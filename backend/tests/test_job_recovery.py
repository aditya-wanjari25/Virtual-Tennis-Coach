"""Tests for recovering jobs a dead process left unfinished, and for timing out
jobs that hang in a live one (app/jobs.py, wired up in app/main.py).

The DB-backed tests run against in-memory SQLite rather than Postgres so the
suite needs no database server. The only Postgres-specific thing the jobs table
uses is JSONB, which is compiled as plain JSON for SQLite below; the recovery
logic itself is ordinary SQL.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app import main
from app.db import Base
from app.jobs import (
    INTERRUPTED_TOO_OFTEN,
    TIMED_OUT,
    VIDEO_GONE,
    is_timed_out,
    plan_recovery,
)
from app.models import JobModel


@compiles(JSONB, "sqlite")
def _jsonb_as_json(_type, _compiler, **_kw):
    return "JSON"


NOW = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)


# --- the policy -------------------------------------------------------------

def test_a_job_that_never_started_is_requeued():
    """Accepted, then the process died before the background task ran."""
    assert plan_recovery(attempts=0, video_exists=True).requeue


def test_an_interrupted_job_gets_another_attempt():
    assert plan_recovery(attempts=1, video_exists=True, max_attempts=2).requeue


def test_retries_stop_at_the_cap():
    """A video that reliably kills the process must not crash-loop the machine."""
    plan = plan_recovery(attempts=2, video_exists=True, max_attempts=2)
    assert not plan.requeue
    assert plan.error == INTERRUPTED_TOO_OFTEN


def test_a_missing_video_fails_rather_than_requeues():
    plan = plan_recovery(attempts=0, video_exists=False)
    assert not plan.requeue
    assert plan.error == VIDEO_GONE


def test_a_long_processing_job_times_out():
    assert is_timed_out("processing", NOW - timedelta(seconds=601), NOW, timeout_s=600)


def test_a_healthy_processing_job_does_not_time_out():
    assert not is_timed_out("processing", NOW - timedelta(seconds=90), NOW, timeout_s=600)


@pytest.mark.parametrize("status", ["pending", "done", "error"])
def test_only_processing_jobs_time_out(status):
    """Pending jobs haven't started, so their age isn't evidence of a hang."""
    assert not is_timed_out(status, NOW - timedelta(days=1), NOW, timeout_s=600)


def test_a_job_with_no_start_time_does_not_time_out():
    """Rows from before the started_at column existed."""
    assert not is_timed_out("processing", None, NOW, timeout_s=600)


# --- against a database -----------------------------------------------------

@pytest.fixture
def db(monkeypatch, tmp_path: Path):
    """In-memory DB plus a storage dir, both swapped into app.main."""
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    make_session = sessionmaker(bind=engine, expire_on_commit=False)
    monkeypatch.setattr(main, "get_session", make_session)
    monkeypatch.setattr(main, "STORAGE_DIR", tmp_path)
    return make_session


def _add(db, job_id: str, status: str, attempts: int = 0, video: bool = True, **fields) -> None:
    session = db()
    session.add(
        JobModel(id=job_id, status=status, attempts=attempts, video_key=f"{job_id}.mp4", **fields)
    )
    session.commit()
    session.close()
    if video:
        (main.STORAGE_DIR / f"{job_id}.mp4").write_bytes(b"video")


def _get(db, job_id: str) -> JobModel:
    session = db()
    job = session.get(JobModel, job_id)
    session.close()
    return job


def test_startup_recovery_sorts_orphans_correctly(db):
    _add(db, "interrupted", "processing", attempts=1, stage="watching")
    _add(db, "never-started", "pending", attempts=0)
    _add(db, "crash-looping", "processing", attempts=2)
    _add(db, "purged", "processing", attempts=1, video=False)
    _add(db, "finished", "done", attempts=1, feedback="Nice swing")

    requeued = main._recover_interrupted_jobs()

    assert [job_id for job_id, _ in requeued] == ["interrupted", "never-started"]
    assert requeued[0][1] == main.STORAGE_DIR / "interrupted.mp4"

    interrupted = _get(db, "interrupted")
    assert (interrupted.status, interrupted.stage) == ("pending", None)  # stale stage cleared

    assert _get(db, "crash-looping").error == INTERRUPTED_TOO_OFTEN
    assert _get(db, "purged").error == VIDEO_GONE

    finished = _get(db, "finished")
    assert (finished.status, finished.feedback) == ("done", "Nice swing")


def test_startup_recovery_with_nothing_to_do(db):
    assert main._recover_interrupted_jobs() == []


@pytest.fixture
def fake_pipeline(monkeypatch):
    """Stub the CV and LLM stages: these tests are about job bookkeeping."""
    monkeypatch.setattr(main, "extract_pose_sequence", lambda path: "pose")
    monkeypatch.setattr(main, "segment_swings", lambda pose, hand: ["swing"])
    monkeypatch.setattr(main, "compute_swing_metrics", lambda pose, swing, hand: _Metrics())
    monkeypatch.setattr(main, "analyze_video", lambda path, pose, swings, hand: {"swings": []})
    monkeypatch.setattr(main, "analyze_swings", lambda metrics, obs, hand: "Turn your shoulders.")


class _Metrics:
    """asdict() needs a dataclass; this stands in for SwingMetrics."""

    __dataclass_fields__: dict = {}


def test_a_run_is_counted_and_stamped(db, fake_pipeline):
    _add(db, "job", "pending", attempts=1)

    main._process_video("job", main.STORAGE_DIR / "job.mp4")

    job = _get(db, "job")
    assert job.status == "done"
    assert job.feedback == "Turn your shoulders."
    assert job.attempts == 2
    assert job.started_at is not None


def test_a_late_result_does_not_overwrite_a_timeout(db, fake_pipeline, monkeypatch):
    """The hung run can't be killed, so it may finish after the client was
    told it failed. It must not flip the job back to done."""
    _add(db, "job", "pending")

    def coach_after_timeout(metrics, obs, hand):
        # While "hung" here, a poll times the job out from another session.
        session = db()
        job = session.get(JobModel, "job")
        job.status, job.error = "error", TIMED_OUT
        session.commit()
        session.close()
        return "Too late."

    monkeypatch.setattr(main, "analyze_swings", coach_after_timeout)
    main._process_video("job", main.STORAGE_DIR / "job.mp4")

    job = _get(db, "job")
    assert (job.status, job.error, job.feedback) == ("error", TIMED_OUT, None)


def test_a_failed_run_records_its_error(db, fake_pipeline, monkeypatch):
    _add(db, "job", "pending")
    monkeypatch.setattr(main, "segment_swings", lambda pose, hand: [])

    main._process_video("job", main.STORAGE_DIR / "job.mp4")

    job = _get(db, "job")
    assert (job.status, job.error) == ("error", "No swings detected in video")


def test_polling_a_hung_job_reports_the_timeout(db):
    _add(db, "job", "processing", attempts=1, stage="watching",
         started_at=datetime.now(timezone.utc) - timedelta(hours=1))

    result = asyncio.run(main.get_video_status("job"))

    assert (result.status, result.stage, result.error) == ("error", None, TIMED_OUT)
    assert _get(db, "job").status == "error"  # persisted, not just reported


def test_polling_a_healthy_job_leaves_it_alone(db):
    _add(db, "job", "processing", attempts=1, stage="watching",
         started_at=datetime.now(timezone.utc) - timedelta(seconds=30))

    result = asyncio.run(main.get_video_status("job"))

    assert (result.status, result.stage) == ("processing", "watching")
