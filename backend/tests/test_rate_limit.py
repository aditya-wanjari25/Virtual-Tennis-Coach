"""Tests for rate limiting (app/guardrails/rate_limit.py) and its wiring into
the upload and chat routes."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

from app import main
from app.guardrails import rate_limit
from app.guardrails.rate_limit import (
    ANALYSIS,
    CHAT,
    Limit,
    RateLimited,
    check,
    client_ip,
    client_key,
    prune,
    record,
)
from app.models import JobModel, UsageEvent

NOW = datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)

PER_CLIENT = Limit(ANALYSIS, 2, timedelta(hours=1), per_client=True, message="slow down")
GLOBAL = Limit(ANALYSIS, 3, timedelta(days=1), per_client=False, message="full today")


def _events(session, kind: str, key: str, *ages: timedelta) -> None:
    for age in ages:
        record(session, kind, key, now=NOW - age)
    session.commit()


# --- the policy -------------------------------------------------------------

def test_under_the_limit_passes(db):
    with db() as s:
        _events(s, ANALYSIS, "alice", timedelta(minutes=5))
        check(s, (PER_CLIENT,), "alice", now=NOW)


def test_at_the_limit_is_refused(db):
    with db() as s:
        _events(s, ANALYSIS, "alice", timedelta(minutes=50), timedelta(minutes=5))
        with pytest.raises(RateLimited) as e:
            check(s, (PER_CLIENT,), "alice", now=NOW)
    assert e.value.message == "slow down"
    # The oldest event (50 min ago) frees its slot in ~10 minutes.
    assert 600 <= e.value.retry_after_s <= 602


def test_one_client_does_not_use_up_anothers_allowance(db):
    with db() as s:
        _events(s, ANALYSIS, "alice", timedelta(minutes=1), timedelta(minutes=2))
        check(s, (PER_CLIENT,), "bob", now=NOW)


def test_events_outside_the_window_do_not_count(db):
    with db() as s:
        _events(s, ANALYSIS, "alice", timedelta(hours=2), timedelta(hours=3))
        check(s, (PER_CLIENT,), "alice", now=NOW)


def test_kinds_are_counted_separately(db):
    """Chatting about an analysis must not use up upload allowance."""
    with db() as s:
        _events(s, CHAT, "alice", timedelta(minutes=1), timedelta(minutes=2))
        check(s, (PER_CLIENT,), "alice", now=NOW)


def test_the_global_cap_counts_every_client(db):
    """The backstop for requests spread across many addresses."""
    with db() as s:
        for who in ("a", "b", "c"):
            _events(s, ANALYSIS, who, timedelta(hours=5))
        with pytest.raises(RateLimited) as e:
            check(s, (GLOBAL,), "someone-new", now=NOW)
    assert e.value.message == "full today"


def test_a_zero_limit_is_disabled(db):
    off = Limit(ANALYSIS, 0, timedelta(hours=1), per_client=True, message="never")
    with db() as s:
        _events(s, ANALYSIS, "alice", *[timedelta(minutes=i) for i in range(1, 10)])
        check(s, (off,), "alice", now=NOW)


def test_prune_drops_only_expired_events(db):
    with db() as s:
        _events(s, ANALYSIS, "alice", timedelta(hours=1), timedelta(days=2))
        assert prune(s, now=NOW) == 1
        assert s.query(UsageEvent).count() == 1


# --- identifying a client ---------------------------------------------------

def _request(headers: dict[str, str] | None = None, host: str = "10.0.0.1") -> Request:
    raw = [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]
    return Request({"type": "http", "headers": raw, "client": (host, 1234)})


def test_fly_client_ip_is_trusted_on_fly(monkeypatch):
    monkeypatch.setenv("FLY_APP_NAME", "virtual-tennis-coach")
    assert client_ip(_request({"Fly-Client-IP": "203.0.113.7"})) == "203.0.113.7"


def test_fly_client_ip_is_ignored_elsewhere(monkeypatch):
    """Off Fly, nothing strips the header, so trusting it would let a client
    choose a fresh identity per request."""
    monkeypatch.delenv("FLY_APP_NAME", raising=False)
    assert client_ip(_request({"Fly-Client-IP": "203.0.113.7"})) == "10.0.0.1"


def test_client_keys_are_stable_and_do_not_contain_the_ip():
    key = client_key("203.0.113.7")
    assert key == client_key("203.0.113.7")
    assert key != client_key("203.0.113.8")
    assert "203.0.113.7" not in key


# --- the routes ---------------------------------------------------------------

@pytest.fixture
def tight_limits(monkeypatch):
    monkeypatch.setattr(rate_limit, "UPLOAD_LIMITS", (Limit(ANALYSIS, 1, timedelta(hours=1), True, "slow down"),))
    monkeypatch.setattr(rate_limit, "CHAT_LIMITS", (Limit(CHAT, 1, timedelta(hours=1), True, "too chatty"),))


@pytest.fixture
def client(db, monkeypatch, tight_limits) -> TestClient:
    # TestClient runs background tasks inline; the pipeline isn't under test.
    monkeypatch.setattr(main, "_process_video", lambda job_id, path: None)
    return TestClient(main.app)


def _upload(client: TestClient, clip: Path):
    with clip.open("rb") as f:
        return client.post("/videos", files={"file": ("clip.mp4", f, "video/mp4")})


def test_upload_is_limited_with_retry_after(client, clip: Path):
    assert _upload(client, clip).status_code == 200
    res = _upload(client, clip)
    assert res.status_code == 429
    assert res.json()["detail"] == "slow down"
    assert int(res.headers["Retry-After"]) > 0


def test_a_limited_upload_leaves_no_file_behind(client, clip: Path):
    _upload(client, clip)
    _upload(client, clip)
    assert len(list(main.STORAGE_DIR.iterdir())) == 1  # only the accepted one


def test_rejected_uploads_do_not_use_up_the_allowance(client, junk_file: Path):
    """A file that fails validation never reaches an LLM, so it's free."""
    with junk_file.open("rb") as f:
        assert client.post("/videos", files={"file": ("junk.mp4", f, "video/mp4")}).status_code != 200
    with junk_file.open("rb") as f:
        assert client.post("/videos", files={"file": ("junk.mp4", f, "video/mp4")}).status_code != 429


def test_a_failed_job_insert_removes_the_stored_video(client, clip: Path, monkeypatch):
    def broken_record(session, kind, key, now=None):
        raise RuntimeError("database went away")

    monkeypatch.setattr(rate_limit, "record", broken_record)
    with pytest.raises(RuntimeError):
        _upload(client, clip)
    assert list(main.STORAGE_DIR.iterdir()) == []


def test_chat_is_limited(client, db, monkeypatch):
    with db() as s:
        s.add(JobModel(id="job", status="done", video_key="job.mp4"))
        s.commit()
    monkeypatch.setattr(main, "chat_ask", lambda job_id, message: "Swing 1.")

    assert client.post("/videos/job/chat", json={"message": "Best swing?"}).status_code == 200
    res = client.post("/videos/job/chat", json={"message": "And now?"})
    assert res.status_code == 429
    assert res.json()["detail"] == "too chatty"
