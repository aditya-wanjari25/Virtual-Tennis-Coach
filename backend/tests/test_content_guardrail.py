"""The "is this tennis?" check: the rule, the detector path, and its place in
the pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pytest

from app import main
from app.guardrails import content
from app.guardrails.content import (
    DETECTOR_MODEL_PATH,
    NOT_TENNIS,
    FrameSignal,
    Verdict,
    check_tennis,
    judge,
)
from app.models import JobModel

requires_detector = pytest.mark.skipif(
    not DETECTOR_MODEL_PATH.exists(),
    reason="object detector not present (fetched at Docker build time, not committed)",
)

RACKET = FrameSignal(racket_score=0.8, racket_aspect=2.0)        # racket with its handle
SQUARE = FrameSignal(racket_score=0.8, racket_aspect=1.1)        # a ball, or a head alone
NOTHING = FrameSignal()


# --- the rule ------------------------------------------------------------------

def test_a_tennis_clip_passes():
    # The weakest real tennis clip in the spike: 9 of 24 frames, 6 elongated.
    signals = [RACKET] * 6 + [SQUARE] * 3 + [NOTHING] * 15
    assert judge(signals).is_tennis


def test_an_occasional_false_racket_is_not_enough():
    # The basketball clip: 4 of 24 frames, only 1 elongated.
    signals = [RACKET] * 1 + [SQUARE] * 3 + [NOTHING] * 20
    assert not judge(signals).is_tennis


def test_frequent_but_square_rackets_are_not_enough():
    """Rate alone isn't the rule: a ball in every frame is not a racket."""
    assert not judge([SQUARE] * 24).is_tennis


def test_elongated_rackets_in_too_few_frames_are_not_enough():
    assert not judge([RACKET] * 2 + [NOTHING] * 22).is_tennis


def test_weak_detections_do_not_count():
    faint = FrameSignal(racket_score=0.2, racket_aspect=2.0)
    assert not judge([faint] * 24).is_tennis


def test_the_rate_is_over_the_frames_actually_read():
    # A short clip that yielded 8 frames: 2 elongated rackets is 25%.
    assert judge([RACKET] * 2 + [NOTHING] * 6).is_tennis


def test_no_frames_fails_open():
    verdict = judge([])
    assert verdict.is_tennis and not verdict.checked


# --- the detector --------------------------------------------------------------

@requires_detector
def test_a_clip_with_no_racket_is_rejected(clip: Path):
    """ffmpeg's test pattern: readable video, nothing in it."""
    verdict = check_tennis(clip)
    assert verdict.checked and not verdict.is_tennis
    assert verdict.racket_frames == 0


def test_a_missing_model_fails_open(clip: Path, tmp_path: Path):
    verdict = check_tennis(clip, model_path=tmp_path / "missing.tflite")
    assert verdict.is_tennis and not verdict.checked


def test_an_unreadable_file_fails_open(junk_file: Path):
    verdict = check_tennis(junk_file)
    assert verdict.is_tennis and not verdict.checked


def test_it_can_be_switched_off(clip: Path, monkeypatch):
    monkeypatch.setattr(content, "ENABLED", False)
    assert check_tennis(clip).is_tennis


# The spike's clips, when present. Not committed (they're people's footage),
# so this runs on a developer machine that has them and is skipped elsewhere.
# It is the closest thing to an eval set the check has.
SAMPLES = Path(__file__).parents[1] / "cv_spike" / "sample_videos"
LABELLED = {
    "VIDEO-2026-06-15-01-55-39.mp4": True,
    "VIDEO-2026-06-15-01-57-05.mp4": True,
    "forehand.MOV": True,
    "rijuls-2.mp4": True,
    "rijuls-forehand.mp4": True,
    "rijuls-forehand-2.mp4": True,
    "basketball.mp4": False,
    "dancing.mp4": False,
    "nonTennis.mp4": False,
}


@requires_detector
@pytest.mark.parametrize("name,is_tennis", LABELLED.items())
def test_sample_clips(name: str, is_tennis: bool):
    path = SAMPLES / name
    if not path.exists():
        pytest.skip(f"{name} not present")
    assert check_tennis(path).is_tennis is is_tennis


# --- the pipeline --------------------------------------------------------------

@dataclass
class _Metrics:
    contact_time_s: float = 1.0


def _add_job(make_session) -> None:
    session = make_session()
    session.add(JobModel(id="job", status="pending", video_key="job.mp4",
                         created_at=datetime.now(timezone.utc)))
    session.commit()
    session.close()


def test_a_rejected_clip_stops_before_anything_expensive(db, monkeypatch):
    _add_job(db)
    called = []
    monkeypatch.setattr(main, "check_tennis",
                        lambda path: Verdict(is_tennis=False, frames=24, racket_frames=1, elongated_frames=0))
    monkeypatch.setattr(main, "extract_pose_sequence", lambda path: called.append("pose"))
    monkeypatch.setattr(main, "analyze_video", lambda *a, **k: called.append("gemini"))
    monkeypatch.setattr(main, "analyze_swings", lambda *a, **k: called.append("claude"))

    main._process_video("job", main.STORAGE_DIR / "job.mp4")

    session = db()
    job = session.get(JobModel, "job")
    assert job.status == "error" and job.error == NOT_TENNIS
    session.close()
    assert called == []


def test_an_accepted_clip_carries_on(db, monkeypatch):
    _add_job(db)
    monkeypatch.setattr(main, "check_tennis",
                        lambda path: Verdict(is_tennis=True, frames=24, racket_frames=9, elongated_frames=6))
    monkeypatch.setattr(main, "extract_pose_sequence", lambda path: "pose")
    monkeypatch.setattr(main, "as_right_handed", lambda pose, hand: pose)
    monkeypatch.setattr(main, "segment_swings", lambda pose, hand: ["swing"])
    monkeypatch.setattr(main, "compute_swing_metrics", lambda pose, swing, hand: _Metrics())
    monkeypatch.setattr(main, "analyze_video", lambda path, pose, swings, hand: None)
    monkeypatch.setattr(main, "analyze_swings", lambda metrics, obs, hand: "Turn your shoulders.")

    main._process_video("job", main.STORAGE_DIR / "job.mp4")

    session = db()
    assert session.get(JobModel, "job").status == "done"
    session.close()
