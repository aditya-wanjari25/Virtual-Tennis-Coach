"""Tests for left-handed support (app/analysis/handedness.py).

The central claim is that a left-hander, mirrored, IS a right-hander -- so the
strongest test builds a synthetic right-handed swing, makes the left-handed
version of it by hand, and checks the pipeline measures both identically.
"""

from __future__ import annotations

import math
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from app import main
from app.analysis.handedness import as_right_handed, describe, mirrored
from app.analysis.landmarks import LANDMARK_NAMES, PoseSequence
from app.analysis.metrics import compute_swing_metrics
from app.analysis.phases import segment_swings
from app.models import JobModel

FPS = 30.0
N = 90  # 3s


def _right_handed_swing() -> PoseSequence:
    """A crude but structurally real forehand, viewed from behind.

    Body still and square, shoulders rotating and back, and the right wrist
    sweeping across the body with one fast pass at t=1.5s -- enough for swing
    segmentation to find one swing and for every metric to be non-trivial.
    """
    t = np.arange(N) / FPS
    base = {name: np.tile([0.5, 0.5], (N, 1)).astype(float) for name in LANDMARK_NAMES}

    turn = 0.25 * np.sin(np.pi * t / 3)  # shoulder line tilts through the swing
    base["left_shoulder"] = np.column_stack([0.45 - 0.0 * t, 0.40 - turn * 0.1])
    base["right_shoulder"] = np.column_stack([0.55 + 0.0 * t, 0.40 + turn * 0.1])
    base["left_hip"] = np.column_stack([np.full(N, 0.46), np.full(N, 0.60)])
    base["right_hip"] = np.column_stack([np.full(N, 0.54), np.full(N, 0.61)])
    base["left_ankle"] = np.column_stack([np.full(N, 0.42), np.full(N, 0.90)])
    base["right_ankle"] = np.column_stack([np.full(N, 0.60), np.full(N, 0.90)])

    # Wrist: slow, then a fast sweep from far right to far left around 1.5s.
    sweep = 1 / (1 + np.exp(-(t - 1.5) * 12))
    base["right_wrist"] = np.column_stack([0.75 - 0.4 * sweep, 0.50 - 0.15 * sweep])
    base["left_wrist"] = np.column_stack([np.full(N, 0.48), np.full(N, 0.55)])

    return PoseSequence(
        xy=base,
        visibility={name: np.ones(N) for name in LANDMARK_NAMES},
        timestamps_s=t,
        fps=FPS,
    )


def _left_handed_version(pose: PoseSequence) -> PoseSequence:
    """What a left-hander making the same swing looks like on camera: the
    whole scene flipped, with each joint still labelled by the player's own
    side. Written out independently of mirrored() so the test isn't circular."""
    xy = {}
    for name in LANDMARK_NAMES:
        if name.startswith("left_"):
            source = "right_" + name[len("left_"):]
        elif name.startswith("right_"):
            source = "left_" + name[len("right_"):]
        elif name.endswith("_left"):
            source = name[: -len("left")] + "right"
        elif name.endswith("_right"):
            source = name[: -len("right")] + "left"
        else:
            source = name
        flipped = pose.xy[source].copy()
        flipped[:, 0] = 1.0 - flipped[:, 0]
        xy[name] = flipped
    return PoseSequence(xy=xy, visibility=pose.visibility, timestamps_s=pose.timestamps_s, fps=pose.fps)


def _metrics(pose: PoseSequence) -> list[dict]:
    swings = segment_swings(pose, hand="right")
    return [asdict(compute_swing_metrics(pose, s, hand="right")) for s in swings]


def _assert_same_metrics(actual: list[dict], expected: list[dict]) -> None:
    """Equal up to float noise: 1 - x is not bit-exact."""
    assert len(actual) == len(expected)
    for got_swing, want_swing in zip(actual, expected):
        for key, want in want_swing.items():
            got = got_swing[key]
            if isinstance(want, float):
                assert math.isclose(got, want, abs_tol=1e-9), key
            else:
                assert got == want, key


# --- the transform ----------------------------------------------------------

def test_mirroring_flips_x_and_swaps_sides():
    pose = _right_handed_swing()
    m = mirrored(pose)
    np.testing.assert_allclose(m.xy["left_wrist"][:, 0], 1.0 - pose.xy["right_wrist"][:, 0])
    np.testing.assert_allclose(m.xy["left_wrist"][:, 1], pose.xy["right_wrist"][:, 1])
    np.testing.assert_allclose(m.xy["nose"][:, 0], 1.0 - pose.xy["nose"][:, 0])


def test_mirroring_handles_suffix_side_names():
    """MediaPipe's mouth landmarks put the side at the end."""
    pose = _right_handed_swing()
    pose.xy["mouth_left"][:, 0] = 0.3
    assert np.allclose(mirrored(pose).xy["mouth_right"][:, 0], 0.7)


def test_mirroring_twice_is_the_identity():
    pose = _right_handed_swing()
    twice = mirrored(mirrored(pose))
    for name in LANDMARK_NAMES:
        np.testing.assert_allclose(twice.xy[name], pose.xy[name])


def test_mirroring_does_not_mutate_its_input():
    pose = _right_handed_swing()
    before = pose.xy["right_wrist"].copy()
    mirrored(pose)
    np.testing.assert_array_equal(pose.xy["right_wrist"], before)


def test_right_handers_are_passed_through_untouched():
    pose = _right_handed_swing()
    assert as_right_handed(pose, "right") is pose


# --- the claim that matters -------------------------------------------------

def test_a_mirrored_left_hander_measures_like_the_right_hander():
    righty = _right_handed_swing()
    lefty = _left_handed_version(righty)

    expected = _metrics(righty)
    assert len(expected) == 1
    _assert_same_metrics(_metrics(as_right_handed(lefty, "left")), expected)


def test_without_mirroring_a_left_hander_is_mismeasured():
    """Guards the guard: if this ever passes unmirrored, the test above has
    stopped proving anything (e.g. the synthetic swing became symmetric)."""
    righty = _right_handed_swing()
    lefty = _left_handed_version(righty)
    assert _metrics(lefty) != _metrics(righty)


# --- prompts ----------------------------------------------------------------

def test_prompts_name_the_hand():
    assert "LEFT-handed" in describe("left")
    assert "mirrored" in describe("left")
    assert describe("right") == "The player is right-handed."


# --- the pipeline uses the stored hand --------------------------------------

def test_pipeline_mirrors_and_informs_models_for_left_handers(monkeypatch, tmp_path: Path):
    """Read from the job row, so a recovered re-run keeps the player's hand."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    import tests.test_job_recovery  # noqa: F401 -- registers the SQLite JSONB shim
    from app.db import Base

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    make_session = sessionmaker(bind=engine, expire_on_commit=False)
    monkeypatch.setattr(main, "get_session", make_session)

    session = make_session()
    session.add(JobModel(id="job", status="pending", video_key="job.mp4", hand="left",
                         created_at=datetime.now(timezone.utc)))
    session.commit()
    session.close()

    raw = _left_handed_version(_right_handed_swing())
    seen: dict = {}
    monkeypatch.setattr(main, "extract_pose_sequence", lambda path: raw)

    def fake_perception(path, pose, swings, hand):
        seen["perception_pose"], seen["perception_hand"] = pose, hand
        return None

    def fake_coach(metrics, obs, hand):
        seen["metrics"], seen["coach_hand"] = metrics, hand
        return "ok"

    monkeypatch.setattr(main, "analyze_video", fake_perception)
    monkeypatch.setattr(main, "analyze_swings", fake_coach)

    main._process_video("job", tmp_path / "job.mp4")

    assert seen["perception_hand"] == seen["coach_hand"] == "left"
    assert seen["perception_pose"] is raw  # Gemini's timestamps come from the real video
    _assert_same_metrics(seen["metrics"], _metrics(_right_handed_swing()))


# Only values that fail validation: anything accepted would reach the real
# handler and the developer's database. (An empty field counts as "not sent"
# to FastAPI and falls back to "right", which is the behaviour we want.)
@pytest.mark.parametrize("bad", ["Left", "ambidextrous"])
def test_upload_rejects_an_unknown_hand(bad, clip: Path):
    from fastapi.testclient import TestClient

    client = TestClient(main.app)
    with clip.open("rb") as f:
        res = client.post("/videos", files={"file": ("clip.mp4", f, "video/mp4")}, data={"hand": bad})
    assert res.status_code == 422
