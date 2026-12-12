"""The pose track behind the skeleton overlay: what's kept, how it's stored,
and how it's served."""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
from fastapi.testclient import TestClient

from app import main
from app.analysis.landmarks import LANDMARK_NAMES, PoseSequence
from app.analysis.overlay import JOINTS, pose_track, save_track, track_path
from app.models import JobModel


def _pose(n: int = 3, visibility: float = 0.9) -> PoseSequence:
    xy = {name: np.array([[0.123456 + i * 0.01, 0.5] for i in range(n)]) for name in LANDMARK_NAMES}
    vis = {name: np.full(n, visibility) for name in LANDMARK_NAMES}
    return PoseSequence(xy=xy, visibility=vis, timestamps_s=np.arange(n) / 30, fps=30.0)


def _add_job(make_session, job_id: str = "job") -> None:
    session = make_session()
    session.add(JobModel(id=job_id, status="pending", video_key=f"{job_id}.mp4",
                         created_at=datetime.now(timezone.utc)))
    session.commit()
    session.close()


# --- the track -----------------------------------------------------------------

def test_one_entry_per_frame_with_every_joint():
    track = pose_track(_pose(n=4))
    assert len(track["t"]) == len(track["xy"]) == 4
    assert all(len(frame) == 2 * len(JOINTS) for frame in track["xy"])
    assert track["joints"] == JOINTS


def test_coordinates_are_rounded():
    track = pose_track(_pose())
    assert track["xy"][0][0] == 0.123
    assert track["t"][1] == 0.033


def test_unsure_joints_are_null_not_guessed():
    pose = _pose()
    pose.visibility["right_elbow"][1] = 0.2
    frame = pose_track(pose)["xy"][1]
    i = JOINTS.index("right_elbow")
    assert frame[2 * i] is None and frame[2 * i + 1] is None
    assert frame[2 * JOINTS.index("left_elbow")] is not None


def test_track_is_valid_json():
    pose = _pose()
    pose.visibility["nose"][:] = 0.0
    json.loads(json.dumps(pose_track(pose)))  # null, not NaN


def test_save_writes_gzip_and_leaves_no_temp_file(tmp_path):
    path = track_path(tmp_path, "job")
    save_track(pose_track(_pose()), path)
    assert json.loads(gzip.decompress(path.read_bytes()))["version"] == 1
    assert [p.name for p in tmp_path.iterdir()] == [path.name]


# --- the pipeline --------------------------------------------------------------

@dataclass
class _Metrics:
    contact_time_s: float = 1.0


def _stub_pipeline(monkeypatch, pose):
    monkeypatch.setattr(main, "extract_pose_sequence", lambda path: pose)
    monkeypatch.setattr(main, "segment_swings", lambda pose, hand: ["swing"])
    monkeypatch.setattr(main, "compute_swing_metrics", lambda pose, swing, hand: _Metrics())
    monkeypatch.setattr(main, "analyze_video", lambda path, pose, swings, hand: None)
    monkeypatch.setattr(main, "analyze_swings", lambda metrics, obs, hand: "Turn your shoulders.")


def test_a_finished_analysis_saves_the_raw_pose(db, monkeypatch):
    _add_job(db)
    session = db()
    session.get(JobModel, "job").hand = "left"
    session.commit()
    session.close()
    pose = _pose()
    _stub_pipeline(monkeypatch, pose)

    main._process_video("job", main.STORAGE_DIR / "job.mp4")

    track = json.loads(gzip.decompress(track_path(main.STORAGE_DIR, "job").read_bytes()))
    # Unmirrored even for a left-hander: it's drawn over the real video.
    assert track["xy"][0][0] == round(pose.xy["nose"][0][0], 3)


def test_a_failed_save_does_not_fail_the_analysis(db, monkeypatch):
    _add_job(db)
    _stub_pipeline(monkeypatch, _pose())

    def broken(track, path):
        raise OSError("disk full")

    monkeypatch.setattr(main, "save_track", broken)
    main._process_video("job", main.STORAGE_DIR / "job.mp4")

    session = db()
    assert session.get(JobModel, "job").status == "done"
    session.close()


# --- the endpoint --------------------------------------------------------------

def test_served_gzipped_and_inflated_by_the_client(db):
    _add_job(db)
    save_track(pose_track(_pose()), track_path(main.STORAGE_DIR, "job"))

    res = TestClient(main.app).get("/videos/job/pose")
    assert res.status_code == 200
    assert res.headers["content-encoding"] == "gzip"
    assert res.json()["joints"] == JOINTS  # httpx inflates, as a browser does


def test_an_analysis_without_a_track_is_a_404(db):
    _add_job(db)
    assert TestClient(main.app).get("/videos/job/pose").status_code == 404


def test_an_unknown_job_is_a_404(db):
    assert TestClient(main.app).get("/videos/nope/pose").status_code == 404
