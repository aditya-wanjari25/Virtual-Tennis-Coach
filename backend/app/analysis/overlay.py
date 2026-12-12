"""The pose track the results page draws over the video.

Metrics are what the analysis keeps; the per-frame landmarks they came from
used to be thrown away. Showing them is the cheapest way to let a player check
the measurement itself -- a skeleton that jumps to the umpire, or lags the arm,
explains a strange piece of feedback better than any metric can.

What's stored is deliberately small:
  - 13 body joints, not MediaPipe's 33 (the face and fingers add nothing a
    viewer can judge at this size);
  - coordinates rounded to 3 decimals (a thousandth of the frame is below one
    pixel on any screen this is drawn on);
  - low-confidence joints as null, so the drawing skips them instead of
    pinning a guessed elbow to the wrong place;
  - gzipped, and served gzipped (see main.get_pose_track).

It's the RAW pose, not the mirrored one metrics use for left-handers: it has
to line up with the real video.

A file beside the video, not a database column: it's bulky, never queried,
and it lives exactly as long as the video it describes, so the retention purge
that deletes one deletes the other.
"""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path

from app.analysis.landmarks import PoseSequence

FORMAT_VERSION = 1

JOINTS = [
    "nose",
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
]

# Below this MediaPipe is guessing, typically at a limb hidden behind the body.
MIN_VISIBILITY = 0.5


def pose_track(pose: PoseSequence) -> dict:
    """Compact, JSON-ready track: one entry in `t` and `xy` per detected frame.

    xy[i] is a flat [x0, y0, x1, y1, ...] in JOINTS order, normalized to the
    frame (0..1), with null for a joint MediaPipe wasn't confident about.
    Frames with no detection are simply absent -- the drawing hides the
    skeleton when no frame is close to the playhead.
    """
    xy: list[list[float | None]] = []
    for i in range(len(pose)):
        flat: list[float | None] = []
        for name in JOINTS:
            if pose.visibility[name][i] < MIN_VISIBILITY:
                flat += [None, None]
            else:
                x, y = pose.xy[name][i]
                flat += [round(float(x), 3), round(float(y), 3)]
        xy.append(flat)

    return {
        "version": FORMAT_VERSION,
        "fps": round(float(pose.fps), 3),
        "joints": JOINTS,
        "t": [round(float(t), 3) for t in pose.timestamps_s],
        "xy": xy,
    }


def track_path(storage_dir: Path, job_id: str) -> Path:
    return storage_dir / f"{job_id}.pose.json.gz"


def save_track(track: dict, path: Path) -> None:
    """Write atomically: a crash mid-write must not leave a truncated gzip
    that the endpoint then serves as if it were whole."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(track, separators=(",", ":")).encode()))
    os.replace(tmp, path)
