"""CLI: pose landmarks JSON -> swing metrics -> coaching feedback.

    uv run python -m app.agent.run path/to/landmarks.json [right|left]
"""

from __future__ import annotations

import os
import sys
from dataclasses import asdict
from pathlib import Path

from dotenv import load_dotenv
from langfuse import get_client, observe

from app.agent.analyst import analyze as analyze_swings
from app.analysis.handedness import HANDS, Hand, as_right_handed
from app.analysis.landmarks import load_pose_sequence
from app.analysis.metrics import compute_swing_metrics
from app.analysis.phases import segment_swings

load_dotenv()
os.environ.setdefault("LANGFUSE_TRACING_ENVIRONMENT", "development")  # as in main.py


# Deliberately not "analyze_swing_video": that is the API's trace name, and
# sharing it would make CLI runs indistinguishable from real ones.
@observe(name="analyze_swing_video_cli")
def analyze(landmarks_path: str | Path, hand: Hand = "right") -> str:
    """Metrics-only path -- this CLI works from a landmarks JSON, so there is no
    video to run perception on. Feedback will cover what the metrics can see."""
    pose = as_right_handed(load_pose_sequence(landmarks_path), hand)
    swings = segment_swings(pose, hand="right")
    swing_metrics = [asdict(compute_swing_metrics(pose, s, hand="right")) for s in swings]

    return analyze_swings(swing_metrics, observations=None, hand=hand)


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3 and sys.argv[2] not in HANDS):
        raise SystemExit("Usage: python -m app.agent.run path/to/landmarks.json [right|left]")
    print(analyze(sys.argv[1], *sys.argv[2:]))
    get_client().flush()
