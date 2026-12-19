"""Content guardrail: is this actually tennis?

The file guardrails (video.py) prove an upload is a real, reasonably sized
video. They say nothing about what's in it, and the pipeline can't tell either:
swing detection finds wrist-speed peaks RELATIVE to the clip's own maximum, so
anyone moving their arms -- dancing, dribbling, writing -- produces "swings",
and Gemini and Claude then get paid to coach it as tennis.

This runs first, before pose tracking and before any paid call. It samples
frames and looks for a tennis racket with an off-the-shelf COCO object detector
(MediaPipe's EfficientDet-Lite2; COCO has a "tennis racket" class).

The rule, from a spike over 6 tennis and 3 non-tennis clips
(cv_spike/racket_spike.py):
  - Score alone can't separate them. The detector called a basketball a
    "tennis racket" at 0.75; real rackets scored 0.79-0.88.
  - How OFTEN a racket appears can. Tennis: a racket in 38-86% of sampled
    frames. Basketball: 17%. Dancing, a classroom: 0%.
  - So can SHAPE. A racket box includes the handle, so it's elongated; a ball
    is square. Tennis clips had 6-12 frames with an elongated racket box out of
    24; the basketball had 1.
Both must hold. The thresholds sit well below the weakest tennis clip, because
the costs aren't symmetric: wrongly rejecting a player is worse than letting
one dance video through. They were tuned on the same 9 clips they were checked
on, so each run logs its numbers for retuning against real uploads.

Fails OPEN: if the check itself breaks (model missing, unreadable frames), the
upload proceeds. A broken guardrail must not take every analysis down with it.
"""

from __future__ import annotations

import logging
import itertools
import math
import os
from dataclasses import dataclass
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# backend/app/guardrails/content.py -> backend/cv_spike/models/
DETECTOR_MODEL_PATH = Path(__file__).parents[2] / "cv_spike" / "models" / "efficientdet_lite2.tflite"


def _env(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


SAMPLE_FRAMES = int(_env("TENNIS_CHECK_FRAMES", 24))
MIN_RACKET_RATE = _env("TENNIS_CHECK_MIN_RACKET_RATE", 0.25)
MIN_ELONGATED_FRAMES = int(_env("TENNIS_CHECK_MIN_ELONGATED_FRAMES", 2))
RACKET_MIN_SCORE = 0.3
# Longer side / shorter side. A racket seen with its handle is ~1.5-4; a ball,
# or a racket head seen alone, is ~1.0-1.3.
ELONGATED_ASPECT = 1.4
ENABLED = os.environ.get("TENNIS_CHECK_ENABLED", "true").lower() != "false"

NOT_TENNIS = (
    "This doesn't look like tennis, we couldn't find a tennis racket in enough of "
    "the video. Upload a clip of your groundstrokes with your racket in view, "
    "ideally filmed from behind the baseline."
)


@dataclass(frozen=True)
class FrameSignal:
    """The best racket seen in one sampled frame."""

    racket_score: float = 0.0
    racket_aspect: float = 0.0  # of the best racket box; 0 when none

    @property
    def has_racket(self) -> bool:
        return self.racket_score >= RACKET_MIN_SCORE

    @property
    def has_elongated_racket(self) -> bool:
        return self.has_racket and self.racket_aspect >= ELONGATED_ASPECT


@dataclass(frozen=True)
class Verdict:
    is_tennis: bool
    frames: int
    racket_frames: int
    elongated_frames: int
    checked: bool = True  # False when the check couldn't run and failed open

    def summary(self) -> dict:
        return {
            "is_tennis": self.is_tennis,
            "checked": self.checked,
            "frames": self.frames,
            "racket_frames": self.racket_frames,
            "elongated_frames": self.elongated_frames,
        }


def judge(
    signals: list[FrameSignal],
    min_racket_rate: float = MIN_RACKET_RATE,
    min_elongated: int = MIN_ELONGATED_FRAMES,
) -> Verdict:
    """The decision, separate from the detector so it can be tested alone."""
    n = len(signals)
    rackets = sum(s.has_racket for s in signals)
    elongated = sum(s.has_elongated_racket for s in signals)
    if n == 0:
        return Verdict(is_tennis=True, frames=0, racket_frames=0, elongated_frames=0, checked=False)
    return Verdict(
        is_tennis=rackets >= math.ceil(min_racket_rate * n) and elongated >= min_elongated,
        frames=n,
        racket_frames=rackets,
        elongated_frames=elongated,
    )


# Frames are shrunk to this long edge as they're read. The detector looks at
# 448px regardless, and even the person crop is larger than that at 1080p, so
# nothing is lost -- while a 4K frame is 25MB, and this runs on a 1GB machine.
MAX_FRAME_EDGE_PX = 1920


def _sample_frames(video_path: Path, n: int) -> Iterator[np.ndarray]:
    """Up to n frames spread over the clip, skipping the first and last 5%
    (phone clips start and end on the recorder fumbling with the screen).

    A generator, so only one frame is in memory at a time and an early accept
    skips decoding the rest. Holding all 24 at 4K would be ~600MB.
    """
    cap = cv2.VideoCapture(str(video_path))
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            return
        for i in np.linspace(total * 0.05, total * 0.95, n).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, frame = cap.read()
            if not ok:
                continue
            h, w = frame.shape[:2]
            scale = MAX_FRAME_EDGE_PX / max(h, w)
            if scale < 1:
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            yield frame
    finally:
        cap.release()


def _detect(detector, bgr: np.ndarray) -> list:
    import mediapipe as mp

    rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)).detections


def _frame_signal(detector, frame: np.ndarray) -> FrameSignal:
    """Best racket in a frame, looked for twice: in the whole frame, then in a
    crop around the most confident person. The detector shrinks its input to
    448px, which leaves a racket filmed from behind the baseline a few pixels
    wide; in the crop it's several times larger. The spike showed the second
    look roughly doubles how often a real racket is found."""
    h, w = frame.shape[:2]
    best = FrameSignal()
    person = None
    person_score = 0.0

    def consider(score: float, bw: float, bh: float) -> None:
        nonlocal best
        if score > best.racket_score:
            best = FrameSignal(score, max(bw, bh) / max(1.0, min(bw, bh)))

    for d in _detect(detector, frame):
        c, b = d.categories[0], d.bounding_box
        if c.category_name == "tennis racket":
            consider(c.score, b.width, b.height)
        elif c.category_name == "person" and c.score > person_score:
            person, person_score = b, c.score

    if person is not None:
        # Expanded well past the body: at contact the racket is an arm's
        # length plus a racket's length from the torso.
        cx, cy = person.origin_x + person.width / 2, person.origin_y + person.height / 2
        side = max(person.width * 2.2, person.height * 1.4)
        x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
        x1, y1 = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
        crop = frame[y0:y1, x0:x1]
        if crop.size:
            for d in _detect(detector, crop):
                c, b = d.categories[0], d.bounding_box
                if c.category_name == "tennis racket":
                    consider(c.score, b.width, b.height)
    return best


def check_tennis(video_path: str | Path, model_path: Path = DETECTOR_MODEL_PATH) -> Verdict:
    """Sample the clip and judge whether it's tennis. Never raises."""
    if not ENABLED:
        return Verdict(is_tennis=True, frames=0, racket_frames=0, elongated_frames=0, checked=False)
    try:
        frames = _sample_frames(Path(video_path), SAMPLE_FRAMES)
        # Read one frame before loading the model: an unreadable file needs no
        # detector, and the file guardrails or pose extraction will report it.
        first = next(frames, None)
        if first is None:
            return judge([])

        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import ObjectDetector, ObjectDetectorOptions, RunningMode

        options = ObjectDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(model_path), delegate=BaseOptions.Delegate.CPU),
            running_mode=RunningMode.IMAGE,
            score_threshold=0.15,
            category_allowlist=["person", "tennis racket"],
            max_results=10,
        )
        signals: list[FrameSignal] = []
        # Against the planned sample size. Frames that fail to decode make the
        # real denominator smaller, which only makes this bar easier to clear.
        needed = math.ceil(MIN_RACKET_RATE * SAMPLE_FRAMES)
        accepted_early = False
        with ObjectDetector.create_from_options(options) as detector:
            for frame in itertools.chain([first], frames):
                signals.append(_frame_signal(detector, frame))
                # Accept early once both bars are cleared: more frames can only
                # add rackets. Rejecting needs every frame, which is why this
                # runs in the background rather than in the upload request.
                if (sum(s.has_racket for s in signals) >= needed
                        and sum(s.has_elongated_racket for s in signals) >= MIN_ELONGATED_FRAMES):
                    accepted_early = True
                    break
        if accepted_early:
            # Unread frames count as racket-less, so the rate is still over
            # the whole sample -- and still clears the bar.
            signals += [FrameSignal()] * (SAMPLE_FRAMES - len(signals))
        return judge(signals)
    except Exception:
        logger.exception("Tennis check failed; letting %s through unchecked", Path(video_path).name)
        return Verdict(is_tennis=True, frames=0, racket_frames=0, elongated_frames=0, checked=False)
