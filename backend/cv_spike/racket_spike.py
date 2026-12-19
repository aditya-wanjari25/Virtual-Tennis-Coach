"""Spike: can an off-the-shelf COCO detector tell, at upload time, that a clip
is tennis -- by finding a person and a tennis racket in a handful of frames?

The risk being measured is FALSE REJECTION of real tennis footage: from behind
the baseline the racket is small and motion-blurred, and the detector shrinks
every frame to 448px before looking. So each sampled frame is tried twice:
  full  -- the whole frame, as the detector would see an upload;
  crop  -- a box around the most confident person, expanded so an outstretched
           racket arm still fits, then detected again at a larger relative size.

Run from backend/:  uv run python cv_spike/racket_spike.py [videos...]
Writes contact sheets (sampled frames with boxes) to --out for eyeballing.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import ObjectDetector, ObjectDetectorOptions, RunningMode

HERE = Path(__file__).parent
MODEL = HERE / "models" / "efficientdet_lite2.tflite"
CLASSES = ["person", "tennis racket", "sports ball"]


@dataclass
class FrameResult:
    t: float
    person: float = 0.0
    racket_full: float = 0.0
    racket_crop: float = 0.0
    ball: float = 0.0
    boxes: list = field(default_factory=list)  # (label, score, x, y, w, h) in full-frame px


def sample_frames(path: Path, n: int) -> list[tuple[float, np.ndarray]]:
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # Skip the first/last 5%: phone clips often start and end on the recorder's fumbling.
    idxs = np.linspace(total * 0.05, total * 0.95, n).astype(int)
    out = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if ok:
            out.append((cap.get(cv2.CAP_PROP_POS_MSEC) / 1000, frame))
    cap.release()
    return out


def detect(detector: ObjectDetector, bgr: np.ndarray):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))).detections


def analyse_frame(detector: ObjectDetector, t: float, frame: np.ndarray) -> FrameResult:
    r = FrameResult(t=t)
    h, w = frame.shape[:2]
    best_person = None
    for d in detect(detector, frame):
        c = d.categories[0]
        b = d.bounding_box
        r.boxes.append((c.category_name, c.score, b.origin_x, b.origin_y, b.width, b.height))
        if c.category_name == "person" and c.score > r.person:
            r.person, best_person = c.score, b
        elif c.category_name == "tennis racket":
            r.racket_full = max(r.racket_full, c.score)
        elif c.category_name == "sports ball":
            r.ball = max(r.ball, c.score)

    if best_person is not None:
        # Expand: the racket can extend well beyond the body box at contact.
        cx = best_person.origin_x + best_person.width / 2
        cy = best_person.origin_y + best_person.height / 2
        side = max(best_person.width * 2.2, best_person.height * 1.4)
        x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
        x1, y1 = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
        crop = frame[y0:y1, x0:x1]
        if crop.size:
            for d in detect(detector, crop):
                c = d.categories[0]
                b = d.bounding_box
                if c.category_name == "tennis racket":
                    if c.score > r.racket_crop:
                        r.racket_crop = c.score
                    r.boxes.append(("racket(crop)", c.score, x0 + b.origin_x, y0 + b.origin_y, b.width, b.height))
                elif c.category_name == "sports ball":
                    r.boxes.append(("ball(crop)", c.score, x0 + b.origin_x, y0 + b.origin_y, b.width, b.height))
    return r


def contact_sheet(frames: list[tuple[float, np.ndarray]], results: list[FrameResult], dest: Path) -> None:
    tiles = []
    for (t, frame), r in zip(frames, results):
        img = frame.copy()
        for label, score, x, y, bw, bh in r.boxes:
            color = {"person": (255, 255, 255), "tennis racket": (76, 240, 212),
                     "racket(crop)": (0, 200, 255), "sports ball": (0, 255, 0),
                     "ball(crop)": (0, 160, 0)}[label]
            cv2.rectangle(img, (int(x), int(y)), (int(x + bw), int(y + bh)), color, 3)
            cv2.putText(img, f"{label} {score:.2f}", (int(x), max(20, int(y) - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        cv2.putText(img, f"{t:.1f}s", (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 255), 3)
        tiles.append(cv2.resize(img, (480, int(480 * img.shape[0] / img.shape[1]))))
    rows = [np.hstack(tiles[i:i + 4] + [np.zeros_like(tiles[0])] * (4 - len(tiles[i:i + 4])))
            for i in range(0, len(tiles), 4)]
    cv2.imwrite(str(dest), np.vstack(rows))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="*", type=Path)
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--out", type=Path, default=HERE / "output" / "racket_spike")
    args = ap.parse_args()
    videos = args.videos or sorted(p for p in (HERE / "sample_videos").iterdir() if not p.name.startswith("."))
    args.out.mkdir(parents=True, exist_ok=True)

    options = ObjectDetectorOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL), delegate=BaseOptions.Delegate.CPU),
        running_mode=RunningMode.IMAGE,
        score_threshold=0.15,
        category_allowlist=CLASSES,
        max_results=10,
    )
    print(f"{'video':32} {'n':>3} {'person≥.5':>9} {'rkt full≥.3':>11} {'rkt crop≥.3':>11} "
          f"{'rkt any≥.3':>10} {'rkt any≥.2':>10} {'max rkt':>7} {'ms/frame':>8}")
    with ObjectDetector.create_from_options(options) as detector:
        for path in videos:
            frames = sample_frames(path, args.frames)
            start = time.perf_counter()
            results = [analyse_frame(detector, t, f) for t, f in frames]
            ms = (time.perf_counter() - start) * 1000 / max(1, len(frames))
            n = len(results)
            best = [max(r.racket_full, r.racket_crop) for r in results]
            print(f"{path.name[:32]:32} {n:>3} "
                  f"{sum(r.person >= .5 for r in results):>9} "
                  f"{sum(r.racket_full >= .3 for r in results):>11} "
                  f"{sum(r.racket_crop >= .3 for r in results):>11} "
                  f"{sum(b >= .3 for b in best):>10} "
                  f"{sum(b >= .2 for b in best):>10} "
                  f"{max(best, default=0):>7.2f} {ms:>8.0f}")
            contact_sheet(frames, results, args.out / f"{path.stem}.jpg")


if __name__ == "__main__":
    main()
