"""Left-handed support by mirroring.

Rather than teach every metric and threshold about two hitting sides, a
left-handed player's pose is mirrored left-to-right before analysis. A mirrored
left-hander IS, geometrically, a right-hander: the racket arm becomes the
"right" arm, the torso turns the right-handed way, and every metric, sign
convention and threshold tuned on right-handed footage applies unchanged.

The mirror is two operations, and it needs both:
  * x -> 1 - x            flips the image (coordinates are normalized to 0-1)
  * left_* <-> right_*    relabels the joints. Flipping alone would leave the
                          player's real left arm labelled "left" while sitting
                          where a right arm would be.

What this does NOT cover is anything that looks at the actual video (Gemini's
perception and the chat's rewatch), which sees the real, unmirrored player.
Those are told the handedness in words instead; see describe().
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from app.analysis.landmarks import PoseSequence

Hand = Literal["right", "left"]
HANDS: tuple[Hand, ...] = ("right", "left")


def _swap_side(name: str) -> str:
    # Token swap rather than prefix swap: MediaPipe also has "mouth_left" /
    # "mouth_right", where the side is a suffix.
    return name.replace("left", "\0").replace("right", "left").replace("\0", "right")


def mirrored(pose: PoseSequence) -> PoseSequence:
    """The same movement as a right-hander would make it. Pure; returns a copy."""

    def flip(xy: np.ndarray) -> np.ndarray:
        out = xy.copy()
        out[:, 0] = 1.0 - out[:, 0]
        return out

    return PoseSequence(
        xy={_swap_side(name): flip(xy) for name, xy in pose.xy.items()},
        visibility={_swap_side(name): vis.copy() for name, vis in pose.visibility.items()},
        timestamps_s=pose.timestamps_s.copy(),
        fps=pose.fps,
    )


def as_right_handed(pose: PoseSequence, hand: Hand) -> PoseSequence:
    """The pose to run metrics on: unchanged for right-handers, mirrored for lefties."""
    return mirrored(pose) if hand == "left" else pose


def describe(hand: Hand) -> str:
    """One sentence for prompts, so every model hears handedness the same way."""
    if hand == "left":
        return (
            "The player is LEFT-handed: their racket is in their left hand, so their "
            "forehand is hit on their left side. Measured metrics were computed on a "
            "mirrored pose, so angle signs follow the right-handed convention; when "
            "talking to the player, refer to their actual left/right sides."
        )
    return "The player is right-handed."
