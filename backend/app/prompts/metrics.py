"""How to read the pose metrics -- shared by every prompt that sees them.

The coaching call gets the metrics in its evidence; the chat agent gets them
from get_swing_metrics. Both need the same reading of them, and two of these
facts are easy to get backwards without being told: the angles are 2D
projections (so their absolute values mean little), and finish height is in
image coordinates (so negative is HIGH).
"""

METRIC_CONVENTIONS = """\
How to read the measured metrics:
- All distances are normalized by the player's shoulder width, so they're
  comparable across swings.
- Rotation and separation angles are 2D projections of the shoulder and hip
  lines as seen from behind, not true 3D rotation. They are reliable for
  comparing this player's swings with each other, but their absolute values
  can't be checked against textbook norms. "hip_shoulder_separation_at_contact_deg"
  is a proxy for X-factor / torso coil (shoulders turned further than hips at
  contact, which generates racket speed): read it as more or less coil than
  their other swings, never as "enough" or "too little" on its own.
- "follow_through_finish_height" is in image coordinates, where y grows
  downward: a NEGATIVE value means the wrist finished ABOVE the shoulder, and
  more negative means higher.
- A null field means the torso was too edge-on to the camera to measure
  reliably; "notes" says which. Do not speculate about null fields.
- The metrics do not record whether a swing was a forehand or a backhand.
  Only name the stroke when the visual observations do.
"""
