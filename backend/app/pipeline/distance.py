"""Monocular distance estimation.

Two cues are combined:

* **Pinhole prior** - ``d = f * H / h_px`` using a typical real-world height
  ``H`` for the object class. Needs the camera focal length in pixels.
* **Relative depth** - MiDaS gives *relative inverse depth*. It is converted to
  metres by scaling it so that it agrees (in the median) with the pinhole
  estimates of the same frame.

These are rough estimates: real object sizes vary, the focal length is derived
from an *assumed* horizontal field of view, and MiDaS depth is only relative.
Do not use them for safety decisions.
"""

import numpy as np

# Typical real-world heights in metres. Both BDD100K and COCO class names are
# listed so the same code works with the pretrained and the fine-tuned model.
# Classes without a reliable height (traffic lights, signs, ...) are omitted;
# they get ``distance_m = None`` instead of a made-up number.
HEIGHTS = {
    "car": 1.5,
    "truck": 3.0,
    "bus": 3.2,
    "person": 1.7,
    "rider": 1.7,
    "bike": 1.5,
    "bicycle": 1.5,
    "motor": 1.4,
    "motorcycle": 1.4,
}

MIN_DISTANCE_M = 0.5
MAX_DISTANCE_M = 200.0


def _clip(distance: float) -> float:
    return float(min(max(distance, MIN_DISTANCE_M), MAX_DISTANCE_M))


def pinhole(box, cls, focal_px):
    """Distance in metres from the box height, or ``None`` for unknown classes."""
    height = HEIGHTS.get(cls)
    if height is None:
        return None
    return _clip(focal_px * height / max(box[3] - box[1], 1.0))


def _inverse_depth(depth_map, box):
    """Median relative inverse depth of the central part of a box."""
    h, w = depth_map.shape[:2]
    x1, y1, x2, y2 = box
    # Use the middle 50% of the box so background pixels count less.
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    hw, hh = (x2 - x1) / 4, (y2 - y1) / 4
    xa, xb = int(max(cx - hw, 0)), int(min(cx + hw, w))
    ya, yb = int(max(cy - hh, 0)), int(min(cy + hh, h))
    patch = depth_map[ya:yb, xa:xb]
    return float(np.median(patch)) if patch.size else 0.0


def estimate(objs, focal_px, depth_map=None):
    """Fill ``distance_m`` for every object (in place) and return the list.

    Without ``depth_map`` only the pinhole prior is used. With a depth map the
    two estimates are averaged for objects that have a known height.
    """
    for obj in objs:
        d = pinhole(obj["bbox"], obj["cls"], focal_px)
        obj["distance_m"] = None if d is None else round(d, 1)

    if depth_map is None:
        return objs

    known = [o for o in objs if o["distance_m"] is not None]
    inverse = [_inverse_depth(depth_map, o["bbox"]) for o in known]
    usable = [(o, i) for o, i in zip(known, inverse) if i > 1e-3]
    if not usable:
        return objs

    # metres * inverse-depth should be constant; take the median as the scale.
    scale = float(np.median([o["distance_m"] * i for o, i in usable]))
    for obj, inv in usable:
        from_depth = scale / inv
        obj["distance_m"] = round(_clip(0.5 * obj["distance_m"] + 0.5 * from_depth), 1)
    return objs
