import logging
import math
import threading
import time

import cv2
import numpy as np

from .detector import Detector
from .distance import estimate
from .lanes import detect_lanes

logger = logging.getLogger(__name__)


class Perception:
    """Detection + tracking + lanes + distance for one camera frame.

    One instance is shared by the whole API, so :meth:`run` is protected by a
    lock (the YOLO tracker and the MiDaS model keep state).
    """

    def __init__(self, weights="yolov8n.pt", use_depth=True, hfov_deg=90):
        self.det = Detector(weights)
        self.depth = None
        if use_depth:
            try:
                from .depth import Depth

                self.depth = Depth()
            except Exception:  # offline, missing timm, no weights...
                logger.exception(
                    "MiDaS depth could not be loaded; using the pinhole "
                    "distance estimate only."
                )
        self.hfov = hfov_deg
        self.lock = threading.Lock()
        self._warm_up()

    def _warm_up(self):
        """Run one blank frame so one-time setup is not counted in real latency."""
        try:
            blank = np.zeros((360, 640, 3), np.uint8)
            self.det.track(blank)
            if self.depth:
                self.depth(blank)
            self.det.reset()
        except Exception:
            logger.exception("Warm-up failed (the first request will be slower).")

    @property
    def depth_available(self):
        return self.depth is not None

    def reset(self):
        """Start a fresh tracking session."""
        with self.lock:
            self.det.reset()

    def run(self, frame, lanes=True, depth=True, conf=0.35, reset=False):
        if frame is None or frame.size == 0:
            raise ValueError("Empty or undecodable frame.")

        with self.lock:
            t0 = time.perf_counter()
            if reset:
                self.det.reset()

            h, w = frame.shape[:2]
            focal = (w / 2) / math.tan(math.radians(self.hfov / 2))

            objs = self.det.track(frame, conf)
            depth_map = self.depth(frame) if (depth and self.depth and objs) else None
            estimate(objs, focal, depth_map)

            lane_lines = detect_lanes(frame) if lanes else []
            out = self._draw(frame, objs, lane_lines)

            ms = (time.perf_counter() - t0) * 1000
            return out, {
                "objects": objs,
                "lanes": lane_lines,
                "latency_ms": round(ms, 1),
                "fps": round(1000 / ms, 1) if ms > 0 else 0.0,
                "depth_used": depth_map is not None,
            }

    @staticmethod
    def _draw(frame, objs, lane_lines):
        out = frame.copy()
        for l in lane_lines:
            cv2.line(out, (l[0], l[1]), (l[2], l[3]), (80, 220, 120), 5)
        for o in objs:
            x1, y1, x2, y2 = [int(v) for v in o["bbox"]]
            col = (0, 170, 255) if o["cls"] in ("person", "rider") else (255, 120, 40)
            cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
            dist = f' {o["distance_m"]}m' if o["distance_m"] is not None else ""
            label = f'#{o["id"]} {o["cls"]}{dist}'
            cv2.putText(
                out, label, (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2
            )
        return out
