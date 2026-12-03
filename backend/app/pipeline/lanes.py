import cv2
import numpy as np


def detect_lanes(frame):
    """Classical lane detection: Canny -> ROI mask -> Hough -> averaged left/right lines.

    Returns up to two lines ``[x1, y1, x2, y2]`` (left, right) in pixel
    coordinates, running from the bottom of the image to 62% of its height.
    Only works for clear, roughly straight lane markings in front of the car.
    """
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)

    # Keep only a triangle-like region in front of the vehicle.
    mask = np.zeros_like(edges)
    roi = np.array(
        [[(0, h), (int(w * 0.45), int(h * 0.6)), (int(w * 0.55), int(h * 0.6)), (w, h)]],
        np.int32,
    )
    cv2.fillPoly(mask, [roi], 255)

    lines = cv2.HoughLinesP(
        cv2.bitwise_and(edges, mask), 1, np.pi / 180, 40, minLineLength=40, maxLineGap=100
    )
    if lines is None:
        return []

    # OpenCV 4 returns shape (N, 1, 4), OpenCV 5 returns (N, 4).
    sides = {"l": [], "r": []}
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        if x2 == x1:
            continue
        slope = (y2 - y1) / (x2 - x1)
        if abs(slope) < 0.4:  # ignore near-horizontal lines
            continue
        # Image y points down, so the left lane has a negative slope.
        sides["l" if slope < 0 else "r"].append((slope, y1 - slope * x1))

    out = []
    for key in ("l", "r"):
        if sides[key]:
            m, b = np.mean(sides[key], axis=0)
            out.append([int((h - b) / m), h, int((h * 0.62 - b) / m), int(h * 0.62)])
    return out
