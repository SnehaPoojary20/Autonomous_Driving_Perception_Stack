import cv2
import numpy as np
import pytest


def road_image(w=1280, h=720):
    """Synthetic road: grey asphalt with two white lane lines."""
    img = np.full((h, w, 3), 110, np.uint8)
    cv2.fillPoly(img, [np.array([[200, h], [560, 430], [720, 430], [1080, h]])], (70, 70, 70))
    cv2.line(img, (330, h), (600, 435), (240, 240, 240), 10)
    cv2.line(img, (950, h), (680, 435), (240, 240, 240), 10)
    return img


def jpeg_bytes(img) -> bytes:
    return cv2.imencode(".jpg", img)[1].tobytes()


class StubPipeline:
    """Stands in for Perception so API tests need no model weights."""

    depth_available = False

    def __init__(self):
        self.reset_calls = 0

    def reset(self):
        self.reset_calls += 1

    def run(self, frame, lanes=True, depth=True, conf=0.35, reset=False):
        self.reset_calls += int(reset)
        objs = [{"id": 1, "cls": "car", "conf": 0.9, "bbox": [10.0, 10.0, 50.0, 60.0], "distance_m": 12.3}]
        return frame, {"objects": objs, "lanes": [], "latency_ms": 5.0, "fps": 200.0, "depth_used": False}


@pytest.fixture
def stub(monkeypatch):
    s = StubPipeline()
    monkeypatch.setattr("app.main.get_pipeline", lambda: s)
    return s


@pytest.fixture
def client():
    from fastapi.testclient import TestClient
    from app.main import app

    return TestClient(app)
