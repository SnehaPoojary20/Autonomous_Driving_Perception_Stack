"""End-to-end tests with the real YOLOv8n model.

Skipped automatically when the weights cannot be downloaded (offline machine).
Depth is disabled here; MiDaS needs a separate download.
"""
import cv2
import pytest

ultralytics = pytest.importorskip("ultralytics")


@pytest.fixture(scope="module")
def pipeline():
    from app.pipeline.perception import Perception

    try:
        return Perception("yolov8n.pt", use_depth=False)
    except Exception as exc:  # no network -> no weights
        pytest.skip(f"YOLO weights unavailable: {exc}")


@pytest.fixture(scope="module")
def street():
    from ultralytics.utils import ASSETS

    img = cv2.imread(str(ASSETS / "bus.jpg"))
    assert img is not None
    return img


def test_detects_objects_with_distances(pipeline, street):
    out, meta = pipeline.run(street, reset=True)

    assert out.shape == street.shape
    classes = {o["cls"] for o in meta["objects"]}
    assert "bus" in classes and "person" in classes
    for o in meta["objects"]:
        assert o["distance_m"] is None or 0.5 <= o["distance_m"] <= 200
    assert meta["latency_ms"] > 0 and meta["depth_used"] is False


def test_tracker_ids_are_stable_then_reset(pipeline, street):
    _, first = pipeline.run(street, reset=True)
    _, second = pipeline.run(street)  # same frame again: same objects keep their IDs
    ids1 = {o["id"] for o in first["objects"]}
    ids2 = {o["id"] for o in second["objects"]}
    assert ids1 & ids2

    _, fresh = pipeline.run(street, reset=True)  # new session: IDs restart
    assert min(o["id"] for o in fresh["objects"]) == 1


def test_confidence_threshold_filters(pipeline, street):
    _, low = pipeline.run(street, conf=0.1, reset=True)
    _, high = pipeline.run(street, conf=0.9, reset=True)
    assert len(high["objects"]) <= len(low["objects"])


def test_unreadable_frame_rejected(pipeline):
    with pytest.raises(ValueError):
        pipeline.run(None)
