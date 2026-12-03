import numpy as np
import pytest

from app.pipeline.distance import estimate, pinhole

FOCAL = 640.0  # 1280 px wide, 90 degree FOV


def obj(cls, y1, y2, x1=100.0, x2=200.0):
    return {"id": 1, "cls": cls, "conf": 0.9, "bbox": [x1, y1, x2, y2]}


def test_pinhole_formula():
    # d = f*H/h = 640 * 1.5 / 96 = 10 m
    assert pinhole([0, 0, 50, 96], "car", FOCAL) == pytest.approx(10.0)


def test_coco_and_bdd_names_both_supported():
    for name in ["bicycle", "bike", "motorcycle", "motor", "person", "rider"]:
        assert pinhole([0, 0, 10, 100], name, FOCAL) is not None


def test_unknown_class_has_no_distance():
    assert pinhole([0, 0, 10, 100], "traffic light", FOCAL) is None
    objs = estimate([obj("traffic sign", 0, 50)], FOCAL)
    assert objs[0]["distance_m"] is None


def test_distance_is_clipped_for_tiny_boxes():
    assert pinhole([0, 0, 1, 0.0], "car", FOCAL) <= 200.0


def test_without_depth_uses_pinhole_only():
    objs = estimate([obj("car", 0, 96)], FOCAL)
    assert objs[0]["distance_m"] == 10.0


def test_depth_fusion_agrees_when_depth_is_consistent():
    # Inverse depth proportional to 1/distance: the two cues agree.
    depth = np.zeros((300, 300), np.float32)
    depth[0:96, 100:200] = 1 / 10.0        # car at 10 m
    depth[100:164, 100:200] = 1 / 15.0     # same-height prior but farther in depth map
    objs = estimate([obj("car", 0, 96), obj("car", 100, 164)], FOCAL, depth)
    near, far = objs
    assert near["distance_m"] < far["distance_m"]


def test_depth_fusion_ignores_unknown_classes_and_empty_depth():
    depth = np.zeros((300, 300), np.float32)  # no usable depth at all
    objs = estimate([obj("car", 0, 96), obj("traffic light", 0, 30)], FOCAL, depth)
    assert objs[0]["distance_m"] == 10.0 and objs[1]["distance_m"] is None
