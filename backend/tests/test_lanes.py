import numpy as np

from app.pipeline.lanes import detect_lanes
from tests.conftest import road_image


def test_detects_left_and_right_lane():
    lanes = detect_lanes(road_image())
    assert len(lanes) == 2
    left, right = sorted(lanes, key=lambda l: l[0])
    assert left[0] < 640 < right[0]          # bottom points on either side of centre
    assert left[1] == right[1] == 720        # both start at the bottom edge
    assert left[3] < left[1]                 # and go up the image


def test_blank_image_has_no_lanes():
    assert detect_lanes(np.zeros((720, 1280, 3), np.uint8)) == []
