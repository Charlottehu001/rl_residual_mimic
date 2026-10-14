import numpy as np
from perception.interaction_motion_audit import hand_distance, outside_hands

def test_hand_distance_no_hand_is_infinite():
    assert np.isinf(hand_distance(np.array([[3., 4.]]), []))

def test_either_hand_no_side_preference():
    points = np.array([[10., 12.], [11., 13.]])
    boxes = [np.array([0., 0., 3., 3.]), np.array([8., 8., 15., 15.])]
    assert hand_distance(points, boxes) == hand_distance(points, boxes[::-1]) == 0

def test_background_excludes_both_hand_regions():
    points = np.array([[10., 10.], [100., 100.], [50., 50.]])
    boxes = [np.array([8., 8., 12., 12.]), np.array([98., 98., 102., 102.])]
    assert outside_hands(points, boxes).tolist() == [False, False, True]

def test_distance_uses_region_median_not_one_lucky_point():
    points = np.array([[0., 0.], [100., 100.], [110., 110.]])
    assert hand_distance(points, [np.array([0., 0., 10., 10.])]) > 100
