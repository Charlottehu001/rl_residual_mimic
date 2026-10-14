import numpy as np
from perception.category_free_candidates import rank_mask

def test_no_hand_has_no_proximity_reward():
    mask = np.ones((10, 10), dtype=bool)
    assert rank_mask(mask, [], 10, 10)[0] == 0

def test_either_hand_order_is_equivalent():
    mask = np.zeros((20, 20), dtype=bool)
    mask[8:12, 8:12] = True
    boxes = [[1, 1, 4, 4], [14, 14, 18, 18]]
    assert rank_mask(mask, boxes, 20, 20) == rank_mask(mask, boxes[::-1], 20, 20)

def test_fully_inside_hand_box_is_penalized():
    mask = np.zeros((20, 20), dtype=bool)
    mask[8:12, 8:12] = True
    assert rank_mask(mask, [[5, 5, 15, 15]], 20, 20)[0] == 0

def test_empty_candidate_does_not_score():
    assert rank_mask(np.zeros((10, 10), dtype=bool), [[0, 0, 10, 10]], 10, 10)[0] == 0
