import math

import pytest

from edgeeye.distance import distance_from_ground, distance_from_height, estimate_distance


def test_height_method_round_trip():
    # Project a 0.7 m cone at 5 m with fy=1000: h = 1000*0.7/5 = 140 px, then invert.
    assert distance_from_height(140, 0.7, 1000) == pytest.approx(5.0)


def test_height_method_rejects_bad_box():
    with pytest.raises(ValueError):
        distance_from_height(0, 0.7, 1000)


def test_ground_method_round_trip():
    # Camera 1.5 m high, object at 10 m: contact row = cy + fy*1.5/10 = 500 + 150.
    assert distance_from_ground(650, 1.5, 1000, 500) == pytest.approx(10.0)


def test_ground_method_above_horizon_is_inf():
    assert math.isinf(distance_from_ground(400, 1.5, 1000, 500))


def test_hybrid_switches_methods():
    cfg = {"real_height_m": 0.7}
    # Near (ground says 5 m) -> ground method; box height is ignored.
    assert estimate_distance((0, 0, 10, 800), 1000, 500, cfg, cam_height_m=1.5) == pytest.approx(5.0)
    # Far (ground says 30 m) -> height method: 1000 * 0.7 / 35 = 20 m.
    assert estimate_distance((0, 515, 10, 550), 1000, 500, cfg, cam_height_m=1.5) == pytest.approx(20.0)
    # No camera height -> height method, using the fit when present: 0.5*1000/50 + 1 = 11 m.
    assert estimate_distance((0, 0, 10, 50), 1000, 500, {**cfg, "fit_a": 0.5, "fit_b": 1.0}) == pytest.approx(11.0)
