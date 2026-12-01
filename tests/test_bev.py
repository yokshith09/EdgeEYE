import numpy as np
import pytest

from edgeeye.bev import ground_to_bev, ground_to_image, image_to_bev_homography


def test_homography_maps_any_ground_point():
    k = {"fx": 1000.0, "fy": 1000.0, "cx": 800.0, "cy": 450.0, "cam_h": 1.5}
    H = image_to_bev_homography(**k, width_m=30, range_m=50, px_per_m=10)
    # A ground point not among the four used to build H: 3 m left, 17 m ahead.
    u, v = ground_to_image(-3.0, 17.0, **k)
    p = H @ np.array([u, v, 1.0])
    assert p[:2] / p[2] == pytest.approx(ground_to_bev(-3.0, 17.0, 30, 50, 10), abs=1e-3)
