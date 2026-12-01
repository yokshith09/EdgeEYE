"""Bird's-eye view (BEV): map the flat ground in the image to a top-down metric grid.

For a level camera at height h, a ground point at lateral X and depth Z appears at
  u = cx + fx * X / Z,   v = cy + fy * h / Z.
Ground plane -> image is a plane-to-plane projection, i.e. a 3x3 homography, so four ground points
fix it. The BEV canvas puts the camera at the bottom centre, `px_per_m` pixels per metre.
"""

import numpy as np


def ground_to_image(x_m: float, z_m: float, fx: float, fy: float, cx: float, cy: float,
                    cam_h: float) -> tuple[float, float]:
    return cx + fx * x_m / z_m, cy + fy * cam_h / z_m


def ground_to_bev(x_m: float, z_m: float, width_m: float, range_m: float,
                  px_per_m: float) -> tuple[float, float]:
    return width_m / 2 * px_per_m + x_m * px_per_m, (range_m - z_m) * px_per_m


def image_to_bev_homography(fx: float, fy: float, cx: float, cy: float, cam_h: float,
                            width_m: float, range_m: float, px_per_m: float) -> np.ndarray:
    """3x3 H with bev_pixel ~ H @ image_pixel (use with cv2.warpPerspective)."""
    import cv2

    ground = [(-width_m / 4, 5.0), (width_m / 4, 5.0), (-width_m / 4, range_m), (width_m / 4, range_m)]
    img = np.float32([ground_to_image(x, z, fx, fy, cx, cy, cam_h) for x, z in ground])
    bev = np.float32([ground_to_bev(x, z, width_m, range_m, px_per_m) for x, z in ground])
    return cv2.getPerspectiveTransform(img, bev)
