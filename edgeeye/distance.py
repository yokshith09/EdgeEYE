"""Monocular distance from a 2D box using pinhole-camera geometry.

K is the 3x3 intrinsic matrix [[fx, 0, cx], [0, fy, cy], [0, 0, 1]] in pixels.
Distances are depth Z along the optical axis, in metres.
"""


def distance_from_height(box_h_px: float, real_height_m: float, fy: float) -> float:
    """Method A, similar triangles: h / fy = H / Z  ->  Z = fy * H / h."""
    if box_h_px <= 0:
        raise ValueError("box height must be positive")
    return fy * real_height_m / box_h_px


def distance_from_ground(y_bottom_px: float, cam_height_m: float, fy: float, cy: float) -> float:
    """Method B, flat ground and level camera: (y_bottom - cy) / fy = cam_height / Z.

    Returns inf when the contact point is at or above the horizon (row cy).
    """
    dy = y_bottom_px - cy
    if dy <= 0:
        return float("inf")
    return fy * cam_height_m / dy


def estimate_distance(box_xyxy, fy: float, cy: float, cls_cfg: dict,
                      cam_height_m: float | None = None, switch_m: float = 10.0) -> float:
    """Hybrid estimate used at inference (best with detector boxes on nuScenes-mini, see README).

    Ground-plane method when the camera height is known and the object is closer than `switch_m`
    (the contact point is precise up close); otherwise Z = fy * H / h with the class height H.
    """
    _, y0, _, y1 = box_xyxy
    if cam_height_m is not None:
        z = distance_from_ground(y1, cam_height_m, fy, cy)
        if z < switch_m:
            return z
    return distance_from_height(y1 - y0, cls_cfg["real_height_m"], fy)
