"""Calibrate the laptop webcam with a printed checkerboard (OpenCV, Zhang's method).

Print a checkerboard (e.g. 9x6 inner corners), hold it in ~15 different poses (tilted, near, far,
corners of the frame). SPACE = capture when corners are found, Q = finish and solve.
Writes configs/calib_webcam.json with fy, cy, image_height and the reprojection error
(good calibration: < 0.5 px).

Run: .venv\\Scripts\\python scripts\\calibrate_webcam.py --cols 9 --rows 6 [--cam-height 0.75]
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cols", type=int, default=9, help="inner corners per row")
    ap.add_argument("--rows", type=int, default=6, help="inner corners per column")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--cam-height", type=float, default=None,
                    help="lens height above the floor in m (enables the ground-plane method)")
    args = ap.parse_args()

    pattern = (args.cols, args.rows)
    # Square size does not change fx/fy/cx/cy (pixels), so unit squares are fine.
    obj = np.zeros((args.cols * args.rows, 3), np.float32)
    obj[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2)
    obj_pts, img_pts = [], []
    cap = cv2.VideoCapture(args.camera)
    size = None
    while True:
        ok, frame = cap.read()
        if not ok:
            raise SystemExit("cannot read from camera")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        size = gray.shape[::-1]
        found, corners = cv2.findChessboardCorners(gray, pattern)
        view = frame.copy()
        if found:
            cv2.drawChessboardCorners(view, pattern, corners, found)
        cv2.putText(view, f"captured {len(obj_pts)}  SPACE=capture  Q=solve", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("calibrate", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" ") and found:
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                       (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
            obj_pts.append(obj)
            img_pts.append(corners)
        elif key == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
    if len(obj_pts) < 8:
        raise SystemExit(f"only {len(obj_pts)} views; capture at least 8 (15+ is better)")

    rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    calib = {"source": f"webcam {args.camera}, {len(obj_pts)} checkerboard views",
             "fx": K[0, 0], "fy": K[1, 1], "cx": K[0, 2], "cy": K[1, 2],
             "image_width": size[0], "image_height": size[1],
             "reprojection_error_px": rms, "dist_coeffs": dist.ravel().tolist(),
             "cam_height_m": args.cam_height}
    out = ROOT / "configs" / "calib_webcam.json"
    out.write_text(json.dumps(calib, indent=2) + "\n")
    print(json.dumps(calib, indent=2))
    print("saved", out)


if __name__ == "__main__":
    main()
