"""Bird's-eye view: camera frame (left) next to a top-down metric map (right).

The road is warped to the top-down view with the ground-plane homography (edgeeye/bev.py).
Each detection is placed at depth Z from the hybrid distance estimate and lateral offset
X = (u - cx) * Z / fx, with u the box's bottom-centre column. Grid lines every 5 m.
Needs fx, fy, cx, cy and cam_height_m in the calibration JSON.

Run: .venv\\Scripts\\python scripts\\bev.py --weights W --source IMG_OR_DIR --calib configs/calib_nuscenes_cam_front.json
"""

import argparse
import json
from pathlib import Path

import cv2
import yaml
from ultralytics import YOLO

from edgeeye.bev import ground_to_bev, image_to_bev_homography
from edgeeye.distance import estimate_distance

ROOT = Path(__file__).resolve().parents[1]
COLORS = {0: (0, 140, 255), 1: (255, 120, 0), 2: (0, 0, 230)}  # BGR, same as annotate.py


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--range", type=float, default=50.0, help="metres ahead shown")
    ap.add_argument("--width", type=float, default=30.0, help="metres side to side shown")
    ap.add_argument("--ppm", type=float, default=12.0, help="BEV pixels per metre")
    args = ap.parse_args()

    calib = json.loads(Path(args.calib).read_text())
    classes = yaml.safe_load((ROOT / "configs" / "classes.yaml").read_text())["classes"]
    model = YOLO(args.weights, task="detect")
    out_dir = ROOT / "runs" / "bev"
    out_dir.mkdir(parents=True, exist_ok=True)
    bw, bh = int(args.width * args.ppm), int(args.range * args.ppm)

    for r in model.predict(args.source, stream=True, conf=args.conf, verbose=False):
        img = r.orig_img.copy()
        s = img.shape[0] / calib["image_height"]  # intrinsics scale with resolution
        fx, fy, cx, cy = (calib[k] * s for k in ("fx", "fy", "cx", "cy"))
        h = calib["cam_height_m"]
        H = image_to_bev_homography(fx, fy, cx, cy, h, args.width, args.range, args.ppm)
        bev = cv2.warpPerspective(img, H, (bw, bh))

        for z in range(5, int(args.range) + 1, 5):  # range rings
            y = int(ground_to_bev(0, z, args.width, args.range, args.ppm)[1])
            cv2.line(bev, (0, y), (bw, y), (200, 200, 200), 1)
            cv2.putText(bev, f"{z}m", (4, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.line(bev, (bw // 2, 0), (bw // 2, bh), (200, 200, 200), 1)
        cv2.drawMarker(bev, (bw // 2, bh - 6), (0, 255, 0), cv2.MARKER_TRIANGLE_UP, 14, 2)

        for (x0, y0, x1, y1), c in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist()):
            c = int(c)
            z = estimate_distance((x0, y0, x1, y1), fy, cy, classes[c], h)
            x = ((x0 + x1) / 2 - cx) * z / fx
            cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), COLORS[c], 2)
            if 0 < z < args.range and abs(x) < args.width / 2:
                px, py = ground_to_bev(x, z, args.width, args.range, args.ppm)
                cv2.circle(bev, (int(px), int(py)), 5, COLORS[c], -1)
                cv2.putText(bev, f"{z:.1f}m", (int(px) + 7, int(py) + 4), cv2.FONT_HERSHEY_SIMPLEX,
                            0.4, (255, 255, 255), 1)

        cam = cv2.resize(img, (round(img.shape[1] * bh / img.shape[0]), bh))
        cv2.imwrite(str(out_dir / f"{Path(r.path).stem}.jpg"), cv2.hconcat([cam, bev]))
    print("saved to", out_dir)


if __name__ == "__main__":
    main()
