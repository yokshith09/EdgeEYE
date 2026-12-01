"""Detect cones, barriers and stop signs and label each box with its distance, e.g. "Cone, 1.5m".

Source: an image, a folder, a video file, or a webcam index ("0").
Weights: any Ultralytics format (.pt, .onnx, .engine, OpenVINO folder).
Calibration JSON (from scripts/calibrate_webcam.py, or configs/calib_*.json):
  {"fy": px, "cy": px, "image_height": px, "cam_height_m": m or null}
fy and cy are rescaled when the frame size differs from the calibration size.

Run: .venv\\Scripts\\python scripts\\annotate.py --weights W --source SRC --calib C [--show]
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import yaml
from ultralytics import YOLO

from edgeeye.distance import estimate_distance

ROOT = Path(__file__).resolve().parents[1]
COLORS = {0: (0, 140, 255), 1: (255, 120, 0), 2: (0, 0, 230)}  # BGR: cone orange, barrier blue, stop red


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--calib", required=True, help="camera calibration JSON")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--show", action="store_true", help="live window (webcam/video)")
    args = ap.parse_args()

    calib = json.loads(Path(args.calib).read_text())
    classes = yaml.safe_load((ROOT / "configs" / "classes.yaml").read_text())["classes"]
    model = YOLO(args.weights, task="detect")
    out_dir = ROOT / "runs" / "annotate"
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = None
    t_last = time.perf_counter()

    for i, r in enumerate(model.predict(args.source, stream=True, conf=args.conf, imgsz=args.imgsz,
                                        verbose=False)):
        img = r.orig_img.copy()
        s = img.shape[0] / calib["image_height"]  # intrinsics scale with resolution
        fy, cy = calib["fy"] * s, calib["cy"] * s
        for (x0, y0, x1, y1), c in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist()):
            c = int(c)
            z = estimate_distance((x0, y0, x1, y1), fy, cy, classes[c], calib.get("cam_height_m"))
            name = classes[c]["name"].replace("_", " ").title()  # "Cone", "Barrier", "Stop Sign"
            label = f"{name}, {z:.1f}m"
            cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), COLORS[c], 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            ty = max(int(y0), th + 6)
            cv2.rectangle(img, (int(x0), ty - th - 6), (int(x0) + tw + 4, ty), COLORS[c], -1)
            cv2.putText(img, label, (int(x0) + 2, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        now = time.perf_counter()
        fps, t_last = 1.0 / max(now - t_last, 1e-6), now
        is_stream = r.path.isdigit() or Path(r.path).suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}
        if is_stream:
            cv2.putText(img, f"{fps:.1f} FPS", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            if writer is None:
                writer = cv2.VideoWriter(str(out_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                         20, (img.shape[1], img.shape[0]))
            writer.write(img)
        else:
            cv2.imwrite(str(out_dir / f"{Path(r.path).stem}.jpg"), img)
        if args.show:
            cv2.imshow("EdgeEYE", img)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print("saved to", out_dir)


if __name__ == "__main__":
    main()
