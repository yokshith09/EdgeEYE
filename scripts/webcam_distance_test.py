"""Real-world check: compare estimated distance with a tape-measured distance, using the webcam.

Place the object (a printed stop sign, a cone) at a measured distance from the lens, press
SPACE to record 30 frames, type the true distance, repeat for several distances, Q to finish.
Use --height for the object's real height when it is not the class default
(a printed A4 stop sign is ~0.2 m, not 0.75 m).
Writes runs/webcam_test/results.csv and prints the error table.

Run: .venv\\Scripts\\python scripts\\webcam_distance_test.py --weights W --cls 2 --height 0.20
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

from edgeeye.distance import estimate_distance

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--cls", type=int, default=2, help="class id of the test object")
    ap.add_argument("--height", type=float, help="real object height in m (overrides config)")
    ap.add_argument("--calib", default=str(ROOT / "configs" / "calib_webcam.json"))
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    calib = json.loads(Path(args.calib).read_text())
    cfg = dict(yaml.safe_load((ROOT / "configs" / "classes.yaml").read_text())["classes"][args.cls])
    if args.height:
        cfg = {"name": cfg["name"], "real_height_m": args.height}  # fitted a, b belong to the class H
    model = YOLO(args.weights, task="detect")
    cap = cv2.VideoCapture(args.camera)
    results = []
    while True:
        ok, frame = cap.read()
        if not ok:
            raise SystemExit("cannot read from camera")
        s = frame.shape[0] / calib["image_height"]
        fy, cy = calib["fy"] * s, calib["cy"] * s
        r = model.predict(frame, conf=0.35, classes=[args.cls], verbose=False)[0]
        z = None
        if len(r.boxes):
            box = r.boxes.xyxy[r.boxes.conf.argmax()].tolist()
            z = estimate_distance(box, fy, cy, cfg, calib.get("cam_height_m"))
            cv2.rectangle(frame, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 0, 230), 2)
        cv2.putText(frame, f"est {z:.2f} m" if z else "no detection", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, "SPACE=record 30 frames  Q=finish", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 0), 2)
        cv2.imshow("distance test", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" "):
            est = []
            for _ in range(30):
                ok, f = cap.read()
                r = model.predict(f, conf=0.35, classes=[args.cls], verbose=False)[0]
                if len(r.boxes):
                    est.append(estimate_distance(r.boxes.xyxy[r.boxes.conf.argmax()].tolist(),
                                                 fy, cy, cfg, calib.get("cam_height_m")))
            true = float(input(f"detected in {len(est)}/30 frames. True distance in m: "))
            if est:
                results.append({"true_m": true, "est_median_m": float(np.median(est)),
                                "est_std_m": float(np.std(est)), "detected_frames": len(est)})
                print(results[-1])
    cap.release()
    cv2.destroyAllWindows()
    if not results:
        return
    out = ROOT / "runs" / "webcam_test"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    print(f"{'true m':>7}{'est m':>8}{'err m':>8}{'err %':>8}{'std m':>8}")
    for r in results:
        e = r["est_median_m"] - r["true_m"]
        print(f"{r['true_m']:>7.2f}{r['est_median_m']:>8.2f}{e:>+8.2f}{e / r['true_m']:>+8.1%}{r['est_std_m']:>8.2f}")


if __name__ == "__main__":
    main()
