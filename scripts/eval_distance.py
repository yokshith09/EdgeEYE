"""Evaluate monocular distance against nuScenes-mini 3D ground truth (cones, barriers).

GT distance Z = depth of the 3D box centre along the camera axis (what both formulas estimate).
Two box sources:
  - default (test 2a): "perfect" 2D box = extent of the 8 projected 3D-box corners, objects fully
    inside the image. Isolates the geometry from detector error.
  - --model W (test 2b): boxes predicted by detector W, matched to GT (IoU >= 0.5, same class).
    This is the error the robot actually gets.
Estimators:
  - A:      Z = fy * H / h             (H = class median height from the other scenes)
  - A-fit:  Z = a * fy / h + b         (a, b least squares on the other scenes; b absorbs the box
                                        being taller than the object, since it includes the top face)
  - A*:     Z = fy * H_true / h        (2a only: true per-object height, geometry-only error)
  - B:      Z = fy * cam_h / (y_bottom - cy)   (flat ground, level camera)
  - hybrid: B when B < 10 m (ground contact is precise up close), else A. A-fit only helps with
            projected GT boxes (inflated by the top face); with detector boxes plain A is better.
Every fitted number is leave-one-scene-out: no object is scored with values fitted on its scene.

Run: .venv\\Scripts\\python scripts\\eval_distance.py [--model runs/detect/.../best.pt]
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.geometry_utils import BoxVisibility, view_points

from edgeeye.distance import distance_from_ground, distance_from_height

ROOT = Path(__file__).resolve().parents[1]
DATAROOT = ROOT / "data" / "raw" / "nuscenes" / "v1.0-mini"
OUT = ROOT / "runs" / "distance"
CLASSES = {"movable_object.trafficcone": "cone", "movable_object.barrier": "barrier"}
CLS_ID = {"cone": 0, "barrier": 1}
CAMS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")
VIS = {"1": "0-40%", "2": "40-60%", "3": "60-80%", "4": "80-100%"}
BINS = ((0, 10), (10, 20), (20, 30), (30, 60))
HYBRID_SWITCH_M = 10.0


def collect(nusc: NuScenes, full_only: bool) -> list[dict]:
    """One row per GT cone/barrier visible in a key-frame camera image."""
    rows = []
    vis_level = BoxVisibility.ALL if full_only else BoxVisibility.ANY
    for scene in nusc.scene:
        tok = scene["first_sample_token"]
        while tok:
            sample = nusc.get("sample", tok)
            for cam in CAMS:
                sd = nusc.get("sample_data", sample["data"][cam])
                cam_h = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])["translation"][2]
                path, boxes, K = nusc.get_sample_data(sd["token"], box_vis_level=vis_level)
                for b in boxes:
                    if b.name not in CLASSES:
                        continue
                    ann = nusc.get("sample_annotation", b.token)
                    if ann["num_lidar_pts"] + ann["num_radar_pts"] == 0:  # standard nuScenes filter
                        continue
                    uv = view_points(b.corners(), K, normalize=True)
                    x0, x1 = np.clip([uv[0].min(), uv[0].max()], 0, sd["width"])
                    y0, y1 = np.clip([uv[1].min(), uv[1].max()], 0, sd["height"])
                    rows.append({
                        "scene": scene["name"], "cam": cam, "img": path, "cls": CLASSES[b.name],
                        "vis": VIS[ann["visibility_token"]], "z_gt": float(b.center[2]),
                        "H_true": float(b.wlh[2]), "gt_box": (float(x0), float(y0), float(x1), float(y1)),
                        "h_px": float(y1 - y0), "y_bottom": float(y1),
                        "fy": float(K[1, 1]), "cy": float(K[1, 2]), "cam_h": float(cam_h),
                    })
            tok = sample["next"]
    return rows


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def use_detector(rows: list[dict], weights: str) -> list[dict]:
    """Replace each GT box by its matched detection (greedy by confidence, IoU >= 0.5)."""
    from ultralytics import YOLO

    model = YOLO(weights)
    by_img: dict[str, list[dict]] = {}
    for r in rows:
        by_img.setdefault(r["img"], []).append(r)
    matched = []
    for res in model.predict(list(by_img), stream=True, imgsz=640, conf=0.25, verbose=False):
        gts = by_img[res.path]
        used = set()
        for (x0, y0, x1, y1), c, _ in sorted(zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist(),
                                                 res.boxes.conf.tolist()), key=lambda t: -t[2]):
            best, best_iou = None, 0.5
            for i, g in enumerate(gts):
                if i not in used and CLS_ID[g["cls"]] == int(c) and iou(g["gt_box"], (x0, y0, x1, y1)) >= best_iou:
                    best, best_iou = i, iou(g["gt_box"], (x0, y0, x1, y1))
            if best is not None:
                used.add(best)
                matched.append({**gts[best], "h_px": y1 - y0, "y_bottom": y1})
    return matched


def summary(rows: list[dict], key: str) -> list[str]:
    """Error table for estimate column `key`, per class and distance bin."""
    lines = [f"{'class':<8}{'range':>8}{'n':>6}{'MAE m':>8}{'bias m':>8}{'med rel':>9}"]
    for cls in ("cone", "barrier"):
        for lo, hi in BINS:
            r = [x for x in rows if x["cls"] == cls and lo <= x["z_gt"] < hi and np.isfinite(x[key])]
            if not r:
                continue
            err = np.array([x[key] - x["z_gt"] for x in r])
            rel = np.abs(err) / np.array([x["z_gt"] for x in r])
            lines.append(f"{cls:<8}{f'{lo}-{hi}m':>8}{len(r):>6}{np.abs(err).mean():>8.2f}"
                         f"{err.mean():>+8.2f}{np.median(rel):>9.1%}")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="detector weights; omit for perfect GT boxes (test 2a)")
    args = ap.parse_args()
    tag = "det" if args.model else "gt"

    nusc = NuScenes("v1.0-mini", dataroot=str(DATAROOT), verbose=False)
    gt_rows = collect(nusc, full_only=not args.model)
    rows = use_detector(gt_rows, args.model) if args.model else gt_rows
    scenes = sorted({r["scene"] for r in rows})

    def median_h(cls: str, exclude: str | None) -> float:
        return float(np.median([r["H_true"] for r in rows if r["cls"] == cls and r["scene"] != exclude]))

    def fit(cls: str, exclude: str | None) -> tuple[float, float]:
        r = [x for x in rows if x["cls"] == cls and x["scene"] != exclude]
        a, b = np.polyfit([x["fy"] / x["h_px"] for x in r], [x["z_gt"] for x in r], 1)
        return float(a), float(b)

    for r in rows:
        H = median_h(r["cls"], r["scene"])
        a, b = fit(r["cls"], r["scene"])
        r["z_A"] = distance_from_height(r["h_px"], H, r["fy"])
        r["z_Afit"] = a * r["fy"] / r["h_px"] + b
        r["z_Atrue"] = distance_from_height(r["h_px"], r["H_true"], r["fy"])
        r["z_B"] = distance_from_ground(r["y_bottom"], r["cam_h"], r["fy"], r["cy"])
        r["z_hybrid"] = r["z_B"] if r["z_B"] < HYBRID_SWITCH_M else r["z_A"]

    params = {c: {"median_height_m": median_h(c, None), "fit_a": fit(c, None)[0], "fit_b": fit(c, None)[1]}
              for c in ("cone", "barrier")}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{tag}_params.json").write_text(json.dumps(params, indent=2))
    with open(OUT / f"{tag}_objects.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in rows[0] if k not in ("img", "gt_box")], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    report = [f"box source: {args.model or 'projected GT 3D boxes, fully in image'}",
              f"objects: {len(rows)} in {len(scenes)} scenes"
              + (f" (matched {len(rows)}/{len(gt_rows)} GT = {len(rows)/len(gt_rows):.1%} recall @IoU0.5)"
                 if args.model else ""),
              "fitted on all scenes: " + json.dumps({c: {k: round(v, 3) for k, v in p.items()}
                                                    for c, p in params.items()})]
    methods = [("z_A", "Method A: fy*H/h, H = class median height"),
               ("z_Afit", "Method A-fit: a*fy/h + b"),
               ("z_B", "Method B: ground plane, fy*cam_h/(y_bottom-cy)"),
               ("z_hybrid", f"Hybrid: B if B < {HYBRID_SWITCH_M:.0f} m else A")]
    if not args.model:
        methods.insert(2, ("z_Atrue", "Method A*: true per-object height (geometry-only error)"))
    else:
        report += ["", "Detection recall by true distance (IoU >= 0.5, conf >= 0.25)"]
        for cls in ("cone", "barrier"):
            for lo, hi in BINS:
                n_gt = sum(1 for g in gt_rows if g["cls"] == cls and lo <= g["z_gt"] < hi)
                n_ok = sum(1 for r in rows if r["cls"] == cls and lo <= r["z_gt"] < hi)
                if n_gt:
                    report.append(f"  {cls:<8}{f'{lo}-{hi}m':>8}  {n_ok:>5}/{n_gt:<5} = {n_ok / n_gt:.1%}")
    for key, title in methods:
        report += ["", title] + summary(rows, key)
    report += ["", "Hybrid by visibility (all ranges)"]
    for v in VIS.values():
        r = [x for x in rows if x["vis"] == v]
        if r:
            rel = [abs(x["z_hybrid"] - x["z_gt"]) / x["z_gt"] for x in r]
            report.append(f"  visibility {v:<8} n={len(r):<5} median rel error {np.median(rel):.1%}")
    text = "\n".join(report)
    (OUT / f"{tag}_report.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
