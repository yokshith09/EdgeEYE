"""Evaluate monocular distance against nuScenes-mini 3D ground truth (cones, barriers).

For every key-frame camera image (6 cameras) and every cone/barrier fully inside the image:
  - GT distance Z = depth of the 3D box centre along the camera axis (what both formulas estimate).
  - "Perfect" 2D box = extent of the 8 projected 3D-box corners.
  - Method A: Z = fy * H / h      (H = class height prior from configs/classes.yaml)
  - Method A*: same, but H = the object's own true height -> isolates geometry error from H error.
  - Method B: Z = fy * cam_height / (y_bottom - cy)   (flat ground, level camera)
Class heights (median GT height) are fitted leave-one-scene-out, so no object is scored with a
height fitted on its own scene.

Run: .venv\\Scripts\\python scripts\\eval_distance.py
"""

import csv
from pathlib import Path

import numpy as np
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.geometry_utils import BoxVisibility, view_points

from edgeeye.distance import distance_from_ground, distance_from_height

ROOT = Path(__file__).resolve().parents[1]
DATAROOT = ROOT / "data" / "raw" / "nuscenes" / "v1.0-mini"
OUT = ROOT / "runs" / "distance"
CLASSES = {"movable_object.trafficcone": "cone", "movable_object.barrier": "barrier"}
CAMS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")
VIS = {"1": "0-40%", "2": "40-60%", "3": "60-80%", "4": "80-100%"}
BINS = ((0, 10), (10, 20), (20, 30), (30, 60))


def collect(nusc: NuScenes) -> list[dict]:
    rows = []
    for scene in nusc.scene:
        tok = scene["first_sample_token"]
        while tok:
            sample = nusc.get("sample", tok)
            for cam in CAMS:
                sd = nusc.get("sample_data", sample["data"][cam])
                cam_h = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])["translation"][2]
                _, boxes, K = nusc.get_sample_data(sd["token"], box_vis_level=BoxVisibility.ALL)
                for b in boxes:
                    if b.name not in CLASSES:
                        continue
                    ann = nusc.get("sample_annotation", b.token)
                    if ann["num_lidar_pts"] + ann["num_radar_pts"] == 0:  # standard nuScenes filter
                        continue
                    uv = view_points(b.corners(), K, normalize=True)
                    rows.append({
                        "scene": scene["name"], "cam": cam, "cls": CLASSES[b.name],
                        "vis": VIS[ann["visibility_token"]], "z_gt": float(b.center[2]),
                        "H_true": float(b.wlh[2]), "h_px": float(uv[1].max() - uv[1].min()),
                        "y_bottom": float(uv[1].max()), "fy": float(K[1, 1]), "cy": float(K[1, 2]),
                        "cam_h": float(cam_h),
                    })
            tok = sample["next"]
    return rows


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
    nusc = NuScenes("v1.0-mini", dataroot=str(DATAROOT), verbose=False)
    rows = collect(nusc)
    scenes = sorted({r["scene"] for r in rows})
    # Leave-one-scene-out: each scene's objects use heights fitted on the OTHER scenes only.
    def median_h(cls: str, exclude: str | None) -> float:
        return float(np.median([r["H_true"] for r in rows if r["cls"] == cls and r["scene"] != exclude]))

    H_loso = {(s, c): median_h(c, s) for s in scenes for c in ("cone", "barrier")}
    H = {c: median_h(c, None) for c in ("cone", "barrier")}  # final values for configs/classes.yaml
    # Method A-fit: Z = a*(fy/h) + b per class, least squares on the other scenes. `a` acts as an
    # effective height and `b` absorbs the box-taller-than-object offset (box includes the top face).
    def fit(cls: str, exclude: str | None) -> tuple[float, float]:
        r = [x for x in rows if x["cls"] == cls and x["scene"] != exclude]
        a, b = np.polyfit([x["fy"] / x["h_px"] for x in r], [x["z_gt"] for x in r], 1)
        return float(a), float(b)

    fit_loso = {(s, c): fit(c, s) for s in scenes for c in ("cone", "barrier")}
    fit_all = {c: fit(c, None) for c in ("cone", "barrier")}
    test = rows
    for r in test:
        r["H_used"] = H_loso[(r["scene"], r["cls"])]
        r["z_A"] = distance_from_height(r["h_px"], r["H_used"], r["fy"])
        a, b = fit_loso[(r["scene"], r["cls"])]
        r["z_Afit"] = a * r["fy"] / r["h_px"] + b
        r["z_Atrue"] = distance_from_height(r["h_px"], r["H_true"], r["fy"])
        r["z_B"] = distance_from_ground(r["y_bottom"], r["cam_h"], r["fy"], r["cy"])

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "gt_boxes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(test[0]))
        w.writeheader()
        w.writerows(test)

    report = [f"objects: {len(rows)} in {len(scenes)} scenes, leave-one-scene-out height calibration",
              "median GT height over all scenes (use in configs): "
              + ", ".join(f"{c} {h:.3f} m" for c, h in H.items()),
              "A-fit on all scenes (a, b): "
              + ", ".join(f"{c} a={a:.3f} b={b:+.2f}" for c, (a, b) in fit_all.items())]
    for key, title in (("z_A", "Method A: fy*H/h, H = class median from other scenes"),
                       ("z_Afit", "Method A-fit: a*fy/h + b, fitted on other scenes"),
                       ("z_Atrue", "Method A*: true per-object height (geometry-only error)"),
                       ("z_B", "Method B: ground plane, fy*cam_h/(y_bottom-cy)")):
        report += ["", title] + summary(test, key)
    report += ["", "Method A by visibility (all ranges)"]
    for v in VIS.values():
        r = [x for x in test if x["vis"] == v]
        if r:
            rel = [abs(x["z_A"] - x["z_gt"]) / x["z_gt"] for x in r]
            report.append(f"  visibility {v:<8} n={len(r):<5} median rel error {np.median(rel):.1%}")
    text = "\n".join(report)
    (OUT / "gt_report.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
