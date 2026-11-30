"""Export the trained detector to edge formats and compare speed, accuracy and size.

Variants (device in brackets):
  PyTorch FP32 [cpu, gpu]   baseline
  PyTorch FP16 [gpu]        half precision
  ONNX FP32 [cpu]           ONNX Runtime
  OpenVINO FP32 / INT8 [cpu]  INT8 = post-training quantization (NNCF), calibrated on val images
  TensorRT FP16 / INT8 [gpu]  INT8 calibrated on val images
Speed: same N test images preloaded in RAM, batch 1, 640 px, 20 warm-up runs, then the median
per-image time. "FPS e2e" includes pre/post-processing; "inf ms" is the network alone.
Accuracy: mAP50 / mAP50-95 on the full test split, with the same format.

Run: .venv\\Scripts\\python scripts\\benchmark.py --weights runs/detect/yolo26n_640/weights/best.pt
"""

import argparse
import csv
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "edgeeye" / "edgeeye.yaml"
OUT = ROOT / "runs" / "benchmark"


def export(weights: Path) -> list[tuple[str, Path, str, bool]]:
    """Return (name, model path, device, half) for every variant, exporting what is missing."""
    d = weights.parent
    stem = weights.stem
    base = YOLO(weights)

    def once(target: Path, **kw) -> Path | None:
        """Export unless already done; None (variant skipped, reason printed) if the export fails."""
        if not target.exists():
            try:
                produced = Path(base.export(imgsz=640, batch=1, **kw))
            except Exception as e:  # noqa: BLE001  any export failure skips only this variant
                print(f"SKIP {target.name}: {type(e).__name__}: {e}", flush=True)
                return None
            if produced != target:
                shutil.move(str(produced), str(target))
        return target

    # Own name: TensorRT export writes its intermediate ONNX to {stem}.onnx and would overwrite it.
    onnx = once(d / f"{stem}_fp32.onnx", format="onnx", simplify=True)
    ov32 = once(d / f"{stem}_openvino_model", format="openvino")
    ov8 = once(d / f"{stem}_int8_openvino_model", format="openvino", int8=True, data=str(DATA), fraction=0.25)
    trt16 = once(d / f"{stem}_fp16.engine", format="engine", half=True, device=0)
    trt8 = once(d / f"{stem}_int8.engine", format="engine", int8=True, data=str(DATA), fraction=0.25, device=0)
    variants = [
        ("PyTorch FP32", weights, "cpu", False),
        ("PyTorch FP32", weights, "0", False),
        ("PyTorch FP16", weights, "0", True),
        ("ONNX FP32", onnx, "cpu", False),
        ("OpenVINO FP32", ov32, "cpu", False),
        ("OpenVINO INT8", ov8, "cpu", False),
        ("TensorRT FP16", trt16, "0", True),
        ("TensorRT INT8", trt8, "0", False),
    ]
    return [v for v in variants if v[1] is not None]


def size_mb(p: Path) -> float:
    files = [p] if p.is_file() else [f for f in p.rglob("*") if f.suffix in {".xml", ".bin"}]
    return sum(f.stat().st_size for f in files) / 1e6


def speed(model: YOLO, imgs: list[np.ndarray], device: str, half: bool) -> tuple[float, float]:
    kw = {"imgsz": 640, "device": device, "half": half, "verbose": False}
    for im in imgs[:20]:
        model.predict(im, **kw)
    wall, inf = [], []
    for im in imgs:
        t = time.perf_counter()
        r = model.predict(im, **kw)[0]
        wall.append((time.perf_counter() - t) * 1000)
        inf.append(r.speed["inference"])
    return float(np.median(wall)), float(np.median(inf))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--n", type=int, default=200, help="images for the speed test")
    args = ap.parse_args()

    test = (ROOT / "data" / "edgeeye" / "test.txt").read_text().split()
    rng = np.random.default_rng(0)
    imgs = [cv2.imread(test[i]) for i in rng.choice(len(test), args.n, replace=False)]

    OUT.mkdir(parents=True, exist_ok=True)
    rows, acc_cache = [], {}
    for name, path, device, half in export(args.weights.resolve()):
        model = YOLO(str(path), task="detect")
        e2e_ms, inf_ms = speed(model, imgs, device, half)
        key = (name, str(path))
        if key not in acc_cache:  # accuracy depends on the format, not on cpu vs gpu
            m = YOLO(str(path), task="detect").val(data=str(DATA), split="test", imgsz=640, batch=1,
                                                   device=device, half=half, verbose=False, plots=False)
            acc_cache[key] = (m.box.map50, m.box.map)
        map50, map5095 = acc_cache[key]
        row = {"variant": name, "device": "GPU" if device == "0" else "CPU", "fps_e2e": 1000 / e2e_ms,
               "e2e_ms": e2e_ms, "inf_ms": inf_ms, "mAP50": map50, "mAP50-95": map5095,
               "size_MB": size_mb(path)}
        rows.append(row)
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}, flush=True)

    with open(OUT / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ["| Variant | Device | FPS (end-to-end) | Inference ms | mAP50 | mAP50-95 | Size MB |",
             "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['variant']} | {r['device']} | {r['fps_e2e']:.1f} | {r['inf_ms']:.1f} | {r['mAP50']:.3f} "
              f"| {r['mAP50-95']:.3f} | {r['size_MB']:.1f} |" for r in rows]
    (OUT / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
