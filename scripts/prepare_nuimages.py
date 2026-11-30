"""nuImages -> YOLO labels for cone (0) and barrier (1).

Reads the unpacked nuImages folders under data/raw/nuscenes. Keeps key frames with at least one cone or barrier, shrinks them to MAX_SIDE px (we train at 640,
so full 1600x900 frames only waste disk), and writes YOLO labels plus frames.json
(image stem -> driving log) so the split script can split by log.

Run:  .venv\\Scripts\\python -I scripts\\prepare_nuimages.py
"""

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from edgeeye.labels import yolo_line

CATS = {"movable_object.trafficcone": 0, "movable_object.barrier": 1}  # names verified in devkit
TABLES = ("category", "object_ann", "sample_data", "sample")
SPLITS = ("train", "val")  # nuImages test split has no public labels
MAX_SIDE = 1024
DATA = Path(__file__).resolve().parents[1] / "data"


def read_metadata(meta_dir: Path) -> dict[tuple[str, str], list]:
    """Returns {(split, table): rows} from <meta_dir>/v1.0-<split>/<table>.json."""
    tables = {}
    for split in SPLITS:
        for name in TABLES:
            rows = json.loads((meta_dir / f"v1.0-{split}" / f"{name}.json").read_text())
            if name == "object_ann":  # drop the large RLE masks immediately
                rows = [(r["sample_data_token"], r["category_token"], r["bbox"]) for r in rows]
            tables[(split, name)] = rows
            print(f"  read {split}/{name}: {len(rows):,} rows")
    return tables


def select_frames(category, object_ann, sample_data, sample) -> dict[str, dict]:
    """Key frames containing a cone/barrier -> {filename: {log, lines}}."""
    cls_of = {c["token"]: CATS[c["name"]] for c in category if c["name"] in CATS}
    sd_of = {sd["token"]: sd for sd in sample_data if sd["is_key_frame"]}
    log_of = {s["token"]: s["log_token"] for s in sample}
    frames: dict[str, dict] = {}
    for sd_token, cat_token, (x0, y0, x1, y1) in object_ann:
        sd = sd_of.get(sd_token)
        if cat_token not in cls_of or sd is None:
            continue
        line = yolo_line(cls_of[cat_token], x0, y0, x1, y1, sd["width"], sd["height"])
        if line:
            f = frames.setdefault(sd["filename"], {"log": log_of[sd["sample_token"]], "lines": []})
            f["lines"].append(line)
    return frames


def resize_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    img = cv2.imdecode(np.fromfile(src, np.uint8), cv2.IMREAD_COLOR)  # fromfile: safe for '+' paths
    scale = MAX_SIDE / max(img.shape[:2])
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 92])


def extract(samples_root: Path, wanted: dict[str, Path]) -> int:
    """Resize-copy the wanted frames; `wanted` keys are sample_data filenames like samples/CAM_X/f.jpg."""
    with ThreadPoolExecutor(8) as pool:  # cv2 releases the GIL, so threads use several cores
        jobs = [pool.submit(resize_copy, samples_root / k, dst) for k, dst in wanted.items()]
        for i, j in enumerate(jobs, 1):
            j.result()
            if i % 2000 == 0:
                print(f"  {i:,}/{len(jobs):,}")
    return len(jobs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=DATA / "raw" / "nuscenes")
    ap.add_argument("--max-train", type=int, default=15000, help="cap on train frames (time budget)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    meta_dir = args.raw / "nuimages-v1.0-all-metadata"
    samples_root = args.raw / "nuimages-v1.0-all-samples"
    out = DATA / "nuimages_yolo"

    print("reading", meta_dir)
    t = read_metadata(meta_dir)
    wanted, log_map = {}, {}
    for split in SPLITS:
        frames = select_frames(*(t[(split, name)] for name in TABLES))
        keys = sorted(frames)
        print(f"{split}: {len(keys):,} key frames with cone/barrier")
        if split == "train" and len(keys) > args.max_train:
            keys = sorted(random.Random(args.seed).sample(keys, args.max_train))
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        log_map[split] = {}
        for k in keys:
            stem = Path(k).stem
            (out / "labels" / split / f"{stem}.txt").write_text("\n".join(frames[k]["lines"]) + "\n")
            wanted[k] = out / "images" / split / f"{stem}.jpg"
            log_map[split][stem] = frames[k]["log"]
        n_cls = [sum(ln[0] == str(c) for k in keys for ln in frames[k]["lines"]) for c in (0, 1)]
        print(f"  kept {len(keys):,} frames: {n_cls[0]:,} cones, {n_cls[1]:,} barriers")
    del t
    (out / "frames.json").write_text(json.dumps(log_map))

    print("resizing frames from", samples_root)
    print("done:", extract(samples_root, wanted), "images")
    missing = [k for k, p in wanted.items() if not p.exists()]
    print("missing images:", len(missing))


if __name__ == "__main__":
    main()
