"""Merge nuImages (cone, barrier) and COCO (stop sign) into one YOLO dataset with train/val/test lists.

Split rules:
- nuImages train split -> train.
- nuImages val split -> val / test, divided by driving log, so near-identical frames from one
  drive never end up on both sides.
- COCO train2017 -> 90% train / 10% val (independent photos, so a per-image split is safe).
- COCO val2017 -> test.
Writes data/edgeeye/{train,val,test}.txt and data/edgeeye/edgeeye.yaml. Images are not copied;
Ultralytics finds each label by swapping /images/ for /labels/ in the image path.
"""

import json
import random
from pathlib import Path

import yaml

DATA = Path(__file__).resolve().parents[1] / "data"
SEED = 0


def split_logs(stem_to_log: dict[str, str], frac: float, seed: int) -> tuple[list[str], list[str]]:
    """Divide stems into two groups at log level; the first group gets about `frac` of the logs."""
    logs = sorted(set(stem_to_log.values()))
    random.Random(seed).shuffle(logs)
    first = set(logs[: round(len(logs) * frac)])
    a = sorted(s for s, log in stem_to_log.items() if log in first)
    b = sorted(s for s, log in stem_to_log.items() if log not in first)
    return a, b


def main() -> None:
    nu = DATA / "nuimages_yolo"
    coco = DATA / "coco_stop"
    frames = json.loads((nu / "frames.json").read_text())

    lists: dict[str, list[Path]] = {"train": [], "val": [], "test": []}
    lists["train"] += [nu / "images" / "train" / f"{s}.jpg" for s in sorted(frames["train"])]
    val, test = split_logs(frames["val"], 0.5, SEED)
    lists["val"] += [nu / "images" / "val" / f"{s}.jpg" for s in val]
    lists["test"] += [nu / "images" / "val" / f"{s}.jpg" for s in test]

    coco_train = sorted((coco / "images" / "train2017").glob("*.jpg"))
    random.Random(SEED).shuffle(coco_train)
    n_val = len(coco_train) // 10
    lists["val"] += coco_train[:n_val]
    lists["train"] += coco_train[n_val:]
    lists["test"] += sorted((coco / "images" / "val2017").glob("*.jpg"))

    out = DATA / "edgeeye"
    out.mkdir(parents=True, exist_ok=True)
    for name, paths in lists.items():
        missing = [p for p in paths if not p.exists()]
        assert not missing, f"{name}: {len(missing)} images missing, e.g. {missing[0]}"
        (out / f"{name}.txt").write_text("\n".join(str(p) for p in paths) + "\n")
        counts = [0, 0, 0]
        for p in paths:
            lbl = p.parents[2] / "labels" / p.parent.name / f"{p.stem}.txt"
            for ln in lbl.read_text().split("\n"):
                if ln:
                    counts[int(ln.split()[0])] += 1
        print(f"{name}: {len(paths):,} images | cone {counts[0]:,}  barrier {counts[1]:,}  "
              f"stop_sign {counts[2]:,}")

    names = {i: c["name"] for i, c in
             yaml.safe_load((DATA.parent / "configs" / "classes.yaml").read_text())["classes"].items()}
    (out / "edgeeye.yaml").write_text(yaml.safe_dump(
        {"path": str(out), "train": "train.txt", "val": "val.txt", "test": "test.txt", "names": names}))


if __name__ == "__main__":
    main()
