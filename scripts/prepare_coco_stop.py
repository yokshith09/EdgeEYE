"""Download only the COCO 2017 images that contain a stop sign, with YOLO labels (class 2).

Source: official COCO 2017 annotations (https://cocodataset.org/#download).
Output: data/coco_stop/{images,labels}/{train2017,val2017}/
Images with a crowd-flagged stop sign are skipped (their box covers several signs, so it is ambiguous).
"""

import json
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from edgeeye.labels import yolo_line

ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_STOP_SIGN = 13  # COCO category id of "stop sign"
OUR_CLASS = 2        # configs/classes.yaml
DATA = Path(__file__).resolve().parents[1] / "data"


def fetch(url: str, dst: Path) -> None:
    if dst.exists():
        return
    tmp = dst.with_suffix(dst.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dst)


def stop_sign_labels(coco: dict) -> dict[int, tuple[dict, list[str]]]:
    images = {im["id"]: im for im in coco["images"]}
    out, crowd = {}, set()
    for a in coco["annotations"]:
        if a["category_id"] != COCO_STOP_SIGN:
            continue
        if a["iscrowd"]:
            crowd.add(a["image_id"])
            continue
        im = images[a["image_id"]]
        x, y, w, h = a["bbox"]
        line = yolo_line(OUR_CLASS, x, y, x + w, y + h, im["width"], im["height"])
        if line:
            out.setdefault(im["id"], (im, []))[1].append(line)
    for i in crowd:
        out.pop(i, None)
    return out


def main() -> None:
    raw = DATA / "raw" / "coco"
    raw.mkdir(parents=True, exist_ok=True)
    zip_path = raw / "annotations_trainval2017.zip"
    print("annotations:", ANN_URL)
    fetch(ANN_URL, zip_path)

    with zipfile.ZipFile(zip_path) as zf:
        for split in ("train2017", "val2017"):
            coco = json.loads(zf.read(f"annotations/instances_{split}.json"))
            items = stop_sign_labels(coco)
            del coco
            img_dir = DATA / "coco_stop" / "images" / split
            lbl_dir = DATA / "coco_stop" / "labels" / split
            img_dir.mkdir(parents=True, exist_ok=True)
            lbl_dir.mkdir(parents=True, exist_ok=True)
            for im, lines in items.values():
                (lbl_dir / Path(im["file_name"]).with_suffix(".txt")).write_text("\n".join(lines) + "\n")
            with ThreadPoolExecutor(16) as pool:
                urls = [im["coco_url"] for im, _ in items.values()]
                dsts = [img_dir / im["file_name"] for im, _ in items.values()]
                list(pool.map(fetch, urls, dsts))
            n_boxes = sum(len(lines) for _, lines in items.values())
            print(f"{split}: {len(items)} images, {n_boxes} stop-sign boxes")


if __name__ == "__main__":
    main()
