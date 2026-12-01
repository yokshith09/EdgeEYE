"""Fine-tune a COCO-pretrained YOLO26 on the merged EdgeEYE dataset (cone, barrier, stop_sign).

Transfer learning: the backbone already knows edges, shapes and textures from COCO, so only the
task-specific parts have to adapt. Ultralytics keeps every pretrained weight whose shape still
fits; only the 80-class head is resized to 3 classes.

Run: .venv\\Scripts\\python scripts\\train.py --model yolo26n --epochs 50
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo26n")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)  # see README: <8 px objects are > ~45 m away
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--fraction", type=float, default=1.0, help="train on a fraction (smoke tests)")
    ap.add_argument("--resume", action="store_true", help="continue the run from its last.pt")
    ap.add_argument("--weights", help="start from these weights instead of the COCO checkpoint")
    ap.add_argument("--name", help="run name (default {model}_{imgsz})")
    ap.add_argument("--lr0", type=float, help="fixed AdamW start LR, no warm-up (continued training)")
    ap.add_argument("--close-mosaic", type=int, default=10, help="last N epochs without mosaic")
    args = ap.parse_args()
    # 2 workers: each worker commits ~1.6 GB on Windows and the train and val loaders (val uses
    # 2x workers) stay alive together; 8 workers exhausted 16 GB RAM and crashed the run.
    workers = 2
    name = args.name or f"{args.model}_{args.imgsz}"
    run_dir = ROOT / "runs" / "detect" / name

    if args.resume:
        YOLO(run_dir / "weights" / "last.pt").train(resume=True, workers=workers)
        return

    # Continued training: "auto" would restart at the first run's peak LR with a 3-epoch warm-up,
    # which knocks a converged model back; a lower fixed LR refines it instead.
    lr = {"optimizer": "AdamW", "lr0": args.lr0, "warmup_epochs": 0} if args.lr0 else {}
    model = YOLO(args.weights or ROOT / "weights" / f"{args.model}.pt")
    model.train(
        data=str(ROOT / "data" / "edgeeye" / "edgeeye.yaml"),
        epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, fraction=args.fraction,
        workers=workers, seed=0, deterministic=True, close_mosaic=args.close_mosaic,
        patience=15,          # stop early if val mAP stalls for 15 epochs
        project=str(ROOT / "runs" / "detect"), name=name, exist_ok=True,
        plots=True, **lr,
    )


if __name__ == "__main__":
    main()
