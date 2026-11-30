# EdgeEYE

Detect **traffic cones, barriers and stop signs** in a single camera frame, estimate each object's **distance using camera geometry**, and benchmark **edge-optimized** versions of the model on CPU and GPU.

> Status: setup done. Data pipeline, training, distance evaluation and benchmarks are in progress.

## Setup (Windows, NVIDIA GPU)

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv -e ".[dev]"
.venv\Scripts\python -m pytest
```

## Plan

| Part | Approach |
|---|---|
| Detection | YOLO26n fine-tuned from COCO weights on nuImages (cone, barrier) + COCO (stop sign) |
| Distance | Pinhole model `Z = fy * H / h` (object height), compared with a ground-plane method; evaluated against nuScenes 3D ground truth |
| Edge | PyTorch FP32 vs ONNX FP32/FP16/INT8, TensorRT, pruning; FPS on CPU and GPU, mAP before vs after |

Dev machine: Ryzen 7 7735HS, RTX 3050 Laptop 6 GB, 16 GB RAM.
