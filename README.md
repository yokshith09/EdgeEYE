# EdgeEYE

Detect **traffic cones, barriers and stop signs** in a single camera frame, estimate each object's
**distance with camera geometry** (labels like `Cone, 9.9m`), and run the detector **optimized for
edge hardware** (ONNX Runtime, OpenVINO INT8, TensorRT FP16/INT8) with speed and accuracy measured
before and after.

![nuScenes front camera, annotated by EdgeEYE](docs/demo/scene-0061.jpg)

| Result | Value | Where |
|---|---|---|
| Detection, test split (2,708 images) | **mAP50 0.791**, mAP50-95 0.535 | [Detection](#1-detection-transfer-learning) |
| Distance, cones (detector boxes, nuScenes 3D ground truth) | **3–5 % median error**, 0–60 m | [Distance](#2-distance-estimation) |
| Distance, barriers | 7 % (< 10 m) to 17 % (10–20 m) | [Distance](#2-distance-estimation) |
| Edge speed, GPU (TensorRT FP16) | **145 FPS** (53 FPS PyTorch), −0.005 mAP50 | [Edge](#3-edge-optimization) |
| Edge speed, CPU (OpenVINO INT8) | **35 FPS** (26 FPS PyTorch), 3.3 MB model | [Edge](#3-edge-optimization) |

Dev machine (also the "edge" device for all timings): Ryzen 7 7735HS (8 cores), RTX 3050 Laptop
6 GB, 16 GB RAM, Windows 11.

---

## 1. Detection (transfer learning)

**Model.** YOLO26n (Ultralytics 8.4.222, 2.5 M parameters), starting from COCO-pretrained
weights and fine-tuned on all layers. YOLO26n is the smallest current Ultralytics detector, which
covers the "lightweight backbone" option for the edge requirement from the start.

**Data.** No single public dataset has all three classes, so two were combined:

| Class | Source | Why |
|---|---|---|
| 0 cone, 1 barrier | [nuImages](https://www.nuscenes.org/nuimages) (2D boxes, `movable_object.trafficcone`, `movable_object.barrier`) | Real driving scenes, the same camera setup as the nuScenes distance ground truth |
| 2 stop sign | [COCO 2017](https://cocodataset.org) category 13 | nuImages has no stop-sign class |

*Why not BDD100K* (suggested, optional in the brief): its 10 detection classes are pedestrian,
rider, car, truck, bus, train, motorcycle, bicycle, traffic light and traffic sign
([BDD100K](https://github.com/bdd100k/bdd100k)). There is no cone or barrier class, and stop signs
are folded into the generic "traffic sign", so it cannot supervise any of the three target classes. nuImages labels cones and barriers directly, and its sister dataset nuScenes
provides the 3D ground truth used to test distance.

Splits never share a source image or driving log:

| Split | Built from | Images | Cones | Barriers | Stop signs |
|---|---|---|---|---|---|
| train | nuImages train (15k frames sampled, seed 0) + 90 % of COCO train2017 stop-sign images | 16,561 | 45,968 | 47,309 | 1,767 |
| val | nuImages val, half the logs + 10 % of COCO train2017 | 3,261 | 10,501 | 8,976 | 216 |
| test | nuImages val, the other half of the logs + COCO val2017 | 2,708 | 8,085 | 9,457 | 75 |

nuImages val is split **by driving log** (`scripts/build_dataset.py`, checked by
`tests/test_build_dataset.py`) because frames from one log look alike; a random split would leak.

*Rejected idea:* pseudo-labelling stop signs inside nuImages with a COCO model. A manual check found
most hits were "No Entry" and other red signs (5 of 7 inspected), so those labels were dropped and
stop signs come only from COCO's human labels.

**Training.** 640 px, batch 16, 30 epochs, AdamW (Ultralytics auto), mosaic off for the last 10
epochs, seed 0, deterministic. 2.3 h on the RTX 3050. Validation mAP50 was still rising at epoch 30
(0.605 → 0.768), so training continued for 10 more epochs from that checkpoint (run
`yolo26n_640_ft10`, 55 min): AdamW at a fixed lower start LR of 0.0005 with no warm-up, so a
converged model is refined rather than knocked back, mosaic off for the last 5. Validation mAP50
0.768 → **0.771**, mAP50-95 0.518 → **0.523**; the continued model was chosen on these validation
numbers alone. The test split confirmed it afterwards: 0.784 → 0.791 mAP50.

**Test-set result** (final model, test split never used for any choice):

| Class | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| all | 2,708 | 17,617 | 0.836 | 0.714 | **0.791** | **0.535** |
| cone | 2,073 | 8,085 | 0.835 | 0.726 | 0.793 | 0.455 |
| barrier | 1,312 | 9,457 | 0.804 | 0.630 | 0.724 | 0.453 |
| stop sign | 69 | 75 | 0.868 | 0.787 | 0.856 | 0.698 |

The stop-sign row rests on only 75 instances, so its uncertainty is large. Barrier recall is
the weakest: barriers vary widely in type and are often long and partly hidden.

## 2. Distance estimation

### Methods (pinhole camera, `edgeeye/distance.py`)

A camera with focal length `fy` (pixels) and principal row `cy` sees an object at depth `Z`:

- **A, object height (similar triangles):** an object of real height `H` appears `h` pixels tall,
  `h / fy = H / Z`, so **`Z = fy · H / h`**. `H` per class is in `configs/classes.yaml`
  (cone 0.736 m and barrier 1.075 m are the median nuScenes 3D-box heights; stop sign 0.75 m is the
  standard 30 in plate).
- **B, ground plane:** on flat ground with a level camera at height `cam_h`, the object's
  ground-contact row `y_bottom` satisfies `(y_bottom − cy) / fy = cam_h / Z`, so
  **`Z = fy · cam_h / (y_bottom − cy)`**. It needs no object size, but one pixel near the horizon
  is many metres, so it degrades fast with distance.
- **Hybrid (deployed):** B when B says < 10 m, otherwise A. Up close the contact row is many
  pixels below the horizon and very precise; far away the box height is the better signal.

### How it was evaluated

Ground truth is [nuScenes v1.0-mini](https://www.nuscenes.org/nuscenes): 3D boxes, camera
intrinsics `K` and camera mounting height for 6 cameras over 10 scenes (`scripts/eval_distance.py`).
True `Z` is the depth of the 3D box centre along the camera axis. Any number fitted from data
(class median height) is computed **leave-one-scene-out**, so no object is scored with values
learned from its own scene.

Two tests:
- **2a, geometry only:** "perfect" 2D boxes made by projecting the 3D boxes, objects fully inside
  the image. Isolates the formulas from detector error.
- **2b, real pipeline:** boxes from the trained detector, matched to ground truth (same class,
  IoU ≥ 0.5). This is the error a robot actually gets.

### Results, test 2b (detector boxes), deployed hybrid

| Class | Range | n | Mean abs. error | Bias | Median rel. error |
|---|---|---|---|---|---|
| cone | 0–10 m | 217 | 0.47 m | −0.16 m | **4.9 %** |
| cone | 10–20 m | 318 | 0.84 m | −0.57 m | **3.3 %** |
| cone | 20–30 m | 113 | 1.21 m | −0.68 m | **4.4 %** |
| cone | 30–60 m | 45 | 2.67 m | −1.44 m | **5.8 %** |
| barrier | 0–10 m | 167 | 0.63 m | −0.13 m | **6.8 %** |
| barrier | 10–20 m | 577 | 2.50 m | +0.68 m | 17.0 % |
| barrier | 20–30 m | 150 | 2.25 m | −1.46 m | 9.8 % |
| barrier | 30–60 m | 247 | 3.83 m | −3.49 m | 8.8 % |

Median relative error over all objects, by method (test 2b):

| Method | Cone | Barrier |
|---|---|---|
| A, `fy·H/h` | 3.4 % | 14.2 % |
| A-fit, `a·fy/h + b` (least squares) | 9.4 % | 17.1 % |
| B, ground plane | 7.8 % | 15.1 % |
| **Hybrid, B < 10 m else A** | 4.2 % | 12.8 % |

For cones, pure A has a slightly lower median than the hybrid, but the hybrid halves the error where
it matters for a robot: 0.47 m vs 1.04 m mean error under 10 m. The 10 m switch was set before
test 2b and was not tuned on it.

Detection recall by true distance (IoU ≥ 0.5, conf ≥ 0.25), which limits what distance can
be given at all: cones 65 % (0–10 m, many are cut off by the image edge), 90 % (10–20 m),
86 % (20–30 m), 41 % (30–60 m); barriers 67 %, 66 %, 45 %, 37 %.

Error grows when objects are partly hidden: median 7.9 % at 80–100 % visibility, 15.4 % at
0–40 %.

### Findings worth knowing

1. **Projected 3D boxes are too tall.** Test 2a projects all 8 corners of the 3D box, so the
   2D box includes the top face and is taller than the object looks. Method A therefore reads
   ~10 % short on 2a (median bias −1.3 m for cones at 10–20 m). A fitted `Z = a·fy/h + b` corrected
   that (cone 7–9 %), but on real detector boxes, which hug the visible object, the same fit is
   *worse* than plain A (9.4 % vs 3.4 %). The fit was learning the projection artefact, so it was
   removed and the deployed estimator uses the plain formula. Full 2a tables:
   `runs/distance/gt_report.txt`.
2. **Ground plane fails far away.** Beyond 20 m method B errs by 12–40 %: road slope and vehicle
   pitch move the horizon by a few pixels, which is many metres there.
3. **Barriers are the hard class.** One "barrier" height has to cover concrete jersey barriers,
   plastic water barriers and fences, so A is off by the spread of real heights (on 2a, using each object's true height lowers the
   barrier error in three of four ranges: 25.9→14.6 %, 14.0→9.7 %, 18.0→6.2 %).

**Stop-sign distance is not measured against ground truth.** nuScenes has no stop-sign class, so
stop signs use the same formulas with the standard plate height (0.75 m), untested. A
non-standard sign size (e.g. 0.6 m plates, printed signs) scales the estimate by the same ratio.

Caveat: nuImages (training) and nuScenes (distance test) come from the same fleet and cities.
The images differ, but this is not a cross-domain test. The webcam test below is.

## 3. Edge optimization

`scripts/benchmark.py` exports the trained model and measures every variant the same way: the same
200 test images preloaded in RAM, batch 1, 640 px, 20 warm-up runs, then the **median** per-image
time. "End-to-end FPS" includes pre- and post-processing; "inference ms" is the network alone.
Accuracy is mAP on the full test split, recomputed with each format. INT8 calibration uses
the validation split (25 %), never the test split.

| Variant | Device | FPS (end-to-end) | Inference ms | mAP50 | mAP50-95 | Size MB |
|---|---|---|---|---|---|---|
| PyTorch FP32 | CPU | 26.4 | 33.7 | 0.791 | 0.535 | 5.4 |
| PyTorch FP32 | GPU | 52.9 | 14.8 | 0.791 | 0.535 | 5.4 |
| PyTorch FP16 | GPU | 44.7 | 18.1 | 0.790 | 0.534 | 5.4 |
| ONNX FP32 | CPU | 30.2 | 27.7 | 0.786 | 0.533 | 9.9 |
| OpenVINO FP32 | CPU | 24.3 | 36.7 | 0.786 | 0.533 | 10.0 |
| OpenVINO INT8 | CPU | 35.4 | 23.6 | 0.782 | 0.526 | 3.3 |
| TensorRT FP16 | GPU | 144.9 | 2.3 | 0.786 | 0.531 | 8.5 |
| TensorRT INT8 | GPU | 149.6 | 2.3 | 0.757 | 0.489 | 5.7 |

Laptop timings vary run to run (temperature, power state): the same benchmark on the 30-epoch
model gave TensorRT FP16 161 FPS. Treat differences under ~10 % as noise.

What the numbers show:

- **GPU: TensorRT FP16 is the pick.** 2.3 ms network time vs 14.8 ms for PyTorch FP32 (6.4×
  faster), 145 vs 53 FPS end to end, for −0.005 mAP50. At this speed most of the 6.9 ms frame
  is Python pre/post-processing, not the network.
- **TensorRT INT8 adds nothing here.** Same speed as FP16 within noise (the 2.5 M-parameter model
  is too small for INT8 math to matter on this GPU) and −2.9 mAP50 / −4.2 mAP50-95. Not worth it.
- **CPU: OpenVINO INT8 is the pick.** 35 FPS vs 26 for PyTorch (1.3×), 24 ms network time vs 34 ms,
  a 3.3 MB model (vs 9.9 MB FP32 ONNX), for −0.004 mAP50 vs the FP32 export.
- **OpenVINO FP32 is slower than ONNX Runtime on this AMD CPU**; OpenVINO is tuned for Intel
  CPUs, so this ranking may differ on Intel hardware.
- **PyTorch FP16 is not faster than FP32** at batch 1: the run time is framework overhead, not math.
- **Exports score ~0.005 mAP50 below PyTorch**, FP32 ONNX included, so the difference is not
  precision. The likely cause (not isolated) is input shape: exported models take
  a fixed 640×640 input, while PyTorch pads each image only as much as needed.
- `.pt` is smaller than FP32 ONNX because Ultralytics stores checkpoint weights in FP16.

**Why no pruning.** Unstructured pruning (zeroing weights) gives no speed-up on CPU/GPU runtimes
without sparse kernels, and structured pruning of a 2.5 M-parameter nano model costs accuracy that
needs a retraining cycle to recover. The assignment's alternatives, a lightweight backbone
(YOLO26n) and quantization (FP16, INT8), are both covered above.

## 4. Extra: bird's-eye view (BEV homography)

![Camera view and top-down map](docs/demo/bev-scene-0061.jpg)

`scripts/bev.py` turns each frame into a top-down metric map, the view a robot's planner needs.

- **Road warp.** For a level camera at height `h`, a ground point at lateral `X`, depth `Z` appears
  at `u = cx + fx·X/Z`, `v = cy + fy·h/Z`. Ground plane to image is a plane-to-plane mapping, a
  3×3 homography, so four ground points fix it (`edgeeye/bev.py`, checked by `tests/test_bev.py`
  on a fifth point). `cv2.warpPerspective` then draws the road from above.
- **Objects.** Each detection is placed at depth `Z` from the hybrid distance estimate and
  lateral offset `X = (u − cx)·Z / fx`, using the box's bottom-centre column `u`.

BEV does not make distances more accurate: it uses the same geometry, shown from above. Its value
is giving lateral position too, so a planner sees which cones are in its lane. Limits are the
same as method B: it assumes flat ground and a level camera, so the warped road smears on slopes
and beyond ~30 m. Buildings and cars are not on the ground plane, so they appear stretched.

```powershell
.venv\Scripts\python scripts\bev.py --weights runs/detect/yolo26n_640_ft10/weights/best.pt --source <image|folder> --calib configs/calib_nuscenes_cam_front.json
```

Optical flow and epipolar depth (the other optional extras) are not implemented.

## 5. Optional: real-world check with a webcam (needs a person)

Not required by the assignment and not yet run. The nuScenes tests above already measure distance
against calibrated 3D ground truth; this would add a test on a camera the model never saw.

1. **Calibrate.** Show a 9×6 inner-corner checkerboard (printed on card, or full-screen on a phone
   or monitor, which is flat too) in ~15 poses (tilted, near, far, frame corners). Press SPACE to
   capture, Q to solve. Writes `configs/calib_webcam.json`; a good reprojection error is below
   0.5 px.
   ```powershell
   .venv\Scripts\python scripts\calibrate_webcam.py --cols 9 --rows 6
   ```
2. **Tape-measure test.** Place the object at measured distances (e.g. 1, 2, 3, 4 m), press SPACE
   to record 30 frames at each and type the true distance. A printed A4 stop sign is about
   0.20 m tall, so pass `--height 0.20`.
   ```powershell
   .venv\Scripts\python scripts\webcam_distance_test.py --weights runs/detect/yolo26n_640_ft10/weights/best.pt --cls 2 --height 0.20
   ```
   Results: `runs/webcam_test/results.csv` and an error table.

## Reproduce

```powershell
# 1. Environment (Python 3.12, CUDA 12.8 wheels)
uv venv --python 3.12 .venv
uv pip install --python .venv torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv -e ".[edge,dev]"
# nuscenes-devkit pulls opencv-python-headless, which overwrites the GUI build (no imshow):
uv pip uninstall --python .venv opencv-python-headless
uv pip install --python .venv --reinstall-package opencv-python opencv-python==4.11.0.86
.venv\Scripts\python -m pytest

# 2. Data: nuImages metadata + samples and nuScenes v1.0-mini under data/raw/nuscenes/
#    (free account at nuscenes.org, terms accepted by you); COCO is downloaded by the script.
.venv\Scripts\python scripts\prepare_coco_stop.py
.venv\Scripts\python scripts\prepare_nuimages.py --max-train 15000
.venv\Scripts\python scripts\build_dataset.py

# 3. Train, test, distance, benchmark, demo
.venv\Scripts\python scripts\train.py --model yolo26n --epochs 30
.venv\Scripts\python scripts\train.py --model yolo26n --weights runs/detect/yolo26n_640/weights/best.pt --name yolo26n_640_ft10 --epochs 10 --lr0 0.0005 --close-mosaic 5
.venv\Scripts\python -c "from ultralytics import YOLO; YOLO('runs/detect/yolo26n_640_ft10/weights/best.pt').val(data='data/edgeeye/edgeeye.yaml', split='test')"
.venv\Scripts\python scripts\eval_distance.py                       # test 2a
.venv\Scripts\python scripts\eval_distance.py --model runs/detect/yolo26n_640_ft10/weights/best.pt
.venv\Scripts\python scripts\benchmark.py --weights runs/detect/yolo26n_640_ft10/weights/best.pt
.venv\Scripts\python scripts\annotate.py --weights runs/detect/yolo26n_640_ft10/weights/best.pt --source <image|folder|video|0> --calib configs/calib_nuscenes_cam_front.json
.venv\Scripts\python scripts\bev.py --weights runs/detect/yolo26n_640_ft10/weights/best.pt --source <image|folder> --calib configs/calib_nuscenes_cam_front.json
```

`annotate.py` accepts any exported format (`.onnx`, `.engine`, `_openvino_model/`) as `--weights`,
and a webcam index as `--source` (add `--show` for a live window).

## Layout

```
edgeeye/distance.py        distance formulas + deployed hybrid
edgeeye/labels.py          box -> YOLO label line
configs/                   class heights, camera calibrations
scripts/prepare_*.py       dataset conversion (nuImages, COCO stop signs)
scripts/build_dataset.py   leak-free train/val/test split
scripts/train.py           fine-tuning
scripts/eval_distance.py   distance tests 2a / 2b against nuScenes 3D boxes
scripts/annotate.py        inference with "Class, X.Xm" labels
edgeeye/bev.py, scripts/bev.py   bird's-eye view (ground-plane homography)
scripts/benchmark.py       export + CPU/GPU speed and accuracy table
scripts/calibrate_webcam.py, scripts/webcam_distance_test.py   real-world check
tests/                     unit tests (pytest)
```

Datasets: nuImages and nuScenes are © Motional, [CC BY-NC-SA 4.0](https://www.nuscenes.org/terms-of-use)
(non-commercial). COCO annotations are CC BY 4.0. No dataset files or weights are committed.
