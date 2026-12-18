# Road Damage Detection

Detects and localizes seven road-scene classes in street-level images and short clips using a fine-tuned YOLO26m model, served through a bilingual English/Arabic Streamlit app.

## What it does

Street-level road inspection usually means someone scrubbing through dashcam clips or street-view photos by hand. This project trains a YOLO26m detector on the SVRDD dataset and wraps it in a two-panel Streamlit interface where you can upload an image or short video, or click one of four built-in test scenes, to get bounding boxes and confidence scores. It detects six damage types plus manhole covers (because a model that confuses a utility cover for a pothole is only half useful).

The app runs on CPU, switches between English and RTL Arabic without losing your loaded input or result, and outputs silent H.264 MP4 clips for video uploads. You can try the hosted version on [Streamlit Community Cloud](https://solayman-road-damage-detection.streamlit.app/).

## Demo

[![Annotated road scene output in the Streamlit app](media/road-damage-detection-preview.jpg)](media/road-damage-detection-demo.mp4)

Watch the [demo walkthrough](media/road-damage-detection-demo.mp4), or see the empty [English](app/assets/streamlit-en.png) and [RTL Arabic](app/assets/streamlit-ar.png) layouts.

## Installation

Requirements:

- Python 3.11
- On Linux: the system libraries in `packages.txt` (`libgl1`, `libglib2.0-0`)

Windows (PowerShell):

```powershell
git clone https://github.com/Solayman-Sameh/road-damage-detection-system.git
cd road-damage-detection-system
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r app/requirements.txt
```

Linux:

```bash
git clone https://github.com/Solayman-Sameh/road-damage-detection-system.git
cd road-damage-detection-system
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r app/requirements.txt
```

`app/requirements.txt` pins the CPU deployment stack (`torch==2.5.1+cpu`, `ultralytics==8.4.191`, `streamlit==1.59.2`, `opencv-python==5.0.0.93`, `imageio-ffmpeg==0.6.0`). No dataset download or training run is required to run the app.

## Quick start

Run Streamlit from the repository root so `.streamlit/config.toml` and `models/v3/yolo26m/` resolve:

```bash
python -m streamlit run app/streamlit_app.py
```

Open `http://localhost:8501` and you should see the `Road Damage Detection` page with `01 Your road scene` on the left, `02 Detection result` on the right, four example scenes, and an `EN` / `العربية` toggle at the top right. Pick an example or upload an image (`JPG`, `PNG`, `WEBP`, up to 15 MiB / 30 MP) and click **Detect**, or upload a video (`MP4`, `AVI`, `MOV`, up to 25 MiB / 30 s / 900 frames / 4K) to start automatic frame-by-frame annotation.

To run the local verification suite against the real checkpoint on CPU:

```bash
python scripts/check_streamlit_app.py
```

## Project structure

```text
road-damage-detection-system/
├── .streamlit/config.toml          # theme colors and 25 MiB upload cap
├── app/
│   ├── streamlit_app.py            # Streamlit UI and session state
│   ├── inference.py                # SHA-256 contract check and YOLO prediction
│   ├── media.py                    # image validation and silent H.264 video pipeline
│   ├── translations.py             # English and Arabic UI strings
│   ├── style.css                   # responsive layout and RTL rules
│   ├── requirements.txt            # pinned CPU app dependencies
│   ├── CPU_SMOKE.json              # local 2-thread CPU latency check
│   ├── examples/                   # four SVRDD test scenes and sources.json
│   └── assets/                     # UI screenshots for English and Arabic
├── media/                          # demo MP4 and clickable preview image
├── models/v3/yolo26m/              # selected 42 MiB weights, contract, and class list
├── notebooks/full_pipeline.ipynb   # Kaggle data audit, training, tuning, and export
├── cloud/                          # Kaggle recovery and Optuna scripts (because drafts fail)
├── scripts/                        # checkpoint audits and check_streamlit_app.py
├── packages.txt                    # Debian libraries for headless OpenCV
└── LICENSE                         # MIT license
```

## Configuration

| Variable | What it does | Default |
|---|---|---|
| `ROAD_MODEL_PATH` | Override the `.pt` checkpoint path (keep its `inference_contract.json` beside it) | `models/v3/yolo26m/best.pt` |
| `ROAD_DEVICE` | Force execution device (for example `cpu`) | `cuda:0` if available, else `cpu` |
| `ROAD_CPU_THREADS` | PyTorch CPU thread count, clamped to `1`-`4` | `2` |
| `YOLO_AUTOINSTALL` | Controls Ultralytics runtime auto-installs | `false` |

Inference settings are locked by `models/v3/yolo26m/inference_contract.json` (`imgsz=1024`, `confidence=0.35`, FP32, `rect=false`, `nms=true`, `iou=0.7`, `max_det=300`, `ultralytics==8.4.191`) and a SHA-256 check on `best.pt`. Mismatched weights raise an error instead of falling back to pretrained COCO weights.

## Dataset

Training and evaluation use the original **SVRDD YOLO** release ([Zenodo record 10100129](https://zenodo.org/records/10100129), DOI `10.5281/zenodo.10100129`), licensed under CC BY 4.0 with Baidu Street View imagery terms. Raw data is excluded from Git.

The source archive holds 8,000 images (6,000 train, 1,000 validation, 1,000 test). A 64-bit difference-hash screen at Hamming distance <= 3 flagged 183 cross-split candidate edges and excluded 109 lower-priority images (keeping test over validation over train), leaving **5,918 train / 973 validation / 1,000 test** images.

The seven classes are `longitudinal crack` (0), `transverse crack` (1), `alligator crack` (2), `pothole` (3), `manhole cover` (4), `longitudinal patch` (5), and `transverse patch` (6). Perceptual hashing reduces near-duplicate overlap across splits, though it does not prove independence by street or capture session, and the dataset has no dedicated clean-road negative split.

## Approach

An initial 20-epoch comparison at 640 pixels (`YOLOv8n`, `YOLO11n`, `YOLO26n`) was still improving at epoch 20, so the second round scaled up to 30 epochs at 1024 pixels with AdamW, global batch 8, and seed 2026 across `YOLOv8s`, `YOLO11s`, and `YOLO26m`. Because both model size and input resolution changed together, gains over round 1 reflect the combined recipe rather than resolution alone.

Round 3 ran a 3-trial Optuna 5.0.0 search per family (3 extra epochs per trial from the 30-epoch checkpoints, `lr0` log-sampled in `1e-5` to `3e-4`, `cls_pw` in `{0.0, 0.5}`, reference `lr0=1e-4` and `cls_pw=0.0`). All nine executed trials sampled `cls_pw=0.0`, so class weighting remains untested. `YOLO26m` trial 002 (`lr0=3.0863737691928355e-05`) won on validation mAP50-95 (`49.888%`), and confidence `0.35` was picked on validation micro-F1 before running the final test comparison.

## Results

All final numbers come from the exported v3 experiment logs on the 1,000-image test split at 1024 pixels (FP32, batch 1, `nms=true`, `iou=0.7`, `max_det=300`). Precision, recall, F1, and matched IoU in the table use confidence `0.25` with class-aware one-to-one matching at IoU `0.50`; latency is measured over 100 test images after 20 warmups on a single Kaggle T4 GPU.

| Model | Test mAP50 | Test mAP50-95 | Precision (0.25) | Recall (0.25) | F1 (0.25) | T4 Mean Latency | T4 FPS | Checkpoint |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8s tuned | 73.68% | 45.50% | 66.44% | 72.67% | 69.42% | 28.68 ms | 34.86 | 21.55 MiB |
| YOLO11s tuned | 72.65% | 45.19% | 68.17% | 71.11% | 69.61% | 28.61 ms | 34.95 | 18.37 MiB |
| **YOLO26m tuned** | **77.94%** | **49.92%** | **70.80%** | **75.04%** | **72.86%** | 64.01 ms | 15.62 | 42.07 MiB |

At the app's operating confidence `0.35`, `YOLO26m` records **78.65% precision**, **69.91% recall**, and **74.02% F1** on the test split (15.59 FPS on a Kaggle T4). In `app/CPU_SMOKE.json`, three warmed CPU predictions on a single example with 2 threads took 0.68-0.69 s per annotated image at 1,046 MiB process RSS; hosted multi-user CPU throughput and long video timings are not benchmarked.

## Reproducing the results

The full workflow lives in [`notebooks/full_pipeline.ipynb`](notebooks/full_pipeline.ipynb) alongside the Kaggle helper modules in [`cloud/`](cloud/).

The recorded Kaggle runtime used Python 3.13.15, PyTorch `2.11.0+cu128`, TorchVision `0.26.0+cu128`, `ultralytics==8.4.191`, `optuna==5.0.0`, two Tesla T4 GPUs, and seed `2026`.

By default, the notebook sets `REUSE_TRAINED_MODELS=True` and `RUN_TRAINING=False` so attached v2 checkpoints are verified by SHA-256 before tuning; set `HPO_RESTORE_FROM` to an attached `road_models_v3_tuning` folder to resume Optuna trials. The notebook's saved final-cell output stops before printing every table, so the summary tables above come from the verified v3 export logs, and only the selected `YOLO26m` weights are committed to Git.

## Deployment

Live app: [solayman-road-damage-detection.streamlit.app](https://solayman-road-damage-detection.streamlit.app/)

To deploy on Streamlit Community Cloud from this repository:

1. Select Python **3.11** and set the entrypoint to `app/streamlit_app.py`.
2. Keep `app/requirements.txt`, root `packages.txt`, root `.streamlit/config.toml`, and `models/v3/yolo26m/` in the branch so the host installs system OpenCV libs, applies the 25 MiB upload limit, and verifies the local checkpoint on startup.

## What I learned

Screening the SVRDD dataset with a 64-bit difference hash caught 183 cross-split near-duplicate candidates and dropped 109 overlapping images, yet that still says nothing about adjacent street-view frames or unseen cities. Verifying every checkpoint by SHA-256 and class list also paid off early, because an uploaded v2 folder named `yolov8n` actually held `YOLOv8s` weights. The 9-trial Optuna search barely moved validation mAP50-95 (`49.772%` to `49.888%` on `YOLO26m`) and never sampled `cls_pw=0.5`, which made it clear that jumping from 640px nano baselines to 1024px medium training mattered far more than short fine-tuning tweaks. On the app side, keeping CPU inference safe meant streaming video frames into a silent H.264 pipe, locking the cached detector across sessions, and sending image previews as inline base64 URIs so cloud media-route glitches cannot hide results.

## License

MIT, see [`LICENSE`](LICENSE). The SVRDD dataset (`CC BY 4.0`, Baidu Street View imagery terms) and third-party dependencies (`Ultralytics`, `Optuna`, `Streamlit`, `PyTorch`) keep their own licenses.

MIT covers the code, not the potholes.
