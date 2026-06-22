# Climbing Hold Detection — Object Detection for Indoor Climbing Walls  
**CVDL Exam Project — University of Verona**

Object detection pipeline for detecting climbing holds on indoor climbing walls. Compares YOLOv8 (one-stage) against Faster R-CNN (two-stage), with ablation studies on model scaling and data augmentation. All GPU training runs on [Modal](https://modal.com).

### Experiments

| Axis | Description |
|------|-------------|
| **A** | YOLOv8s / YOLOv5s vs Faster R-CNN |
| **B** | YOLOv8 ablation: scaling (n/s/m) + augmentation levels |

## Setup

### 1. Conda environment

```bash
conda env create -f environment.yml
conda activate cv_env
```

### 2. Download dataset

```bash
bash dataset_download.sh
```

Then upload it to the Modal volume:

```bash
modal run modal_app.py::setup_data
```

### 3. Set up Modal

```bash
pip install modal
modal token new
```

## Training on Modal

All commands use the `modal_app.py` entrypoint. Training runs on a cloud GPU (T4 for YOLO, A10G for Faster R-CNN).

| Command | Description |
|---------|-------------|
| `modal run modal_app.py::train_experiment --experiment-name yolo_debug --debug` | Quick pipeline test (2 epochs) |
| `modal run modal_app.py::train_experiment --experiment-name exp1_yolov8s` | YOLOv8s (Axis A) |
| `modal run modal_app.py::train_experiment --experiment-name exp1_yolov5s` | YOLOv5s (Axis A) |
| `modal run modal_app.py::train_experiment --experiment-name exp1_frcnn` | Faster R-CNN (Axis A) |
| `modal run modal_app.py::train_experiment --experiment-name exp2_yolov8n` | YOLOv8n scaling (Axis B) |
| `modal run modal_app.py::train_experiment --experiment-name exp2_yolov8m` | YOLOv8m scaling (Axis B) |
| `modal run modal_app.py::train_experiment --experiment-name exp3_yolov8s_aug_none` | No augmentation (Axis B) |
| `modal run modal_app.py::train_experiment --experiment-name exp3_yolov8s_aug_aggressive` | Aggressive aug (Axis B) |
| `modal run modal_app.py::train_all` | Run all YOLO experiments sequentially |
| `modal run modal_app.py::download_results --experiment-name exp1_yolov8s` | Download results to `./results/` |
| `modal run modal_app.py::list_outputs` | List all outputs on the volume |

### Retrain from scratch

```bash
modal run modal_app.py::train_experiment --experiment-name exp1_yolov8s --retrain
```

## Dataset

Indoor Climbing Gym Hold Classification Dataset, Kaggle. https://www.kaggle.com/datasets/diegospaziani/indoor-climbing-gym-hold-classification-dataset

## Results

Results for all completed experiments are in `results/`. Each experiment folder contains:
- **`test_metrics.json`** — mAP@0.5, mAP@0.5:0.95, Precision, Recall, F1
- **`epoch_history.json`** — per-epoch training/validation metrics
- **`predictions.json`** — per-image predictions
- **`results.csv`** — training log
- **Curves & visualizations** — PR curves, confusion matrix, sample predictions
