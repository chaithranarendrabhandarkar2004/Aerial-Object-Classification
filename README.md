# 🛸 Aerial Object Classification & Detection
### Bird 🐦 vs Drone 🚁 — Complete Project Guide

---

## 📁 Project Structure

```
aerial_classification/
│
├── data/
│   ├── classification_dataset/        ← Download & place here
│   │   ├── train/  bird/  drone/
│   │   ├── valid/  bird/  drone/
│   │   └── test/   bird/  drone/
│   └── object_detection_dataset/      ← Optional (YOLO)
│       ├── train/  images/  labels/
│       ├── valid/  images/  labels/
│       └── test/   images/  labels/
│
├── src/
│   ├── data_preprocessing.py          ← Step 1-3: EDA + generators
│   ├── custom_cnn.py                  ← Step 4a: Custom CNN
│   ├── transfer_learning.py           ← Step 4b: ResNet/MobileNet/EfficientNet
│   ├── evaluate.py                    ← Step 6-7: Evaluation + comparison
│   └── yolov8_detection.py            ← Optional: YOLOv8
│
├── streamlit_app/
│   └── app.py                         ← Streamlit UI
│
├── notebooks/
│   └── aerial_classification.ipynb    ← Jupyter walkthrough
│
├── scripts/
│   └── train_all.py                   ← One-command full training
│
├── models/                            ← Saved .h5 files go here (auto-created)
├── outputs/                           ← Plots, CSVs go here (auto-created)
├── configs/                           ← YOLO data.yaml (auto-created)
└── requirements.txt
```

---

## ⚙️ Setup (One-Time)

### Step 1 — Create a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac / Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 2 — Install dependencies

```bash
pip install -r requirements.txt
```

> 💡 **GPU users (NVIDIA):** Replace `tensorflow==2.13.0` in requirements.txt with `tensorflow-gpu==2.13.0` and ensure CUDA 11.8 + cuDNN 8.6 are installed.

### Step 3 — Download datasets

1. **Classification dataset** → [Google Drive link from project doc](https://drive.google.com/drive/folders/1nn1vqsh8juhafkJcleembrjQ9EqtIoMh)  
   Extract into: `data/classification_dataset/`

2. **Object Detection dataset** (optional) → [Google Drive link](https://drive.google.com/drive/folders/114wV_igIhWldcG0HftNIZZsivrs8G22p)  
   Extract into: `data/object_detection_dataset/`

**Expected folder structure after extraction:**
```
data/classification_dataset/
  train/
    bird/   ← 1414 images
    drone/  ← 1248 images
  valid/
    bird/   ← 217 images
    drone/  ← 225 images
  test/
    bird/   ← 121 images
    drone/  ← 94 images
```

---

## 🚀 Running the Project

### Option A — Run everything with one command

```bash
python scripts/train_all.py
```

**Available flags:**
```bash
# Train only specific models
python scripts/train_all.py --models cnn mobilenetv2

# Skip YOLO (faster)
python scripts/train_all.py --skip-yolo

# Custom epochs
python scripts/train_all.py --cnn-epochs 20 --tl-head-epochs 8 --tl-fine-epochs 15
```

---

### Option B — Step by step (recommended for learning)

#### Step 1 — Explore data

```bash
python src/data_preprocessing.py
```
✅ Outputs: `outputs/class_distribution.png`, `outputs/sample_images.png`, `outputs/augmentation_samples.png`

#### Step 2 — Train Custom CNN

```bash
python src/custom_cnn.py
```
✅ Saves: `models/custom_cnn.h5`

#### Step 3 — Train Transfer Learning Models

```bash
python src/transfer_learning.py
```
✅ Saves: `models/resnet50.h5`, `models/mobilenetv2.h5`, `models/efficientnetb0.h5`

#### Step 4 — Evaluate & Compare

```bash
python src/evaluate.py
```
✅ Outputs: Confusion matrices, ROC curves, `outputs/model_comparison.png`, `outputs/model_comparison.csv`

#### Step 5 — (Optional) Train YOLOv8

```bash
python src/yolov8_detection.py
```
✅ Saves: `aerial_yolo/bird_drone_v1/weights/best.pt`

#### Step 6 — Launch Streamlit App

```bash
streamlit run streamlit_app/app.py
```
🌐 Opens at: `http://localhost:8501`

---

### Option C — Jupyter Notebook

```bash
jupyter notebook notebooks/aerial_classification.ipynb
```

Run each cell in order. Covers all steps interactively.

---

## 🔧 Common Errors & Fixes

| Error | Cause | Fix |
|-------|-------|-----|
| `ModuleNotFoundError: tensorflow` | Not installed | `pip install tensorflow==2.13.0` |
| `FileNotFoundError: data/classification_dataset` | Wrong path | Update `BASE_DIR` in the script |
| `CUDA out of memory` | Batch size too large | Reduce `BATCH_SIZE` to 16 or 8 |
| `ultralytics not found` | YOLO not installed | `pip install ultralytics` |
| `streamlit: command not found` | Not installed | `pip install streamlit` |
| Model loads but gives wrong predictions | Threshold issue | Adjust `conf_threshold` slider in app |
| `OOM when allocating tensor` | GPU memory | Add at top of script: `tf.config.experimental.set_memory_growth(gpu, True)` |

---

## 🛠 GPU Memory Fix (if needed)

Add this at the top of any training script:

```python
import tensorflow as tf
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
```

---

## 📊 Expected Results (Approximate)

| Model | Accuracy | F1-Score | Training Time |
|-------|----------|----------|---------------|
| Custom CNN | ~88-91% | ~0.88 | ~15 min (GPU) |
| ResNet50 | ~93-96% | ~0.93 | ~20 min (GPU) |
| MobileNetV2 | ~92-95% | ~0.92 | ~18 min (GPU) |
| EfficientNetB0 | ~94-97% | ~0.94 | ~22 min (GPU) |

---

## 📌 Key Files to Edit

| What to change | File | Variable |
|----------------|------|----------|
| Dataset path | `src/data_preprocessing.py` | `BASE_DIR` |
| Batch size | `src/data_preprocessing.py` | `BATCH_SIZE` |
| Training epochs | `src/custom_cnn.py` | `EPOCHS` |
| Fine-tune layers | `src/transfer_learning.py` | `base.layers[:-30]` |
| YOLO dataset path | `src/yolov8_detection.py` | `DETECTION_DATASET_DIR` |

---

## 📦 Deliverables Checklist

- [x] `src/custom_cnn.py` — Custom CNN training
- [x] `src/transfer_learning.py` — Transfer learning (3 models)
- [x] `src/evaluate.py` — Evaluation + model comparison
- [x] `src/yolov8_detection.py` — YOLOv8 detection (optional)
- [x] `streamlit_app/app.py` — Streamlit deployment
- [x] `notebooks/aerial_classification.ipynb` — Jupyter notebook
- [x] `scripts/train_all.py` — One-command training
- [x] `outputs/model_comparison.csv` — Generated after evaluation
