"""
Optional: YOLOv8 Object Detection
===================================
Trains YOLOv8 for Bird vs Drone bounding box detection.

Prerequisites:
    pip install ultralytics

Dataset must be in YOLOv8 format:
    object_detection_dataset/
    ├── train/
    │   ├── images/   ← .jpg files
    │   └── labels/   ← .txt files  (class_id cx cy w h)
    ├── valid/
    │   ├── images/
    │   └── labels/
    └── test/
        ├── images/
        └── labels/
"""

import os
import yaml
from pathlib import Path


# ─────────────────────────────────────────
# CONFIG  — edit to match your paths
# ─────────────────────────────────────────
DETECTION_DATASET_DIR = "data/object_detection_dataset"  # ← your path
DATA_YAML_PATH        = "configs/yolo_data.yaml"
YOLO_MODEL            = "yolov8n.pt"   # nano; swap to yolov8s/m for better accuracy
EPOCHS                = 50
IMG_SIZE              = 640
BATCH_SIZE            = 16
PROJECT_NAME          = "aerial_yolo"
RUN_NAME              = "bird_drone_v1"


# ─────────────────────────────────────────
# STEP 1: CREATE data.yaml
# ─────────────────────────────────────────
def create_data_yaml(dataset_dir=DETECTION_DATASET_DIR,
                     yaml_path=DATA_YAML_PATH):
    """Generate the YOLOv8 data configuration file."""
    os.makedirs(os.path.dirname(yaml_path), exist_ok=True)

    abs_dir = str(Path(dataset_dir).resolve())

    config = {
        "path": abs_dir,
        "train": "train/images",
        "val":   "valid/images",
        "test":  "test/images",
        "nc":    2,
        "names": ["bird", "drone"],
    }

    with open(yaml_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    print(f"✅ data.yaml created → {yaml_path}")
    print(f"   Contents:\n{yaml.dump(config, default_flow_style=False)}")
    return yaml_path


# ─────────────────────────────────────────
# STEP 2: TRAIN
# ─────────────────────────────────────────
def train_yolo(yaml_path=DATA_YAML_PATH,
               model_name=YOLO_MODEL,
               epochs=EPOCHS,
               img_size=IMG_SIZE,
               batch=BATCH_SIZE):
    """Train YOLOv8 on the detection dataset."""
    try:
        from ultralytics import YOLO
    except ImportError:
        print("❌ ultralytics not installed. Run: pip install ultralytics")
        return None

    print(f"\n{'─'*55}")
    print(f"  Training YOLOv8 — {model_name}")
    print(f"  Epochs: {epochs}  |  Img size: {img_size}  |  Batch: {batch}")
    print(f"{'─'*55}\n")

    model = YOLO(model_name)   # downloads pretrained weights automatically

    results = model.train(
        data    = yaml_path,
        epochs  = epochs,
        imgsz   = img_size,
        batch   = batch,
        project = PROJECT_NAME,
        name    = RUN_NAME,
        patience= 15,          # EarlyStopping
        save    = True,
        plots   = True,
        verbose = True,
    )

    best_weights = f"{PROJECT_NAME}/{RUN_NAME}/weights/best.pt"
    print(f"\n✅ YOLOv8 training complete!")
    print(f"   Best weights → {best_weights}")
    return model, best_weights


# ─────────────────────────────────────────
# STEP 3: VALIDATE
# ─────────────────────────────────────────
def validate_yolo(weights_path, yaml_path=DATA_YAML_PATH):
    """Validate on the validation set and print metrics."""
    from ultralytics import YOLO

    model = YOLO(weights_path)
    metrics = model.val(data=yaml_path, verbose=True)

    print(f"\n{'─'*55}")
    print(f"  YOLOv8 Validation Metrics")
    print(f"{'─'*55}")
    print(f"  mAP50   : {metrics.box.map50:.4f}")
    print(f"  mAP50-95: {metrics.box.map:.4f}")
    print(f"  Precision: {metrics.box.mp:.4f}")
    print(f"  Recall   : {metrics.box.mr:.4f}")
    return metrics


# ─────────────────────────────────────────
# STEP 4: INFERENCE
# ─────────────────────────────────────────
def run_inference(weights_path, source,
                  conf=0.25, save_dir="outputs/yolo_predictions"):
    """
    Run inference on:
      - A single image path (str)
      - A directory of images (str)
      - A video file (str)

    Annotated results saved to save_dir.
    """
    from ultralytics import YOLO
    import cv2
    import numpy as np

    model = YOLO(weights_path)
    results = model.predict(
        source=source,
        conf=conf,
        save=True,
        project=save_dir,
        name="detections",
        verbose=True,
    )

    print(f"\n✅ Inference complete. Results saved → {save_dir}/detections")
    return results


def predict_and_display(weights_path, img_path, conf=0.25):
    """
    Predict a single image and display it with bounding boxes.
    Returns numpy array with drawn boxes.
    """
    import cv2
    import numpy as np
    from ultralytics import YOLO

    model  = YOLO(weights_path)
    result = model.predict(img_path, conf=conf, verbose=False)[0]

    # Draw boxes on image
    img_bgr  = cv2.imread(img_path)
    CLASS_COLORS = [(0, 200, 255), (255, 120, 50)]   # bird=cyan, drone=orange
    CLASS_NAMES  = ["bird", "drone"]

    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cls_id  = int(box.cls[0])
        conf_sc = float(box.conf[0])
        color   = CLASS_COLORS[cls_id]
        label   = f"{CLASS_NAMES[cls_id]} {conf_sc:.2f}"

        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img_bgr, label, (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return img_rgb


# ─────────────────────────────────────────
# STANDALONE
# ─────────────────────────────────────────
if __name__ == "__main__":
    yaml_path = create_data_yaml()
    model, best_weights = train_yolo(yaml_path)

    if best_weights and os.path.exists(best_weights):
        validate_yolo(best_weights, yaml_path)
