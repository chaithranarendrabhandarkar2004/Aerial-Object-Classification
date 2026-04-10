"""
scripts/train_all.py
=====================
Master script — run this to train ALL models in sequence.

Usage:
    python scripts/train_all.py                     # train everything
    python scripts/train_all.py --models cnn        # only custom CNN
    python scripts/train_all.py --models resnet50 mobilenetv2
    python scripts/train_all.py --skip-yolo         # skip YOLO
"""

import os
import sys
import argparse

# Allow imports from src/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data_preprocessing import get_data_generators, inspect_dataset
from evaluate import evaluate_model, compare_models

BASE_DIR  = "data/classification_dataset"   # ← update if needed
TRAIN_DIR = os.path.join(BASE_DIR, "train")
VALID_DIR = os.path.join(BASE_DIR, "valid")
TEST_DIR  = os.path.join(BASE_DIR, "test")

os.makedirs("models",  exist_ok=True)
os.makedirs("outputs", exist_ok=True)
os.makedirs("logs",    exist_ok=True)


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+",
                        choices=["cnn", "resnet50", "mobilenetv2", "efficientnetb0"],
                        default=["cnn", "resnet50", "mobilenetv2", "efficientnetb0"],
                        help="Which classification models to train")
    parser.add_argument("--skip-yolo", action="store_true",
                        help="Skip YOLOv8 training")
    parser.add_argument("--cnn-epochs",     type=int, default=30)
    parser.add_argument("--tl-head-epochs", type=int, default=10)
    parser.add_argument("--tl-fine-epochs", type=int, default=20)
    args = parser.parse_args()

    # ── Step 1: Data overview ─────────────
    print("\n📊 Step 1: Dataset Overview")
    inspect_dataset(BASE_DIR)

    # ── Step 2-3: Generators ─────────────
    print("\n🔄 Step 2-3: Preparing data generators …")
    train_gen, valid_gen, test_gen = get_data_generators(
        TRAIN_DIR, VALID_DIR, TEST_DIR
    )

    all_metrics = []

    # ── Step 4-5: Train models ────────────
    if "cnn" in args.models:
        print("\n🏗️  Training Custom CNN …")
        from custom_cnn import train_custom_cnn, plot_history
        model, history = train_custom_cnn(
            train_gen, valid_gen, epochs=args.cnn_epochs
        )
        plot_history(history, "Custom CNN")

    for tl_name in ["resnet50", "mobilenetv2", "efficientnetb0"]:
        if tl_name in args.models:
            print(f"\n🏗️  Training {tl_name.upper()} …")
            from transfer_learning import train_transfer_model, plot_transfer_history
            _, h_head, h_fine = train_transfer_model(
                tl_name, train_gen, valid_gen,
                epochs_head=args.tl_head_epochs,
                epochs_fine=args.tl_fine_epochs,
            )
            plot_transfer_history(h_head, h_fine, tl_name)

    # ── Step 6: Evaluate ─────────────────
    print("\n📊 Step 6: Evaluating on test set …")
    model_map = {
        "Custom CNN":     "models/custom_cnn.h5",
        "ResNet50":       "models/resnet50.h5",
        "MobileNetV2":    "models/mobilenetv2.h5",
        "EfficientNetB0": "models/efficientnetb0.h5",
    }
    for name, path in model_map.items():
        if os.path.exists(path):
            m, _ = evaluate_model(path, test_gen, model_name=name)
            all_metrics.append(m)

    # ── Step 7: Compare ──────────────────
    if len(all_metrics) > 1:
        print("\n📊 Step 7: Model Comparison")
        compare_models(all_metrics)

    # ── Optional: YOLO ───────────────────
    if not args.skip_yolo:
        print("\n🎯 Optional: YOLOv8 Training …")
        try:
            from yolov8_detection import create_data_yaml, train_yolo, validate_yolo
            yaml_path = create_data_yaml()
            model_yolo, best_weights = train_yolo(yaml_path)
            if best_weights and os.path.exists(best_weights):
                validate_yolo(best_weights, yaml_path)
        except Exception as e:
            print(f"⚠️  YOLOv8 skipped: {e}")

    print("\n🎉 All done! Launch Streamlit with:")
    print("   streamlit run streamlit_app/app.py\n")


if __name__ == "__main__":
    run()
