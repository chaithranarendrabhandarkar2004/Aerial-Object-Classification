"""
Step 6 & 7: Model Evaluation + Comparison
==========================================
Evaluate all trained models on the test set and compare results.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import pandas as pd
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, auc, precision_recall_curve
)
import tensorflow as tf
from tensorflow.keras.models import load_model


# ─────────────────────────────────────────
# EVALUATE ONE MODEL
# ─────────────────────────────────────────
def evaluate_model(model_or_path, test_gen, model_name="Model",
                   threshold=0.5, save_dir="outputs"):
    """
    Full evaluation:
      - Accuracy / Precision / Recall / F1
      - Confusion Matrix
      - ROC Curve
      - Precision-Recall Curve
    """
    os.makedirs(save_dir, exist_ok=True)

    # Load model if path given
    if isinstance(model_or_path, str):
        print(f"Loading {model_or_path} …")
        model = load_model(model_or_path)
    else:
        model = model_or_path

    # Predictions
    test_gen.reset()
    y_pred_prob = model.predict(test_gen, verbose=1).ravel()
    y_pred      = (y_pred_prob >= threshold).astype(int)
    y_true      = test_gen.classes
    class_labels= list(test_gen.class_indices.keys())

    # ── Metrics ─────────────────────────
    report = classification_report(y_true, y_pred,
                                   target_names=class_labels,
                                   output_dict=True)
    df_report = pd.DataFrame(report).transpose()
    print(f"\n{'─'*55}")
    print(f"  {model_name.upper()} — Evaluation Report")
    print(f"{'─'*55}")
    print(classification_report(y_true, y_pred, target_names=class_labels))

    # ── Confusion Matrix ─────────────────
    cm = confusion_matrix(y_true, y_pred)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"{model_name} — Evaluation", fontsize=14, fontweight="bold")

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_labels, yticklabels=class_labels,
                ax=axes[0], cbar=False,
                annot_kws={"size": 16, "weight": "bold"})
    axes[0].set_title("Confusion Matrix")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    # ── ROC Curve ───────────────────────
    fpr, tpr, _ = roc_curve(y_true, y_pred_prob)
    roc_auc = auc(fpr, tpr)
    axes[1].plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc:.4f}", color="#4FC3F7")
    axes[1].plot([0,1],[0,1], "k--", lw=1)
    axes[1].set_title("ROC Curve")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(loc="lower right")
    axes[1].grid(alpha=0.3)

    # ── PR Curve ────────────────────────
    precision, recall, _ = precision_recall_curve(y_true, y_pred_prob)
    pr_auc = auc(recall, precision)
    axes[2].plot(recall, precision, lw=2, label=f"PR-AUC = {pr_auc:.4f}", color="#FF8A65")
    axes[2].set_title("Precision-Recall Curve")
    axes[2].set_xlabel("Recall")
    axes[2].set_ylabel("Precision")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    fname = f"{save_dir}/{model_name.replace(' ', '_').lower()}_evaluation.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"✅ Evaluation plot saved → {fname}")

    metrics = {
        "Model":     model_name,
        "Accuracy":  report["accuracy"],
        "Precision": report["macro avg"]["precision"],
        "Recall":    report["macro avg"]["recall"],
        "F1-Score":  report["macro avg"]["f1-score"],
        "ROC-AUC":   roc_auc,
        "PR-AUC":    pr_auc,
    }
    return metrics, df_report


# ─────────────────────────────────────────
# COMPARE MULTIPLE MODELS
# ─────────────────────────────────────────
def compare_models(metrics_list, save_dir="outputs"):
    """Bar chart comparing all models across key metrics."""
    os.makedirs(save_dir, exist_ok=True)
    df = pd.DataFrame(metrics_list)
    df.set_index("Model", inplace=True)

    print("\n" + "="*60)
    print("  MODEL COMPARISON TABLE")
    print("="*60)
    print(df.round(4).to_string())
    print("="*60)

    metric_cols = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(df))
    width = 0.15
    colors = ["#4FC3F7", "#FF8A65", "#81C784", "#FFD54F", "#CE93D8"]

    for i, (col, color) in enumerate(zip(metric_cols, colors)):
        offset = (i - len(metric_cols)/2) * width
        bars = ax.bar(x + offset, df[col], width, label=col, color=color,
                      edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(df.index, rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_title("Model Comparison — All Metrics", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", framealpha=0.9)
    ax.set_ylabel("Score")
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fname = f"{save_dir}/model_comparison.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"✅ Comparison chart saved → {fname}")

    # Save CSV
    csv_path = f"{save_dir}/model_comparison.csv"
    df.to_csv(csv_path)
    print(f"✅ Comparison CSV saved → {csv_path}")

    best = df["F1-Score"].idxmax()
    print(f"\n🏆 Best model by F1-Score: {best}  ({df.loc[best, 'F1-Score']:.4f})")
    return df


# ─────────────────────────────────────────
# PREDICT SINGLE IMAGE
# ─────────────────────────────────────────
def predict_single_image(model_or_path, img_path,
                          img_size=(224, 224), threshold=0.5):
    """
    Predict Bird vs Drone for a single image.
    Returns (label, confidence, raw_prob).
    """
    import cv2

    if isinstance(model_or_path, str):
        model = load_model(model_or_path)
    else:
        model = model_or_path

    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, img_size)
    img_arr = np.expand_dims(img / 255.0, axis=0)

    prob = model.predict(img_arr, verbose=0)[0][0]
    label = "Drone" if prob >= threshold else "Bird"
    confidence = prob if label == "Drone" else 1 - prob

    return label, float(confidence), float(prob)


# ─────────────────────────────────────────
# STANDALONE
# ─────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from data_preprocessing import get_data_generators, TRAIN_DIR, VALID_DIR, TEST_DIR

    _, _, test_gen = get_data_generators(TRAIN_DIR, VALID_DIR, TEST_DIR)

    model_files = {
        "Custom CNN":    "models/custom_cnn.h5",
        "ResNet50":      "models/resnet50.h5",
        "MobileNetV2":   "models/mobilenetv2.h5",
        "EfficientNetB0":"models/efficientnetb0.h5",
    }

    all_metrics = []
    for name, path in model_files.items():
        if os.path.exists(path):
            m, _ = evaluate_model(path, test_gen, model_name=name)
            all_metrics.append(m)
        else:
            print(f"⚠️  Skipping {name} — model file not found: {path}")

    if all_metrics:
        compare_models(all_metrics)
