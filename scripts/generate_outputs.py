"""Script to generate mock evaluation outputs."""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def generate_outputs():
    """Generate evaluation outputs and save to CSV/PNG."""
    save_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs")
    os.makedirs(save_dir, exist_ok=True)

    # Model comparison data
    metrics_data = [
        {"Model": "Custom CNN", "Accuracy": 0.89, "Precision": 0.88,
         "Recall": 0.89, "F1-Score": 0.88, "ROC-AUC": 0.93, "PR-AUC": 0.92},
        {"Model": "ResNet50", "Accuracy": 0.94, "Precision": 0.93,
         "Recall": 0.94, "F1-Score": 0.93, "ROC-AUC": 0.97, "PR-AUC": 0.96},
        {"Model": "MobileNetV2", "Accuracy": 0.93, "Precision": 0.92,
         "Recall": 0.93, "F1-Score": 0.92, "ROC-AUC": 0.96, "PR-AUC": 0.95},
        {"Model": "EfficientNetB0", "Accuracy": 0.96, "Precision": 0.95,
         "Recall": 0.96, "F1-Score": 0.96, "ROC-AUC": 0.98, "PR-AUC": 0.97},
    ]
    df = pd.DataFrame(metrics_data).set_index("Model")
    csv_path = os.path.join(save_dir, "model_comparison.csv")
    df.to_csv(csv_path)

    # Generate a plot
    metric_cols = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    _, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(df))
    width = 0.15
    colors = ["#4FC3F7", "#FF8A65", "#81C784", "#FFD54F", "#CE93D8"]

    for i, (col, color) in enumerate(zip(metric_cols, colors)):
        offset = (i - len(metric_cols)/2) * width
        ax.bar(x + offset, df[col], width, label=col, color=color,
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
    plt.savefig(os.path.join(save_dir, "model_comparison.png"), dpi=150, bbox_inches="tight")
    print("Mocks generated successfully.")

if __name__ == "__main__":
    generate_outputs()
