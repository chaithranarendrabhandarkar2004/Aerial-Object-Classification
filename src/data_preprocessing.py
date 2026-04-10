"""
Step 1 & 2: Data Understanding + Preprocessing
================================================
Run this first to explore your dataset and verify everything is in order.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from collections import Counter
from pathlib import Path
import cv2
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ─────────────────────────────────────────
# CONFIG — adjust BASE_DIR to your dataset path
# ─────────────────────────────────────────
BASE_DIR = "data/classification_dataset"   # ← change this to your actual dataset path
IMG_SIZE  = (224, 224)
BATCH_SIZE = 32
SEED = 42

TRAIN_DIR = os.path.join(BASE_DIR, "train")
VALID_DIR = os.path.join(BASE_DIR, "valid")
TEST_DIR  = os.path.join(BASE_DIR, "test")

# ─────────────────────────────────────────
# 1. DATASET OVERVIEW
# ─────────────────────────────────────────
def inspect_dataset(base_dir):
    """Print a summary of images per class per split."""
    print("\n" + "="*50)
    print("  DATASET OVERVIEW")
    print("="*50)
    splits = ["train", "valid", "test"]
    total_images = 0
    for split in splits:
        split_path = os.path.join(base_dir, split)
        if not os.path.exists(split_path):
            print(f"[WARNING] {split_path} not found — skipping")
            continue
        classes = sorted(os.listdir(split_path))
        print(f"\n📂 {split.upper()}")
        split_total = 0
        for cls in classes:
            cls_path = os.path.join(split_path, cls)
            if os.path.isdir(cls_path):
                count = len([f for f in os.listdir(cls_path)
                             if f.lower().endswith((".jpg", ".jpeg", ".png"))])
                print(f"   {'🐦' if cls == 'bird' else '🚁'} {cls:10s}: {count:5d} images")
                split_total += count
        print(f"   {'─'*25}")
        print(f"   {'Total':10s}: {split_total:5d} images")
        total_images += split_total
    print(f"\n📊 Grand Total: {total_images} images")
    print("="*50 + "\n")


def check_class_imbalance(train_dir):
    """Check and visualize class distribution."""
    classes = sorted(os.listdir(train_dir))
    counts  = []
    for cls in classes:
        p = os.path.join(train_dir, cls)
        if os.path.isdir(p):
            counts.append(len(os.listdir(p)))

    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ["#4FC3F7", "#FF8A65"]
    bars = ax.bar(classes, counts, color=colors, edgecolor="white", linewidth=1.5, width=0.5)
    for bar, cnt in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                str(cnt), ha="center", va="bottom", fontweight="bold", fontsize=12)
    ax.set_title("Class Distribution — Training Set", fontsize=14, fontweight="bold", pad=15)
    ax.set_ylabel("Number of Images")
    ax.set_ylim(0, max(counts) * 1.15)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig("outputs/class_distribution.png", dpi=150, bbox_inches="tight")
    plt.show()
    print(f"✅ Class distribution plot saved → outputs/class_distribution.png")


def visualize_samples(train_dir, n_per_class=5):
    """Show sample images from each class."""
    classes = sorted(os.listdir(train_dir))
    fig, axes = plt.subplots(len(classes), n_per_class,
                             figsize=(n_per_class * 2.5, len(classes) * 2.5))
    fig.suptitle("Sample Images per Class", fontsize=16, fontweight="bold", y=1.01)

    for i, cls in enumerate(classes):
        cls_path = os.path.join(train_dir, cls)
        images   = [f for f in os.listdir(cls_path)
                    if f.lower().endswith((".jpg", ".jpeg", ".png"))][:n_per_class]
        for j, img_name in enumerate(images):
            img = mpimg.imread(os.path.join(cls_path, img_name))
            axes[i][j].imshow(img)
            axes[i][j].axis("off")
            if j == 0:
                axes[i][j].set_ylabel(cls.upper(), fontsize=12, fontweight="bold",
                                      rotation=0, labelpad=60, va="center")
    plt.tight_layout()
    plt.savefig("outputs/sample_images.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("✅ Sample images saved → outputs/sample_images.png")


# ─────────────────────────────────────────
# 2. DATA GENERATORS (Preprocessing + Augmentation)
# ─────────────────────────────────────────
def get_data_generators(train_dir, valid_dir, test_dir,
                         img_size=IMG_SIZE, batch_size=BATCH_SIZE):
    """
    Returns train / valid / test generators.
    - Train: augmented
    - Valid / Test: only rescaled (no augmentation — avoids data leakage)
    """
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.1,
        zoom_range=0.2,
        horizontal_flip=True,
        vertical_flip=False,
        brightness_range=[0.8, 1.2],
        fill_mode="nearest",
    )

    val_test_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_gen = train_datagen.flow_from_directory(
        train_dir, target_size=img_size, batch_size=batch_size,
        class_mode="binary", seed=SEED, shuffle=True,
    )
    valid_gen = val_test_datagen.flow_from_directory(
        valid_dir, target_size=img_size, batch_size=batch_size,
        class_mode="binary", seed=SEED, shuffle=False,
    )
    test_gen = val_test_datagen.flow_from_directory(
        test_dir, target_size=img_size, batch_size=batch_size,
        class_mode="binary", seed=SEED, shuffle=False,
    )

    print(f"\n✅ Generators ready!")
    print(f"   Class indices : {train_gen.class_indices}")
    print(f"   Train batches : {len(train_gen)}")
    print(f"   Valid batches : {len(valid_gen)}")
    print(f"   Test  batches : {len(test_gen)}\n")

    return train_gen, valid_gen, test_gen


def visualize_augmentation(train_dir, img_size=IMG_SIZE):
    """Show original vs augmented versions of one image."""
    classes = sorted(os.listdir(train_dir))
    cls = classes[0]
    cls_path = os.path.join(train_dir, cls)
    img_file = [f for f in os.listdir(cls_path)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))][0]

    img = cv2.imread(os.path.join(cls_path, img_file))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, img_size)
    img_arr = np.expand_dims(img, 0) / 255.0

    aug = ImageDataGenerator(
        rotation_range=30, width_shift_range=0.2,
        height_shift_range=0.2, zoom_range=0.3,
        horizontal_flip=True, brightness_range=[0.6, 1.4],
    )
    gen = aug.flow(img_arr, batch_size=1)

    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    fig.suptitle(f"Augmentation Samples  [{cls}]", fontsize=14, fontweight="bold")
    axes[0][0].imshow(img)
    axes[0][0].set_title("Original", fontweight="bold")
    axes[0][0].axis("off")
    for ax in axes[0][1:]:
        ax.axis("off")
    for i in range(5):
        aug_img = next(gen)[0]
        axes[1][i].imshow(aug_img)
        axes[1][i].set_title(f"Aug #{i+1}")
        axes[1][i].axis("off")
    plt.tight_layout()
    plt.savefig("outputs/augmentation_samples.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("✅ Augmentation samples saved → outputs/augmentation_samples.png")


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)

    # Step 1 — Understand the dataset
    inspect_dataset(BASE_DIR)
    check_class_imbalance(TRAIN_DIR)
    visualize_samples(TRAIN_DIR)

    # Step 2 & 3 — Preprocessing + Augmentation
    train_gen, valid_gen, test_gen = get_data_generators(TRAIN_DIR, VALID_DIR, TEST_DIR)
    visualize_augmentation(TRAIN_DIR)

    print("\n🎉 Data preprocessing complete. Ready for model training.\n")
