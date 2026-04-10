"""
Step 4a: Custom CNN Model
==========================
Defines and trains a custom Convolutional Neural Network from scratch.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, regularizers
from tensorflow.keras.optimizers import Adam


# ─────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────
IMG_SIZE   = (224, 224)
IMG_SHAPE  = (224, 224, 3)
EPOCHS     = 30
BATCH_SIZE = 32
LR         = 1e-3
MODEL_SAVE_PATH = "models/custom_cnn.h5"


# ─────────────────────────────────────────
# MODEL ARCHITECTURE
# ─────────────────────────────────────────
def build_custom_cnn(input_shape=IMG_SHAPE):
    """
    3-block CNN:
      Block 1: 32 filters → MaxPool
      Block 2: 64 filters → MaxPool
      Block 3: 128 filters → MaxPool
      Head   : GlobalAvgPool → Dense(256) → Dropout → Sigmoid
    """
    model = models.Sequential([
        # Input
        layers.Input(shape=input_shape),

        # ── Block 1 ──────────────────────────
        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.25),

        # ── Block 2 ──────────────────────────
        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.25),

        # ── Block 3 ──────────────────────────
        layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.25),

        # ── Block 4 ──────────────────────────
        layers.Conv2D(256, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.25),

        # ── Classification Head ───────────────
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation="relu",
                     kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid"),   # Binary output
    ], name="CustomCNN")

    return model


# ─────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────
def get_callbacks(model_path=MODEL_SAVE_PATH):
    """EarlyStopping + ModelCheckpoint + ReduceLROnPlateau."""
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    return [
        callbacks.EarlyStopping(
            monitor="val_loss", patience=7,
            restore_best_weights=True, verbose=1
        ),
        callbacks.ModelCheckpoint(
            filepath=model_path, monitor="val_accuracy",
            save_best_only=True, verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.3, patience=4,
            min_lr=1e-7, verbose=1
        ),
        callbacks.TensorBoard(log_dir="logs/custom_cnn"),
    ]


def train_custom_cnn(train_gen, valid_gen,
                     epochs=EPOCHS, lr=LR,
                     model_path=MODEL_SAVE_PATH):
    """Compile + train the custom CNN."""
    model = build_custom_cnn()
    model.summary()

    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=["accuracy",
                 tf.keras.metrics.Precision(name="precision"),
                 tf.keras.metrics.Recall(name="recall"),
                 tf.keras.metrics.AUC(name="auc")],
    )

    history = model.fit(
        train_gen,
        validation_data=valid_gen,
        epochs=epochs,
        callbacks=get_callbacks(model_path),
        verbose=1,
    )

    print(f"\n✅ Custom CNN training complete. Best model → {model_path}")
    return model, history


# ─────────────────────────────────────────
# PLOTTING
# ─────────────────────────────────────────
def plot_history(history, model_name="Custom CNN", save_dir="outputs"):
    """Plot accuracy and loss curves."""
    os.makedirs(save_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"{model_name} — Training History", fontsize=15, fontweight="bold")

    # Accuracy
    axes[0].plot(history.history["accuracy"],     label="Train Acc",  lw=2)
    axes[0].plot(history.history["val_accuracy"], label="Val Acc",    lw=2, linestyle="--")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Loss
    axes[1].plot(history.history["loss"],     label="Train Loss", lw=2)
    axes[1].plot(history.history["val_loss"], label="Val Loss",   lw=2, linestyle="--")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    fname = f"{save_dir}/{model_name.replace(' ', '_').lower()}_history.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"✅ Training plot saved → {fname}")


# ─────────────────────────────────────────
# STANDALONE ENTRY POINT
# ─────────────────────────────────────────
if __name__ == "__main__":
    from data_preprocessing import get_data_generators, TRAIN_DIR, VALID_DIR, TEST_DIR

    train_gen, valid_gen, test_gen = get_data_generators(TRAIN_DIR, VALID_DIR, TEST_DIR)
    model, history = train_custom_cnn(train_gen, valid_gen)
    plot_history(history, model_name="Custom CNN")
