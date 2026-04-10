"""
Step 4b: Transfer Learning Models
===================================
Loads pretrained backbones (ResNet50, MobileNetV2, EfficientNetB0) and
fine-tunes them on the Bird vs Drone dataset.
"""

import os
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications import (
    ResNet50, MobileNetV2, EfficientNetB0
)
import matplotlib.pyplot as plt

# ─────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────
IMG_SHAPE    = (224, 224, 3)
EPOCHS_HEAD  = 10    # Phase 1: train only the new head
EPOCHS_FINE  = 20    # Phase 2: unfreeze top layers
BATCH_SIZE   = 32
LR_HEAD      = 1e-3
LR_FINE      = 1e-5  # much smaller LR for fine-tuning

SUPPORTED_MODELS = ["resnet50", "mobilenetv2", "efficientnetb0"]


# ─────────────────────────────────────────
# BUILD
# ─────────────────────────────────────────
def _get_base(model_name: str, input_shape=IMG_SHAPE):
    """Return a frozen pretrained base model."""
    kwargs = dict(include_top=False, weights="imagenet",
                  input_shape=input_shape)
    bases = {
        "resnet50":       ResNet50,
        "mobilenetv2":    MobileNetV2,
        "efficientnetb0": EfficientNetB0,
    }
    if model_name.lower() not in bases:
        raise ValueError(f"Unknown model '{model_name}'. "
                         f"Choose from {SUPPORTED_MODELS}")
    base = bases[model_name.lower()](**kwargs)
    base.trainable = False          # freeze during phase 1
    return base


def build_transfer_model(model_name: str, input_shape=IMG_SHAPE):
    """
    Two-phase transfer learning model:
      Phase 1: frozen backbone + trainable head
      Phase 2: unfreeze top N layers + fine-tune
    """
    base = _get_base(model_name, input_shape)

    model = models.Sequential([
        base,
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(1, activation="sigmoid"),
    ], name=f"TL_{model_name}")

    return model, base


# ─────────────────────────────────────────
# CALLBACKS
# ─────────────────────────────────────────
def get_callbacks(model_path):
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    return [
        callbacks.EarlyStopping(
            monitor="val_loss", patience=6,
            restore_best_weights=True, verbose=1
        ),
        callbacks.ModelCheckpoint(
            filepath=model_path, monitor="val_accuracy",
            save_best_only=True, verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.3,
            patience=3, min_lr=1e-8, verbose=1
        ),
    ]


# ─────────────────────────────────────────
# TRAINING (2-Phase)
# ─────────────────────────────────────────
def train_transfer_model(model_name: str,
                          train_gen, valid_gen,
                          epochs_head=EPOCHS_HEAD,
                          epochs_fine=EPOCHS_FINE):
    """
    Phase 1 — Train head only (backbone frozen).
    Phase 2 — Unfreeze last 30 layers and fine-tune at low LR.
    """
    model_path = f"models/{model_name}.h5"
    model, base = build_transfer_model(model_name)

    # ── PHASE 1: head training ────────────
    print(f"\n{'─'*55}")
    print(f"  PHASE 1: Head training  [{model_name.upper()}]")
    print(f"{'─'*55}")
    model.compile(
        optimizer=Adam(LR_HEAD),
        loss="binary_crossentropy",
        metrics=["accuracy",
                 tf.keras.metrics.Precision(name="precision"),
                 tf.keras.metrics.Recall(name="recall")],
    )
    history_head = model.fit(
        train_gen, validation_data=valid_gen,
        epochs=epochs_head,
        callbacks=get_callbacks(model_path),
        verbose=1,
    )

    # ── PHASE 2: fine-tuning ─────────────
    print(f"\n{'─'*55}")
    print(f"  PHASE 2: Fine-tuning top layers  [{model_name.upper()}]")
    print(f"{'─'*55}")
    # Unfreeze last 30 layers of the backbone
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer=Adam(LR_FINE),
        loss="binary_crossentropy",
        metrics=["accuracy",
                 tf.keras.metrics.Precision(name="precision"),
                 tf.keras.metrics.Recall(name="recall")],
    )
    history_fine = model.fit(
        train_gen, validation_data=valid_gen,
        epochs=epochs_fine,
        callbacks=get_callbacks(model_path),
        verbose=1,
    )

    print(f"\n✅ {model_name.upper()} training complete → {model_path}")
    return model, history_head, history_fine


# ─────────────────────────────────────────
# PLOTTING
# ─────────────────────────────────────────
def plot_transfer_history(history_head, history_fine,
                           model_name, save_dir="outputs"):
    """Merge phase 1 & 2 histories and plot."""
    os.makedirs(save_dir, exist_ok=True)

    def _merge(key):
        return history_head.history[key] + history_fine.history[key]

    acc     = _merge("accuracy")
    val_acc = _merge("val_accuracy")
    loss    = _merge("loss")
    val_loss= _merge("val_loss")
    split   = len(history_head.history["accuracy"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"{model_name.upper()} — Training History", fontsize=15, fontweight="bold")

    for ax, train, val, title, ylabel in zip(
        axes,
        [acc, loss], [val_acc, val_loss],
        ["Accuracy", "Loss"],
        ["Accuracy", "Loss"]
    ):
        ax.plot(train, label=f"Train {ylabel}", lw=2)
        ax.plot(val,   label=f"Val {ylabel}",   lw=2, linestyle="--")
        ax.axvline(split - 1, color="red", linestyle=":", lw=1.5, label="Fine-tune start")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()
    fname = f"{save_dir}/{model_name}_history.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"✅ Plot saved → {fname}")


# ─────────────────────────────────────────
# STANDALONE
# ─────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from data_preprocessing import get_data_generators, TRAIN_DIR, VALID_DIR, TEST_DIR

    train_gen, valid_gen, test_gen = get_data_generators(TRAIN_DIR, VALID_DIR, TEST_DIR)

    for name in ["resnet50", "mobilenetv2", "efficientnetb0"]:
        model, h_head, h_fine = train_transfer_model(name, train_gen, valid_gen)
        plot_transfer_history(h_head, h_fine, name)
