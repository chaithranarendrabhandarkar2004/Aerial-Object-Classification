"""
Streamlit Deployment — Aerial Object Classifier
================================================
Run:  streamlit run streamlit_app/app.py
"""

import importlib
import os
import sys
import tempfile
import numpy as np
import cv2
from PIL import Image
import streamlit as st
import matplotlib.pyplot as plt
import plotly.graph_objects as go

# Allow imports from src/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

# ─────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────
st.set_page_config(
    page_title="Aerial Object Classifier",
    page_icon="🛸",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────
# CSS THEME
# ─────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp { background: linear-gradient(135deg, #0f0c29, #302b63, #24243e); }

    /* Headers */
    h1, h2, h3 { color: #4FC3F7 !important; }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: rgba(255,255,255,0.05);
        border-right: 1px solid rgba(255,255,255,0.1);
    }

    /* Metric cards */
    [data-testid="stMetricValue"] { color: #FFD54F !important; font-size: 2rem !important; }
    [data-testid="stMetricLabel"] { color: #B0BEC5 !important; }

    /* File uploader */
    [data-testid="stFileUploader"] {
        background: rgba(255,255,255,0.05);
        border: 2px dashed #4FC3F7;
        border-radius: 12px;
        padding: 12px;
    }

    /* Prediction badge */
    .pred-card {
        background: rgba(79,195,247,0.15);
        border: 2px solid #4FC3F7;
        border-radius: 16px;
        padding: 24px;
        text-align: center;
        margin: 8px 0;
    }
    .pred-label { font-size: 2.5rem; font-weight: 800; color: #fff; margin: 0; }
    .pred-conf  { font-size: 1.1rem; color: #B0BEC5; margin-top: 6px; }

    /* Drone badge override */
    .drone-card {
        background: rgba(255,138,101,0.15);
        border-color: #FF8A65;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────
@st.cache_resource(show_spinner="Loading models …")
def load_classification_models():
    """Load all available .h5 classification models."""
    try:
        tf = importlib.import_module("tensorflow")
    except ImportError:
        st.sidebar.error("TensorFlow not installed or incompatible with Python version. Classification models unavailable.")
        return {}
    models_dir = os.path.join(os.path.dirname(__file__), "..", "models")
    model_map  = {}
    model_files = {
        "Custom CNN":     "custom_cnn.h5",
        "ResNet50":       "resnet50.h5",
        "MobileNetV2":    "mobilenetv2.h5",
        "EfficientNetB0": "efficientnetb0.h5",
    }
    for name, fname in model_files.items():
        path = os.path.join(models_dir, fname)
        if os.path.exists(path):
            try:
                model_map[name] = tf.keras.models.load_model(path)
                st.sidebar.success(f"✅ {name}")
            except Exception as e:
                st.sidebar.warning(f"⚠️ {name}: {e}")
    return model_map


@st.cache_resource(show_spinner="Loading YOLOv8 …")
def load_yolo_model():
    """Load YOLOv8 model if available."""
    try:
        yolo_mod = importlib.import_module("ultralytics")
        YOLO = getattr(yolo_mod, "YOLO")
        weights = os.path.join(
            os.path.dirname(__file__), "..",
            "aerial_yolo", "bird_drone_v1", "weights", "best.pt"
        )
        if os.path.exists(weights):
            return YOLO(weights)
    except (ImportError, AttributeError):
        pass
    return None


def preprocess_image(pil_img, size=(224, 224)):
    """Resize + normalize PIL image for classification."""
    img = np.array(pil_img.convert("RGB"))
    img = cv2.resize(img, size)
    return np.expand_dims(img / 255.0, axis=0)


def classify_image(model, pil_img, threshold=0.5):
    """Run binary classification; returns (label, confidence, raw_prob)."""
    img_arr  = preprocess_image(pil_img)
    prob     = float(model.predict(img_arr, verbose=0)[0][0])
    label    = "Drone 🚁" if prob >= threshold else "Bird 🐦"
    conf     = prob if prob >= threshold else 1 - prob
    return label, conf, prob


def detect_objects_yolo(yolo_model, pil_img, conf_threshold=0.25):
    """Run YOLO detection; returns annotated numpy image + raw results."""
    img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    # Save temp file (YOLO needs a file path or numpy array)
    tmp = os.path.join(tempfile.gettempdir(), "yolo_input.jpg")
    cv2.imwrite(tmp, img_bgr)

    results = yolo_model.predict(tmp, conf=conf_threshold, verbose=False)
    result  = results[0]

    CLASS_COLORS = {"bird": (0, 200, 255), "drone": (255, 120, 50)}
    CLASS_NAMES  = ["bird", "drone"]

    annotated = img_bgr.copy()
    detections = []

    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cls_id  = int(box.cls[0])
        conf_sc = float(box.conf[0])
        cls_name= CLASS_NAMES[cls_id]
        color   = CLASS_COLORS[cls_name]

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
        label_txt = f"{cls_name.upper()} {conf_sc:.2f}"
        (tw, th), _ = cv2.getTextSize(label_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        cv2.rectangle(annotated, (x1, y1 - th - 10), (x1 + tw + 6, y1), color, -1)
        cv2.putText(annotated, label_txt, (x1 + 3, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)

        detections.append({"class": cls_name, "confidence": conf_sc,
                           "bbox": [x1, y1, x2, y2]})

    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    os.remove(tmp)
    return annotated_rgb, detections


def confidence_gauge(conf, label):
    """Plotly gauge chart for confidence score."""
    color = "#FF8A65" if "Drone" in label else "#4FC3F7"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=conf * 100,
        number={"suffix": "%", "font": {"size": 28, "color": color}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#ccc"},
            "bar": {"color": color},
            "bgcolor": "rgba(0,0,0,0)",
            "bordercolor": "rgba(255,255,255,0.2)",
            "steps": [
                {"range": [0, 50],  "color": "rgba(255,255,255,0.05)"},
                {"range": [50, 75], "color": "rgba(255,255,255,0.08)"},
                {"range": [75,100], "color": "rgba(255,255,255,0.12)"},
            ],
            "threshold": {"line": {"color": "white", "width": 2}, "value": 90},
        },
        title={"text": "Confidence", "font": {"size": 14, "color": "#B0BEC5"}},
    ))
    fig.update_layout(
        height=220, margin=dict(t=40, b=0, l=20, r=20),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "white"},
    )
    return fig


# ─────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Settings")
    st.markdown("---")

    st.subheader("📦 Model Status")
    models_map = load_classification_models()
    yolo_model = load_yolo_model()

    if not models_map:
        st.error("No classification models found in `models/`.\n"
                 "Train the models first (see README).")

    st.markdown("---")

    if models_map:
        selected_clf = st.selectbox(
            "Classification Model",
            list(models_map.keys()),
            help="Choose the model used for classification"
        )
    else:
        selected_clf = None

    conf_threshold = st.slider(
        "Classification Threshold", 0.1, 0.9, 0.5, 0.05,
        help="Probability threshold: above → Drone, below → Bird"
    )

    use_yolo = st.checkbox(
        "Enable YOLOv8 Detection",
        value=yolo_model is not None,
        disabled=yolo_model is None,
        help="Show bounding boxes using trained YOLOv8 model"
    )
    if yolo_model:
        yolo_conf = st.slider("YOLO Confidence", 0.1, 0.9, 0.25, 0.05)
        st.success("✅ YOLOv8 loaded")
    else:
        yolo_conf = 0.25
        st.info("YOLOv8 model not found.\nTrain it first (optional).")

    st.markdown("---")
    st.caption("Aerial Object Classifier v1.0\nBird 🐦 vs Drone 🚁")


# ─────────────────────────────────────────
# MAIN PAGE
# ─────────────────────────────────────────
st.title("🛸 Aerial Object Classifier")
st.markdown("Upload an aerial image to classify it as **Bird** or **Drone**.")
st.markdown("---")

uploaded = st.file_uploader(
    "Upload an image", type=["jpg", "jpeg", "png"],
    help="Supports JPG and PNG"
)

if uploaded is None:
    # Landing state
    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("🐦 **Bird** — Wildlife, airports, environmental monitoring")
    with col2:
        st.info("🚁 **Drone** — Security surveillance, airspace safety")
    with col3:
        st.info("📊 **Metrics** — Confidence score + bounding boxes")

else:
    pil_img = Image.open(uploaded).convert("RGB")

    # ── Layout ─────────────────────────────
    left_col, right_col = st.columns([1, 1], gap="large")

    with left_col:
        st.subheader("📷 Uploaded Image")
        st.image(pil_img, use_column_width=True)
        st.caption(f"Size: {pil_img.width} × {pil_img.height} px  |  "
                   f"Mode: {pil_img.mode}")

    with right_col:
        st.subheader("🔍 Classification Result")

        if selected_clf and models_map:
            with st.spinner(f"Running {selected_clf} …"):
                label, conf, raw_prob = classify_image(
                    models_map[selected_clf], pil_img, conf_threshold
                )

            is_drone  = "Drone" in label
            card_cls  = "pred-card drone-card" if is_drone else "pred-card"
            st.markdown(
                f'<div class="{card_cls}">'
                f'  <p class="pred-label">{label}</p>'
                f'  <p class="pred-conf">Model: {selected_clf}</p>'
                f'</div>',
                unsafe_allow_html=True
            )

            # Gauge
            st.plotly_chart(confidence_gauge(conf, label),
                            use_container_width=True)

            # Prob breakdown
            bird_prob  = 1 - raw_prob
            drone_prob = raw_prob
            fig_bar = go.Figure()
            fig_bar.add_trace(go.Bar(
                x=["Bird 🐦", "Drone 🚁"],
                y=[bird_prob * 100, drone_prob * 100],
                marker_color=["#4FC3F7", "#FF8A65"],
                text=[f"{bird_prob*100:.1f}%", f"{drone_prob*100:.1f}%"],
                textposition="outside",
            ))
            fig_bar.update_layout(
                title="Class Probability",
                yaxis=dict(range=[0, 115], title="Probability (%)"),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="white"),
                height=250,
                margin=dict(t=40, b=20, l=20, r=20),
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        else:
            st.warning("No models loaded. Please train the models first.")

    # ── YOLOv8 Detection ───────────────────
    if use_yolo and yolo_model:
        st.markdown("---")
        st.subheader("🎯 YOLOv8 Object Detection")

        with st.spinner("Running YOLOv8 detection …"):
            annotated_img, detections = detect_objects_yolo(
                yolo_model, pil_img, yolo_conf
            )

        det_col1, det_col2 = st.columns([2, 1])
        with det_col1:
            st.image(annotated_img, caption="Detected Objects", use_column_width=True)

        with det_col2:
            st.subheader(f"📋 Detections ({len(detections)})")
            if detections:
                for i, d in enumerate(detections):
                    emoji = "🐦" if d["class"] == "bird" else "🚁"
                    st.metric(
                        label=f"{emoji} Detection #{i+1}",
                        value=d["class"].upper(),
                        delta=f"conf: {d['confidence']:.2%}"
                    )
            else:
                st.info("No objects detected above the confidence threshold.")

# ─────────────────────────────────────────
# BATCH INFERENCE TAB (bonus)
# ─────────────────────────────────────────
st.markdown("---")
with st.expander("📁 Batch Inference (multiple images)"):
    batch_files = st.file_uploader(
        "Upload multiple images", type=["jpg", "jpeg", "png"],
        accept_multiple_files=True
    )

    if batch_files and selected_clf and models_map:
        st.write(f"Processing {len(batch_files)} images …")
        results_data = []
        prog = st.progress(0)

        for i, f in enumerate(batch_files):
            img = Image.open(f).convert("RGB")
            lbl, cf, _ = classify_image(
                models_map[selected_clf], img, conf_threshold
            )
            results_data.append({
                "Filename":   f.name,
                "Prediction": lbl,
                "Confidence": f"{cf:.2%}",
            })
            prog.progress((i + 1) / len(batch_files))

        import pandas as pd
        df = pd.DataFrame(results_data)
        st.dataframe(df, use_container_width=True)

        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download Results CSV", csv,
                           "batch_predictions.csv", "text/csv")
