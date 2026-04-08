import json
import os
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image

# ============================================================
# CONFIG
# ============================================================
ARTIFACT_DIR = "artifacts"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Character Recognition (B, O, E)",
    page_icon="🔤",
    layout="wide"
)

# ============================================================
# CUSTOM CSS (Better UI)
# ============================================================
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }

    .title-text {
        font-size: 3rem;
        font-weight: 800;
        color: white;
        margin-bottom: 0.2rem;
    }

    .subtitle-text {
        font-size: 1.1rem;
        color: #b8c1cc;
        margin-bottom: 2rem;
    }

    .card {
        background: linear-gradient(145deg, #161b22, #11161c);
        padding: 1.4rem;
        border-radius: 18px;
        border: 1px solid rgba(255,255,255,0.08);
        box-shadow: 0 8px 25px rgba(0,0,0,0.25);
        margin-bottom: 1rem;
    }

    .metric-card {
        background: linear-gradient(145deg, #102a1d, #133322);
        padding: 1.5rem;
        border-radius: 18px;
        border: 1px solid rgba(0,255,120,0.15);
        box-shadow: 0 8px 25px rgba(0,0,0,0.25);
        margin-bottom: 1rem;
    }

    .metric-title {
        font-size: 1rem;
        color: #a8ffcb;
        margin-bottom: 0.5rem;
    }

    .metric-value {
        font-size: 2rem;
        font-weight: 800;
        color: #ffffff;
    }

    .small-label {
        color: #9aa4af;
        font-size: 0.95rem;
    }

    .section-header {
        font-size: 1.35rem;
        font-weight: 700;
        color: white;
        margin-top: 0.5rem;
        margin-bottom: 1rem;
    }

    .info-pill {
        display: inline-block;
        padding: 0.45rem 0.8rem;
        border-radius: 999px;
        background: #1f2937;
        color: #d1d5db;
        font-size: 0.9rem;
        margin-right: 0.5rem;
        margin-bottom: 0.5rem;
        border: 1px solid rgba(255,255,255,0.08);
    }

    .footer-note {
        color: #7d8792;
        font-size: 0.9rem;
        margin-top: 1.5rem;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# MODEL
# ============================================================
class MLP(nn.Module):
    def __init__(self, input_dim=64, hidden_dim=3, output_dim=3, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        return self.net(x)

# ============================================================
# LOAD METADATA / SCALER / MODEL
# ============================================================
@st.cache_resource
def load_artifacts():
    metadata_path = os.path.join(ARTIFACT_DIR, "metadata.json")
    scaler_path = os.path.join(ARTIFACT_DIR, "scaler.npz")
    model_path = os.path.join(ARTIFACT_DIR, "best_model.pth")

    if not os.path.exists(metadata_path) or not os.path.exists(scaler_path) or not os.path.exists(model_path):
        st.error("Required files not found. Please run train.py first.")
        st.stop()

    with open(metadata_path, "r") as f:
        metadata = json.load(f)

    scaler = np.load(scaler_path)
    mean = scaler["mean"]
    std = scaler["std"]

    hidden_dim = metadata["best_hidden_dim"]
    class_names = metadata["class_names"]

    model = MLP(input_dim=64, hidden_dim=hidden_dim, output_dim=3).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()

    return model, mean, std, class_names, hidden_dim, metadata

# ============================================================
# PREPROCESS
# ============================================================
def preprocess_image(uploaded_image, mean, std):
    img = Image.open(uploaded_image).convert("L")
    img_resized = img.resize((8, 8))

    arr = np.array(img_resized).astype(np.float32)

    # Binarize: darker pixels -> black stroke
    binary = np.where(arr < 128, -1.0, 1.0).astype(np.float32)

    flat = binary.flatten()[None, :]  # shape (1, 64)

    # Standardize using train scaler
    flat_std = (flat - mean) / std

    return img, img_resized, binary, flat_std

# ============================================================
# HEADER
# ============================================================
st.markdown('<div class="title-text">Character Recognition Web App</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle-text">A neural network-based recognizer for <b>B</b>, <b>O</b>, and <b>E</b> using noisy 8×8 synthetic character patterns.</div>',
    unsafe_allow_html=True
)

# Load model
model, mean, std, class_names, hidden_dim, metadata = load_artifacts()

# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("## ⚙️ Model Information")
    st.markdown(f"**Best Architecture:** `64-{hidden_dim}-3`")
    st.markdown(f"**Classes:** `{', '.join(class_names)}`")
    st.markdown(f"**Samples per class:** `{metadata['samples_per_class']}`")
    st.markdown(f"**Total samples:** `{metadata['total_samples']}`")
    st.markdown(f"**Noise range:** `{metadata['noise_range'][0]} to {metadata['noise_range'][1]}`")
    st.markdown("---")
    st.markdown("### 📌 Instructions")
    st.markdown("""
    - Upload a clear image of **B**, **O**, or **E**
    - The app converts it to **8×8 grayscale**
    - It then binarizes and classifies the pattern
    """)

# ============================================================
# TOP INFO CARDS
# ============================================================
c1, c2, c3 = st.columns(3)

with c1:
    st.markdown(f"""
    <div class="card">
        <div class="small-label">Input Resolution</div>
        <div class="metric-value">8 × 8</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class="card">
        <div class="small-label">Classification Type</div>
        <div class="metric-value">3-Class</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div class="card">
        <div class="small-label">Best Hidden Units</div>
        <div class="metric-value">{hidden_dim}</div>
    </div>
    """, unsafe_allow_html=True)

# ============================================================
# FILE UPLOAD
# ============================================================
st.markdown('<div class="section-header">📤 Upload Character Image</div>', unsafe_allow_html=True)
uploaded_file = st.file_uploader("Choose an image...", type=["png", "jpg", "jpeg"])

# ============================================================
# MAIN PREDICTION SECTION
# ============================================================
if uploaded_file is not None:
    original_img, img_resized, binary_img, input_data = preprocess_image(uploaded_file, mean, std)

    input_tensor = torch.tensor(input_data, dtype=torch.float32).to(DEVICE)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        pred_idx = int(np.argmax(probs))
        pred_label = class_names[pred_idx]
        confidence = probs[pred_idx] * 100

    left, middle, right = st.columns([1.1, 1, 1.2])

    # ------------------------------------------------------------
    # Original Image
    # ------------------------------------------------------------
    with left:
        st.markdown('<div class="section-header">🖼 Original Input</div>', unsafe_allow_html=True)
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.image(original_img, caption="Uploaded image", use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # ------------------------------------------------------------
    # Processed Image
    # ------------------------------------------------------------
    with middle:
        st.markdown('<div class="section-header">⚙️ Processed 8×8 Input</div>', unsafe_allow_html=True)
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.image(img_resized, caption="Resized 8×8 grayscale image", use_container_width=True)
        st.image(
            ((binary_img + 1) / 2 * 255).astype(np.uint8),
            caption="Binarized input used for prediction",
            use_container_width=True
        )
        st.markdown('</div>', unsafe_allow_html=True)

    # ------------------------------------------------------------
    # Prediction Result
    # ------------------------------------------------------------
    with right:
        st.markdown('<div class="section-header">🎯 Prediction Result</div>', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Predicted Character</div>
            <div class="metric-value">{pred_label}</div>
            <div class="small-label">Confidence: {confidence:.2f}%</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### Probability Distribution")
        prob_dict = {class_names[i]: float(probs[i]) for i in range(len(class_names))}
        st.bar_chart(prob_dict)
        st.markdown('</div>', unsafe_allow_html=True)

    # ============================================================
    # DETAILED SCORES
    # ============================================================
    st.markdown('<div class="section-header">📊 Detailed Class Scores</div>', unsafe_allow_html=True)
    d1, d2, d3 = st.columns(3)

    for i, col in enumerate([d1, d2, d3]):
        with col:
            st.markdown(f"""
            <div class="card">
                <div class="small-label">Class</div>
                <div class="metric-value">{class_names[i]}</div>
                <div class="small-label">Probability: {probs[i]*100:.2f}%</div>
            </div>
            """, unsafe_allow_html=True)

    # ============================================================
    # EXTRA MODEL DETAILS
    # ============================================================
    st.markdown('<div class="section-header">🧠 Model Notes</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="card">
        <span class="info-pill">Architecture: 64-{hidden_dim}-3</span>
        <span class="info-pill">Activation: ReLU</span>
        <span class="info-pill">Input: 8×8 → 64 features</span>
        <span class="info-pill">Classes: B, O, E</span>
        <span class="info-pill">Inference: Softmax</span>
    </div>
    """, unsafe_allow_html=True)

else:
    st.markdown(f"""
    <div class="card">
        <h3 style="color:white;">👆 No image uploaded yet</h3>
        <p style="color:#b8c1cc;">
            Upload an image of <b>B</b>, <b>O</b>, or <b>E</b> to see the model prediction,
            processed 8×8 representation, and probability distribution.
        </p>
    </div>
    """, unsafe_allow_html=True)

# ============================================================
# FOOTER
# ============================================================
st.markdown(
    '<div class="footer-note">Built for TFML Assignment — Character Recognition using a feedforward neural network.</div>',
    unsafe_allow_html=True
)