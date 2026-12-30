"""
Phase 6 (Step 9): Attractive Streamlit Web Application + Grad-CAM + Results Dashboard.

Run with:
    streamlit run app.py
"""

from datetime import datetime
import json
import os
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

from preprocess import IMG_SIZE, apply_clahe, crop_black_borders, preprocess_array

MODEL_PATH = os.path.join("saved_model", "dr_cnn.h5")
METRICS_PATH = os.path.join("saved_model", "metrics.json")
HYBRID_PATH = os.path.join("saved_model", "hybrid.pt")
HYBRID_METRICS_PATH = os.path.join("saved_model", "hybrid_metrics.json")
EXPERIMENTS_PATH = os.path.join("saved_model", "experiments.json")
VERIFIED_IMG_DIR = os.path.join("data", "verified_new", "images")
VERIFIED_CSV = os.path.join("data", "verified_new", "labels.csv")

GRADE_INFO = [
    {
        "name": "Grade 0 — No DR",
        "short": "No DR",
        "color": "#10b981",
        "bg": "rgba(16, 185, 129, 0.12)",
        "urgency": "Routine Annual Screening",
        "note": "No visible diabetic retinopathy lesions detected. Maintain regular annual eye checkups.",
    },
    {
        "name": "Grade 1 — Mild NPDR",
        "short": "Mild NPDR",
        "color": "#f59e0b",
        "bg": "rgba(245, 158, 11, 0.12)",
        "urgency": "Follow-up in 6–12 Months",
        "note": "Early stage: tiny microaneurysms may be present. Monitor blood sugar and schedule follow-up.",
    },
    {
        "name": "Grade 2 — Moderate NPDR",
        "short": "Moderate NPDR",
        "color": "#f97316",
        "bg": "rgba(249, 115, 22, 0.12)",
        "urgency": "Ophthalmologist Review (3–6 Months)",
        "note": "Moderate stage: microaneurysms, dot/blot hemorrhages, or hard exudates detected.",
    },
    {
        "name": "Grade 3 — Severe NPDR",
        "short": "Severe NPDR",
        "color": "#ef4444",
        "bg": "rgba(239, 68, 68, 0.12)",
        "urgency": "Prompt Specialist Referral",
        "note": "Severe stage: widespread intraretinal hemorrhages. Prompt ophthalmologist evaluation advised.",
    },
    {
        "name": "Grade 4 — Proliferative DR",
        "short": "Proliferative DR",
        "color": "#a855f7",
        "bg": "rgba(168, 85, 247, 0.12)",
        "urgency": "Urgent Ophthalmologist Care",
        "note": "Advanced stage: neovascularization or vitreous hemorrhage risk. Urgent specialist care required.",
    },
]


def inject_custom_css():
    """Apply clean, modern medical-AI styling."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }
        .hero-banner {
            background: linear-gradient(135deg, #0f172a 0%, #134e4a 55%, #0f766e 100%);
            padding: 1.8rem 2rem;
            border-radius: 16px;
            color: #ffffff;
            margin-bottom: 1.4rem;
            box-shadow: 0 10px 25px rgba(15, 23, 42, 0.18);
        }
        .hero-title {
            font-size: 2rem;
            font-weight: 700;
            margin: 0 0 0.4rem 0;
            letter-spacing: -0.02em;
        }
        .hero-subtitle {
            font-size: 1rem;
            color: #cbd5e1;
            margin: 0 0 1rem 0;
        }
        .pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }
        .pill {
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.22);
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 500;
            color: #f8fafc;
        }
        .result-card {
            padding: 1.25rem 1.5rem;
            border-radius: 14px;
            margin: 0.8rem 0 1.2rem 0;
            border-left: 6px solid;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.06);
        }
        .result-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.5rem;
        }
        .result-grade {
            font-size: 1.5rem;
            font-weight: 700;
            margin: 0;
        }
        .urgency-badge {
            padding: 0.3rem 0.85rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            color: #ffffff;
        }
        .conf-row {
            margin-bottom: 0.65rem;
        }
        .conf-label-row {
            display: flex;
            justify-content: space-between;
            font-size: 0.9rem;
            margin-bottom: 0.25rem;
        }
        .conf-track {
            width: 100%;
            height: 11px;
            background: rgba(148, 163, 184, 0.22);
            border-radius: 999px;
            overflow: hidden;
        }
        .conf-fill {
            height: 100%;
            border-radius: 999px;
            transition: width 0.4s ease;
        }
        .img-card-title {
            font-weight: 600;
            font-size: 0.95rem;
            margin-bottom: 0.35rem;
            text-align: center;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_trained_model():
    """Load the saved Keras .h5 model once and cache it (compile=False for custom loss safety)."""
    # WHY @st.cache_resource? Streamlit reruns the whole script on every button click;
    # caching loads dr_cnn.h5 into RAM once instead of reloading it on every user action.
    if not os.path.exists(MODEL_PATH):
        return None
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


@st.cache_resource
def load_hybrid_model():
    """Load the PyTorch CNN + ResNet-50 hybrid once (imported here so the CNN works without torch)."""
    from hybrid_model import load_checkpoint

    return load_checkpoint(HYBRID_PATH)[0]


def load_metrics(use_hybrid=False):
    """Load saved evaluation metrics if available."""
    if use_hybrid:
        if not os.path.exists(HYBRID_METRICS_PATH):
            return None
        with open(HYBRID_METRICS_PATH, "r") as f:
            return json.load(f)["hybrid"]
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r") as f:
            return json.load(f)
    return None


def load_experiments():
    """Load experiment comparison logs (E1, E2, E5, E6) if available."""
    if os.path.exists(EXPERIMENTS_PATH):
        with open(EXPERIMENTS_PATH, "r") as f:
            return json.load(f)
    return None


def predict_single_image(model, model_input, use_tta=True):
    """Run inference on one preprocessed image, optionally averaging 4 TTA views."""
    # WHY expand_dims(axis=0)? Keras models always expect a 4D batch (batch, H, W, C),
    # so a single (224, 224, 3) image becomes (1, 224, 224, 3).
    img_batch = np.expand_dims(model_input, axis=0)
    if not use_tta:
        return model.predict(img_batch, verbose=0)[0]

    # WHY 4-view TTA? Averaging predictions across flipped/rotated views stabilizes results
    # on unseen images without adding any extra model parameters.
    h, w = model_input.shape[:2]
    rot_pos = cv2.warpAffine(
        model_input, cv2.getRotationMatrix2D((w / 2, h / 2), 10, 1.0), (w, h), borderMode=cv2.BORDER_REFLECT_101
    )
    rot_neg = cv2.warpAffine(
        model_input, cv2.getRotationMatrix2D((w / 2, h / 2), -10, 1.0), (w, h), borderMode=cv2.BORDER_REFLECT_101
    )
    tta_batch = np.stack([model_input, model_input[:, ::-1, :], rot_pos, rot_neg], axis=0)
    probs = model.predict(tta_batch, verbose=0)
    return np.mean(probs, axis=0)


def save_verified_sample(img_rgb, source_name, verified_grade):
    """Save an independently verified retinal image for controlled continual learning."""
    # WHY save raw images separately? Neural networks store weights, not training photos;
    # keeping verified images on disk lets adapt.py retrain cleanly alongside replay_buffer.csv.
    os.makedirs(VERIFIED_IMG_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    clean_name = "".join(c if c.isalnum() or c in "._-" else "_" for c in source_name)
    filename = f"{stamp}_{clean_name}"
    if not filename.lower().endswith((".png", ".jpg", ".jpeg")):
        filename += ".png"

    save_path = os.path.join(VERIFIED_IMG_DIR, filename)
    cv2.imwrite(save_path, cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))

    # Append verified grade label to data/verified_new/labels.csv for future adapt.py runs
    new_row = pd.DataFrame([{"filename": filename, "diagnosis": int(verified_grade), "verified_at": stamp}])
    if os.path.exists(VERIFIED_CSV):
        existing = pd.read_csv(VERIFIED_CSV)
        pd.concat([existing, new_row], ignore_index=True).to_csv(VERIFIED_CSV, index=False)
    else:
        new_row.to_csv(VERIFIED_CSV, index=False)
    return filename


def make_gradcam_heatmap(img_batch, model, last_conv_layer_name="relu_4"):
    """Generate a 2D Grad-CAM heatmap highlighting regions used for prediction."""
    # HOW Grad-CAM works (3 steps):
    # 1. Create a sub-model outputting both the last conv layer (relu_4: 28x28x256) and final class probs.
    grad_model = tf.keras.models.Model(
        inputs=model.inputs[0],
        outputs=[model.get_layer(last_conv_layer_name).output, model.outputs[0]],
    )

    # 2. Compute gradients of the winning grade score w.r.t. relu_4 feature maps (which regions mattered?)
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_batch)
        pred_index = tf.argmax(predictions[0])
        class_score = predictions[:, pred_index]

    # Global-average the gradients across height & width -> 1 importance weight per feature map (256 weights)
    grads = tape.gradient(class_score, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # 3. Multiply each of the 256 feature maps by its importance weight, keep only positive contributions
    #    (ReLU via tf.maximum(heatmap, 0)), and normalize to [0, 1] for visualization.
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def overlay_gradcam(original_rgb, heatmap, alpha=0.4):
    """Overlay the Grad-CAM heatmap onto the 224x224 RGB image."""
    # Upscale 28x28 Grad-CAM grid to 224x224, apply JET colormap (Blue=low, Red=high focus),
    # and blend (1-alpha)*retina + alpha*heatmap so clinicians can see both the eye and the hotspot.
    heatmap_resized = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(original_rgb, 1 - alpha, heatmap_rgb, alpha, 0)
    return heatmap_rgb, overlay


def render_confidence_bars(probs, pred_grade):
    """Render sleek color-coded confidence bars for all 5 DR grades."""
    for grade, info in enumerate(GRADE_INFO):
        pct = float(probs[grade]) * 100
        bar_color = info["color"] if grade == pred_grade else "#64748b"
        weight = "700" if grade == pred_grade else "500"
        st.markdown(
            f"""
            <div class="conf-row">
                <div class="conf-label-row" style="font-weight: {weight};">
                    <span>{info['name']}</span>
                    <span>{pct:.1f}%</span>
                </div>
                <div class="conf-track">
                    <div class="conf-fill" style="width: {pct:.1f}%; background: {bar_color};"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_results_tab(metrics):
    """Display saved dataset, training, and 20% test evaluation plots."""
    st.subheader("Model Performance on Unseen 20% Test Split")
    if metrics:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Test Accuracy", f"{metrics['test_accuracy'] * 100:.2f}%")
        m2.metric("Balanced Accuracy", f"{metrics.get('balanced_accuracy', 0) * 100:.2f}%")
        m3.metric("Quadratic Weighted Kappa", f"{metrics['qwk']:.4f}")
        m4.metric("Unseen Test Images", f"{metrics['num_test_samples']}")
    else:
        st.info("Run `python evaluate.py` to generate test metrics.")

    experiments = load_experiments()
    if experiments:
        st.markdown("#### Experiment Comparison (E1 -> E6)")
        rows = []
        for tag, exp in experiments.items():
            rows.append(
                {
                    "Experiment": tag,
                    "Accuracy": f"{exp['test_accuracy'] * 100:.2f}%",
                    "Balanced Acc": f"{exp.get('balanced_accuracy', 0) * 100:.2f}%",
                    "QWK": f"{exp['qwk']:.4f}",
                    "Macro F1": f"{exp.get('macro_f1', 0):.4f}",
                    "TTA": "ON" if exp.get("tta") else "OFF",
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.divider()
    c1, c2 = st.columns(2)
    cm_path = os.path.join("saved_model", "confusion_matrix.png")
    curves_path = os.path.join("saved_model", "training_curves.png")
    dist_path = os.path.join("saved_model", "grade_distribution.png")
    prep_path = os.path.join("saved_model", "preprocessing_before_after.png")

    with c1:
        if os.path.exists(cm_path):
            st.image(cm_path, caption="Confusion Matrix (20% Unseen Test Set)", width="stretch")
        if os.path.exists(dist_path):
            st.image(dist_path, caption="APTOS 2019 Class Distribution (Grades 0–4)", width="stretch")
    with c2:
        if os.path.exists(curves_path):
            st.image(curves_path, caption="Training vs. Validation Accuracy & Loss", width="stretch")
        if os.path.exists(prep_path):
            st.image(prep_path, caption="CLAHE Preprocessing Before vs. After (Grades 0–4)", width="stretch")


def main():
    st.set_page_config(
        page_title="Retinal AI — Diabetic Retinopathy Screening",
        page_icon="👁️",
        layout="wide",
    )
    inject_custom_css()

    use_hybrid = False

    # Sidebar: Project info and model accuracy
    with st.sidebar:
        st.markdown("## 👁️ Retinal AI")
        st.caption("Automated Diabetic Retinopathy Detection & Grading")
        st.divider()

        # The hybrid option appears only after hybrid_train.py has produced a checkpoint
        if os.path.exists(HYBRID_PATH):
            use_hybrid = st.radio("Model", ["Hybrid (CNN + ResNet-50)", "Custom CNN"]).startswith("Hybrid")
        metrics = load_metrics(use_hybrid)

        st.markdown("### Model Performance")
        if metrics and metrics.get("leaky_init"):
            st.warning("These scores are inflated: the ResNet had already seen some test images.")
        if metrics:
            st.metric("Test Accuracy (20% Split)", f"{metrics['test_accuracy'] * 100:.2f}%")
            st.metric("Quadratic Weighted Kappa", f"{metrics['qwk']:.4f}")
            st.caption(f"Tested on **{metrics['num_test_samples']}** unseen fundus images.")
        else:
            script = "hybrid_evaluate.py" if use_hybrid else "evaluate.py"
            st.info(f"Run `python {script}` to see test metrics.")

        st.divider()
        st.markdown("### Pipeline Summary")
        st.markdown(
            "- **Dataset**: APTOS 2019 (`2,930` images)\n"
            "- **Split**: `70%` Train / `10%` Val / `20%` Test\n"
            "- **Input**: `224 × 224 × 3` RGB\n"
            "- **Preprocessing**: Auto-Crop + CLAHE + `/ 255.0`\n"
            "- **CNN**: `32 → 64 → 128 → 256` (`423,397` params)\n"
            "- **Learning**: Focal Loss + Adaptive LR + Replay/EWC\n"
            "- **Explainability**: Grad-CAM (`relu_4`)"
        )

    # Hero Header Banner
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">👁️ Retinal AI — Diabetic Retinopathy Screening</div>
            <div class="hero-subtitle">
                Upload a retinal fundus photograph for automated ICDR severity grading (Grades 0–4)
                with CLAHE enhancement and Grad-CAM visual explainability.
            </div>
            <div class="pill-row">
                <span class="pill">Custom 4-Block CNN</span>
                <span class="pill">CLAHE Contrast Enhancement</span>
                <span class="pill">Grad-CAM Explainability</span>
                <span class="pill">APTOS 2019 (70/10/20 Split)</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_screen, tab_results = st.tabs(["🔬 Live Screening & Grad-CAM", "📊 Model Results & Charts"])

    with tab_screen:
        model = load_hybrid_model() if use_hybrid else load_trained_model()
        if model is None:
            st.warning(f"Trained model not found at `{MODEL_PATH}`. Run `python train.py` first.")
            return

        # Input Selection Row
        up_col, samp_col, opt_col = st.columns([2, 2, 1])
        with up_col:
            uploaded_file = st.file_uploader(
                "Upload Retinal Fundus Image",
                type=["png", "jpg", "jpeg"],
                help="Select a fundus photograph (.png, .jpg, .jpeg)",
            )
        with samp_col:
            sample_files = (
                sorted([f for f in os.listdir("samples") if f.endswith(".png")])
                if os.path.exists("samples")
                else []
            )
            default_idx = 1 if sample_files else 0
            sample_choice = st.selectbox(
                "Or test with a benchmark sample:",
                ["-- Select a sample --"] + sample_files,
                index=default_idx,
            )
        with opt_col:
            alpha = st.slider("Heatmap Opacity", 0.2, 0.7, 0.4, 0.05)
            use_tta = st.checkbox("Use TTA (4-view)", value=True, help="Average 4 views for steadier unseen accuracy")

        img_rgb = None
        source_name = ""
        if uploaded_file is not None:
            img_rgb = np.array(Image.open(uploaded_file).convert("RGB"))
            source_name = uploaded_file.name
        elif sample_choice and sample_choice != "-- Select a sample --":
            img_rgb = np.array(Image.open(os.path.join("samples", sample_choice)).convert("RGB"))
            source_name = sample_choice

        if img_rgb is None:
            st.info("Upload a retinal image or choose a sample above to view diagnosis & Grad-CAM.")
            return

        # Step 1: Prepare original, auto-cropped, CLAHE-enhanced, and normalized CNN input images
        original_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
        cropped_resized = cv2.resize(crop_black_borders(img_rgb), (IMG_SIZE, IMG_SIZE))
        clahe_uint8 = apply_clahe(img_rgb, size=IMG_SIZE)
        model_input = preprocess_array(img_rgb, size=IMG_SIZE)
        img_batch = np.expand_dims(model_input, axis=0)

        # Step 2: Run CNN prediction (with optional 4-view TTA) and pick highest-probability grade
        if use_hybrid:
            from hybrid_data import gradcam, make_views, predict_views

            cnn_view, resnet_view = make_views(img_rgb)
            hybrid_out = predict_views(model, cnn_view[None], resnet_view[None], use_tta=use_tta)
            probs = hybrid_out["hybrid"][0]
        else:
            probs = predict_single_image(model, model_input, use_tta=use_tta)
        pred_grade = int(np.argmax(probs))
        confidence = float(probs[pred_grade]) * 100
        info = GRADE_INFO[pred_grade]

        # Step 3: Compute Grad-CAM attention heatmap and overlay it on the auto-cropped fundus
        if use_hybrid:
            heatmap, resnet_heatmap = gradcam(model, cnn_view, resnet_view)
        else:
            heatmap = make_gradcam_heatmap(img_batch, model, last_conv_layer_name="relu_4")
        heatmap_rgb, gradcam_overlay = overlay_gradcam(cropped_resized, heatmap, alpha=alpha)

        # Styled Diagnosis Banner Card
        st.markdown(
            f"""
            <div class="result-card" style="background: {info['bg']}; border-left-color: {info['color']};">
                <div class="result-header">
                    <div class="result-grade" style="color: {info['color']};">
                        {info['name']} &nbsp;·&nbsp; {confidence:.1f}% Confidence
                    </div>
                    <span class="urgency-badge" style="background: {info['color']};">
                        {info['urgency']}
                    </span>
                </div>
                <p style="margin: 0.55rem 0 0 0; font-size: 0.96rem;">
                    <strong>Source:</strong> <code>{source_name}</code> — {info['note']}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Main 2-Part Visual Layout: Images + Confidence Breakdown
        left_panel, right_panel = st.columns([3, 2], gap="large")

        with left_panel:
            st.markdown("#### Retinal Imaging & Grad-CAM Inspection")
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown('<div class="img-card-title">1. Original (224×224)</div>', unsafe_allow_html=True)
                st.image(original_resized, width="stretch")
            with c2:
                st.markdown('<div class="img-card-title">2. CLAHE Preprocessed</div>', unsafe_allow_html=True)
                st.image(clahe_uint8, width="stretch")
            with c3:
                st.markdown('<div class="img-card-title">3. Grad-CAM Overlay</div>', unsafe_allow_html=True)
                st.image(gradcam_overlay, width="stretch")

            if use_hybrid:
                st.markdown("#### What each branch contributed")
                b1, b2 = st.columns(2)
                b1.image(gradcam_overlay, caption="Custom CNN branch focus", width="stretch")
                b2.image(
                    overlay_gradcam(original_resized, resnet_heatmap, alpha=alpha)[1],
                    caption="ResNet-50 branch focus",
                    width="stretch",
                )
                st.caption(
                    f"Gate leaned {float(hybrid_out['resnet_share'][0]):.0%} towards ResNet-50. On their own: "
                    f"CNN says {GRADE_INFO[int(hybrid_out['cnn'][0].argmax())]['short']}, "
                    f"ResNet-50 says {GRADE_INFO[int(hybrid_out['resnet'][0].argmax())]['short']}."
                )

            with st.expander("View Raw Grad-CAM Attention Heatmap"):
                st.image(heatmap_rgb, caption="CNN Focus Regions (Red = High Importance)", width=260)

        with right_panel:
            st.markdown("#### Grade Confidence Breakdown (0–4)")
            render_confidence_bars(probs, pred_grade)
            st.caption(
                "Note: Clinical screening support only. Confirm diagnoses with a licensed ophthalmologist."
            )

            with st.expander("Save Verified Label for Continual Learning"):
                st.caption(
                    "Only save images after an expert verifies the true grade. "
                    "Unverified predictions are never used for training."
                )
                verified_grade = st.selectbox(
                    "Verified DR Grade",
                    options=[0, 1, 2, 3, 4],
                    format_func=lambda g: GRADE_INFO[g]["name"],
                    index=pred_grade,
                )
                if st.button("Save Verified Sample"):
                    saved_name = save_verified_sample(img_rgb, source_name, verified_grade)
                    st.success(f"Saved `{saved_name}` (Grade {verified_grade}). Run `python adapt.py` to adapt.")

    with tab_results:
        render_results_tab(metrics)


if __name__ == "__main__":
    main()
