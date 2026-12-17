"""Vintage Indian Bank Ledger Streamlit App for Case Study 148:
Cheque Amount Digit Recognizer for a Bank Branch.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import (  # noqa: E402
    PreprocessingError,
    preprocess_digit_image,
    split_amount_into_digits,
)

# Vintage Indian Bank Ledger & Cheque Book Color Palette (NO black, NO blue)
CREAM_BG = "#FBF5E9"
CARD_BG = "#F2E6CF"
CARD_ALT = "#EADAC0"
MAROON = "#8C2F39"
DEEP_MAROON = "#5C1B22"
MUSTARD = "#D9A21B"
OLIVE = "#5E7D4A"
COFFEE = "#4A2E22"
TAN_BORDER = "#C8B397"

SAMPLE_OPTIONS: Tuple[Tuple[str, str], ...] = (
    ("Synthetic 0", "synthetic_digit_0.png"),
    ("Synthetic 2", "synthetic_digit_2.png"),
    ("Synthetic 4", "synthetic_digit_4.png"),
    ("Synthetic 5", "synthetic_digit_5.png"),
    ("Synthetic 7", "synthetic_digit_7.png"),
)

CREAM_MAROON_CMAP = LinearSegmentedColormap.from_list(
    "cream_to_maroon",
    ["#FBF5E9", "#F2E6CF", "#E3C1AA", "#C47D75", "#8C2F39", "#5C1B22"],
)

plt.rcParams.update(
    {
        "figure.facecolor": CREAM_BG,
        "axes.facecolor": CARD_BG,
        "axes.edgecolor": MAROON,
        "axes.labelcolor": COFFEE,
        "axes.titlecolor": MAROON,
        "text.color": COFFEE,
        "xtick.color": COFFEE,
        "ytick.color": COFFEE,
        "grid.color": TAN_BORDER,
        "grid.linestyle": "-",
        "grid.alpha": 0.45,
        "font.family": "serif",
    }
)

st.set_page_config(
    page_title="Cheque Digit Recognizer — Branch Ledger Desk",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_vintage_css() -> None:
    """Apply vintage ledger styling with dashed borders ONLY on header and uploader."""
    st.markdown(
        f"""
        <style>
        html, body, [class*="css"] {{
            font-family: Georgia, "Times New Roman", serif;
            color: {COFFEE};
        }}
        .stApp {{
            background-color: {CREAM_BG};
        }}
        header[data-testid="stHeader"] {{
            background-color: {CREAM_BG};
            color: {COFFEE};
        }}
        /* Hide Deploy button cleanly */
        [data-testid="stAppDeployButton"],
        .stAppDeployButton,
        button[kind="header"] {{
            display: none !important;
        }}
        [data-testid="stToolbar"] svg,
        [data-testid="collapsedControl"] svg {{
            fill: {MAROON} !important;
            color: {MAROON} !important;
        }}
        /* Keep space below Streamlit's top toolbar so header is never clipped */
        [data-testid="stMainBlockContainer"],
        .block-container {{
            padding-top: 3.1rem !important;
            padding-bottom: 1.0rem !important;
        }}
        [data-testid="stSidebar"] {{
            background-color: {CARD_BG};
            border-right: 1px solid {TAN_BORDER};
            overflow-x: hidden;
        }}
        [data-testid="stSidebar"] * {{
            word-wrap: break-word;
            overflow-wrap: break-word;
        }}
        h1, h2, h3, h4 {{
            font-family: Georgia, "Times New Roman", serif !important;
            color: {MAROON} !important;
        }}
        a, a:visited {{
            color: {MAROON} !important;
        }}
        /* Replace default browser focus blue with maroon */
        *:focus, *:focus-visible {{
            outline: 2px solid {MAROON} !important;
            box-shadow: 0 0 0 2px rgba(140, 47, 57, 0.22) !important;
        }}
        /* Dashed border #1: Cheque header */
        .cheque-header {{
            background-color: {CARD_BG};
            border: 2px dashed {MAROON};
            border-radius: 8px;
            padding: 0.65rem 1.2rem;
            margin-bottom: 0.65rem;
        }}
        .cheque-title {{
            font-size: 2.4rem !important;
            font-weight: 700 !important;
            line-height: 1.15 !important;
            color: {MAROON} !important;
            margin: 0 !important;
        }}
        .cheque-subtitle {{
            font-size: 0.92rem !important;
            color: {COFFEE} !important;
            margin-top: 0.2rem !important;
            margin-bottom: 0 !important;
        }}
        /* Dashed border #2: File uploader dropzone */
        [data-testid="stFileUploaderDropzone"] {{
            background-color: {CARD_BG} !important;
            border: 2px dashed {MAROON} !important;
            border-radius: 8px !important;
            color: {COFFEE} !important;
            padding-top: 0.55rem !important;
            padding-bottom: 0.55rem !important;
        }}
        [data-testid="stFileUploaderDropzone"] svg {{
            fill: {MAROON} !important;
            color: {MAROON} !important;
        }}
        [data-testid="stFileUploaderDropzone"] button {{
            background-color: {MAROON} !important;
            color: {CREAM_BG} !important;
            border: 1px solid {DEEP_MAROON} !important;
        }}
        [data-testid="stFileUploaderDropzone"] button:hover {{
            background-color: {DEEP_MAROON} !important;
            color: {CREAM_BG} !important;
        }}
        /* Sample buttons: plain warm cards with maroon hover (no black/blue) */
        div[data-testid="stButton"] > button[kind="secondary"] {{
            background-color: {CARD_BG} !important;
            color: {COFFEE} !important;
            border: 1px solid {MAROON} !important;
            border-radius: 6px !important;
            font-family: Georgia, "Times New Roman", serif !important;
            font-weight: 600 !important;
            padding: 0.35rem 0.6rem !important;
        }}
        div[data-testid="stButton"] > button[kind="secondary"]:hover {{
            background-color: {MAROON} !important;
            color: {CREAM_BG} !important;
            border-color: {DEEP_MAROON} !important;
        }}
        div[data-testid="stButton"] > button[kind="primary"] {{
            background-color: {MAROON} !important;
            color: {CREAM_BG} !important;
            border: 1px solid {DEEP_MAROON} !important;
            border-radius: 6px !important;
            font-family: Georgia, "Times New Roman", serif !important;
            font-weight: 700 !important;
            padding: 0.35rem 0.6rem !important;
        }}
        div[data-testid="stButton"] > button[kind="primary"]:hover {{
            background-color: {DEEP_MAROON} !important;
            color: {CREAM_BG} !important;
        }}
        /* Tab bar styling (override default rgb(0,0,0) borders) */
        button[data-baseweb="tab"] {{
            color: {COFFEE} !important;
            border-color: transparent !important;
            font-family: Georgia, "Times New Roman", serif !important;
            font-weight: 600 !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: {MAROON} !important;
        }}
        div[data-baseweb="tab-highlight"] {{
            background-color: {MAROON} !important;
        }}
        /* Plain metric cards */
        [data-testid="stMetric"] {{
            background-color: {CARD_BG};
            border: 1px solid {TAN_BORDER};
            border-left: 4px solid {MAROON};
            border-radius: 6px;
            padding: 0.5rem 0.8rem;
        }}
        [data-testid="stMetricLabel"] {{
            color: {COFFEE} !important;
            font-weight: 600 !important;
        }}
        [data-testid="stMetricValue"] {{
            color: {MAROON} !important;
            font-size: 1.55rem !important;
        }}
        /* Preview & stamp boxes (plain solid borders) */
        .preview-label {{
            font-size: 0.88rem;
            font-weight: 700;
            color: {MAROON};
            margin-bottom: 0.35rem;
        }}
        .stamp-wrapper {{
            background-color: {CARD_BG};
            border: 1px solid {TAN_BORDER};
            border-radius: 8px;
            padding: 0.7rem 0.8rem;
            text-align: center;
            margin-bottom: 0.55rem;
        }}
        .rubber-stamp {{
            display: inline-block;
            border: 4px double {MAROON};
            border-radius: 10px;
            padding: 0.4rem 1.2rem;
            color: {MAROON};
            background-color: rgba(251, 245, 233, 0.78);
            transform: rotate(-2deg);
            box-shadow: inset 0 0 0 1px rgba(140, 47, 57, 0.25);
        }}
        .rubber-stamp.verified {{
            border-color: {OLIVE};
            color: {OLIVE};
            box-shadow: inset 0 0 0 1px rgba(94, 125, 74, 0.25);
        }}
        .stamp-caption {{
            font-size: 0.68rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            font-weight: 700;
        }}
        .stamp-digit {{
            font-size: 2.2rem;
            font-weight: 800;
            line-height: 1.05;
        }}
        .ledger-card {{
            background-color: {CARD_BG};
            border: 1px solid {TAN_BORDER};
            border-radius: 8px;
            padding: 0.75rem 1rem;
            margin-bottom: 0.65rem;
        }}
        .ledger-notice-warn {{
            background-color: #F7E8C6;
            border: 1px solid {MUSTARD};
            border-left: 5px solid {MUSTARD};
            border-radius: 6px;
            padding: 0.5rem 0.8rem;
            color: {COFFEE};
            font-weight: 600;
            margin: 0.45rem 0 0 0;
        }}
        .ledger-notice-error {{
            background-color: #F5E0DC;
            border: 1px solid {MAROON};
            border-left: 5px solid {MAROON};
            border-radius: 6px;
            padding: 0.75rem 1rem;
            color: {DEEP_MAROON};
            font-weight: 600;
            margin: 0.55rem 0;
        }}
        /* Plain solid border on policy box */
        .ledger-notice-policy {{
            background-color: {CARD_ALT};
            border: 1px solid {TAN_BORDER};
            border-left: 4px solid {MAROON};
            border-radius: 6px;
            padding: 0.55rem 0.9rem;
            color: {COFFEE};
            font-weight: 700;
            margin-top: 0.6rem;
        }}
        /* Plain styling for expander */
        [data-testid="stExpander"] {{
            background-color: {CARD_BG};
            border: 1px solid {TAN_BORDER} !important;
            border-radius: 6px !important;
        }}
        [data-testid="stExpander"] summary {{
            color: {COFFEE} !important;
        }}
        [data-testid="stExpander"] summary:hover {{
            color: {MAROON} !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_trained_model():
    model_path = PROJECT_ROOT / "model" / "digit_model.joblib"
    return joblib.load(model_path)


@st.cache_data
def load_evaluation_metrics() -> Dict[str, Any]:
    metrics_path = PROJECT_ROOT / "model" / "evaluation_metrics.json"
    with open(metrics_path, "r", encoding="utf-8") as f:
        return json.load(f)


def render_probability_chart(probs: np.ndarray, predicted_digit: int) -> plt.Figure:
    """Plot 10-digit calibrated probabilities in vintage maroon/mustard/olive colors."""
    digits = [str(d) for d in range(10)]
    pcts = probs * 100.0
    colors = [
        OLIVE if (d == predicted_digit and pcts[d] >= 80.0)
        else MUSTARD if d == predicted_digit
        else MAROON
        for d in range(10)
    ]

    fig, ax = plt.subplots(figsize=(10.5, 1.95))
    bars = ax.bar(digits, pcts, color=colors, edgecolor=COFFEE, linewidth=0.9)
    ax.axhline(80.0, color=MUSTARD, linestyle="--", linewidth=1.3, label="80% Clerk Review Threshold")

    for idx, bar in enumerate(bars):
        h = bar.get_height()
        if h >= 1.0 or idx == predicted_digit:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.8,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color=COFFEE,
                fontweight="bold" if idx == predicted_digit else "normal",
            )

    ax.set_title("Calibrated Probability Distribution (Digits 0–9)", fontsize=10.5, fontweight="bold", pad=6)
    ax.set_xlabel("Digit Class", fontsize=9)
    ax.set_ylabel("Confidence (%)", fontsize=9)
    ax.set_ylim(0, 114)
    ax.grid(axis="y")
    ax.legend(frameon=True, facecolor=CREAM_BG, edgecolor=MAROON, fontsize=8, loc="upper right")
    plt.tight_layout()
    return fig


def render_confusion_matrix_figure(cm_list, title: str) -> plt.Figure:
    """Render confusion matrix using the custom cream-to-maroon colormap."""
    cm = np.array(cm_list, dtype=int)
    fig, ax = plt.subplots(figsize=(5.5, 4.4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap=CREAM_MAROON_CMAP,
        linewidths=0.6,
        linecolor=CREAM_BG,
        cbar=False,
        ax=ax,
    )
    max_v = max(1, int(cm.max()))
    for txt in ax.texts:
        val = int(txt.get_text())
        txt.set_color(CREAM_BG if val > 0.45 * max_v else COFFEE)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel("Predicted Digit")
    ax.set_ylabel("True Digit")
    plt.tight_layout()
    return fig


def render_sidebar() -> None:
    """Display 3 short instructions and a plain-language model summary."""
    with st.sidebar:
        st.markdown("### Teller Desk Instructions")
        st.markdown(
            "1. Upload a cropped PNG or JPG containing a single handwritten digit.\n"
            "2. Or click a synthetic sample button below the uploader to test immediately.\n"
            "3. Inspect the 8×8 input preview and check any result under 80% manually."
        )
        st.markdown("---")
        st.markdown("### Model Summary")
        st.markdown(
            "This assistant uses a calibrated Support Vector Classifier trained on 1,797 "
            "handwritten digits stored as 8×8 grayscale blocks. Each upload is converted to the "
            "same 8×8 scale and scored across digits 0 to 9."
        )
        st.markdown(
            '<div class="ledger-notice-policy">Cheque amounts must always be verified by a second clerk.</div>',
            unsafe_allow_html=True,
        )
        st.markdown("---")
        st.caption("Submitted by Sameer Mishra • Roll No. 150096725193")


def select_sample(sample_label: str, filename: str) -> None:
    """Callback when a user clicks one of the synthetic sample buttons."""
    st.session_state["uploader_nonce"] = st.session_state.get("uploader_nonce", 0) + 1
    st.session_state["last_upload_id"] = None
    st.session_state["active_source_type"] = "sample"
    st.session_state["active_sample_label"] = sample_label
    st.session_state["active_sample_path"] = str(PROJECT_ROOT / "sample_digits" / filename)


def run_prediction_flow(image_source: Any, source_caption: str, model: Any) -> None:
    """Run preprocessing + calibrated prediction and render side-by-side layout."""
    try:
        result = preprocess_digit_image(image_source)
        probs = model.predict_proba(result.flat_features)[0]
        pred_digit = int(np.argmax(probs))
        confidence_pct = float(probs[pred_digit] * 100.0)
        is_high_conf = confidence_pct >= 80.0

        # Side-by-side Row: Original Image | Processed 8x8 Input | Stamp Result
        col_orig, col_proc, col_stamp = st.columns([1.0, 1.0, 1.25], gap="medium")

        with col_orig:
            st.markdown('<div class="preview-label">Original Image</div>', unsafe_allow_html=True)
            st.image(
                result.original_rgb,
                caption=f"{source_caption} ({result.metadata['original_size'][0]}×{result.metadata['original_size'][1]} px)",
                width=155,
            )

        with col_proc:
            st.markdown('<div class="preview-label">Processed 8×8 Input</div>', unsafe_allow_html=True)
            st.image(
                result.processed_8x8_pil,
                caption="32×32 → 8×8 by counting ink in 4×4 blocks (enlarged for display)",
                width=155,
            )

        with col_stamp:
            st.markdown('<div class="preview-label">Stamp Result &amp; Metrics</div>', unsafe_allow_html=True)
            stamp_cls = "rubber-stamp verified" if is_high_conf else "rubber-stamp"
            stamp_status = "CLEARED ≥ 80%" if is_high_conf else "MANUAL CHECK"
            st.markdown(
                f"""
                <div class="stamp-wrapper">
                    <div class="{stamp_cls}">
                        <div class="stamp-caption">{stamp_status}</div>
                        <div class="stamp-digit">{pred_digit}</div>
                        <div class="stamp-caption">CONFIDENCE {confidence_pct:.1f}%</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            m1, m2 = st.columns(2)
            with m1:
                st.metric("Predicted Digit", str(pred_digit))
            with m2:
                st.metric("Confidence", f"{confidence_pct:.2f}%")

            if not is_high_conf:
                st.markdown(
                    '<div class="ledger-notice-warn">Low confidence: check manually</div>',
                    unsafe_allow_html=True,
                )

        # Full-width probability distribution chart directly below
        prob_fig = render_probability_chart(probs, pred_digit)
        st.pyplot(prob_fig, width="stretch")
        plt.close(prob_fig)

        with st.expander("Preprocessing Audit Details"):
            st.write(
                {
                    "Light Background Inverted": result.metadata["was_inverted"],
                    "NumPy Otsu Threshold": result.metadata["otsu_threshold"],
                    "Digit Bounding Box (x0, y0, x1, y1)": result.metadata["bbox"],
                    "Cleaned Ink Ratio": result.metadata["ink_ratio"],
                    "Max 4×4 Block Sum (0–16)": result.metadata["max_block_sum"],
                }
            )

    except PreprocessingError as err:
        st.markdown(
            f'<div class="ledger-notice-error">Unreadable Cheque Crop: {err}</div>',
            unsafe_allow_html=True,
        )
    except Exception as exc:
        st.markdown(
            f'<div class="ledger-notice-error">Could not process the uploaded image: {exc}</div>',
            unsafe_allow_html=True,
        )


def main() -> None:
    inject_vintage_css()
    render_sidebar()

    model = load_trained_model()
    metrics = load_evaluation_metrics()

    st.markdown(
        """
        <div class="cheque-header">
            <p class="cheque-title">Cheque Amount Digit Recognizer</p>
            <p class="cheque-subtitle">
                Branch teller assistant for reading single handwritten digits from scanned cheque amounts.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_predict, tab_analytics, tab_full_amount = st.tabs(
        [
            "✒️ Cheque Digit Desk",
            "📊 Model Comparison & Ledger Analytics",
            "Full Amount (Experimental)",
        ]
    )

    with tab_predict:
        uploader_nonce = st.session_state.get("uploader_nonce", 0)
        uploaded_file = st.file_uploader(
            "Upload a cropped cheque digit image (PNG or JPG, one digit per image)",
            type=["png", "jpg", "jpeg"],
            key=f"digit_uploader_{uploader_nonce}",
            help="Upload a cropped PNG/JPG containing a single handwritten digit.",
        )

        # Detect newly uploaded or cleared file without overriding newly clicked sample buttons
        current_upload_id = (
            (uploaded_file.name, uploaded_file.size) if uploaded_file is not None else None
        )
        prev_upload_id = st.session_state.get("last_upload_id")
        if current_upload_id != prev_upload_id:
            st.session_state["last_upload_id"] = current_upload_id
            if current_upload_id is not None:
                st.session_state["active_source_type"] = "upload"
            elif st.session_state.get("active_source_type") == "upload":
                st.session_state["active_source_type"] = None

        st.markdown(
            "**Try a sample digit** *(synthetic samples generated for testing)*"
        )
        btn_cols = st.columns(len(SAMPLE_OPTIONS))
        active_type = st.session_state.get("active_source_type")
        active_sample_label = st.session_state.get("active_sample_label")
        for col, (label, filename) in zip(btn_cols, SAMPLE_OPTIONS):
            is_active = active_type == "sample" and active_sample_label == label
            with col:
                st.button(
                    label,
                    key=f"btn_{filename}",
                    type="primary" if is_active else "secondary",
                    width="stretch",
                    on_click=select_sample,
                    args=(label, filename),
                )
        if active_type == "upload" and uploaded_file is not None:
            run_prediction_flow(uploaded_file, uploaded_file.name, model)
        elif active_type == "sample":
            sample_path = Path(st.session_state["active_sample_path"])
            sample_label = st.session_state["active_sample_label"]
            run_prediction_flow(sample_path, f"{sample_label} (synthetic)", model)
        else:
            st.markdown(
                """
                <div class="ledger-card">
                    <strong>Ready for Entry:</strong> Upload a single-digit PNG or JPG image above, or click one of the
                    five synthetic sample buttons to test the cheque digit pipeline.
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            '<div class="ledger-notice-policy">Cheque amounts must always be verified by a second clerk.</div>',
            unsafe_allow_html=True,
        )

    with tab_analytics:
        st.markdown("#### Model Comparison (5-Fold CV & Held-Out 20% Test Set)")
        comp_df = pd.DataFrame(metrics["comparison"])
        st.dataframe(comp_df, width="stretch", hide_index=True)

        st.markdown(
            f"""
            <div class="ledger-card">
                <strong>Model Selection Justification (Old vs. New):</strong>
                The production pipeline (<strong>{metrics["selected_model"]}</strong>) was selected strictly from
                <strong>5-fold group-safe cross-validation on original images</strong>:
                augmented calibrated SVC achieved <strong>{metrics["comparison"][2]["CV Accuracy (%)"]}%</strong> CV accuracy
                versus <strong>{metrics["comparison"][0]["CV Accuracy (%)"]}%</strong> for baseline calibrated SVC,
                <strong>{metrics["comparison"][1]["CV Accuracy (%)"]}%</strong> for baseline KNN, and
                <strong>{metrics["comparison"][3]["CV Accuracy (%)"]}%</strong> for augmented KNN.
                On the untouched 360-digit test set, test accuracy also rose from
                <strong>{metrics["comparison"][0]["Test Accuracy (%)"]}%</strong> to
                <strong>{metrics["comparison"][2]["Test Accuracy (%)"]}%</strong>.
            </div>
            """,
            unsafe_allow_html=True,
        )

        cm_col1, cm_col2 = st.columns(2, gap="medium")
        with cm_col1:
            fig_svc = render_confusion_matrix_figure(
                metrics["confusion_matrix_svc"],
                f"{metrics['selected_model']} — Confusion Matrix (Test N = 360)",
            )
            st.pyplot(fig_svc, width="stretch")
            plt.close(fig_svc)

        with cm_col2:
            fig_knn = render_confusion_matrix_figure(
                metrics["confusion_matrix_knn"],
                f"{metrics.get('selected_knn_model', 'Tuned KNN')} — Confusion Matrix (Test N = 360)",
            )
            st.pyplot(fig_knn, width="stretch")
            plt.close(fig_knn)

        st.markdown("#### Most Common Confused Digit Pairs (Test Set)")
        st.dataframe(
            pd.DataFrame(metrics["confused_pairs"]),
            width="stretch",
            hide_index=True,
        )

        st.markdown("#### Dataset Specification (load_digits)")
        ds = metrics["dataset"]
        ds_cols = st.columns(4)
        ds_cols[0].metric("Total Samples", f"{ds['total_samples']:,}")
        ds_cols[1].metric("Image / Features", "8×8 (64)")
        ds_cols[2].metric("Pixel Value Range", "0 – 16")
        ds_cols[3].metric("Train / Test Split", "80/20 (seed 42)")

        st.markdown(
            """
            <div class="ledger-card">
                <strong>Preprocessing &amp; Scaling Consistency:</strong>
                Both training and Streamlit inference divide the 0–16 block counts by 16.0 inside the
                scikit-learn Pipeline, avoiding per-pixel mean/variance distortion on zero-variance border cells.
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="ledger-notice-policy">Cheque amounts must always be verified by a second clerk.</div>',
            unsafe_allow_html=True,
        )

    with tab_full_amount:
        st.markdown(
            """
            <div class="ledger-card">
                <strong>Full Amount (Experimental):</strong> Upload one PNG or JPG image containing a handwritten number
                with <strong>clearly separated digits</strong>. The image is split left-to-right via connected components
                (ignoring tiny noise such as commas and dots), and each digit passes through the existing preprocessing and model.
                <br><strong>Limitation:</strong> <em>Touching digits are not supported</em> and will be read as a single merged shape.
            </div>
            """,
            unsafe_allow_html=True,
        )

        amount_file = st.file_uploader(
            "Upload a handwritten number image (PNG or JPG, clearly separated digits)",
            type=["png", "jpg", "jpeg"],
            key="full_amount_uploader",
            help="Touching digits are not supported. Tiny commas, dots, and specks are ignored.",
        )

        if amount_file is None:
            st.markdown(
                """
                <div class="ledger-card">
                    <strong>Ready for Amount Scan:</strong> Upload an image of separated handwritten digits above
                    (for example, <code>4 2 5 0</code> or <code>4,250</code>).
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            try:
                split_res = split_amount_into_digits(amount_file)
                digit_results = []
                for crop in split_res.crops:
                    res = preprocess_digit_image(crop.crop_image)
                    probs = model.predict_proba(res.flat_features)[0]
                    pred_d = int(np.argmax(probs))
                    conf_pct = float(probs[pred_d] * 100.0)
                    digit_results.append(
                        {
                            "index": crop.index,
                            "crop_image": crop.crop_image,
                            "processed_8x8": res.processed_8x8_pil,
                            "digit": pred_d,
                            "confidence": conf_pct,
                            "low_conf": conf_pct < 80.0,
                        }
                    )

                combined_number = "".join(str(item["digit"]) for item in digit_results)
                any_low_conf = any(item["low_conf"] for item in digit_results)
                min_conf = min(item["confidence"] for item in digit_results)

                top_c1, top_c2 = st.columns([1.2, 1.0], gap="medium")
                with top_c1:
                    st.markdown('<div class="preview-label">Uploaded Amount Image</div>', unsafe_allow_html=True)
                    st.image(
                        split_res.source_image,
                        caption=(
                            f"Detected {len(digit_results)} digit(s) left-to-right"
                            + (
                                f" (ignored {split_res.ignored_components} tiny mark/comma/dot)"
                                if split_res.ignored_components > 0
                                else ""
                            )
                        ),
                        width=340,
                    )
                with top_c2:
                    st.markdown('<div class="preview-label">Combined Number</div>', unsafe_allow_html=True)
                    stamp_cls = "rubber-stamp" if any_low_conf else "rubber-stamp verified"
                    stamp_hdr = "MANUAL CHECK REQUIRED" if any_low_conf else "ALL DIGITS ≥ 80%"
                    st.markdown(
                        f"""
                        <div class="stamp-wrapper">
                            <div class="{stamp_cls}">
                                <div class="stamp-caption">{stamp_hdr}</div>
                                <div class="stamp-digit">{combined_number}</div>
                                <div class="stamp-caption">MIN DIGIT CONFIDENCE {min_conf:.1f}%</div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    if any_low_conf:
                        low_positions = [
                            f"#{item['index']} ({item['digit']} at {item['confidence']:.1f}%)"
                            for item in digit_results
                            if item["low_conf"]
                        ]
                        st.markdown(
                            f'<div class="ledger-notice-warn">Low confidence: check manually — digit(s) {", ".join(low_positions)} below 80%.</div>',
                            unsafe_allow_html=True,
                        )

                st.markdown("#### Segmented Digits (Left to Right)")
                per_row = 5
                for start in range(0, len(digit_results), per_row):
                    chunk = digit_results[start : start + per_row]
                    cols = st.columns(len(chunk), gap="small")
                    for col, item in zip(cols, chunk):
                        with col:
                            st.image(
                                item["crop_image"],
                                caption=f"Digit #{item['index']}",
                                width=110,
                            )
                            st.metric(
                                f"Pos #{item['index']}",
                                str(item["digit"]),
                                delta=f"{item['confidence']:.1f}%",
                                delta_color="off",
                            )
                            if item["low_conf"]:
                                st.markdown(
                                    '<div class="ledger-notice-warn">Low confidence: check manually</div>',
                                    unsafe_allow_html=True,
                                )

            except PreprocessingError as err:
                st.markdown(
                    f'<div class="ledger-notice-error">Unreadable Amount Image: {err}</div>',
                    unsafe_allow_html=True,
                )
            except Exception as exc:
                st.markdown(
                    f'<div class="ledger-notice-error">Could not process the amount image: {exc}</div>',
                    unsafe_allow_html=True,
                )

        st.markdown(
            '<div class="ledger-notice-policy">Cheque amounts must always be verified by a second clerk. Touching digits are not supported.</div>',
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
