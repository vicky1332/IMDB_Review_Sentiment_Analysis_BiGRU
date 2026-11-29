"""
Streamlit web application for IMDb Movie Review Sentiment Analysis (BiGRU).

Retains the visual identity of the original TF-IDF + LinearSVC app while
upgrading the backend to a custom Bidirectional GRU with a trainable
Embedding layer.
"""

from __future__ import annotations

import streamlit as st

from src import config
from src.prediction import load_metrics, load_sentiment_model, predict_sentiment

# Page Configuration
st.set_page_config(
    page_title="IMDb Movie Review Sentiment Analyzer",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inject Custom CSS for Premium IMDb-Inspired Cinematic Dark Theme
st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Main Container Background */
    .stApp {
        background: radial-gradient(circle at 50% 0%, #1a1e29 0%, #0b0d13 70%, #050608 100%);
        color: #f8fafc;
    }

    /* IMDb Header Styling */
    .imdb-header-container {
        background: linear-gradient(135deg, rgba(26, 30, 41, 0.9) 0%, rgba(15, 23, 42, 0.95) 100%);
        border-radius: 16px;
        padding: 2rem 1.5rem;
        border: 1px solid rgba(245, 197, 24, 0.25);
        box-shadow: 0 12px 35px rgba(0, 0, 0, 0.6), inset 0 1px 0 rgba(255, 255, 255, 0.1);
        margin-bottom: 2rem;
        text-align: center;
        position: relative;
        overflow: hidden;
    }

    .imdb-header-container::before {
        content: "";
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 4px;
        background: linear-gradient(90deg, #f5c518, #e2b616, #f5c518);
    }

    .imdb-badge {
        display: inline-block;
        background: #f5c518;
        color: #000000;
        font-weight: 900;
        font-size: 1.25rem;
        padding: 0.2rem 0.6rem;
        border-radius: 6px;
        letter-spacing: -0.5px;
        vertical-align: middle;
        margin-right: 0.6rem;
        box-shadow: 0 2px 8px rgba(245, 197, 24, 0.4);
    }

    .main-title {
        display: inline-block;
        font-size: 2.3rem;
        font-weight: 800;
        color: #ffffff;
        letter-spacing: -0.5px;
        vertical-align: middle;
    }

    .header-subtitle {
        color: #94a3b8;
        font-size: 1.05rem;
        margin-top: 0.6rem;
        font-weight: 400;
    }

    .section-header-title {
        font-size: 1.25rem;
        font-weight: 700;
        color: #f5c518;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    /* Selected Movie Context Banner */
    .movie-banner {
        background: rgba(245, 197, 24, 0.08);
        border-left: 4px solid #f5c518;
        padding: 0.75rem 1rem;
        border-radius: 6px;
        margin-top: 0.5rem;
        margin-bottom: 1rem;
        font-size: 0.92rem;
        color: #fef3c7;
    }

    /* Result Cards */
    .result-placeholder {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        min-height: 295px;
        background: rgba(15, 23, 42, 0.4);
        border: 2px dashed rgba(255, 255, 255, 0.12);
        border-radius: 14px;
        padding: 2rem;
        text-align: center;
        color: #64748b;
    }

    .result-card-positive {
        background: linear-gradient(145deg, rgba(16, 185, 129, 0.18) 0%, rgba(6, 78, 59, 0.25) 100%);
        border: 2px solid #10b981;
        border-radius: 14px;
        padding: 2rem 1.5rem;
        text-align: center;
        box-shadow: 0 0 30px rgba(16, 185, 129, 0.3);
        animation: fadeIn 0.4s ease-in-out;
        min-height: 295px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
    }

    .result-card-negative {
        background: linear-gradient(145deg, rgba(239, 68, 68, 0.18) 0%, rgba(127, 29, 29, 0.25) 100%);
        border: 2px solid #ef4444;
        border-radius: 14px;
        padding: 2rem 1.5rem;
        text-align: center;
        box-shadow: 0 0 30px rgba(239, 68, 68, 0.3);
        animation: fadeIn 0.4s ease-in-out;
        min-height: 295px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
    }

    .result-subtitle {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 2px;
        color: #94a3b8;
        font-weight: 600;
        margin-bottom: 0.65rem;
    }

    .result-badge-positive {
        color: #34d399;
        font-size: 2.5rem;
        font-weight: 900;
        letter-spacing: -0.5px;
        margin-bottom: 0.6rem;
    }

    .result-badge-negative {
        color: #f87171;
        font-size: 2.5rem;
        font-weight: 900;
        letter-spacing: -0.5px;
        margin-bottom: 0.6rem;
    }

    .result-explanation {
        color: #f1f5f9;
        font-size: 1.05rem;
        max-width: 90%;
        line-height: 1.5;
        font-weight: 500;
        margin-bottom: 1.1rem;
    }

    .score-pill {
        background: rgba(11, 13, 19, 0.75);
        border: 1px solid rgba(245, 197, 24, 0.35);
        border-radius: 10px;
        padding: 0.65rem 1.1rem;
        width: 88%;
        max-width: 340px;
    }

    .score-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #94a3b8;
        font-weight: 600;
    }

    .score-value {
        font-size: 1.35rem;
        font-weight: 800;
        color: #f5c518;
        margin-top: 0.15rem;
    }

    .score-bar-track {
        background: rgba(255, 255, 255, 0.12);
        border-radius: 999px;
        height: 7px;
        margin-top: 0.5rem;
        overflow: hidden;
    }

    .score-bar-fill-pos {
        background: linear-gradient(90deg, #10b981, #34d399);
        height: 100%;
        border-radius: 999px;
    }

    .score-bar-fill-neg {
        background: linear-gradient(90deg, #ef4444, #f87171);
        height: 100%;
        border-radius: 999px;
    }

    .low-confidence-note {
        margin-top: 0.9rem;
        width: 88%;
        max-width: 340px;
        background: rgba(245, 197, 24, 0.10);
        border: 1px solid rgba(245, 197, 24, 0.45);
        border-radius: 8px;
        padding: 0.55rem 0.8rem;
        color: #fde68a;
        font-size: 0.85rem;
        line-height: 1.45;
    }

    /* Model Specifications Grid at Bottom */
    .spec-card {
        background: rgba(22, 27, 38, 0.75);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.3);
        margin-top: 1rem;
        height: 100%;
    }

    .metrics-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 0.85rem;
        margin-top: 0.75rem;
    }

    .metric-item {
        background: rgba(11, 13, 19, 0.8);
        border: 1px solid rgba(245, 197, 24, 0.2);
        border-radius: 10px;
        padding: 0.9rem 0.6rem;
        text-align: center;
    }

    .metric-val {
        font-size: 1.5rem;
        font-weight: 800;
        color: #f5c518;
    }

    .metric-lbl {
        font-size: 0.78rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        margin-top: 0.2rem;
        font-weight: 600;
    }

    /* Streamlit Button Styling */
    div.stButton > button {
        background: linear-gradient(90deg, #f5c518 0%, #d4a017 100%) !important;
        color: #000000 !important;
        font-weight: 700 !important;
        font-size: 1.1rem !important;
        padding: 0.75rem 2rem !important;
        border-radius: 10px !important;
        border: none !important;
        box-shadow: 0 4px 16px rgba(245, 197, 24, 0.35) !important;
        transition: all 0.2s ease-in-out !important;
        width: 100% !important;
        margin-top: 0.5rem !important;
    }

    div.stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 24px rgba(245, 197, 24, 0.55) !important;
        background: linear-gradient(90deg, #f7d038 0%, #e2b616 100%) !important;
    }

    @keyframes fadeIn {
        from { opacity: 0; transform: scale(0.97); }
        to { opacity: 1; transform: scale(1); }
    }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def get_model():
    """Load and cache the end-to-end BiGRU Keras model."""
    return load_sentiment_model(config.MODEL_PATH)


@st.cache_data
def get_metrics():
    """Load the saved test-set evaluation metrics JSON."""
    return load_metrics(config.METRICS_PATH)


def main() -> None:
    # Header Banner with IMDb branding
    st.markdown(
        """
    <div class="imdb-header-container">
        <div>
            <span class="imdb-badge">IMDb</span>
            <span class="main-title">Movie Review Sentiment Analyzer</span>
        </div>
        <div class="header-subtitle">
            Deep Learning binary sentiment classification using a custom Bidirectional GRU (BiGRU) with trainable word embeddings.
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    # Load Model
    try:
        model = get_model()
    except FileNotFoundError:
        st.error(
            "❌ Trained BiGRU model file not found!\n\n"
            f"Expected model at `{config.MODEL_PATH}`. Please run the training notebook first."
        )
        st.stop()
    except Exception as exc:
        st.error(f"❌ Failed to load the BiGRU model: {exc}")
        st.stop()

    metrics_data = get_metrics()

    # Predefined IMDb Movie List (Fixed UI Context)
    movie_list = [
        "The Shawshank Redemption (1994)",
        "The Godfather (1972)",
        "The Dark Knight (2008)",
        "Pulp Fiction (1994)",
        "Forrest Gump (1994)",
        "Inception (2010)",
        "Fight Club (1999)",
        "Interstellar (2014)",
        "The Matrix (1999)",
        "Goodfellas (1990)",
        "The Lord of the Rings: The Return of the King (2003)",
        "The Silence of the Lambs (1991)",
        "Saving Private Ryan (1998)",
        "Gladiator (2000)",
        "The Green Mile (1999)",
        "Parasite (2019)",
        "The Departed (2006)",
        "Whiplash (2014)",
        "The Prestige (2006)",
        "Avengers: Endgame (2019)",
    ]

    # TOP HALF: Side-by-Side Review Input (Left) & Sentiment Result (Right)
    col_input, col_result = st.columns([6, 5], gap="large")

    with col_input:
        st.markdown(
            '<div class="section-header-title">📝 1. Enter Review</div>',
            unsafe_allow_html=True,
        )

        selected_movie = st.selectbox(
            "Select Movie Context:",
            options=movie_list,
            index=0,
            help="Movie title is UI context only and is not passed as a feature to the BiGRU model.",
        )

        st.markdown(
            f"""
        <div class="movie-banner">
            🎬 <strong>Selected Context:</strong> {selected_movie}<br>
            <span style="color: #cbd5e1; font-size: 0.85rem;">Title provides visual context only. The BiGRU model analyzes the review text exclusively.</span>
        </div>
        """,
            unsafe_allow_html=True,
        )

        review_text = st.text_area(
            "Movie Review Text",
            placeholder="Write your review here... Tell us what you thought about the plot, direction, performances, and cinematography.",
            height=180,
            label_visibility="collapsed",
        )

        analyze_clicked = st.button("🔍 Analyze Sentiment", use_container_width=True)

    with col_result:
        st.markdown(
            '<div class="section-header-title">🎯 2. Predicted Sentiment</div>',
            unsafe_allow_html=True,
        )

        if analyze_clicked:
            cleaned_text = review_text.strip()
            if not cleaned_text:
                st.warning(
                    "⚠️ Please write a movie review before clicking Analyze Sentiment."
                )
            else:
                try:
                    test_threshold = (
                        metrics_data.get("test_metrics", {}).get("threshold", config.DECISION_THRESHOLD)
                        if metrics_data
                        else config.DECISION_THRESHOLD
                    )
                    with st.spinner("Running BiGRU inference..."):
                        result = predict_sentiment(model, cleaned_text, threshold=test_threshold)
                    score = result["score"]
                    pct = max(0.0, min(100.0, score * 100.0))
                    confidence_note = (
                        '<div class="low-confidence-note">⚠️ <strong>Low confidence:</strong> '
                        "the score is close to the decision threshold, so the model is unsure about this review. "
                        "Subtle, sarcastic or slang-heavy reviews are harder for it.</div>"
                        if result.get("low_confidence")
                        else ""
                    )

                    if result["label"] == "Positive":
                        st.markdown(
                            f"""
                        <div class="result-card-positive">
                            <div class="result-subtitle">Classification Result</div>
                            <div class="result-badge-positive">👍 POSITIVE</div>
                            <div class="result-explanation">The BiGRU model detected an overall positive sentiment in this review.</div>
                            <div class="score-pill">
                                <div class="score-label">Model Sigmoid Score (Threshold: {result['threshold']:.2f})</div>
                                <div class="score-value">{score:.4f}</div>
                                <div class="score-bar-track">
                                    <div class="score-bar-fill-pos" style="width: {pct:.1f}%;"></div>
                                </div>
                            </div>{confidence_note}
                        </div>
                        """,
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            f"""
                        <div class="result-card-negative">
                            <div class="result-subtitle">Classification Result</div>
                            <div class="result-badge-negative">👎 NEGATIVE</div>
                            <div class="result-explanation">The BiGRU model detected an overall negative sentiment in this review.</div>
                            <div class="score-pill">
                                <div class="score-label">Model Sigmoid Score (Threshold: {result['threshold']:.2f})</div>
                                <div class="score-value">{score:.4f}</div>
                                <div class="score-bar-track">
                                    <div class="score-bar-fill-neg" style="width: {pct:.1f}%;"></div>
                                </div>
                            </div>{confidence_note}
                        </div>
                        """,
                            unsafe_allow_html=True,
                        )
                except Exception as exc:
                    st.error(f"❌ Prediction failed: {exc}")
        else:
            st.markdown(
                """
            <div class="result-placeholder">
                <div style="font-size: 3rem; margin-bottom: 0.5rem; opacity: 0.7;">🎬</div>
                <div style="font-size: 1.1rem; font-weight: 600; color: #cbd5e1; margin-bottom: 0.25rem;">Awaiting Review Input</div>
                <div style="font-size: 0.9rem;">Write a movie review on the left and click <strong>Analyze Sentiment</strong> to view the real-time BiGRU prediction here.</div>
            </div>
            """,
                unsafe_allow_html=True,
            )

    # BOTTOM HALF: Full-width Model Specifications & Test Metrics
    st.markdown(
        "<br><hr style='border-color: rgba(255,255,255,0.1); margin-top: 1.5rem; margin-bottom: 1.5rem;'>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-header-title">📊 Model Specifications &amp; Test Performance</div>',
        unsafe_allow_html=True,
    )

    spec_col1, spec_col2 = st.columns([5, 6], gap="large")

    hp = metrics_data.get("hyperparameters", {}) if metrics_data else {}
    vocab_sz = hp.get("vocab_size", config.VOCAB_SIZE)
    emb_dim = hp.get("embedding_dim", config.EMBEDDING_DIM)
    gru_units = hp.get("gru_units", config.GRU_UNITS)
    seq_len = hp.get("sequence_length", 500)
    pooling = hp.get("pooling", "maxavg")
    pooling_desc = (
        "Final Hidden State" if pooling == "last" else "Global Max + Avg Pooling"
    )
    if "head_tokens" in hp:
        seq_desc = f"first {hp['head_tokens']} + last {hp['tail_tokens']} tokens per review"
    else:
        seq_desc = f"max length {seq_len}"
    n_final = hp.get("n_models_in_final", 1)
    ensemble_desc = (
        f"<li><strong>Ensemble:</strong> average of {n_final} independently trained BiGRUs (chosen on validation data)</li>"
        if n_final > 1
        else ""
    )

    with spec_col1:
        st.markdown(
            f"""
        <div class="spec-card">
            <h4 style="margin-top:0; color:#f5c518; font-size:1.1rem;">Deep Learning BiGRU Pipeline</h4>
            <ul style="padding-left: 1.2rem; color: #cbd5e1; font-size: 0.92rem; line-height: 1.7; margin-bottom:0;">
                <li><strong>Architecture:</strong> TextVectorization → Trainable Embedding ({emb_dim}d) → Bidirectional GRU ({gru_units} units/dir, {pooling_desc}) → Dense (ReLU) → Sigmoid</li>
                <li><strong>Vocabulary &amp; Sequence:</strong> {vocab_sz:,} tokens (from scratch, no pretrained weights) &bull; {seq_desc}</li>
                {ensemble_desc}
                <li><strong>Task:</strong> Binary Sentiment Classification (Positive / Negative)</li>
                <li><strong>Dataset:</strong> IMDb Large Movie Review Dataset (25,000 train / 25,000 test)</li>
            </ul>
        </div>
        """,
            unsafe_allow_html=True,
        )

    with spec_col2:
        if metrics_data and "test_metrics" in metrics_data:
            tm = metrics_data["test_metrics"]
            acc = tm["accuracy"] * 100
            prec = tm["precision"] * 100
            rec = tm["recall"] * 100
            f1 = tm["f1"] * 100
            auc = tm.get("roc_auc", 0.0)
            base_acc = config.BASELINE_METRICS["accuracy"] * 100
            base_f1 = config.BASELINE_METRICS["f1"] * 100

            st.markdown(
                f"""
            <div class="spec-card">
                <h4 style="margin-top:0; color:#f5c518; font-size:1.1rem;">Final Test Evaluation Metrics (BiGRU)</h4>
                <p style="font-size:0.85rem; color:#94a3b8; margin-bottom: 0.5rem;">
                    Evaluated on the untouched 25,000-review official IMDb test set (ROC-AUC: <strong style="color:#f8fafc;">{auc:.4f}</strong>).
                    Previous TF-IDF + LinearSVC baseline: Accuracy {base_acc:.2f}%, F1 {base_f1:.2f}%.
                </p>
                <div class="metrics-grid">
                    <div class="metric-item">
                        <div class="metric-val">{acc:.2f}%</div>
                        <div class="metric-lbl">Accuracy</div>
                    </div>
                    <div class="metric-item">
                        <div class="metric-val">{prec:.2f}%</div>
                        <div class="metric-lbl">Precision</div>
                    </div>
                    <div class="metric-item">
                        <div class="metric-val">{rec:.2f}%</div>
                        <div class="metric-lbl">Recall</div>
                    </div>
                    <div class="metric-item">
                        <div class="metric-val">{f1:.2f}%</div>
                        <div class="metric-lbl">F1-Score</div>
                    </div>
                </div>
            </div>
            """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
            <div class="spec-card">
                <h4 style="margin-top:0; color:#f5c518; font-size:1.1rem;">Final Test Evaluation Metrics</h4>
                <p style="font-size:0.9rem; color:#94a3b8; margin-bottom:0;">
                    Evaluation metrics file (<code>models/metrics.json</code>) is not yet available. Run the training notebook to populate official test results.
                </p>
            </div>
            """,
                unsafe_allow_html=True,
            )

    st.markdown(
        """
    <div style="text-align: center; color: #64748b; font-size: 0.8rem; margin-top: 2rem;">
        💡 <strong>Note on Model Score:</strong> The displayed value is the raw sigmoid output of the BiGRU model in <code>[0, 1]</code> (higher = more positive). It is a model score, not a calibrated probability. Reviews scoring at or above the decision threshold (chosen on validation data) are classified as <strong>Positive</strong>, all others as <strong>Negative</strong>. Scores within ±0.15 of the threshold are flagged as <strong>low confidence</strong>.
    </div>
    """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
