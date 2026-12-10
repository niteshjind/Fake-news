"""TruthLens AI — Fake News Detection Web Application (Text + Image OCR + Live Feedback)."""

import html
import streamlit as st

from dataset import SAMPLE_ARTICLES
from feedback_store import (
    clear_feedback,
    get_feedback_stats,
    get_feedback_training_pairs,
    load_feedback,
    save_feedback_entry,
)
from model import ModelArtifacts, predict_news, train_and_evaluate
from ocr_utils import extract_text_from_image

st.set_page_config(
    page_title="TruthLens AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Training TruthLens ensemble model...")
def get_model(_feedback_version: int = 0) -> ModelArtifacts:
    """Cache the trained model artifacts; cache busts when feedback_version increments."""
    extra_samples = get_feedback_training_pairs()
    return train_and_evaluate(extra_samples=extra_samples)


def inject_styles() -> None:
    """Inject cohesive dark-mode glassmorphic CSS styling across main view and sidebar."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        .stApp {
            background:
                radial-gradient(circle at 12% 8%, rgba(59, 130, 246, 0.16), transparent 32%),
                radial-gradient(circle at 88% 12%, rgba(99, 102, 241, 0.14), transparent 34%),
                #060913;
            color: #f8fafc;
        }

        /* Force dark cohesive sidebar regardless of browser/OS theme */
        section[data-testid="stSidebar"] {
            background: #0a0f1d !important;
            border-right: 1px solid rgba(148, 163, 184, 0.14) !important;
        }

        section[data-testid="stSidebar"] * {
            color: #e2e8f0;
        }

        section[data-testid="stSidebar"] [data-testid="stMetricValue"] {
            color: #f8fafc !important;
            font-weight: 800 !important;
        }

        section[data-testid="stSidebar"] [data-testid="stMetricLabel"] {
            color: #94a3b8 !important;
        }

        .block-container {
            max-width: 1200px;
            padding-top: 3.1rem;
            padding-bottom: 2.5rem;
        }

        /* Header */
        .tl-hero {
            background: linear-gradient(135deg, rgba(15, 23, 42, 0.92), rgba(30, 41, 59, 0.72));
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 22px;
            padding: 1.65rem 2rem;
            margin-bottom: 1.4rem;
            box-shadow: 0 20px 50px rgba(0, 0, 0, 0.35);
            backdrop-filter: blur(12px);
        }

        .tl-hero-eyebrow {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #60a5fa;
            background: rgba(59, 130, 246, 0.12);
            border: 1px solid rgba(96, 165, 250, 0.25);
            border-radius: 999px;
            padding: 0.3rem 0.8rem;
            margin-bottom: 0.7rem;
        }

        .tl-hero h1 {
            display: flex;
            align-items: center;
            gap: 0.65rem;
            font-size: 2.15rem;
            font-weight: 800;
            letter-spacing: -0.03em;
            margin: 0 0 0.45rem 0;
            color: #f8fafc;
        }

        .tl-hero h1 .tl-accent {
            background: linear-gradient(90deg, #60a5fa, #818cf8);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .tl-hero p {
            margin: 0;
            color: #94a3b8;
            font-size: 0.96rem;
            line-height: 1.55;
        }

        /* Section titles */
        .tl-panel-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: #e2e8f0;
            margin-bottom: 0.25rem;
        }

        .tl-panel-sub {
            font-size: 0.85rem;
            color: #94a3b8;
            margin-bottom: 0.85rem;
        }

        /* Inputs */
        div[data-testid="stTextArea"] textarea,
        div[data-testid="stTextInput"] input {
            background: rgba(15, 23, 42, 0.95) !important;
            color: #f8fafc !important;
            caret-color: #60a5fa !important;
            border: 1px solid rgba(148, 163, 184, 0.22) !important;
            border-radius: 14px !important;
        }

        div[data-testid="stTextArea"] textarea {
            padding: 1rem 1.1rem !important;
            font-size: 0.95rem !important;
            line-height: 1.6 !important;
        }

        div[data-testid="stTextArea"] textarea:focus,
        div[data-testid="stTextInput"] input:focus {
            border-color: #60a5fa !important;
            box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.18) !important;
        }

        div[data-testid="stTextArea"] textarea::placeholder,
        div[data-testid="stTextInput"] input::placeholder {
            color: #64748b !important;
            opacity: 1 !important;
        }

        /* File uploader dark surface */
        div[data-testid="stFileUploader"] section {
            background: rgba(15, 23, 42, 0.85) !important;
            border: 1px dashed rgba(96, 165, 250, 0.35) !important;
            border-radius: 16px !important;
        }

        /* Tabs */
        button[data-baseweb="tab"] {
            color: #94a3b8 !important;
            font-weight: 600 !important;
        }

        button[data-baseweb="tab"][aria-selected="true"] {
            color: #60a5fa !important;
        }

        /* Primary & secondary buttons */
        div.stButton > button[kind="primary"] {
            height: 46px;
            border-radius: 12px;
            border: none;
            background: linear-gradient(135deg, #2563eb, #4f46e5);
            color: #ffffff;
            font-weight: 700;
            font-size: 0.94rem;
            box-shadow: 0 8px 24px rgba(37, 99, 235, 0.32);
        }

        div.stButton > button[kind="primary"]:hover {
            background: linear-gradient(135deg, #3b82f6, #6366f1);
            box-shadow: 0 10px 28px rgba(59, 130, 246, 0.42);
        }

        div.stButton > button[kind="secondary"] {
            height: 41px;
            padding: 0 0.45rem;
            border-radius: 11px;
            background: rgba(30, 41, 59, 0.78);
            border: 1px solid rgba(148, 163, 184, 0.22);
            color: #e2e8f0;
            font-weight: 600;
            font-size: 0.78rem;
            white-space: nowrap;
        }

        div.stButton > button[kind="secondary"]:hover {
            background: rgba(51, 65, 85, 0.9);
            border-color: rgba(148, 163, 184, 0.42);
            color: #ffffff;
        }

        /* Cards */
        .tl-card {
            background: rgba(15, 23, 42, 0.8);
            border: 1px solid rgba(148, 163, 184, 0.15);
            border-radius: 18px;
            padding: 1.35rem;
            margin-bottom: 0.9rem;
            box-shadow: 0 14px 36px rgba(0, 0, 0, 0.25);
        }

        .tl-empty {
            text-align: center;
            padding: 3rem 1.5rem;
            color: #94a3b8;
        }

        .tl-empty-icon {
            font-size: 2.1rem;
            margin-bottom: 0.65rem;
        }

        .tl-empty h3 {
            margin: 0 0 0.4rem 0;
            color: #e2e8f0;
            font-size: 1.08rem;
            font-weight: 700;
        }

        .tl-empty p {
            margin: 0;
            font-size: 0.88rem;
            line-height: 1.55;
        }

        .tl-verdict {
            border-radius: 18px;
            padding: 1.35rem 1.45rem;
            margin-bottom: 0.9rem;
        }

        .tl-verdict-real {
            background: linear-gradient(145deg, rgba(16, 185, 129, 0.16), rgba(6, 78, 59, 0.22));
            border: 1px solid rgba(52, 211, 153, 0.38);
        }

        .tl-verdict-fake {
            background: linear-gradient(145deg, rgba(239, 68, 68, 0.16), rgba(127, 29, 29, 0.22));
            border: 1px solid rgba(248, 113, 113, 0.38);
        }

        .tl-verdict-uncertain {
            background: linear-gradient(145deg, rgba(245, 158, 11, 0.16), rgba(120, 53, 15, 0.22));
            border: 1px solid rgba(251, 191, 36, 0.38);
        }

        .tl-verdict-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            margin-bottom: 0.75rem;
        }

        .tl-verdict-badge {
            font-size: 0.78rem;
            font-weight: 800;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            padding: 0.35rem 0.85rem;
            border-radius: 999px;
            white-space: nowrap;
        }

        .badge-real {
            background: rgba(16, 185, 129, 0.2);
            color: #6ee7b7;
            border: 1px solid rgba(52, 211, 153, 0.35);
        }

        .badge-fake {
            background: rgba(239, 68, 68, 0.2);
            color: #fca5a5;
            border: 1px solid rgba(248, 113, 113, 0.35);
        }

        .badge-uncertain {
            background: rgba(245, 158, 11, 0.2);
            color: #fcd34d;
            border: 1px solid rgba(251, 191, 36, 0.35);
        }

        .tl-source-pill {
            display: inline-block;
            font-size: 0.7rem;
            font-weight: 700;
            color: #93c5fd;
            background: rgba(59, 130, 246, 0.15);
            border: 1px solid rgba(96, 165, 250, 0.3);
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            margin-left: 0.45rem;
            vertical-align: middle;
        }

        .tl-verdict-score {
            font-size: 2.2rem;
            font-weight: 800;
            letter-spacing: -0.03em;
            color: #f8fafc;
            line-height: 1;
            text-align: right;
        }

        .tl-verdict-caption {
            font-size: 0.76rem;
            color: #cbd5e1;
            text-align: right;
            margin-top: 0.2rem;
        }

        .tl-verdict-summary {
            color: #e2e8f0;
            font-size: 0.9rem;
            line-height: 1.5;
            margin: 0;
        }

        /* Probability bars */
        .tl-prob-row {
            margin-bottom: 0.8rem;
        }

        .tl-prob-row:last-child {
            margin-bottom: 0;
        }

        .tl-prob-label {
            display: flex;
            justify-content: space-between;
            font-size: 0.84rem;
            font-weight: 600;
            color: #cbd5e1;
            margin-bottom: 0.32rem;
        }

        .tl-bar-track {
            width: 100%;
            height: 9px;
            background: rgba(30, 41, 59, 0.95);
            border-radius: 999px;
            overflow: hidden;
            border: 1px solid rgba(148, 163, 184, 0.12);
        }

        .tl-bar-real {
            height: 100%;
            background: linear-gradient(90deg, #10b981, #34d399);
            border-radius: 999px;
        }

        .tl-bar-fake {
            height: 100%;
            background: linear-gradient(90deg, #ef4444, #f87171);
            border-radius: 999px;
        }

        /* Dynamic task metrics grid */
        .tl-stats-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 0.65rem;
            margin-bottom: 0.9rem;
        }

        .tl-stat-tile {
            background: rgba(15, 23, 42, 0.8);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 14px;
            padding: 0.8rem 0.6rem;
            text-align: center;
        }

        .tl-stat-val {
            font-size: 1.15rem;
            font-weight: 700;
            color: #f8fafc;
        }

        .tl-stat-lbl {
            font-size: 0.72rem;
            color: #94a3b8;
            margin-top: 0.18rem;
        }

        /* Sidebar history pill */
        .tl-history-item {
            background: rgba(30, 41, 59, 0.65);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 12px;
            padding: 0.6rem 0.75rem;
            margin-bottom: 0.5rem;
            font-size: 0.8rem;
        }

        .tl-history-meta {
            display: flex;
            justify-content: space-between;
            font-weight: 700;
            margin-bottom: 0.2rem;
        }

        .tl-history-snippet {
            color: #94a3b8;
            line-height: 1.35;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_state() -> None:
    """Initialize session state keys safely."""
    defaults = {
        "news_input": "",
        "latest_result": None,
        "last_analyzed_text": "",
        "last_source": "text",
        "ocr_preview_text": "",
        "ocr_engine_label": "",
        "input_warning": None,
        "image_warning": None,
        "feedback_banner": None,
        "feedback_note": "",
        "feedback_version": 0,
        "history": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def record_prediction(artifacts: ModelArtifacts, text: str, source: str = "text") -> bool:
    """Run prediction, store result, and append to recent session history."""
    cleaned = text.strip()
    target_warn_key = "image_warning" if source == "image" else "input_warning"

    if not cleaned:
        st.session_state[target_warn_key] = (
            "error",
            "No readable article text found. Please enter or upload clearer content.",
        )
        return False
    if len(cleaned) < 20:
        st.session_state[target_warn_key] = (
            "warning",
            "Please provide at least 20 characters for an accurate prediction.",
        )
        return False

    st.session_state["input_warning"] = None
    st.session_state["image_warning"] = None
    st.session_state["feedback_banner"] = None

    result = predict_news(artifacts, cleaned)
    result["source"] = source
    st.session_state["latest_result"] = result
    st.session_state["last_analyzed_text"] = cleaned
    st.session_state["last_source"] = source

    snippet = cleaned if len(cleaned) <= 75 else f"{cleaned[:72].rstrip()}..."
    entry = {
        "verdict": result["verdict"],
        "tone": result["tone"],
        "confidence": result["confidence"],
        "source": source,
        "snippet": snippet,
    }
    history = [item for item in st.session_state["history"] if item["snippet"] != snippet]
    st.session_state["history"] = [entry, *history][:5]
    return True


def on_analyze(artifacts: ModelArtifacts) -> None:
    """Analyze the current textarea contents before the page renders."""
    record_prediction(artifacts, st.session_state.get("news_input", ""), source="text")


def on_load_sample(kind: str, artifacts: ModelArtifacts) -> None:
    """Populate textarea with a sample article and analyze it immediately."""
    sample_text = SAMPLE_ARTICLES[kind]
    st.session_state["news_input"] = sample_text
    record_prediction(artifacts, sample_text, source="text")


def on_clear() -> None:
    """Reset input and current prediction."""
    st.session_state["news_input"] = ""
    st.session_state["latest_result"] = None
    st.session_state["last_analyzed_text"] = ""
    st.session_state["ocr_preview_text"] = ""
    st.session_state["input_warning"] = None
    st.session_state["image_warning"] = None
    st.session_state["feedback_banner"] = None


def on_submit_feedback(user_label: int) -> None:
    """Persist user review, increment corpus version, and re-score the analyzed item."""
    analyzed_text = st.session_state.get("last_analyzed_text", "").strip()
    latest = st.session_state.get("latest_result")
    if not analyzed_text or latest is None:
        return

    note = st.session_state.get("feedback_note", "")
    record = save_feedback_entry(
        text=analyzed_text,
        predicted_label=latest.get("predicted_label"),
        user_label=user_label,
        review_note=note,
        source=st.session_state.get("last_source", "text"),
    )

    st.session_state["feedback_note"] = ""
    st.session_state["feedback_version"] += 1

    # Retrain immediately with the newly reviewed sample and refresh the verdict
    updated_artifacts = get_model(st.session_state["feedback_version"])
    refreshed = predict_news(updated_artifacts, analyzed_text)
    refreshed["source"] = st.session_state.get("last_source", "text")
    st.session_state["latest_result"] = refreshed

    label_name = "Real" if user_label == 1 else "Fake"
    match_note = "matched your review" if record["is_correct"] else "model updated from your correction"
    st.session_state["feedback_banner"] = (
        f"Review saved as **{label_name}** ({match_note}). "
        f"Corpus size is now **{updated_artifacts.dataset_size}**."
    )


def render_sidebar(artifacts: ModelArtifacts) -> None:
    """Render sidebar with cross-validated metrics, feedback accuracy, and recent checks."""
    fb_stats = get_feedback_stats()

    with st.sidebar:
        st.markdown("## 🧠 TruthLens AI")
        st.caption("Ensemble NLP + OCR Fake News Classifier")
        st.markdown("---")

        st.markdown("### Model Performance")
        c1, c2 = st.columns(2)
        c1.metric("CV Accuracy", f"{artifacts.cv_accuracy * 100:.1f}%")
        c2.metric("CV F1 Score", f"{artifacts.cv_f1 * 100:.1f}%")
        c3, c4 = st.columns(2)
        c3.metric("ROC-AUC", f"{artifacts.cv_roc_auc:.3f}")
        c4.metric("Corpus Size", f"{artifacts.dataset_size}")

        st.markdown("### Live Review Accuracy")
        f1, f2 = st.columns(2)
        review_acc_str = (
            f"{fb_stats['review_accuracy']:.1f}%"
            if fb_stats["review_accuracy"] is not None
            else "—"
        )
        f1.metric("User-Verified Acc", review_acc_str)
        f2.metric("Reviews Saved", f"{fb_stats['total_reviews']}")

        if fb_stats["total_reviews"] > 0:
            if st.button("Reset Saved Reviews", use_container_width=True):
                clear_feedback()
                st.session_state["feedback_version"] += 1
                st.session_state["feedback_banner"] = None
                st.rerun()

        if st.session_state["history"]:
            st.markdown("---")
            st.markdown("### Recent Checks")
            color_map = {
                "real": "#34d399",
                "fake": "#f87171",
                "uncertain": "#fbbf24",
            }
            for item in st.session_state["history"]:
                color = color_map.get(item["tone"], "#cbd5e1")
                snippet_safe = html.escape(item["snippet"])
                tag = "IMG" if item.get("source") == "image" else "TXT"
                st.markdown(
                    f"""
                    <div class="tl-history-item">
                        <div class="tl-history-meta">
                            <span style="color:{color};">{item['verdict']} · {tag}</span>
                            <span style="color:#e2e8f0;">{item['confidence']:.1f}%</span>
                        </div>
                        <div class="tl-history-snippet">{snippet_safe}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            if st.button("Clear History", use_container_width=True):
                st.session_state["history"] = []
                st.rerun()

        st.markdown("---")
        st.caption(
            "⚠️ **Disclaimer:** Predictions estimate linguistic and structural similarity "
            "to real or misleading news and do not verify live facts against external sources."
        )


def render_result_panel(result: dict | None, artifacts: ModelArtifacts) -> None:
    """Render empty state, dynamic per-task accuracy/verdict metrics, and user feedback box."""
    if result is None:
        st.markdown(
            f"""
            <div class="tl-card tl-empty">
                <div class="tl-empty-icon">🛡️</div>
                <h3>Ready to Verify</h3>
                <p>
                    Paste an article or upload an article screenshot on the left to compute
                    live verdict confidence, ensemble agreement, and credibility metrics
                    (current model CV accuracy: <strong>{artifacts.cv_accuracy * 100:.1f}%</strong>).
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    tone = result["tone"]
    verdict_class = f"tl-verdict-{tone}"
    badge_class = f"badge-{tone}"
    summary_safe = html.escape(result["summary"])
    source_label = "IMAGE OCR" if result.get("source") == "image" else "TEXT"

    st.markdown(
        f"""
        <div class="tl-verdict {verdict_class}">
            <div class="tl-verdict-top">
                <div>
                    <span class="tl-verdict-badge {badge_class}">{result['verdict']}</span>
                    <span class="tl-source-pill">{source_label}</span>
                </div>
                <div>
                    <div class="tl-verdict-score">{result['confidence']:.1f}%</div>
                    <div class="tl-verdict-caption">Task Confidence</div>
                </div>
            </div>
            <p class="tl-verdict-summary">{summary_safe}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    real_pct = min(max(result["real_percent"], 0.0), 100.0)
    fake_pct = min(max(result["fake_percent"], 0.0), 100.0)

    st.markdown(
        f"""
        <div class="tl-card">
            <div class="tl-panel-title" style="margin-bottom:0.85rem;">Probability Breakdown</div>
            <div class="tl-prob-row">
                <div class="tl-prob-label">
                    <span>Real Likelihood</span>
                    <span style="color:#6ee7b7;">{real_pct:.1f}%</span>
                </div>
                <div class="tl-bar-track">
                    <div class="tl-bar-real" style="width:{real_pct:.1f}%;"></div>
                </div>
            </div>
            <div class="tl-prob-row">
                <div class="tl-prob-label">
                    <span>Fake Likelihood</span>
                    <span style="color:#fca5a5;">{fake_pct:.1f}%</span>
                </div>
                <div class="tl-bar-track">
                    <div class="tl-bar-fake" style="width:{fake_pct:.1f}%;"></div>
                </div>
            </div>
        </div>
        <div class="tl-stats-grid">
            <div class="tl-stat-tile">
                <div class="tl-stat-val">{result['ensemble_agreement']:.1f}%</div>
                <div class="tl-stat-lbl">Model Agreement</div>
            </div>
            <div class="tl-stat-tile">
                <div class="tl-stat-val">{result['journalistic_score']:.0f}/100</div>
                <div class="tl-stat-lbl">Journalistic Tone</div>
            </div>
            <div class="tl-stat-tile">
                <div class="tl-stat-val">{result['sensational_level']} ({result['sensational_score']:.0f}%)</div>
                <div class="tl-stat-lbl">Sensational Risk</div>
            </div>
        </div>
        <div class="tl-stats-grid">
            <div class="tl-stat-tile">
                <div class="tl-stat-val">{result['word_count']}</div>
                <div class="tl-stat-lbl">Words</div>
            </div>
            <div class="tl-stat-tile">
                <div class="tl-stat-val">{result['sentence_count']}</div>
                <div class="tl-stat-lbl">Sentences</div>
            </div>
            <div class="tl-stat-tile">
                <div class="tl-stat-val">{result['char_count']}</div>
                <div class="tl-stat-lbl">Characters</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Feedback & Review section
    st.markdown(
        """
        <div class="tl-card" style="padding:1.1rem 1.25rem; margin-bottom:0.5rem;">
            <div class="tl-panel-title" style="font-size:0.96rem;">Submit Your Review</div>
            <div class="tl-panel-sub" style="margin-bottom:0.4rem;">
                Was this prediction accurate? Confirm whether this article is actually Real or Fake to train and refine TruthLens AI.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.text_input(
        "Optional review note",
        key="feedback_note",
        placeholder="Optional review note (e.g. verified source or known hoax)...",
        label_visibility="collapsed",
    )

    fb1, fb2 = st.columns(2)
    with fb1:
        st.button(
            "✅ Confirm: Real News",
            type="secondary",
            use_container_width=True,
            on_click=on_submit_feedback,
            args=(1,),
        )
    with fb2:
        st.button(
            "🚩 Mark: Fake News",
            type="secondary",
            use_container_width=True,
            on_click=on_submit_feedback,
            args=(0,),
        )

    if st.session_state.get("feedback_banner"):
        st.success(st.session_state["feedback_banner"])


def main() -> None:
    inject_styles()
    init_state()
    artifacts = get_model(st.session_state["feedback_version"])
    render_sidebar(artifacts)

    st.markdown(
        """
        <div class="tl-hero">
            <div class="tl-hero-eyebrow">NLP Ensemble • Image OCR • Adaptive Feedback</div>
            <h1>
                <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="#60a5fa" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                    <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
                    <path d="m9 12 2 2 4-4"/>
                </svg>
                <span>Truth<span class="tl-accent">Lens AI</span></span>
            </h1>
            <p>
                Verify news headlines, full articles, or uploaded article screenshots with a calibrated
                ensemble model that improves continuously from your feedback.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left_col, right_col = st.columns([1.25, 1.05], gap="large")

    with left_col:
        st.markdown('<div class="tl-panel-title">Article Input</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="tl-panel-sub">Paste article text directly or upload an image/screenshot of a news story.</div>',
            unsafe_allow_html=True,
        )

        tab_text, tab_image = st.tabs(["📝 Paste Article Text", "🖼️ Upload Article Image"])

        with tab_text:
            st.text_area(
                "News article input",
                key="news_input",
                height=255,
                placeholder=(
                    "Paste your news headline or article here...\n\n"
                    "Example: The central bank announced on Wednesday that benchmark "
                    "interest rates would remain unchanged at 4.25 percent..."
                ),
                label_visibility="collapsed",
            )

            st.button(
                "🔍 Analyze Article",
                type="primary",
                use_container_width=True,
                on_click=on_analyze,
                args=(artifacts,),
            )

            s1, s2, s3 = st.columns([1.25, 1.25, 0.8])
            with s1:
                st.button(
                    "Real Sample",
                    type="secondary",
                    use_container_width=True,
                    on_click=on_load_sample,
                    args=("real", artifacts),
                )
            with s2:
                st.button(
                    "Fake Sample",
                    type="secondary",
                    use_container_width=True,
                    on_click=on_load_sample,
                    args=("fake", artifacts),
                )
            with s3:
                st.button(
                    "Clear",
                    type="secondary",
                    use_container_width=True,
                    on_click=on_clear,
                )

            warning_info = st.session_state.get("input_warning")
            if warning_info:
                level, msg = warning_info
                if level == "error":
                    st.error(msg)
                else:
                    st.warning(msg)

        with tab_image:
            uploaded = st.file_uploader(
                "Upload news article image or screenshot",
                type=["png", "jpg", "jpeg", "webp", "bmp"],
                key="article_image_uploader",
            )
            if uploaded is not None:
                st.image(uploaded, caption=f"Uploaded: {uploaded.name}", use_container_width=True)
                if st.button("🔍 Extract & Analyze Image", type="primary", use_container_width=True):
                    with st.spinner("Reading text from image..."):
                        try:
                            ocr_res = extract_text_from_image(uploaded.getvalue())
                            st.session_state["ocr_preview_text"] = ocr_res.text
                            st.session_state["ocr_engine_label"] = (
                                f"{ocr_res.engine} • {ocr_res.width}×{ocr_res.height}px"
                            )
                            record_prediction(artifacts, ocr_res.text, source="image")
                            st.rerun()
                        except Exception as exc:
                            st.session_state["image_warning"] = (
                                "error",
                                f"Could not read text from this image: {exc}",
                            )

            if st.session_state.get("ocr_preview_text"):
                st.caption(f"Extracted Text ({st.session_state.get('ocr_engine_label', 'OCR')})")
                st.info(st.session_state["ocr_preview_text"])

            img_warn = st.session_state.get("image_warning")
            if img_warn:
                level, msg = img_warn
                if level == "error":
                    st.error(msg)
                else:
                    st.warning(msg)

        # Show latest saved reviews summary at bottom left if any exist
        recent_reviews = load_feedback()
        if recent_reviews:
            with st.expander(f"📋 Saved User Reviews ({len(recent_reviews)})", expanded=False):
                for rev in recent_reviews[:5]:
                    lbl = "Real" if rev.get("user_label") == 1 else "Fake"
                    status = "Matched" if rev.get("is_correct") else "Corrected"
                    note = f" — _{rev['review_note']}_" if rev.get("review_note") else ""
                    snippet = str(rev.get("text", ""))
                    snippet = snippet if len(snippet) <= 95 else f"{snippet[:92]}..."
                    st.markdown(f"- **{lbl}** ({status}): {snippet}{note}")

    with right_col:
        st.markdown('<div class="tl-panel-title">Prediction & Task Metrics</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="tl-panel-sub">Live confidence, ensemble agreement, and credibility signals updated per task.</div>',
            unsafe_allow_html=True,
        )
        render_result_panel(st.session_state["latest_result"], artifacts)


if __name__ == "__main__":
    main()
