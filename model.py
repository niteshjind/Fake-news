"""NLP feature engineering, ensemble model training, and prediction utilities for TruthLens AI."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MaxAbsScaler
from sklearn.svm import LinearSVC

from dataset import TRAINING_DATA


def clean_text(text: str) -> str:
    """Normalize text for lexical and character n-gram TF-IDF vectorization."""
    text = str(text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s']", " ", text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


class StylisticFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract non-negative linguistic and structural cues from raw article text."""

    _HEDGING_OR_UNVERIFIED = re.compile(
        r"\b(allegedly|supposedly|rumor|rumors|unconfirmed|unverified|secretly|"
        r"anonymous|unnamed|shocking|bombshell|miracle|banned|leaked|suppressed|"
        r"hoax|forbidden|conspiracy|exposed|mainstream media)\b",
        re.IGNORECASE,
    )
    _ATTRIBUTION_OR_DATA = re.compile(
        r"\b(according to|announced|reported|confirmed|published|study|data|"
        r"percent|quarter|fiscal|officials|regulators|researchers|committee|"
        r"department|ministry|court|survey|trial)\b",
        re.IGNORECASE,
    )

    def fit(self, X, y=None):
        return self

    def transform(self, X) -> np.ndarray:
        features: List[List[float]] = []
        for raw in X:
            text = str(raw)
            length = max(len(text), 1)
            words = re.findall(r"\b\w+\b", text)
            word_count = max(len(words), 1)

            exclamations = text.count("!")
            multi_exclamations = len(re.findall(r"!{2,}", text))
            questions = text.count("?")
            uppercase_chars = sum(1 for c in text if c.isupper())
            all_caps_words = sum(1 for w in words if len(w) >= 3 and w.isupper())
            numeric_tokens = len(re.findall(r"\b\d+(?:\.\d+)?%?\b", text))
            currency_or_pct = len(re.findall(r"[$€£%]", text))
            avg_word_len = sum(len(w) for w in words) / word_count
            unverified_hits = len(self._HEDGING_OR_UNVERIFIED.findall(text))
            attribution_hits = len(self._ATTRIBUTION_OR_DATA.findall(text))

            features.append(
                [
                    exclamations / length * 100.0,
                    float(multi_exclamations > 0),
                    questions / length * 100.0,
                    uppercase_chars / length,
                    all_caps_words / word_count,
                    numeric_tokens / word_count,
                    currency_or_pct / word_count,
                    avg_word_len / 10.0,
                    unverified_hits / word_count,
                    attribution_hits / word_count,
                ]
            )
        return np.asarray(features, dtype=np.float64)


def build_pipeline() -> Pipeline:
    """Create the hybrid TF-IDF + stylistic ensemble classification pipeline."""
    features = FeatureUnion(
        transformer_list=[
            (
                "word_tfidf",
                TfidfVectorizer(
                    preprocessor=clean_text,
                    ngram_range=(1, 2),
                    min_df=1,
                    max_df=0.95,
                    sublinear_tf=True,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    preprocessor=clean_text,
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            (
                "stylistic",
                Pipeline(
                    [
                        ("extract", StylisticFeatureExtractor()),
                        ("scale", MaxAbsScaler()),
                    ]
                ),
            ),
        ],
        transformer_weights={
            "word_tfidf": 1.0,
            "char_tfidf": 0.75,
            "stylistic": 0.9,
        },
    )

    ensemble = VotingClassifier(
        estimators=[
            (
                "lr",
                LogisticRegression(
                    C=3.0,
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
            (
                "cnb",
                ComplementNB(alpha=0.5),
            ),
            (
                "svc",
                CalibratedClassifierCV(
                    LinearSVC(C=1.0, class_weight="balanced", random_state=42),
                    cv=3,
                    method="sigmoid",
                ),
            ),
        ],
        voting="soft",
        weights=[2.0, 1.0, 2.0],
    )

    return Pipeline(
        [
            ("features", features),
            ("classifier", ensemble),
        ]
    )


@dataclass(frozen=True)
class ModelArtifacts:
    """Trained pipeline alongside cross-validation performance metrics."""

    pipeline: Pipeline
    cv_accuracy: float
    cv_f1: float
    cv_roc_auc: float
    dataset_size: int
    real_count: int
    fake_count: int
    feedback_count: int


def _merge_corpus(
    extra_samples: Optional[Sequence[Tuple[str, int]]] = None,
) -> tuple[List[str], np.ndarray, int]:
    """Merge base dataset with user-reviewed samples, giving newer reviews priority."""
    merged: Dict[str, int] = {text.strip(): label for text, label in TRAINING_DATA}
    added_feedback = 0
    if extra_samples:
        for text, label in extra_samples:
            cleaned = text.strip()
            if cleaned and label in (0, 1):
                merged[cleaned] = int(label)
                added_feedback += 1

    texts = list(merged.keys())
    labels = np.array(list(merged.values()), dtype=int)
    return texts, labels, added_feedback


def train_and_evaluate(
    extra_samples: Optional[Sequence[Tuple[str, int]]] = None,
) -> ModelArtifacts:
    """Evaluate the pipeline with 5-fold stratified CV, then fit on the full corpus."""
    texts, labels, feedback_count = _merge_corpus(extra_samples)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_results = cross_validate(
        build_pipeline(),
        texts,
        labels,
        cv=cv,
        scoring=("accuracy", "f1", "roc_auc"),
        n_jobs=1,
    )

    final_pipeline = build_pipeline()
    final_pipeline.fit(texts, labels)

    return ModelArtifacts(
        pipeline=final_pipeline,
        cv_accuracy=float(np.mean(cv_results["test_accuracy"])),
        cv_f1=float(np.mean(cv_results["test_f1"])),
        cv_roc_auc=float(np.mean(cv_results["test_roc_auc"])),
        dataset_size=len(texts),
        real_count=int(np.sum(labels == 1)),
        fake_count=int(np.sum(labels == 0)),
        feedback_count=feedback_count,
    )


def _compute_dynamic_signals(artifacts: ModelArtifacts, text: str) -> Dict[str, object]:
    """Compute per-article ensemble agreement and stylistic risk scores."""
    feature_union = artifacts.pipeline.named_steps["features"]
    classifier = artifacts.pipeline.named_steps["classifier"]

    X_vec = feature_union.transform([text])
    estimator_real_probs = [
        float(est.predict_proba(X_vec)[0][1]) for est in classifier.estimators_
    ]

    # Agreement across LR, ComplementNB, and Calibrated LinearSVC (100% = zero spread)
    spread = float(np.std(estimator_real_probs))
    ensemble_agreement = max(0.0, min(100.0, (1.0 - spread * 2.0) * 100.0))

    raw_style = StylisticFeatureExtractor().transform([text])[0]
    exclam_rate = raw_style[0]
    multi_exclam = raw_style[1]
    all_caps_ratio = raw_style[4]
    numeric_ratio = raw_style[5]
    unverified_ratio = raw_style[8]
    attribution_ratio = raw_style[9]

    sensational_score = min(
        100.0,
        exclam_rate * 12.0
        + multi_exclam * 22.0
        + all_caps_ratio * 140.0
        + unverified_ratio * 320.0,
    )
    if sensational_score >= 55.0:
        sensational_level = "High"
    elif sensational_score >= 22.0:
        sensational_level = "Moderate"
    else:
        sensational_level = "Low"

    journalistic_score = min(
        100.0,
        35.0 + attribution_ratio * 320.0 + numeric_ratio * 180.0 - sensational_score * 0.45,
    )
    journalistic_score = max(5.0, journalistic_score)

    return {
        "ensemble_agreement": ensemble_agreement,
        "sensational_score": sensational_score,
        "sensational_level": sensational_level,
        "journalistic_score": journalistic_score,
    }


def predict_news(artifacts: ModelArtifacts, text: str) -> Dict[str, object]:
    """Predict whether a news text resembles real or fake news with calibrated confidence."""
    probabilities = artifacts.pipeline.predict_proba([text])[0]
    fake_prob = float(probabilities[0]) * 100.0
    real_prob = float(probabilities[1]) * 100.0

    if real_prob >= 62.0:
        verdict = "LIKELY REAL"
        predicted_label: Optional[int] = 1
        tone = "real"
        confidence = real_prob
        summary = (
            "The article's structure, attribution style, and phrasing closely align "
            "with verified journalistic reporting patterns."
        )
    elif fake_prob >= 62.0:
        verdict = "LIKELY FAKE"
        predicted_label = 0
        tone = "fake"
        confidence = fake_prob
        summary = (
            "The article exhibits linguistic and structural patterns commonly found "
            "in fabricated, clickbait, or unverified claims."
        )
    else:
        verdict = "UNCERTAIN"
        predicted_label = None
        tone = "uncertain"
        confidence = max(real_prob, fake_prob)
        summary = (
            "Signals are mixed between factual reporting and speculative phrasing. "
            "Consider reviewing primary sources before drawing conclusions."
        )

    words = text.split()
    sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    dynamic = _compute_dynamic_signals(artifacts, text)

    return {
        "verdict": verdict,
        "predicted_label": predicted_label,
        "tone": tone,
        "confidence": confidence,
        "real_percent": real_prob,
        "fake_percent": fake_prob,
        "summary": summary,
        "word_count": len(words),
        "char_count": len(text),
        "sentence_count": len(sentences),
        **dynamic,
    }
