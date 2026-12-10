"""Persistent feedback storage so user reviews continuously improve model predictions."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

FEEDBACK_FILE = Path(__file__).resolve().parent / "data" / "feedback_store.json"


def load_feedback(path: Path = FEEDBACK_FILE) -> List[Dict[str, object]]:
    """Load saved user review records from disk."""
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def _write_feedback(entries: List[Dict[str, object]], path: Path = FEEDBACK_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")


def save_feedback_entry(
    text: str,
    predicted_label: Optional[int],
    user_label: int,
    review_note: str = "",
    source: str = "text",
    path: Path = FEEDBACK_FILE,
) -> Dict[str, object]:
    """Save or update a user review for an analyzed article or image."""
    cleaned_text = text.strip()
    entries = load_feedback(path)
    is_correct = predicted_label == user_label if predicted_label is not None else False

    record: Dict[str, object] = {
        "text": cleaned_text,
        "predicted_label": predicted_label,
        "user_label": int(user_label),
        "is_correct": bool(is_correct),
        "review_note": review_note.strip(),
        "source": source,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    # Replace any prior review for the exact same text to avoid duplicates
    entries = [item for item in entries if str(item.get("text", "")).strip() != cleaned_text]
    entries.insert(0, record)
    _write_feedback(entries, path)
    return record


def get_feedback_training_pairs(path: Path = FEEDBACK_FILE) -> List[Tuple[str, int]]:
    """Return (text, user_label) pairs ready to append to the training corpus."""
    pairs: List[Tuple[str, int]] = []
    for item in load_feedback(path):
        text = str(item.get("text", "")).strip()
        label = item.get("user_label")
        if text and label in (0, 1):
            pairs.append((text, int(label)))
    return pairs


def get_feedback_stats(path: Path = FEEDBACK_FILE) -> Dict[str, object]:
    """Compute live review statistics across all user-verified tasks."""
    entries = load_feedback(path)
    total = len(entries)
    if total == 0:
        return {
            "total_reviews": 0,
            "correct_count": 0,
            "review_accuracy": None,
            "real_reviews": 0,
            "fake_reviews": 0,
        }

    correct = sum(1 for item in entries if item.get("is_correct"))
    real_reviews = sum(1 for item in entries if item.get("user_label") == 1)
    fake_reviews = sum(1 for item in entries if item.get("user_label") == 0)

    return {
        "total_reviews": total,
        "correct_count": correct,
        "review_accuracy": (correct / total) * 100.0,
        "real_reviews": real_reviews,
        "fake_reviews": fake_reviews,
    }


def clear_feedback(path: Path = FEEDBACK_FILE) -> None:
    """Remove all stored feedback records."""
    if path.exists():
        path.unlink()
