"""
Inference utilities used by the notebook and the Streamlit app.

The saved model contains the TextVectorization layer, so raw review strings
can be passed directly. Importing `src.preprocessing` registers the custom
standardization function that Keras needs to deserialize the model.
"""

from __future__ import annotations

import json
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from src import config
from src import model as _model_layers  # noqa: F401  (registers MaskedGlobalMaxPooling1D)
from src import preprocessing  # noqa: F401  (registers custom_standardization, HeadTailCrop)


def load_sentiment_model(model_path: Path = config.MODEL_PATH) -> keras.Model:
    """Load the end-to-end BiGRU model (raw text in, sigmoid score out)."""
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    return keras.models.load_model(model_path, compile=False)


def load_metrics(metrics_path: Path = config.METRICS_PATH) -> dict | None:
    """Load the saved evaluation results (written by the notebook)."""
    metrics_path = Path(metrics_path)
    if not metrics_path.exists():
        return None
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def predict_scores(model: keras.Model, reviews) -> np.ndarray:
    """Return the sigmoid model score for each review (higher = more positive)."""
    if isinstance(reviews, str):
        reviews = [reviews]
    reviews = [str(r) for r in reviews]
    batch = tf.constant(reviews, dtype=tf.string)[:, tf.newaxis]
    return model.predict(batch, verbose=0).ravel()


def predict_sentiment(
    model: keras.Model,
    review: str,
    threshold: float = config.DECISION_THRESHOLD,
) -> dict:
    """Classify a single raw review as Positive or Negative.

    * `score` is the raw sigmoid output of the model in [0, 1]
      (higher = more positive; it is a model score, not a calibrated probability).
    * `label` is "Positive" if score >= threshold, otherwise "Negative".
    * `low_confidence` is True when the score is within
      `config.LOW_CONFIDENCE_MARGIN` of the threshold (the model is unsure).
    * Raises ValueError for empty input.
    """
    if review is None or not str(review).strip():
        raise ValueError("Review text is empty.")
    score = float(predict_scores(model, str(review).strip())[0])
    label = "Positive" if score >= threshold else "Negative"
    low_confidence = abs(score - threshold) < config.LOW_CONFIDENCE_MARGIN
    return {"label": label, "score": score, "threshold": threshold, "low_confidence": low_confidence}
