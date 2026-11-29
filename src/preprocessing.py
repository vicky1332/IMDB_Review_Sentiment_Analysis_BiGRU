"""
Data loading and text preprocessing.

The same `custom_standardization` function is used during training and inside
the saved end-to-end Keras model, so raw reviews at inference time go through
exactly the same cleaning steps as the training reviews.
"""

from __future__ import annotations

import json
import re
import tarfile
import urllib.request
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import tensorflow as tf

from src import config

# ---------------------------------------------------------------------------
# 1. Dataset loading
# ---------------------------------------------------------------------------

def download_imdb(archive_path: Path = config.DATASET_ARCHIVE) -> Path:
    """Download the official IMDb archive (aclImdb_v1.tar.gz, ~84 MB) once."""
    archive_path = Path(archive_path)
    if not archive_path.exists():
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading IMDb dataset from {config.DATASET_URL} ...")
        urllib.request.urlretrieve(config.DATASET_URL, archive_path)
    return archive_path


def _read_splits_from_archive(archive_path: Path) -> dict[str, pd.DataFrame]:
    """Stream the labelled train/test reviews straight out of the .tar.gz.

    Reading one archive is much faster than opening 50,000 small text files.
    The unlabelled ("unsup") reviews are skipped.
    """
    pattern = re.compile(r"^aclImdb/(train|test)/(pos|neg)/([^/]+)\.txt$")
    rows = {"train": [], "test": []}
    with tarfile.open(archive_path, "r:gz") as tar:
        for member in tar:
            match = pattern.match(member.name)
            if not (member.isfile() and match):
                continue
            split, label_name, file_id = match.groups()
            text = tar.extractfile(member).read().decode("utf-8")
            rows[split].append((label_name, file_id, text))

    frames = {}
    for split, items in rows.items():
        items.sort(key=lambda r: (r[0], r[1]))          # deterministic order
        frames[split] = pd.DataFrame({
            "review": [r[2] for r in items],
            "sentiment": [1 if r[0] == "pos" else 0 for r in items],
        })
    return frames


def load_imdb_split(split: str, data_dir: Path = config.DATA_DIR) -> pd.DataFrame:
    """Load the official `train` or `test` split into a DataFrame.

    Columns: `review` (raw text) and `sentiment` (1 = positive, 0 = negative).
    The first call downloads/reads the official archive and caches both splits
    as CSV files in `data/` so later calls take a second or two.
    """
    if split not in {"train", "test"}:
        raise ValueError("split must be 'train' or 'test'")
    data_dir = Path(data_dir)
    cache = data_dir / f"imdb_{split}.csv"
    if not cache.exists():
        archive = download_imdb(data_dir / "raw" / "aclImdb_v1.tar.gz")
        for name, frame in _read_splits_from_archive(archive).items():
            frame.to_csv(data_dir / f"imdb_{name}.csv", index=False, encoding="utf-8")
    return pd.read_csv(cache, encoding="utf-8", keep_default_na=False)


# ---------------------------------------------------------------------------
# 2. Text cleaning
# ---------------------------------------------------------------------------
# Cleaning steps (identical in the TensorFlow and plain-Python versions):
#   1. lowercase
#   2. remove HTML tags such as <br />
#   3. expand the negation "n't" -> " not"  (don't -> do not, isn't -> is not)
#   4. keep "!" and "?" as separate tokens (they carry emotion)
#   5. remove every other character except letters, digits and spaces
#   6. collapse repeated whitespace
# Stop words are NOT removed, so "not", "never", "no" and "but" survive.

_HTML_TAG = r"<[^>]+>"
_NEGATION = r"n't\b"
_PUNCT_KEEP = r"([!?])"
_NON_ALNUM = r"[^a-z0-9!? ]"
_MULTI_SPACE = r"\s+"


@keras.saving.register_keras_serializable(package="imdb_bigru", name="custom_standardization")
def custom_standardization(text: tf.Tensor) -> tf.Tensor:
    """TensorFlow text cleaning used inside the TextVectorization layer."""
    text = tf.strings.lower(text)
    text = tf.strings.regex_replace(text, _HTML_TAG, " ")
    text = tf.strings.regex_replace(text, _NEGATION, " not")
    text = tf.strings.regex_replace(text, _PUNCT_KEEP, r" \1 ")
    text = tf.strings.regex_replace(text, r"\s", " ")
    text = tf.strings.regex_replace(text, _NON_ALNUM, "")
    text = tf.strings.regex_replace(text, _MULTI_SPACE, " ")
    return tf.strings.strip(text)


def clean_text(text: str) -> str:
    """Plain-Python version of `custom_standardization` (for EDA and tests)."""
    text = text.lower()
    text = re.sub(_HTML_TAG, " ", text)
    text = re.sub(_NEGATION, " not", text)
    text = re.sub(_PUNCT_KEEP, r" \1 ", text)
    text = re.sub(r"\s", " ", text)
    text = re.sub(_NON_ALNUM, "", text)
    text = re.sub(_MULTI_SPACE, " ", text)
    return text.strip()


# ---------------------------------------------------------------------------
# 3. Tokenization / vectorization
# ---------------------------------------------------------------------------

def build_vectorizer(
    max_tokens: int = config.VOCAB_SIZE,
    sequence_length: int | None = 400,
) -> keras.layers.TextVectorization:
    """Create (but do not yet fit) the TextVectorization layer.

    * index 0 is reserved for padding, index 1 for out-of-vocabulary words
    * every review becomes exactly `sequence_length` integers: shorter reviews
      are padded with 0 at the end, longer reviews are truncated
    """
    return keras.layers.TextVectorization(
        max_tokens=max_tokens,
        standardize=custom_standardization,
        split="whitespace",
        output_mode="int",
        output_sequence_length=sequence_length,
        name="text_vectorization",
    )


def save_vectorizer_artifacts(
    vectorizer: keras.layers.TextVectorization,
    config_path: Path = config.VECTORIZER_CONFIG_PATH,
    vocab_path: Path = config.VOCABULARY_PATH,
) -> None:
    """Save the vectorizer settings (JSON) and vocabulary (one token per line).

    The vectorizer itself is also embedded in the saved .keras model; these
    files are a transparent, human-readable copy of the same configuration.
    """
    vocab = vectorizer.get_vocabulary()
    cfg = vectorizer.get_config()
    readable = {
        "max_tokens": cfg["max_tokens"],
        "output_sequence_length": cfg["output_sequence_length"],
        "output_mode": cfg["output_mode"],
        "split": cfg["split"],
        "standardize": "src.preprocessing.custom_standardization",
        "standardization_steps": [
            "lowercase",
            "remove HTML tags (e.g. <br />)",
            "expand n't -> ' not'",
            "separate '!' and '?' as tokens",
            "remove all other non-alphanumeric characters",
            "collapse whitespace",
        ],
        "padding": "post (index 0)",
        "truncation": "post (keep the first output_sequence_length tokens)",
        "oov_token_index": 1,
        "vocabulary_size": len(vocab),
        "fitted_on": "IMDb training subset only (validation and test excluded)",
    }
    Path(config_path).parent.mkdir(parents=True, exist_ok=True)
    Path(config_path).write_text(json.dumps(readable, indent=2), encoding="utf-8")
    Path(vocab_path).write_text("\n".join(vocab), encoding="utf-8")


@keras.saving.register_keras_serializable(package="imdb_bigru", name="HeadTailCrop")
class HeadTailCrop(keras.layers.Layer):
    """Keep the first `head` and the last `tail` tokens of long reviews.

    Plain truncation keeps only the beginning of a review and throws away its
    ending - but reviewers very often state their final verdict at the end
    ("Overall, a waste of time."). This layer keeps both ends.

    Input : int token ids, post-padded with 0 (any length).
    Output: exactly `head + tail` ids, still post-padded with 0.
            Reviews shorter than `head + tail` are left unchanged (padded).
    """

    def __init__(self, head: int, tail: int, **kwargs):
        super().__init__(**kwargs)
        self.head = int(head)
        self.tail = int(tail)

    def call(self, token_ids):
        token_ids = tf.cast(token_ids, tf.int64)
        total = self.head + self.tail
        # Real (non-padding) length of every review. OOV = 1, padding = 0.
        lengths = tf.reduce_sum(tf.cast(token_ids != 0, tf.int32), axis=1)
        # Make sure there are at least `total` columns to gather from.
        extra = tf.maximum(total - tf.shape(token_ids)[1], 0)
        token_ids = tf.pad(token_ids, [[0, 0], [0, extra]])

        positions = tf.range(total)[tf.newaxis, :]                 # (1, total)
        is_long = (lengths > total)[:, tf.newaxis]                  # (batch, 1)
        # For long reviews, positions >= head are shifted to the review's end.
        tail_positions = lengths[:, tf.newaxis] - total + positions
        index = tf.where(is_long & (positions >= self.head), tail_positions, positions)
        return tf.gather(token_ids, index, batch_dims=1)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], self.head + self.tail)

    def get_config(self):
        return {**super().get_config(), "head": self.head, "tail": self.tail}


def review_lengths(texts) -> np.ndarray:
    """Number of tokens per review after cleaning."""
    return np.array([len(clean_text(t).split()) for t in texts])
