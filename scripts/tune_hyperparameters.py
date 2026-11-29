"""
Small, transparent hyperparameter search for the BiGRU model.

* Uses ONLY the official training split (80% train / 20% validation).
* The official test split is never loaded here, so it cannot influence
  model selection.
* Each configuration is trained with EarlyStopping on validation loss and the
  best validation accuracy / loss / AUC is appended to
  reports/tuning_results.csv.

Usage (from the project root):
    python scripts/tune_hyperparameters.py            # run all configs
    python scripts/tune_hyperparameters.py --only A B # run selected configs
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import keras  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from src import config  # noqa: E402
from src.model import build_bigru_model  # noqa: E402
from src.preprocessing import build_vectorizer, load_imdb_split  # noqa: E402

# Candidate configurations. "A" is the initial configuration from the brief.
CONFIGS = {
    "A": dict(seq_len=400, vocab=20_000, emb=128, gru=64, dropout=0.3, pooling="last", sdrop=0.0, lr=1e-3),
    "B": dict(seq_len=400, vocab=20_000, emb=128, gru=64, dropout=0.3, pooling="maxavg", sdrop=0.2, lr=1e-3),
    "C": dict(seq_len=400, vocab=30_000, emb=128, gru=64, dropout=0.4, pooling="maxavg", sdrop=0.3, lr=1e-3),
    "D": dict(seq_len=600, vocab=20_000, emb=128, gru=64, dropout=0.3, pooling="maxavg", sdrop=0.2, lr=1e-3),
    "E": dict(seq_len=400, vocab=20_000, emb=64, gru=64, dropout=0.4, pooling="maxavg", sdrop=0.3, lr=5e-4),
}

RESULTS_PATH = config.REPORTS_DIR / "tuning_results.csv"


def make_dataset(vectorizer, texts, labels, shuffle):
    ds = tf.data.Dataset.from_tensor_slices((texts, labels.astype("float32")))
    if shuffle:
        ds = ds.shuffle(len(texts), seed=config.SEED)
    ds = ds.batch(config.BATCH_SIZE)
    ds = ds.map(lambda x, y: (vectorizer(x), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def run(name: str, cfg: dict, train_df, val_df, max_epochs: int) -> dict:
    keras.utils.set_random_seed(config.SEED)
    vectorizer = build_vectorizer(max_tokens=cfg["vocab"], sequence_length=cfg["seq_len"])
    vectorizer.adapt(train_df["review"].values, batch_size=512)

    train_ds = make_dataset(vectorizer, train_df["review"].values, train_df["sentiment"].values, True)
    val_ds = make_dataset(vectorizer, val_df["review"].values, val_df["sentiment"].values, False)

    model = build_bigru_model(
        sequence_length=cfg["seq_len"], vocab_size=cfg["vocab"], embedding_dim=cfg["emb"],
        gru_units=cfg["gru"], dropout=cfg["dropout"], pooling=cfg["pooling"],
        spatial_dropout=cfg["sdrop"], learning_rate=cfg.get("lr", config.LEARNING_RATE),
    )
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1, min_lr=1e-5),
    ]
    start = time.time()
    hist = model.fit(train_ds, validation_data=val_ds, epochs=max_epochs,
                     callbacks=callbacks, verbose=2).history
    best = int(np.argmin(hist["val_loss"]))
    return {
        "config": name, **cfg,
        "best_epoch": best + 1,
        "epochs_run": len(hist["val_loss"]),
        "val_loss": round(hist["val_loss"][best], 4),
        "val_accuracy": round(hist["val_accuracy"][best], 4),
        "val_auc": round(hist["val_auc"][best], 4),
        "minutes": round((time.time() - start) / 60, 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=list(CONFIGS))
    parser.add_argument("--epochs", type=int, default=6)
    args = parser.parse_args()

    full_train = load_imdb_split("train")
    train_df, val_df = train_test_split(
        full_train, test_size=config.VALIDATION_SIZE,
        stratify=full_train["sentiment"], random_state=config.SEED,
    )
    print(f"train={len(train_df)}  validation={len(val_df)}  (test set not used)")

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    for name in args.only:
        print(f"\n=== Config {name}: {CONFIGS[name]} ===", flush=True)
        row = run(name, CONFIGS[name], train_df, val_df, args.epochs)
        print(row, flush=True)
        write_header = not RESULTS_PATH.exists()
        with RESULTS_PATH.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if write_header:
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    main()
