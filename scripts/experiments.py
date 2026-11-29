"""
Improvement experiments for the BiGRU (validation data only).

The official test split is NEVER loaded in this script. Every configuration
is trained on 80% of the official training split and judged on the other
20% (validation). Results go to reports/experiments.csv, including the
train-vs-validation accuracy gap as an over-fitting indicator.

Usage (from the project root):
    python scripts/experiments.py --only H1 H2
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
from keras import layers  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from src import config  # noqa: E402
from src.preprocessing import HeadTailCrop, build_vectorizer, load_imdb_split  # noqa: E402

BASE = dict(vocab=20_000, crop="head_tail", head=150, tail=350, emb=64, gru=64,
            sdrop=0.4, drop=0.5, dense=64, lr=1e-3, batch=64, l2=0.0, conv=0)

CONFIGS = {
    # Reproduces the previous (Antigravity) setup: plain truncation at 500.
    "P0": {**BASE, "vocab": 25_000, "crop": "post", "emb": 128, "sdrop": 0.4, "drop": 0.4, "lr": 5e-4},
    # Head+tail truncation, smaller embedding, stronger dropout.
    "H1": {**BASE},
    # As H1 but even smaller embedding (fewer parameters to memorise with).
    "H2": {**BASE, "emb": 32},
    # As H1 but larger batch and lower LR (smoother optimisation).
    "H3": {**BASE, "batch": 128, "lr": 7e-4},
    # As H1 with a longer window (more of each review is read).
    "H4": {**BASE, "head": 200, "tail": 400},
    # As H1 with a smaller vocabulary (rare words -> OOV, less memorisation).
    "H5": {**BASE, "vocab": 12_000},
}

RESULTS_PATH = config.REPORTS_DIR / "experiments_runs.csv"
CACHE_DIR = config.DATA_DIR / "cache"
SCORES_DIR = config.REPORTS_DIR / "val_scores"


def vectorize(cfg, train_texts, val_texts):
    """Fit the vocabulary on the training subset only, then encode both sets."""
    length = None if cfg["crop"] == "head_tail" else cfg["head"] + cfg["tail"]
    key = f"v{cfg['vocab']}_{cfg['crop']}_{cfg['head']}_{cfg['tail']}"
    cache = CACHE_DIR / f"{key}.npz"
    if cache.exists():
        d = np.load(cache)
        return d["x_train"], d["x_val"]

    vectorizer = build_vectorizer(max_tokens=cfg["vocab"], sequence_length=length)
    vectorizer.adapt(train_texts, batch_size=512)
    crop = HeadTailCrop(cfg["head"], cfg["tail"]) if length is None else None

    def encode(texts):
        out = []
        for i in range(0, len(texts), 512):
            ids = vectorizer(tf.constant(texts[i:i + 512]))
            if crop is not None:
                ids = crop(ids)
            out.append(ids.numpy().astype("int32"))
        return np.concatenate(out)

    x_train, x_val = encode(train_texts), encode(val_texts)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, x_train=x_train, x_val=x_val)
    return x_train, x_val


def build(cfg, seq_len):
    reg = keras.regularizers.l2(cfg["l2"]) if cfg["l2"] else None
    inputs = keras.Input(shape=(seq_len,), dtype="int32")
    x = layers.Embedding(cfg["vocab"], cfg["emb"], mask_zero=True, embeddings_regularizer=reg)(inputs)
    x = layers.SpatialDropout1D(cfg["sdrop"])(x)
    x = layers.Bidirectional(layers.GRU(cfg["gru"], return_sequences=True))(x)
    x = layers.Concatenate()([layers.GlobalMaxPooling1D()(x), layers.GlobalAveragePooling1D()(x)])
    x = layers.Dropout(cfg["drop"])(x)
    x = layers.Dense(cfg["dense"], activation="relu")(x)
    x = layers.Dropout(cfg["drop"])(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(cfg["lr"]), loss="binary_crossentropy",
                  metrics=["accuracy"])
    return model


def run(name, cfg, train_df, val_df, max_epochs, seed=config.SEED):
    keras.utils.set_random_seed(seed)
    x_train, x_val = vectorize(cfg, train_df["review"].values, val_df["review"].values)
    y_train = train_df["sentiment"].values.astype("float32")
    y_val = val_df["sentiment"].values.astype("float32")

    model = build(cfg, x_train.shape[1])
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1, min_lr=1e-5),
    ]
    start = time.time()
    hist = model.fit(x_train, y_train, validation_data=(x_val, y_val), epochs=max_epochs,
                     batch_size=cfg["batch"], callbacks=callbacks, verbose=2).history
    best = int(np.argmin(hist["val_loss"]))
    # Accuracy of the restored best weights on the training subset (no dropout).
    train_eval_acc = model.evaluate(x_train, y_train, batch_size=256, verbose=0)[1]
    # Keep validation scores so runs can be ensembled afterwards (still validation only).
    SCORES_DIR.mkdir(parents=True, exist_ok=True)
    np.save(SCORES_DIR / f"{name}_seed{seed}.npy", model.predict(x_val, batch_size=512, verbose=0).ravel())
    return {
        "config": name, "seed": seed, **cfg, "seq_len": x_train.shape[1],
        "best_epoch": best + 1, "epochs_run": len(hist["val_loss"]),
        "val_loss": round(hist["val_loss"][best], 4),
        "val_accuracy": round(hist["val_accuracy"][best], 4),
        "train_accuracy": round(train_eval_acc, 4),
        "gap_pp": round((train_eval_acc - hist["val_accuracy"][best]) * 100, 2),
        "val_acc_by_epoch": " ".join(f"{a:.4f}" for a in hist["val_accuracy"]),
        "minutes": round((time.time() - start) / 60, 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=list(CONFIGS))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seeds", nargs="*", type=int, default=[config.SEED])
    args = parser.parse_args()

    full_train = load_imdb_split("train")
    train_df, val_df = train_test_split(full_train, test_size=config.VALIDATION_SIZE,
                                        stratify=full_train["sentiment"], random_state=config.SEED)
    print(f"train={len(train_df)} validation={len(val_df)} (official test set not loaded)", flush=True)

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    for name in args.only:
        for seed in args.seeds:
            print(f"\n=== {name} seed={seed}: {CONFIGS[name]} ===", flush=True)
            row = run(name, CONFIGS[name], train_df, val_df, args.epochs, seed)
            print("RESULT", row, flush=True)
            new_file = not RESULTS_PATH.exists()
            with RESULTS_PATH.open("a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(row))
                if new_file:
                    writer.writeheader()
                writer.writerow(row)


if __name__ == "__main__":
    main()
