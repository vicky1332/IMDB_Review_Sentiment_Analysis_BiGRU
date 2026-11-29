"""
Model definitions: a custom Bidirectional GRU with a trainable Embedding layer.

No pretrained embeddings or pretrained weights are used anywhere: the
Embedding matrix starts from random values and is learned from the IMDb
training reviews by backpropagation.
"""

from __future__ import annotations

import keras
from keras import layers, ops

from src import config


@keras.saving.register_keras_serializable(package="imdb_bigru", name="MaskedGlobalMaxPooling1D")
class MaskedGlobalMaxPooling1D(layers.Layer):
    """Global max pooling over time that ignores padded time steps.

    Keras' built-in GlobalMaxPooling1D discards the padding mask, so padded
    positions (output 0) can win the max. This version only looks at real
    tokens. A completely empty sequence returns zeros.
    """

    def call(self, inputs, mask=None):
        if mask is None:
            return ops.max(inputs, axis=1)
        mask = ops.expand_dims(ops.cast(mask, "bool"), -1)            # (B, T, 1)
        very_negative = ops.full_like(inputs, -1e9)
        pooled = ops.max(ops.where(mask, inputs, very_negative), axis=1)
        has_tokens = ops.any(mask, axis=1)                            # (B, 1)
        return ops.where(has_tokens, pooled, ops.zeros_like(pooled))

    def compute_mask(self, inputs, mask=None):
        return None

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[2])


def build_bigru_model(
    sequence_length: int,
    vocab_size: int = config.VOCAB_SIZE,
    embedding_dim: int = config.EMBEDDING_DIM,
    gru_units: int = config.GRU_UNITS,
    dropout: float = config.DROPOUT,
    dense_units: int = config.DENSE_UNITS,
    pooling: str = "last",
    spatial_dropout: float = 0.0,
    learning_rate: float = config.LEARNING_RATE,
    embedding_l2: float = 0.0,
    weight_decay: float = 0.0,
) -> keras.Model:
    """Build and compile the BiGRU classifier (integer sequences -> score).

    Architecture:
        Input (token ids) -> Embedding (trainable, mask_zero=True)
        -> [optional SpatialDropout1D]
        -> Bidirectional(GRU)
        -> [optional global max + average pooling over time]
        -> Dropout -> Dense(ReLU) -> Dropout -> Dense(1, sigmoid)

    pooling:
        "last"    - use the final hidden state of each GRU direction
        "maxavg"  - use all time steps; concatenate global max and global
                    average pooling of the BiGRU outputs
    """
    if pooling not in {"last", "maxavg"}:
        raise ValueError("pooling must be 'last' or 'maxavg'")

    inputs = keras.Input(shape=(sequence_length,), dtype="int64", name="token_ids")

    # Trainable embedding learned from scratch. mask_zero=True tells the
    # following layers to ignore the padding index 0.
    emb_reg = keras.regularizers.l2(embedding_l2) if embedding_l2 > 0 else None
    x = layers.Embedding(
        input_dim=vocab_size,
        output_dim=embedding_dim,
        mask_zero=True,
        embeddings_regularizer=emb_reg,
        name="embedding",
    )(inputs)

    if spatial_dropout > 0:
        x = layers.SpatialDropout1D(spatial_dropout, name="spatial_dropout")(x)

    return_sequences = pooling == "maxavg"
    x = layers.Bidirectional(
        layers.GRU(gru_units, return_sequences=return_sequences),
        merge_mode="concat",
        name="bidirectional_gru",
    )(x)

    if return_sequences:
        max_pool = MaskedGlobalMaxPooling1D(name="global_max_pool")(x)
        avg_pool = layers.GlobalAveragePooling1D(name="global_avg_pool")(x)
        x = layers.Concatenate(name="pool_concat")([max_pool, avg_pool])

    x = layers.Dropout(dropout, name="dropout")(x)
    x = layers.Dense(dense_units, activation="relu", name="dense_relu")(x)
    x = layers.Dropout(dropout, name="dropout_dense")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="sentiment")(x)

    optimizer = (
        keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=weight_decay)
        if weight_decay > 0
        else keras.optimizers.Adam(learning_rate=learning_rate)
    )
    model = keras.Model(inputs, outputs, name="bigru_sentiment")
    model.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )
    return model


def build_end_to_end_model(
    vectorizer: keras.layers.TextVectorization,
    trained_model: keras.Model,
) -> keras.Model:
    """Wrap the fitted vectorizer and the trained BiGRU into one model.

    The resulting model accepts raw review strings, so inference needs no
    separate preprocessing code and is always consistent with training.
    """
    raw_text = keras.Input(shape=(1,), dtype="string", name="review_text")
    token_ids = vectorizer(raw_text)
    score = trained_model(token_ids)
    return keras.Model(raw_text, score, name="imdb_bigru_end_to_end")
