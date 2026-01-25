from __future__ import annotations

from typing import Dict

import tensorflow as tf

from .config import TrainingConfig


def _conv_block(x: tf.Tensor, filters: int, kernel_size: int, dropout: float) -> tf.Tensor:
    x = tf.keras.layers.Conv1D(
        filters=filters,
        kernel_size=kernel_size,
        padding="same",
        use_bias=False,
    )(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("gelu")(x)
    x = tf.keras.layers.SpatialDropout1D(dropout)(x)
    return x


def _positional_encoding(num_positions: int, embed_dim: int) -> tf.Tensor:
    positions = tf.range(start=0, limit=num_positions, delta=1)
    pos_embed = tf.keras.layers.Embedding(input_dim=num_positions, output_dim=embed_dim)(
        positions
    )
    pos_embed = tf.expand_dims(pos_embed, axis=0)
    return pos_embed


def _transformer_block(
    x: tf.Tensor,
    embed_dim: int,
    num_heads: int,
    ff_dim: int,
    dropout: float,
) -> tf.Tensor:
    attention = tf.keras.layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=embed_dim // num_heads,
        dropout=dropout,
    )(x, x)
    x = tf.keras.layers.Add()([x, attention])
    x = tf.keras.layers.LayerNormalization(epsilon=1e-6)(x)

    ff = tf.keras.Sequential(
        [
            tf.keras.layers.Dense(ff_dim, activation="gelu"),
            tf.keras.layers.Dropout(dropout),
            tf.keras.layers.Dense(embed_dim),
        ]
    )
    x = tf.keras.layers.Add()([x, ff(x)])
    x = tf.keras.layers.LayerNormalization(epsilon=1e-6)(x)
    return x


def build_late_fusion_model(metadata: Dict, config: TrainingConfig) -> tf.keras.Model:
    num_channels = metadata["num_channels"]
    features_per_channel = metadata["features_per_channel"]
    demo_dim = len(metadata["demographic_columns"])
    num_classes = metadata["num_classes"]

    eeg_input = tf.keras.Input(shape=(num_channels * features_per_channel,), name="eeg_input")
    x = tf.keras.layers.Reshape((num_channels, features_per_channel))(eeg_input)

    for kernel_size in config.conv_kernel_sizes:
        x = _conv_block(x, config.conv_filters, kernel_size, config.conv_dropout)

    pos_encoding = _positional_encoding(num_channels, config.conv_filters)
    x = tf.keras.layers.Add()([x, pos_encoding])

    for _ in range(config.transformer_blocks):
        x = _transformer_block(
            x,
            embed_dim=config.conv_filters,
            num_heads=config.transformer_heads,
            ff_dim=config.transformer_ff_dim,
            dropout=config.transformer_dropout,
        )

    eeg_repr = tf.keras.layers.GlobalAveragePooling1D(name="eeg_global_pool")(x)

    demo_input = tf.keras.Input(shape=(demo_dim,), name="demo_input")
    d = demo_input
    for units in config.demo_hidden_units:
        d = tf.keras.layers.Dense(units, activation="gelu")(d)
        d = tf.keras.layers.BatchNormalization()(d)
        d = tf.keras.layers.Dropout(config.demo_dropout)(d)

    fused = tf.keras.layers.Concatenate(name="fusion_concat")([eeg_repr, d])
    for units in config.fusion_units:
        fused = tf.keras.layers.Dense(units, activation="gelu")(fused)
        fused = tf.keras.layers.BatchNormalization()(fused)
        fused = tf.keras.layers.Dropout(config.fusion_dropout)(fused)

    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="classifier")(fused)

    model = tf.keras.Model(
        inputs={"eeg_input": eeg_input, "demo_input": demo_input},
        outputs=outputs,
    )
    return model


def build_early_fusion_model(metadata: Dict, config: TrainingConfig) -> tf.keras.Model:
    num_channels = metadata["num_channels"]
    features_per_channel = metadata["features_per_channel"]
    demo_dim = len(metadata["demographic_columns"])
    num_classes = metadata["num_classes"]

    eeg_input = tf.keras.Input(shape=(num_channels * features_per_channel,), name="eeg_input")
    x_eeg = tf.keras.layers.Reshape((num_channels, features_per_channel))(eeg_input)
    
    demo_input = tf.keras.Input(shape=(demo_dim,), name="demo_input")
    d_proj = tf.keras.layers.Dense(features_per_channel, activation="linear", name="demo_projection")(demo_input)
    d_proj = tf.keras.layers.Activation("gelu")(d_proj)
    d_expanded = tf.keras.layers.Reshape((1, features_per_channel))(d_proj)

    x_combined = tf.keras.layers.Concatenate(axis=1, name="early_fusion_concat")([x_eeg, d_expanded])
    total_channels = num_channels + 1
    x = x_combined
    for kernel_size in config.conv_kernel_sizes:
        x = _conv_block(x, config.conv_filters, kernel_size, config.conv_dropout)

    pos_encoding = _positional_encoding(total_channels, config.conv_filters)
    x = tf.keras.layers.Add()([x, pos_encoding])

    for _ in range(config.transformer_blocks):
        x = _transformer_block(x, config.conv_filters, config.transformer_heads, config.transformer_ff_dim, config.transformer_dropout)

    x = tf.keras.layers.GlobalAveragePooling1D(name="global_pool")(x)
    
    for units in config.fusion_units:
        x = tf.keras.layers.Dense(units, activation="gelu")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Dropout(config.fusion_dropout)(x)

    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="classifier")(x)

    model = tf.keras.Model(
        inputs={"eeg_input": eeg_input, "demo_input": demo_input},
        outputs=outputs,
    )
    return model


def build_simple_mlp_model(metadata: Dict, config: TrainingConfig) -> tf.keras.Model:
    """Simple MLP model using signal median and demographic data."""
    demo_dim = len(metadata["demographic_columns"])
    num_classes = metadata["num_classes"]
    num_channels = metadata["num_channels"]
    
    # Only use signal_median and demo inputs
    demo_input = tf.keras.Input(shape=(demo_dim,), name="demo_input")
    signal_median_input = tf.keras.Input(shape=(num_channels,), name="signal_median_input")
    
    # Concatenate median signal and demographic data
    combined = tf.keras.layers.Concatenate(name="mlp_concat")([signal_median_input, demo_input])
    
    # MLP layers with sensible sizes
    x = tf.keras.layers.Dense(64, activation="gelu")(combined)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    
    x = tf.keras.layers.Dense(32, activation="gelu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    
    x = tf.keras.layers.Dense(16, activation="gelu")(x)
    x = tf.keras.layers.Dropout(0.1)(x)
    
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="classifier")(x)
    
    model = tf.keras.Model(
        inputs={"demo_input": demo_input, "signal_median_input": signal_median_input},
        outputs=outputs,
    )
    return model


def build_model(metadata: Dict, config: TrainingConfig, model_type: str) -> tf.keras.Model:
    if model_type == "early_fusion":
        model = build_early_fusion_model(metadata, config)
    elif model_type == "late_fusion":
        model = build_late_fusion_model(metadata, config)
    elif model_type == "simple_mlp":
        model = build_simple_mlp_model(metadata, config)
    else:
        return None
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config.learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[
            tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy"),
            tf.keras.metrics.SparseTopKCategoricalAccuracy(k=3, name="top3_acc"),
        ],
    )
    return model
