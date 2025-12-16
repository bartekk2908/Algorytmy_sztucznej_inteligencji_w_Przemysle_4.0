from __future__ import annotations

import json
from pathlib import Path

import tensorflow as tf

from .config import TrainingConfig
from .data_utils import build_tf_datasets, prepare_datasets
from .model import build_model


def train(config: TrainingConfig | None = None) -> None:
    config = config or TrainingConfig()
    config.ensure_artifact_dirs()

    datasets, metadata, class_weights = prepare_datasets(config)
    tf_datasets = build_tf_datasets(datasets, config)

    model = build_model(metadata, config, model_type = "early_fusion") # "late_fusion", "early_fusion"

    checkpoint_path = config.artifacts_dir / "checkpoints" / "best.keras"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=config.early_stopping_patience,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=config.reduce_lr_factor,
            patience=config.reduce_lr_patience,
            min_lr=1e-6,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_accuracy",
            save_best_only=True,
        ),
    ]

    history = model.fit(
        tf_datasets["train"],
        validation_data=tf_datasets["val"],
        epochs=config.epochs,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=2,
    )

    test_metrics = model.evaluate(tf_datasets["test"], return_dict=True)

    history_path = config.artifacts_dir / "history.json"
    metrics_path = config.artifacts_dir / "test_metrics.json"
    model_path = config.artifacts_dir / "final_model.keras"

    with history_path.open("w", encoding="utf-8") as fp:
        json.dump(history.history, fp, indent=2)

    with metrics_path.open("w", encoding="utf-8") as fp:
        json.dump(test_metrics, fp, indent=2)

    model.save(model_path)


if __name__ == "__main__":
    train()
