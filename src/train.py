from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score, confusion_matrix

from .config import TrainingConfig
from .data_utils import build_tf_datasets, prepare_datasets
from .model import build_model


class F1ScoreCallback(tf.keras.callbacks.Callback):
    """Callback to compute F1 score after each epoch."""
    
    def __init__(self, train_data, train_labels, val_labels, tf_datasets):
        super().__init__()
        self.train_data = train_data
        self.train_labels = train_labels
        self.val_labels = val_labels
        self.tf_datasets = tf_datasets
        
    def on_epoch_end(self, epoch, logs=None):
        if logs is None:
            logs = {}
        
        # Get predictions for training set
        y_train_probs = self.model.predict(self.train_data, verbose=0)
        y_train_pred = np.argmax(y_train_probs, axis=1)
        train_f1 = f1_score(self.train_labels, y_train_pred, average="weighted", zero_division=0)
        logs["f1_score"] = train_f1
        
        # Get predictions for validation set
        y_val_probs = self.model.predict(self.tf_datasets["val"], verbose=0)
        y_val_pred = np.argmax(y_val_probs, axis=1)
        val_f1 = f1_score(self.val_labels, y_val_pred, average="weighted", zero_division=0)
        logs["val_f1_score"] = val_f1


def train(config: TrainingConfig | None = None, model_type: str = "simple_mlp") -> None:
    """Train a model and evaluate with F1 score and confusion matrix.
    
    Args:
        config: Training configuration
        model_type: Type of model - "late_fusion", "early_fusion", or "simple_mlp"
    """
    config = config or TrainingConfig()
    config.ensure_artifact_dirs()

    datasets, metadata, class_weights = prepare_datasets(config)
    tf_datasets = build_tf_datasets(datasets, config, model_type=model_type)

    model = build_model(metadata, config, model_type=model_type)

    checkpoint_path = config.artifacts_dir / "checkpoints" / f"best_{model_type}.keras"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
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
            monitor="val_loss",
            save_best_only=True,
        ),
        F1ScoreCallback(
            train_data={
                "demo_input": datasets["train"]["demo"],
                "signal_median_input": datasets["train"]["signal_median"],
                **({'eeg_input': datasets["train"]["eeg"]} if model_type != "simple_mlp" else {})
            },
            train_labels=datasets["train"]["labels"],
            val_labels=datasets["val"]["labels"],
            tf_datasets=tf_datasets,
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

    # Get predictions for test set to calculate confusion matrix and F1 score
    y_true = datasets["test"]["labels"]
    y_pred_probs = model.predict(tf_datasets["test"], verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    # Calculate F1 score (weighted average for multi-class)
    f1 = f1_score(y_true, y_pred, average="weighted")
    
    # Calculate confusion matrix
    conf_matrix = confusion_matrix(y_true, y_pred)
    conf_matrix_list = conf_matrix.tolist()

    test_metrics = model.evaluate(tf_datasets["test"], return_dict=True)
    test_metrics["f1_score"] = float(f1)
    test_metrics["confusion_matrix"] = conf_matrix_list

    history_path = config.artifacts_dir / f"history_{model_type}.json"
    metrics_path = config.artifacts_dir / f"test_metrics_{model_type}.json"
    model_path = config.artifacts_dir / f"final_model_{model_type}.keras"

    with history_path.open("w", encoding="utf-8") as fp:
        json.dump(history.history, fp, indent=2)

    with metrics_path.open("w", encoding="utf-8") as fp:
        json.dump(test_metrics, fp, indent=2)

    model.save(model_path)
    print(f"\n=== Model: {model_type} ===")
    print(f"F1 Score: {f1:.4f}")
    print(f"Confusion Matrix:\n{conf_matrix}")


if __name__ == "__main__":
    # Train all three models
    models_to_train = ["simple_mlp"]
    
    for model_type in models_to_train:
        print(f"\n{'='*50}")
        print(f"Training {model_type} model...")
        print(f"{'='*50}")
        train(model_type=model_type)
