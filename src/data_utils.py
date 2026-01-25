from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils import class_weight

from .config import TrainingConfig


def _sanitize_dataframe(df: pd.DataFrame, config: TrainingConfig) -> pd.DataFrame:
    df = df.copy()

    df.replace({"NA": np.nan, "": np.nan}, inplace=True)

    for col in config.drop_columns:
        if col in df.columns:
            df.drop(columns=col, inplace=True)

    if "sex" in df.columns:
        df["sex"] = (
            df["sex"]
            .astype(str)
            .str.upper()
            .str.strip()
            .map({"M": 0, "F": 1})
            .astype(float)
        )

    for col in config.demographic_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def _select_feature_columns(
    df: pd.DataFrame, config: TrainingConfig
) -> Tuple[List[str], List[str]]:
    eeg_cols = [col for col in df.columns if col.startswith("AB.")]
    if not eeg_cols:
        raise ValueError("No EEG features with prefix 'AB.' found in the dataset.")
    coherence_cols: List[str] = []
    if config.use_coherence_features:
        coherence_cols = [col for col in df.columns if col.startswith("COH.")]
    return eeg_cols, coherence_cols


def _order_columns_by_channel(eeg_cols: List[str]) -> Tuple[List[str], List[str]]:
    grouped: Dict[str, List[str]] = {}
    for col in eeg_cols:
        electrode = col.split(".")[-1]
        grouped.setdefault(electrode, []).append(col)

    ordered_channels = sorted(grouped.keys())
    ordered_columns: List[str] = []
    expected_len = None
    for channel in ordered_channels:
        channel_cols = sorted(grouped[channel])
        if expected_len is None:
            expected_len = len(channel_cols)
        elif len(channel_cols) != expected_len:
            raise ValueError("Inconsistent number of features per channel detected.")
        ordered_columns.extend(channel_cols)
    return ordered_columns, ordered_channels


def _scale_features(
    eeg_df: pd.DataFrame, demo_df: pd.DataFrame
) -> Tuple[np.ndarray, np.ndarray, StandardScaler, StandardScaler]:
    eeg_scaler = StandardScaler()
    demo_scaler = StandardScaler()
    eeg_scaled = eeg_scaler.fit_transform(eeg_df)
    demo_scaled = demo_scaler.fit_transform(demo_df)
    return eeg_scaled.astype(np.float32), demo_scaled.astype(np.float32), eeg_scaler, demo_scaler


def _train_val_test_split(
    num_samples: int,
    labels: np.ndarray,
    config: TrainingConfig,
) -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    indices = np.arange(num_samples)
    val_test_size = config.val_size + config.test_size
    train_idx, temp_idx, y_train, y_temp = train_test_split(
        indices,
        labels,
        test_size=val_test_size,
        stratify=labels,
        random_state=config.random_state,
    )
    val_fraction = config.val_size / val_test_size
    val_idx, test_idx, y_val, y_test = train_test_split(
        temp_idx,
        y_temp,
        test_size=1 - val_fraction,
        stratify=y_temp,
        random_state=config.random_state,
    )
    return (train_idx, val_idx, test_idx), (y_train, y_val, y_test)


def _save_artifacts(
    config: TrainingConfig,
    label_encoder: LabelEncoder,
    eeg_scaler: StandardScaler,
    demo_scaler: StandardScaler,
    metadata: Dict,
) -> None:
    config.ensure_artifact_dirs()
    joblib.dump(eeg_scaler, config.artifacts_dir / "scalers" / "eeg_scaler.pkl")
    joblib.dump(demo_scaler, config.artifacts_dir / "scalers" / "demo_scaler.pkl")
    joblib.dump(label_encoder, config.artifacts_dir / "label_encoder.pkl")

    metadata_path = config.artifacts_dir / "metadata.json"
    with metadata_path.open("w", encoding="utf-8") as fp:
        json.dump(metadata, fp, indent=2, ensure_ascii=False)


def prepare_datasets(config: TrainingConfig):
    """Load the CSV, prepare numpy arrays, and persist preprocessing assets."""
    if not config.raw_csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at {config.raw_csv_path}")

    df = pd.read_csv(config.raw_csv_path)
    df = _sanitize_dataframe(df, config)
    df.dropna(subset=[config.label_column], inplace=True)

    eeg_cols, coherence_cols = _select_feature_columns(df, config)
    ordered_eeg_cols, ordered_channels = _order_columns_by_channel(eeg_cols)
    eeg_df = (
        df[ordered_eeg_cols]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(df[ordered_eeg_cols].median())
    )

    demo_df = df[config.demographic_columns].copy()
    demo_df = demo_df.fillna(demo_df.median())

    if coherence_cols:
        coh_df = (
            df[coherence_cols]
            .apply(pd.to_numeric, errors="coerce")
            .fillna(df[coherence_cols].median())
        )
        demo_df = pd.concat([demo_df, coh_df], axis=1)
    demo_feature_columns = list(demo_df.columns)

    labels = df[config.label_column].astype(str).values
    label_encoder = LabelEncoder()
    encoded_labels = label_encoder.fit_transform(labels)

    eeg_scaled, demo_scaled, eeg_scaler, demo_scaler = _scale_features(eeg_df, demo_df)

    (train_idx, val_idx, test_idx), (y_train, y_val, y_test) = _train_val_test_split(
        len(encoded_labels), encoded_labels, config
    )

    # Calculate signal median (mean across features per channel)
    num_channels = len(ordered_channels)
    features_per_channel = len(ordered_eeg_cols) // num_channels
    
    eeg_reshaped = eeg_scaled.reshape(-1, num_channels, features_per_channel)
    signal_median = np.median(eeg_reshaped, axis=2).astype(np.float32)  # Shape: (n_samples, num_channels)

    datasets = {
        "train": {
            "eeg": eeg_scaled[train_idx],
            "demo": demo_scaled[train_idx],
            "signal_median": signal_median[train_idx],
            "labels": y_train,
        },
        "val": {
            "eeg": eeg_scaled[val_idx],
            "demo": demo_scaled[val_idx],
            "signal_median": signal_median[val_idx],
            "labels": y_val,
        },
        "test": {
            "eeg": eeg_scaled[test_idx],
            "demo": demo_scaled[test_idx],
            "signal_median": signal_median[test_idx],
            "labels": y_test,
        },
    }

    metadata = {
        "label_mapping": {int(k): str(v) for k, v in enumerate(label_encoder.classes_)},
        "num_classes": len(label_encoder.classes_),
        "ordered_eeg_columns": ordered_eeg_cols,
        "demographic_columns": demo_feature_columns,
        "coherence_columns": coherence_cols,
        "num_channels": num_channels,
        "features_per_channel": features_per_channel,
        "config": {
            "batch_size": config.batch_size,
            "epochs": config.epochs,
            "learning_rate": config.learning_rate,
        },
    }

    _save_artifacts(config, label_encoder, eeg_scaler, demo_scaler, metadata)

    class_weights = None
    if config.class_weighting:
        weights = class_weight.compute_class_weight(
            class_weight="balanced",
            classes=np.unique(y_train),
            y=y_train,
        )
        class_weights = {int(cls): float(w) for cls, w in zip(np.unique(y_train), weights)}

    return datasets, metadata, class_weights


def build_tf_datasets(datasets: Dict[str, Dict[str, np.ndarray]], config: TrainingConfig, model_type: str = "late_fusion"):
    """Convert numpy arrays into tf.data.Dataset objects lazily to defer TF import."""
    import tensorflow as tf  # local import to avoid dependency during data inspection

    tf_datasets = {}
    for split, arrays in datasets.items():
        if model_type == "simple_mlp":
            # Simple MLP only needs demo and signal_median
            inputs_dict = {
                "demo_input": arrays["demo"],
                "signal_median_input": arrays["signal_median"],
            }
        else:
            # Late fusion and early fusion need all inputs
            inputs_dict = {
                "eeg_input": arrays["eeg"],
                "demo_input": arrays["demo"],
                "signal_median_input": arrays["signal_median"],
            }
        
        ds = tf.data.Dataset.from_tensor_slices(
            (inputs_dict, arrays["labels"])
        )
        drop_remainder = split == "train"
        if split == "train":
            ds = ds.shuffle(len(arrays["labels"]), seed=config.random_state)
        ds = ds.batch(config.batch_size, drop_remainder=drop_remainder).prefetch(tf.data.AUTOTUNE)
        tf_datasets[split] = ds
    return tf_datasets


