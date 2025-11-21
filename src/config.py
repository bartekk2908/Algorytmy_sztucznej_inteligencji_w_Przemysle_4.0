from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass
class TrainingConfig:
    """Configuration container for data preparation and model training."""

    # Paths
    project_root: Path = Path(__file__).resolve().parent.parent
    raw_csv_path: Path = project_root / "data" / "raw" / "EEG.machinelearing_data_BRMH.csv"
    artifacts_dir: Path = project_root / "artifacts"

    # Data settings
    label_column: str = "specific.disorder"
    demographic_columns: List[str] = field(default_factory=lambda: ["sex", "age", "education", "IQ"])
    drop_columns: List[str] = field(
        default_factory=lambda: ["no.", "eeg.date", "main.disorder"]
    )
    use_coherence_features: bool = True
    test_size: float = 0.15
    val_size: float = 0.15
    random_state: int = 42

    # Training settings
    batch_size: int = 32
    epochs: int = 80
    learning_rate: float = 3e-4
    early_stopping_patience: int = 12
    reduce_lr_patience: int = 6
    reduce_lr_factor: float = 0.5
    class_weighting: bool = True

    # Architecture hyperparameters
    conv_filters: int = 128
    conv_kernel_sizes: List[int] = field(default_factory=lambda: [5, 3])
    conv_dropout: float = 0.2
    transformer_blocks: int = 3
    transformer_heads: int = 4
    transformer_ff_dim: int = 256
    transformer_dropout: float = 0.2
    demo_hidden_units: List[int] = field(default_factory=lambda: [64, 32])
    demo_dropout: float = 0.3
    fusion_units: List[int] = field(default_factory=lambda: [256, 128])
    fusion_dropout: float = 0.4

    def ensure_artifact_dirs(self) -> None:
        """Create directories used for storing training artifacts."""
        (self.artifacts_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        (self.artifacts_dir / "scalers").mkdir(parents=True, exist_ok=True)


