# EEG Psychiatric Disorders – Transformer + Demographic Fusion

Implementation of the alternative architecture described in `Algorytmy_sztucznej_inteligencji_w_Przemyśle_4_0.pdf`.  
The pipeline downloads the Kaggle dataset, prepares PSD-based EEG tensors, and trains a hybrid CNN→Transformer branch with demographic fusion in TensorFlow.

## Project layout

```
data/raw/                # Kaggle CSV (already downloaded)
src/config.py            # Hyperparameters & paths
src/data_utils.py        # Cleaning, scaling, TF dataset builder
src/model.py             # EEG conv blocks, transformer encoder, demographic branch
src/train.py             # End-to-end training script
artifacts/               # Saved scalers, metadata, checkpoints (created at runtime)
```

## Environment

TensorFlow wheels are not yet published for Python 3.14.  
Create/activate a Python ≥3.9 & ≤3.12 environment (recommended 3.11) and install:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

If you must stay on Python 3.14, install a compatible nightly build (`tf-nightly`) once it becomes available.

## Training

1. Download or refresh the dataset (already placed under `data/raw`):
   ```bash
   source .venv/bin/activate
   kaggle datasets download -d shashwatwork/eeg-psychiatric-disorders-dataset -p data/raw
   unzip -o data/raw/eeg-psychiatric-disorders-dataset.zip -d data/raw
   ```
2. Launch training (saves weights, history, scalers in `artifacts/`):
   ```bash
   python -m src.train
   ```

`src/train.py`:
- Splits the data (train/val/test) with stratification.
- Standardizes EEG PSD features (grouped per electrode) and demographic vectors (sex, age, education, IQ).
- Builds the transformer-based EEG branch and fuses demographics late in the network, as suggested in the PDF.
- Applies early stopping, LR scheduling, and checkpointing.

## Customisation

- Adjust hyperparameters in `TrainingConfig` (`src/config.py`) – e.g., transformer depth, dropout, or whether to include coherence features.
- Replace/extend `config.demographic_columns` to add more metadata.
- Switch labels to `main.disorder` by editing `config.label_column`.

## Outputs

- `artifacts/scalers/*.pkl` – fitted `StandardScaler` objects.
- `artifacts/label_encoder.pkl` – label mapping (`specific.disorder` → id).
- `artifacts/metadata.json` – structure info (channels, features per channel, column order).
- `artifacts/checkpoints/best.keras` – best validation checkpoint.
- `artifacts/final_model.keras` – final weights after training.
- `artifacts/history.json`, `artifacts/test_metrics.json` – logs and evaluation metrics.

## Notes

- Only the PSD features (`AB.*`) are used for the conv+transformer branch to preserve the per-electrode structure described in the PDF. Set `use_coherence_features=True` if you want to experiment with FC metrics, but the conv reshaping logic will need to be adjusted.
- Demographic data is introduced after the transformer encoder as a parallel MLP pathway, mirroring the “alternatywna architektura” narrative (EEG feature learning first, demographics fused later).
- The script currently assumes balanced training via class weights; disable via `config.class_weighting = False` if undesired.

