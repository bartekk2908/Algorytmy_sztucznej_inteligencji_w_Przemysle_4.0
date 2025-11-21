**Architektura**
- **Główne moduły**: `src/config.py`: kontener konfiguracji; `src/data_utils.py`: wczytywanie i przygotowanie danych; `src/model.py`: definicja i budowa modelu; `src/train.py`: pętla treningowa i uruchamianie eksperymentu.
- **Przepływ danych**: CSV z `data/raw/EEG.machinelearing_data_BRMH.csv` jest wczytywane przez `prepare_datasets` w `src/data_utils.py`, przetwarzane (oczyszczanie, wybór cech, skalowanie) i zapisywane jako artefakty (skalery, label encoder, metadata) w `artifacts/`.
- **Zapis artefaktów**: skalery i encodery są zapisywane w `artifacts/scalers/` i `artifacts/label_encoder.pkl`, a szczegóły datasetu w `artifacts/metadata.json`. Model/checkpointy trafiają do `artifacts/checkpoints/`.

**Parsowanie danych (jak to działa w `src/data_utils.py`)**
- **Wczytanie**: `pd.read_csv(config.raw_csv_path)` — plik oczekiwany w `data/raw/EEG.machinelearing_data_BRMH.csv`.
- **Sanityzacja**: `_sanitize_dataframe` — zamienia wartości `"NA"` i puste ciągi na `NaN`, usuwa kolumny z `config.drop_columns`, normalizuje kolumnę `sex` (mapowanie `M->0`, `F->1`) i konwertuje kolumny demograficzne do typów numerycznych.
- **Wybór cech**: `_select_feature_columns` wybiera kolumny EEG z prefiksem `AB.`; opcjonalnie wybiera cechy koherencji z prefiksem `COH.` kiedy `config.use_coherence_features` jest `True`.
- **Porządkowanie kanałów**: `_order_columns_by_channel` grupuje kolumny EEG po elektroodzie (koniec nazwy po kropce) i zapewnia spójność liczby cech na kanał.
- **Uzupełnianie braków**: brakujące wartości w macierzach cech zastępowane są medianą danej kolumny.
- **Skalowanie**: `_scale_features` używa `StandardScaler` dla EEG i cech demograficznych; skalery są zwracane i zapisywane do `artifacts/scalers/`.
- **Podział na zbiory**: `_train_val_test_split` wykonuje stratyfikowany podział na trening/walidację/test, używając `config.val_size`, `config.test_size` i `config.random_state`.
- **Metadane**: tworzony obiekt `metadata` zawiera mapowanie etykiet, listę uporządkowanych kolumn EEG, kolumny demograficzne, liczbę kanałów, cechy na kanał i podstawowe parametry treningu; zapisywany do `artifacts/metadata.json`.
- **Wagi klas**: jeżeli `config.class_weighting` jest `True`, obliczane są `class_weights` przy użyciu `sklearn.utils.class_weight.compute_class_weight`.
- **Konwersja do TF**: `build_tf_datasets` konwertuje numpy arrays do `tf.data.Dataset` (lokalny import TensorFlow), shuffle dla treningu i batching zgodnie z `config.batch_size`.

**Struktura projektu (pliki i ich rola)**
- **`README.md`**: informacje o projekcie i szybki start.
- **`requirements.txt`**: zależności Pythona (do instalacji środowiska).
- **`data/raw/`**: surowe dane wejściowe — głównie `EEG.machinelearing_data_BRMH.csv`.
- **`artifacts/`**: wygenerowane pliki po preprocessing/treningu: `final_model.keras`, `checkpoints/`, `scalers/`, `metadata.json`, `history.json`, `test_metrics.json`.
- **`src/config.py`**: kontener konfiguracji (`TrainingConfig`) — wszystkie parametry eksperymentu i ścieżki.
- **`src/data_utils.py`**: funkcje przygotowania datasetów: wczytywanie, sanityzacja, wybór cech, skalowanie, przechowywanie artefaktów oraz budowa `tf.data.Dataset`.
- **`src/model.py`**: (tu definiowany jest model sieciowy; konwencja: warstwa konwolucyjna dla cech EEG + przetwarzanie cech demograficznych + fuzja i klasyfikator).
- **`src/train.py`**: procedura treningu: ładowanie konfiguracji, przygotowanie datasetów, budowa modelu, trenowanie, zapisywanie wyników i checkpointów.

**Opis zmiennych w `src/config.py`**
- **`project_root`**: `Path` — root projektu (wyznaczany relatywnie do pliku `config.py`).
- **`raw_csv_path`**: `Path` — ścieżka do pliku CSV z danymi surowymi (`data/raw/EEG.machinelearing_data_BRMH.csv`).
- **`artifacts_dir`**: `Path` — katalog do zapisu artefaktów (skalery, model, metadata, checkpointy).
- **`label_column`**: `str` — nazwa kolumny etykiet (domyślnie `"specific.disorder"`).
- **`demographic_columns`**: `List[str]` — lista kolumn demograficznych używanych jako dodatkowe cechy (domyślnie `['sex','age','education','IQ']`).
- **`drop_columns`**: `List[str]` — kolumny do usunięcia przy preprocessingie (np. numer próbki, data, kolumna `main.disorder`).
- **`use_coherence_features`**: `bool` — czy uwzględniać cechy koherencji (`COH.`) obok cech EEG.
- **`test_size`, `val_size`**: `float` — ułamki zbioru przeznaczone na test i walidację (np. `0.15`).
- **`random_state`**: `int` — seed do powtarzalnych podziałów i shuffli.
- **`batch_size`, `epochs`, `learning_rate`**: podstawowe parametry treningu.
- **`early_stopping_patience`, `reduce_lr_patience`, `reduce_lr_factor`**: ustawienia kontroli uczenia (early stopping i zmniejszanie LR).
- **`class_weighting`**: `bool` — czy obliczać wagi klas dla zrównoważenia podczas trenowania.
- **Architektura / hyperparametry**:
  - **`conv_filters`**: liczba filtrów w warstwach konwolucyjnych.
  - **`conv_kernel_sizes`**: lista rozmiarów kernelów dla warstw konwolucyjnych.
  - **`conv_dropout`**: dropout w części konwolucyjnej.
  - **`transformer_blocks`, `transformer_heads`, `transformer_ff_dim`, `transformer_dropout`**: parametry bloku transformera (jeżeli używany).
  - **`demo_hidden_units`, `demo_dropout`**: parametry sieci przetwarzającej cechy demograficzne.
  - **`fusion_units`, `fusion_dropout`**: parametry warstw fuzji cech przed klasyfikatorem.

**Dodatkowe wskazówki**
- Jeśli chcesz uruchomić przygotowanie danych ręcznie:

```
python -c "from src.config import TrainingConfig; from src.data_utils import prepare_datasets; cfg = TrainingConfig(); prepare_datasets(cfg)"
```

- Artefakty preprocessingowe trafią do `artifacts/scalers/` i `artifacts/metadata.json` — użyj ich podczas ładowania modelu aby zagwarantować spójne skalowanie nowych danych.
