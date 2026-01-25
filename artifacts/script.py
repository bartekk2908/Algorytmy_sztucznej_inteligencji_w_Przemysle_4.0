import json
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from pathlib import Path

# --- KONFIGURACJA PLIKÓW ---
MODELS = {
    'late_fusion': 'history_late_fusion.json',
    'early_fusion': 'history_early_fusion.json',
    'simple_mlp': 'history_simple_mlp.json',
}

METRICS_FILES = {
    'late_fusion': 'test_metrics_late_fusion.json',
    'early_fusion': 'test_metrics_early_fusion.json',
    'simple_mlp': 'test_metrics_simple_mlp.json',
}

def load_data(filename):
    """Wczytuje plik JSON i zwraca dane."""
    try:
        with open(filename, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Błąd: Nie znaleziono pliku {filename}")
        return None

def plot_metric_for_model(model_name, history, metric_name, metric_label):
    """Tworzy wykres dla jednej metryki i modelu."""
    if metric_name not in history or f'val_{metric_name}' not in history:
        print(f"Ostrzeżenie: Brak metryki '{metric_name}' dla modelu {model_name}")
        return
    
    epochs = range(1, len(history[metric_name]) + 1)
    
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history[metric_name], 'b-', linewidth=2, label=f'Train {metric_label}')
    plt.plot(epochs, history[f'val_{metric_name}'], 'r--', linewidth=2, label=f'Val {metric_label}')
    plt.title(f'{model_name.replace("_", " ").title()}: {metric_label}', fontsize=14, fontweight='bold')
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel(metric_label, fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{model_name}_{metric_name}.png', dpi=300)
    print(f"✓ Zapisano: {model_name}_{metric_name}.png")
    plt.show()

def plot_confusion_matrix(model_name, metrics):
    """Tworzy wizualizację macierzy pomylek w spektrum niebieskiego."""
    if 'confusion_matrix' not in metrics:
        print(f"Ostrzeżenie: Brak macierzy pomylek dla modelu {model_name}")
        return
    
    conf_matrix = np.array(metrics['confusion_matrix'])
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', cbar=True,
                xticklabels=range(conf_matrix.shape[1]),
                yticklabels=range(conf_matrix.shape[0]),
                cbar_kws={'label': 'Count'})
    plt.title(f'{model_name.replace("_", " ").title()}: Confusion Matrix', 
              fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(f'{model_name}_confusion_matrix.png', dpi=300)
    print(f"✓ Zapisano: {model_name}_confusion_matrix.png")
    plt.show()

# Główny kod
print("="*60)
print("Generowanie wykresów dla wszystkich modeli...")
print("="*60)

for model_name, history_file in MODELS.items():
    print(f"\n>>> Przetwarzanie modelu: {model_name}")
    
    # Wczytanie historii trenowania
    history = load_data(history_file)
    if history is None:
        continue
    
    # Wykresy dla każdej metryki
    plot_metric_for_model(model_name, history, 'accuracy', 'Accuracy')
    plot_metric_for_model(model_name, history, 'f1_score', 'F1 Score')
    plot_metric_for_model(model_name, history, 'loss', 'Loss')
    
    # Wczytanie test metrics i wizualizacja confusion matrix
    metrics_file = METRICS_FILES[model_name]
    metrics = load_data(metrics_file)
    if metrics is not None:
        plot_confusion_matrix(model_name, metrics)

print("\n" + "="*60)
print("✓ Wszystkie wykresy zostały wygenerowane!")
print("="*60)