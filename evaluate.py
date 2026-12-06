import os
import time
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from dataset_generator import FEATURE_COLUMNS, ATTACK_LABELS, generate_flow_batch
from ids_engine import RealtimeIDS

os.makedirs("results", exist_ok=True)

def run_evaluation():
    ids = RealtimeIDS()
    print("Generowanie niezależnego zbioru testowego (10 000 przepływów)...")
    df_test = generate_flow_batch(n_samples=10000, random_state=999)
    X_test = df_test[FEATURE_COLUMNS]
    y_true = df_test["label"].values

    # Pomiar czasu predykcji wsadowej i jednostkowej
    t0 = time.perf_counter()
    y_pred = ids.pipeline.predict(X_test)
    total_time_ms = (time.perf_counter() - t0) * 1000.0
    avg_latency_ms = total_time_ms / len(X_test)

    acc = accuracy_score(y_true, y_pred)
    target_names = [ATTACK_LABELS[i] for i in sorted(ATTACK_LABELS.keys())]
    report_dict = classification_report(y_true, y_pred, target_names=target_names, output_dict=True)
    report_text = classification_report(y_true, y_pred, target_names=target_names)

    print("\n=== WYNIKI EWALUACJI MODELU IDS ===")
    print(report_text)
    print(f"Dokładność całkowita (Accuracy): {acc * 100:.2f}%")
    print(f"Średni czas klasyfikacji 1 przepływu (wsadowo): {avg_latency_ms:.5f} ms")

    # Zapis raportu JSON i CSV
    with open("results/metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump({
            "accuracy": round(acc, 4),
            "avg_batch_latency_ms": round(avg_latency_ms, 5),
            "classification_report": report_dict
        }, f, indent=2)

    pd.DataFrame(report_dict).transpose().to_csv("results/classification_report.csv")

    # 1. Wykres: Macierz pomyłek (Confusion Matrix)
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=target_names, yticklabels=target_names)
    plt.title("Macierz pomyłek klasyfikatora Random Forest (N = 10 000)")
    plt.xlabel("Klasa przewidziana przez IDS")
    plt.ylabel("Klasa rzeczywista")
    plt.tight_layout()
    plt.savefig("results/confusion_matrix.png", dpi=300)
    plt.close()

    # 2. Wykres: Istotność cech (Feature Importance)
    rf_model = ids.pipeline.named_steps["clf"]
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)

    plt.figure(figsize=(9, 5))
    plt.barh(range(len(indices)), importances[indices], color="#2b5c8f", align="center")
    plt.yticks(range(len(indices)), [FEATURE_COLUMNS[i] for i in indices])
    plt.xlabel("Waga cechy (Gini Importance)")
    plt.title("Istotność cech ruchu sieciowego w detekcji ataków")
    plt.tight_layout()
    plt.savefig("results/feature_importance.png", dpi=300)
    plt.close()

    print("\nZapisano wykresy i tabele w folderze 'results/':")
    print(" - results/confusion_matrix.png")
    print(" - results/feature_importance.png")
    print(" - results/classification_report.csv")
    print(" - results/metrics_summary.json")

if __name__ == "__main__":
    run_evaluation()
