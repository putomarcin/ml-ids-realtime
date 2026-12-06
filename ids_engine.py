import time
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from dataset_generator import FEATURE_COLUMNS, ATTACK_LABELS, generate_flow_batch

MODEL_PATH = "ids_rf_model.joblib"

def train_and_save_model():
    print("Generowanie danych treningowych (20 000 przepływów)...")
    df = generate_flow_batch(n_samples=20000, random_state=42)
    X = df[FEATURE_COLUMNS]
    y = df["label"]

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=100,
            max_depth=14,
            random_state=42,
            n_jobs=-1
        ))
    ])

    start_time = time.perf_counter()
    pipeline.fit(X, y)
    elapsed = time.perf_counter() - start_time

    joblib.dump(pipeline, MODEL_PATH)
    print(f"Model wytrenowany w {elapsed:.2f} s i zapisany jako '{MODEL_PATH}'.")
    return pipeline

class RealtimeIDS:
    def __init__(self, model_path: str = MODEL_PATH):
        try:
            self.pipeline = joblib.load(model_path)
        except FileNotFoundError:
            self.pipeline = train_and_save_model()

    def inspect_flow(self, flow_features: dict) -> dict:
        t0 = time.perf_counter()
        row = pd.DataFrame([[flow_features[col] for col in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
        pred_class = int(self.pipeline.predict(row)[0])
        proba = self.pipeline.predict_proba(row)[0]
        confidence = float(np.max(proba))
        inference_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "is_attack": pred_class != 0,
            "class_id": pred_class,
            "attack_type": ATTACK_LABELS[pred_class],
            "confidence": round(confidence * 100, 2),
            "inference_time_ms": round(inference_ms, 3)
        }

if __name__ == "__main__":
    train_and_save_model()
