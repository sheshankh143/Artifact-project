import os
import json
import joblib
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

model = joblib.load("models/model.pkl")

X_test = pd.read_csv("models/X_test.csv")
y_test = pd.read_csv("models/y_test.csv")["Churn"]

y_pred = model.predict(X_test)

metrics = {
    "accuracy": float(accuracy_score(y_test, y_pred)),
    "precision": float(precision_score(y_test, y_pred)),
    "recall": float(recall_score(y_test, y_pred)),
    "f1_score": float(f1_score(y_test, y_pred))
}

Path("reports").mkdir(exist_ok=True)

with open("reports/metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

print(json.dumps(metrics, indent=4))

threshold = float(
    os.getenv("ACCURACY_THRESHOLD", "0.80")
)

if metrics["accuracy"] < threshold:
    print("Model evaluation failed")
    raise SystemExit(1)

print("Model evaluation successful")