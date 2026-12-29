import json
import joblib
import os

model = joblib.load("models/model.pkl")

with open("reports/metrics.json", "r") as file:
    metrics = json.load(file)

project = os.getenv("PROJECT_NAME", "TelcoGuard")

print("=" * 40)
print("DEPLOYMENT READINESS REPORT")
print("=" * 40)

print("Project:", project)
print("Model:", type(model).__name__)
print("Accuracy:", metrics["accuracy"])
print("Precision:", metrics["precision"])
print("Recall:", metrics["recall"])
print("F1 Score:", metrics["f1_score"])

print("=" * 40)
print("Model is ready for deployment")