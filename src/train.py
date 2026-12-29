import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv("data/validated_data.csv")

X = df.drop(columns=["Churn"])
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

Path("models").mkdir(exist_ok=True)

joblib.dump(model, "models/model.pkl")

X_test.to_csv("models/X_test.csv", index=False)
y_test.to_csv("models/y_test.csv", index=False)

print("Model training successful")
print("Model saved successfully")
print("Test dataset saved successfully")