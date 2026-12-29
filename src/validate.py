from sklearn.datasets import make_classification
import pandas as pd
from pathlib import Path

X, y = make_classification(
    n_samples=1000,
    n_features=10,
    n_informative=6,
    random_state=42
)

df = pd.DataFrame(
    X,
    columns=[f"feature_{i}" for i in range(10)]
)

df["Churn"] = y

print("Dataset shape:", df.shape)

if df.empty:
    raise ValueError("Dataset is empty")

if df.isnull().sum().sum() > 0:
    raise ValueError("Missing values detected")

Path("data").mkdir(exist_ok=True)

df.to_csv("data/validated_data.csv", index=False)

print("Data validation successful")
print("Validated dataset saved")