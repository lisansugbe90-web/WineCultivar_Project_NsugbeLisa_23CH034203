import os
import joblib
import pandas as pd

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, precision_recall_fscore_support

# 1) Load Wine dataset (sklearn)
wine = load_wine(as_frame=True)
df = wine.frame.rename(columns={"target": "cultivar"})

# 2) Select exactly 6 input features
features = [
    "alcohol",
    "malic_acid",
    "ash",
    "magnesium",
    "color_intensity",
    "proline"
]
X = df[features]
y = df["cultivar"]  # 0,1,2

# 3) Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4) Pipeline (scaling mandatory)
clf = Pipeline(steps=[
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=2000, random_state=42))
])

# 5) Train
clf.fit(X_train, y_train)

# 6) Evaluate (multiclass metrics)
pred = clf.predict(X_test)
acc = accuracy_score(y_test, pred)
prec, rec, f1, _ = precision_recall_fscore_support(y_test, pred, average="weighted")

print(f"Accuracy: {acc:.4f}")
print(f"Weighted Precision: {prec:.4f}")
print(f"Weighted Recall: {rec:.4f}")
print(f"Weighted F1: {f1:.4f}")
print("\nClassification Report:\n", classification_report(y_test, pred))

# 7) Save model
os.makedirs("model", exist_ok=True)
joblib.dump(clf, "model/wine_cultivar_model.pkl")
print("Saved model to model/wine_cultivar_model.pkl")