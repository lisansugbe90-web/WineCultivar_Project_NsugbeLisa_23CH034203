import os
import joblib
import pandas as pd

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

# 1) Load Wine dataset (sklearn)
wine = load_wine(as_frame=True)
df = wine.frame  # includes target column named 'target'

# Rename target to 'cultivar' to match project wording
df = df.rename(columns={"target": "cultivar"})

# 2) Select exactly 6 input features (from allowed list)
# Allowed list mapping in sklearn dataset:
# alcohol, malic_acid, ash, alcalinity_of_ash, magnesium,
# total_phenols, flavanoids, color_intensity, hue,
# od280/od315_of_diluted_wines, proline

features = [
    "alcohol",
    "malic_acid",
    "ash",
    "magnesium",
    "color_intensity",
    "proline"
]  # exactly 6

X = df[features]
y = df["cultivar"]  # multiclass: 0,1,2

# 3) Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4) Pipeline (scaling mandatory)
clf = Pipeline(steps=[
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=2000, multi_class="auto"))
])

# 5) Train
clf.fit(X_train, y_train)

# 6) Evaluate
pred = clf.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))
print("\nClassification Report:\n", classification_report(y_test, pred))

# 7) Save model
os.makedirs("model", exist_ok=True)
joblib.dump(clf, "model/wine_cultivar_model.pkl")
print("Saved model to model/wine_cultivar_model.pkl")
