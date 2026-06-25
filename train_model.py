"""
Trains a customer churn prediction model.
- Loads data/customers.csv
- Builds a preprocessing + RandomForest pipeline
- Evaluates on a held-out test set
- Saves the trained pipeline to model/churn_model.joblib
- Saves feature importances + metrics to model/metrics.json
"""
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)
import joblib

df = pd.read_csv("data/customers.csv")

# Target
y = (df["Churn"] == "Yes").astype(int)
X = df.drop(columns=["Churn", "customerID"])

categorical_cols = X.select_dtypes(include="object").columns.tolist()
numeric_cols = X.select_dtypes(exclude="object").columns.tolist()

print("Categorical:", categorical_cols)
print("Numeric:", numeric_cols)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ]
)

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    min_samples_leaf=5,
    random_state=42,
    class_weight="balanced",
)

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", model),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)
y_proba = pipeline.predict_proba(X_test)[:, 1]

metrics = {
    "accuracy": round(accuracy_score(y_test, y_pred), 4),
    "precision": round(precision_score(y_test, y_pred), 4),
    "recall": round(recall_score(y_test, y_pred), 4),
    "f1_score": round(f1_score(y_test, y_pred), 4),
    "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
    "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    "n_train": len(X_train),
    "n_test": len(X_test),
    "churn_rate": round(float(y.mean()), 4),
}

print(json.dumps(metrics, indent=2))

# Feature importances (mapped back from one-hot encoded names)
ohe = pipeline.named_steps["preprocessor"].named_transformers_["cat"]
cat_feature_names = ohe.get_feature_names_out(categorical_cols).tolist()
all_feature_names = numeric_cols + cat_feature_names

importances = pipeline.named_steps["classifier"].feature_importances_
feat_imp = sorted(
    zip(all_feature_names, importances.tolist()),
    key=lambda x: x[1], reverse=True
)[:15]

metrics["top_features"] = [{"feature": f, "importance": round(i, 4)} for f, i in feat_imp]

with open("model/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

# Save the column lists too (needed by Flask app to build forms / validate input)
schema = {
    "categorical_cols": categorical_cols,
    "numeric_cols": numeric_cols,
    "categories": {col: sorted(X[col].unique().tolist()) for col in categorical_cols},
    "numeric_ranges": {
        col: {"min": float(X[col].min()), "max": float(X[col].max())}
        for col in numeric_cols
    },
}
with open("model/schema.json", "w") as f:
    json.dump(schema, f, indent=2)

joblib.dump(pipeline, "model/churn_model.joblib")
print("\nModel saved to model/churn_model.joblib")
print("Metrics saved to model/metrics.json")
print("Schema saved to model/schema.json")
    