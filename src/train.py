from pathlib import Path
import json
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score, RocCurveDisplay
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
DATA_PATH = Path("data/raw/Telco-Customer-Churn.csv")
MODEL_PATH = Path("artifacts/churn_pipeline.joblib")
SCHEMA_PATH = Path("artifacts/feature_schema.json")
REPORTS = Path("reports")

def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} not found. First run: python -m src.download_data"
        )
    df = pd.read_csv(DATA_PATH)
    required = {"customerID", "Churn", "TotalCharges"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    df = df.drop_duplicates(subset=["customerID"]).copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})
    df = df.dropna(subset=["Churn"])
    return df

def make_pipeline(X, estimator):
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    prep = ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", categorical_pipe, categorical)
    ])
    return Pipeline([("preprocess", prep), ("model", estimator)])

def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    df = load_data()
    print(f"Loaded dataset: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print("Churn distribution:")
    print(df["Churn"].value_counts().rename(index={0: "No", 1: "Yes"}))

    # Basic EDA outputs
    plt.figure(figsize=(6, 4))
    churn_counts = df["Churn"].value_counts().reindex([0, 1], fill_value=0)
    plt.bar(["No churn", "Churn"], churn_counts.values)
    plt.ylabel("Number of customers")
    plt.title("Customer churn distribution")
    plt.tight_layout()
    plt.savefig(REPORTS / "churn_distribution.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 4))
    groups = [df.loc[df["Churn"] == label, "MonthlyCharges"].dropna().values for label in [0, 1]]
    plt.boxplot(groups, tick_labels=["No churn", "Churn"])
    plt.ylabel("Monthly charges")
    plt.title("Monthly charges by churn status")
    plt.tight_layout()
    plt.savefig(REPORTS / "monthly_charges_by_churn.png", dpi=150)
    plt.close()

    X = df.drop(columns=["customerID", "Churn"])
    y = df["Churn"].astype(int)

    # 70% train, 15% validation, 15% test, stratified by target.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=350, min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=42, n_jobs=-1
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=350, min_samples_leaf=2,
            class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42)
    }

    fitted = {}
    rows = []
    for name, estimator in models.items():
        pipe = make_pipeline(X_train, estimator)
        pipe.fit(X_train, y_train)
        val_prob = pipe.predict_proba(X_val)[:, 1]
        val_pred = (val_prob >= 0.5).astype(int)
        score = roc_auc_score(y_val, val_prob)
        fitted[name] = pipe
        rows.append({
            "model": name,
            "validation_roc_auc": score,
            "validation_accuracy": accuracy_score(y_val, val_pred),
            "validation_precision": precision_score(y_val, val_pred, zero_division=0),
            "validation_recall": recall_score(y_val, val_pred, zero_division=0),
            "validation_f1": f1_score(y_val, val_pred, zero_division=0)
        })
        print(f"{name}: validation ROC-AUC = {score:.4f}")

    comparison = pd.DataFrame(rows).sort_values(
        "validation_roc_auc", ascending=False
    )
    comparison.to_csv(REPORTS / "model_comparison.csv", index=False)
    best_name = comparison.iloc[0]["model"]
    best_model = fitted[best_name]

    # The test set is used only after model selection.
    test_prob = best_model.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= 0.5).astype(int)
    metrics = {
        "selected_model": best_name,
        "selection_metric": "validation ROC-AUC",
        "test_accuracy": float(accuracy_score(y_test, test_pred)),
        "test_precision": float(precision_score(y_test, test_pred, zero_division=0)),
        "test_recall": float(recall_score(y_test, test_pred, zero_division=0)),
        "test_f1": float(f1_score(y_test, test_pred, zero_division=0)),
        "test_roc_auc": float(roc_auc_score(y_test, test_prob)),
        "train_rows": int(len(X_train)),
        "validation_rows": int(len(X_val)),
        "test_rows": int(len(X_test)),
        "dataset_rows_after_deduplication": int(len(df))
    }
    (REPORTS / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    (REPORTS / "classification_report.txt").write_text(
        classification_report(y_test, test_pred, target_names=["No churn", "Churn"])
    )

    cm = confusion_matrix(y_test, test_pred)
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, interpolation="nearest")
    plt.colorbar()
    plt.xticks([0, 1], ["No churn", "Churn"])
    plt.yticks([0, 1], ["No churn", "Churn"])
    for (i, j), value in np.ndenumerate(cm):
        plt.text(j, i, str(value), ha="center", va="center")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Held-out test confusion matrix")
    plt.tight_layout()
    plt.savefig(REPORTS / "confusion_matrix.png", dpi=150)
    plt.close()

    RocCurveDisplay.from_predictions(y_test, test_prob)
    plt.title(f"ROC curve — {best_name}")
    plt.tight_layout()
    plt.savefig(REPORTS / "roc_curve.png", dpi=150)
    plt.close()

    joblib.dump(best_model, MODEL_PATH)
    schema = {}
    for col in X.columns:
        if pd.api.types.is_numeric_dtype(X[col]):
            vals = pd.to_numeric(X[col], errors="coerce")
            default = float(vals.median()) if vals.notna().any() else 0.0
            schema[col] = {"type": "number", "default": default}
        else:
            options = sorted(X[col].dropna().astype(str).unique().tolist())
            mode = str(X[col].mode(dropna=True).iloc[0])
            schema[col] = {"type": "category", "options": options, "default": mode}
    SCHEMA_PATH.write_text(json.dumps(schema, indent=2))

    print("\nSelected model:", best_name)
    print("Held-out test metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")
    print(f"\nSaved model: {MODEL_PATH}")
    print(f"Saved schema: {SCHEMA_PATH}")
    print(f"Saved reports in: {REPORTS}")

if __name__ == "__main__":
    main()
