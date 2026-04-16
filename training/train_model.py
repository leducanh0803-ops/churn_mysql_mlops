import os
import json
from datetime import datetime

import joblib
import pandas as pd
import yaml
from sqlalchemy import create_engine

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

# Optional XGBoost
try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False


def load_config(path="config/config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def get_engine(cfg):
    m = cfg["mysql"]
    conn = f"mysql+mysqlconnector://{m['user']}:{m['password']}@{m['host']}:{m['port']}/{m['database']}"
    return create_engine(conn)


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "pr_auc": float(average_precision_score(y_test, y_prob))
    }


def build_preprocessor(X):
    categorical_cols = ["Geography", "Gender", "tenure_group"]
    numeric_cols = [c for c in X.columns if c not in categorical_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
        ]
    )
    return preprocessor


def get_models():
    models = {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_split=10,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
    }

    if XGB_AVAILABLE:
        models["xgboost"] = XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        )

    return models


def train_model():
    cfg = load_config()
    engine = get_engine(cfg)

    os.makedirs(cfg["paths"]["model_dir"], exist_ok=True)
    os.makedirs(cfg["paths"]["metrics_dir"], exist_ok=True)

    df = pd.read_sql("SELECT * FROM gold_churn_features", con=engine)

    # Features / target
    X = df.drop(columns=["CustomerId", "Exited", "feature_created_at"])
    y = df["Exited"]

    # Preprocessor
    preprocessor = build_preprocessor(X)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=cfg["training"]["test_size"],
        random_state=cfg["training"]["random_state"],
        stratify=y
    )

    # Build candidate models
    candidate_models = get_models()

    results = []
    trained_models = {}

    for model_name, estimator in candidate_models.items():
        print(f"Training: {model_name}")

        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", estimator)
        ])

        pipeline.fit(X_train, y_train)
        metrics = evaluate_model(pipeline, X_test, y_test)

        record = {
            "model_name": model_name,
            **metrics,
            "trained_at": datetime.now().isoformat()
        }
        results.append(record)
        trained_models[model_name] = pipeline

    # Comparison results
    results_df = pd.DataFrame(results).sort_values(by="roc_auc", ascending=False).reset_index(drop=True)

    comparison_csv_path = os.path.join(cfg["paths"]["metrics_dir"], "model_comparison.csv")
    comparison_json_path = os.path.join(cfg["paths"]["metrics_dir"], "model_comparison.json")
    metrics_path = os.path.join(cfg["paths"]["metrics_dir"], "metrics.json")

    results_df.to_csv(comparison_csv_path, index=False)
    results_df.to_json(comparison_json_path, orient="records", indent=2)

    # Best model by ROC-AUC
    best_model_name = results_df.iloc[0]["model_name"]
    best_model = trained_models[best_model_name]
    best_metrics = results_df.iloc[0].to_dict()

    # Save best model
    best_model_path = os.path.join(cfg["paths"]["model_dir"], "best_model.joblib")
    joblib.dump(best_model, best_model_path)

    metadata = {
        "best_model_name": best_model_name,
        "selection_metric": "roc_auc",
        "best_metrics": best_metrics,
        "all_models": results_df.to_dict(orient="records"),
        "trained_at": datetime.now().isoformat()
    }

    metadata_path = os.path.join(cfg["paths"]["model_dir"], "best_model_metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    # Also keep backward-compatible metrics.json for Streamlit
    with open(metrics_path, "w") as f:
        json.dump(best_metrics, f, indent=2)

    print("\nTraining completed.")
    print("Model comparison:")
    print(results_df)
    print(f"\nBest model: {best_model_name}")
    print(f"Saved best model to: {best_model_path}")


if __name__ == "__main__":
    train_model()
