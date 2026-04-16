from datetime import datetime
import pandas as pd
import numpy as np
import yaml
from sqlalchemy import create_engine

def load_config(path="config/config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def get_engine(cfg):
    m = cfg["mysql"]
    conn = f"mysql+mysqlconnector://{m['user']}:{m['password']}@{m['host']}:{m['port']}/{m['database']}"
    return create_engine(conn)

def build_gold():
    cfg = load_config()
    engine = get_engine(cfg)

    df = pd.read_sql("SELECT * FROM silver_churn_clean", con=engine)

    df["balance_zero_flag"] = (df["Balance"] == 0).astype(int)
    df["is_senior"] = (df["Age"] >= 60).astype(int)

    df["tenure_group"] = np.where(
        df["Tenure"] <= 3, "short",
        np.where(df["Tenure"] <= 7, "mid", "long")
    )

    gold_cols = [
        "CustomerId", "CreditScore", "Geography", "Gender", "Age", "Tenure",
        "Balance", "NumOfProducts", "HasCrCard", "IsActiveMember",
        "EstimatedSalary", "balance_zero_flag", "is_senior", "tenure_group", "Exited"
    ]
    gold_df = df[gold_cols].copy()
    gold_df["feature_created_at"] = datetime.now()

    gold_df.to_sql("gold_churn_features", con=engine, if_exists="replace", index=False)

if __name__ == "__main__":
    build_gold()
