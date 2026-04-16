from datetime import datetime
import pandas as pd
import yaml
from sqlalchemy import create_engine

def load_config(path="config/config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def get_engine(cfg):
    m = cfg["mysql"]
    conn = f"mysql+mysqlconnector://{m['user']}:{m['password']}@{m['host']}:{m['port']}/{m['database']}"
    return create_engine(conn)

def clean_to_silver():
    cfg = load_config()
    engine = get_engine(cfg)

    df = pd.read_sql("SELECT * FROM bronze_churn_raw", con=engine)

    # Keep only source columns
    keep_cols = [
        "RowNumber", "CustomerId", "Surname", "CreditScore", "Geography", "Gender",
        "Age", "Tenure", "Balance", "NumOfProducts", "HasCrCard",
        "IsActiveMember", "EstimatedSalary", "Exited"
    ]
    df = df[keep_cols].copy()

    # Type conversion
    int_cols = ["RowNumber", "CustomerId", "CreditScore", "Age", "Tenure",
                "NumOfProducts", "HasCrCard", "IsActiveMember", "Exited"]
    float_cols = ["Balance", "EstimatedSalary"]

    for c in int_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    for c in float_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["Geography"] = df["Geography"].astype(str).str.strip().str.title()
    df["Gender"] = df["Gender"].astype(str).str.strip().str.title()
    df["Surname"] = df["Surname"].astype(str).str.strip()

    # Remove duplicates
    df = df.drop_duplicates(subset=["CustomerId"])

    # Remove invalid target
    df = df[df["Exited"].isin([0, 1])]

    # Fill missing if any
    df["Geography"] = df["Geography"].fillna("Unknown")
    df["Gender"] = df["Gender"].fillna("Unknown")

    numeric_fill = {
        "CreditScore": df["CreditScore"].groupby('Gender').median(),
        "Age": df["Age"].groupby('Gender').median(),
        "Tenure": df["Tenure"].groupby('Gender').median(),
        "Balance": df["Balance"].groupby('Gender').median(),
        "NumOfProducts": df["NumOfProducts"].groupby('Gender').median(),
        "HasCrCard": df["HasCrCard"].groupby('Gender').mode()[0],
        "IsActiveMember": df["IsActiveMember"].groupby('Gender').mode()[0],
        "EstimatedSalary": df["EstimatedSalary"].groupby('Gender').median(),
    }
    df = df.fillna(numeric_fill)

    df["cleaned_at"] = datetime.now()

    # Replace Silver table
    df.to_sql("silver_churn_clean", con=engine, if_exists="replace", index=False)

if __name__ == "__main__":
    clean_to_silver()
