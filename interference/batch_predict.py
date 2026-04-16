import joblib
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

def predict_batch():
    cfg = load_config()
    engine = get_engine(cfg)

    model = joblib.load("artifacts/models/churn_model.joblib")
    df = pd.read_sql("SELECT * FROM gold_churn_features", con=engine)

    X = df.drop(columns=["CustomerId", "Exited", "feature_created_at"])
    df["churn_probability"] = model.predict_proba(X)[:, 1]
    df["predicted_exited"] = model.predict(X)

    print(df[["CustomerId", "churn_probability", "predicted_exited"]].head())

if __name__ == "__main__":
    predict_batch()