import uuid
import logging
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

def ingest_to_bronze():
    cfg = load_config()
    engine = get_engine(cfg)

    logging.basicConfig(
        filename=cfg["paths"]["log_file"],
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s"
    )

    batch_id = str(uuid.uuid4())
    ingested_at = datetime.now()

    df = pd.read_csv(cfg["data"]["source_url"])

    raw_df = df.copy().astype(str)
    raw_df["batch_id"] = batch_id
    raw_df["source_file"] = "Churn_Modelling.csv"
    raw_df["ingested_at"] = ingested_at

    # Put metadata columns first
    meta_cols = ["batch_id", "source_file", "ingested_at"]
    other_cols = [c for c in raw_df.columns if c not in meta_cols]
    raw_df = raw_df[meta_cols + other_cols]

    raw_df.to_sql("bronze_churn_raw", con=engine, if_exists="append", index=False)

    log_df = pd.DataFrame([{
        "batch_id": batch_id,
        "source_file": "Churn_Modelling.csv",
        "ingested_at": ingested_at,
        "row_count": len(df),
        "column_count": len(df.columns),
        "notes": "Raw file ingested into Bronze"
    }])

    log_df.to_sql("bronze_ingestion_log", con=engine, if_exists="append", index=False)

    logging.info(f"Bronze ingestion complete. batch_id={batch_id}, rows={len(df)}")

if __name__ == "__main__":
    ingest_to_bronze()