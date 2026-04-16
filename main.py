from module_1_ingestion import ingest_to_bronze
from module_2_cleaning import clean_to_silver
from module_3_features import build_gold
from training.train_model import train_model
from eda.generate_eda import generate_eda

if __name__ == "__main__":
    ingest_to_bronze()
    clean_to_silver()
    generate_eda()
    build_gold()
    train_model()