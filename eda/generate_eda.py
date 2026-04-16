import os
import json
import yaml
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sqlalchemy import create_engine

def load_config(path="config/config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def get_engine(cfg):
    m = cfg["mysql"]
    conn = f"mysql+mysqlconnector://{m['user']}:{m['password']}@{m['host']}:{m['port']}/{m['database']}"
    return create_engine(conn)

def save_plot(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)

def build_geo_summary(df: pd.DataFrame) -> pd.DataFrame:
    geo_map = pd.DataFrame({
        "Geography": ["France", "Germany", "Spain"],
        "lat": [46.2276, 51.1657, 40.4637],
        "lon": [2.2137, 10.4515, -3.7492]
    })

    geo_summary = (
        df.groupby("Geography")
        .agg(
            customer_count=("CustomerId", "count"),
            churn_count=("Exited", "sum"),
            churn_rate=("Exited", "mean"),
            avg_balance=("Balance", "mean"),
            avg_salary=("EstimatedSalary", "mean")
        )
        .reset_index()
    )

    geo_summary = geo_summary.merge(geo_map, on="Geography", how="left")
    return geo_summary

def generate_eda():
    cfg = load_config()
    engine = get_engine(cfg)

    os.makedirs("eda/charts", exist_ok=True)
    os.makedirs("eda/reports", exist_ok=True)

    df = pd.read_sql("SELECT * FROM silver_churn_clean", con=engine)

    # -------------------------
    # Summary report
    # -------------------------
    summary = {
        "row_count": int(df.shape[0]),
        "column_count": int(df.shape[1]),
        "null_counts": df.isnull().sum().to_dict(),
        "duplicate_customerid_count": int(df.duplicated(subset=["CustomerId"]).sum()),
        "target_distribution": df["Exited"].value_counts(normalize=True).to_dict()
    }

    with open("eda/reports/summary_report.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    # -------------------------
    # 1. Target distribution
    # -------------------------
    fig = plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x="Exited")
    plt.title("Target Distribution - Exited")
    save_plot(fig, "eda/charts/target_distribution.png")

    # -------------------------
    # 2. Churn rate by Geography
    # -------------------------
    geo = (
        df.groupby("Geography")["Exited"]
        .mean()
        .sort_values(ascending=False)
        .reset_index()
    )

    fig = plt.figure(figsize=(7, 4))
    sns.barplot(data=geo, x="Geography", y="Exited")
    plt.title("Churn Rate by Geography")
    plt.ylabel("Churn Rate")
    save_plot(fig, "eda/charts/churn_by_geography.png")

    # -------------------------
    # 3. Churn rate by Gender
    # -------------------------
    gender = (
        df.groupby("Gender")["Exited"]
        .mean()
        .sort_values(ascending=False)
        .reset_index()
    )

    fig = plt.figure(figsize=(6, 4))
    sns.barplot(data=gender, x="Gender", y="Exited")
    plt.title("Churn Rate by Gender")
    plt.ylabel("Churn Rate")
    save_plot(fig, "eda/charts/churn_by_gender.png")

    # -------------------------
    # 4. Age distribution by churn
    # -------------------------
    fig = plt.figure(figsize=(8, 4))
    sns.histplot(
        data=df,
        x="Age",
        hue="Exited",
        bins=30,
        kde=True,
        stat="density",
        common_norm=False
    )
    plt.title("Age Distribution by Exited")
    save_plot(fig, "eda/charts/age_distribution_by_churn.png")

    # -------------------------
    # 5. Balance distribution by churn
    # -------------------------
    fig = plt.figure(figsize=(8, 4))
    sns.histplot(
        data=df,
        x="Balance",
        hue="Exited",
        bins=30,
        kde=True,
        stat="density",
        common_norm=False
    )
    plt.title("Balance Distribution by Exited")
    save_plot(fig, "eda/charts/balance_distribution_by_churn.png")

    # -------------------------
    # 6. Correlation heatmap
    # -------------------------
    numeric_cols = [
        "CreditScore", "Age", "Tenure", "Balance",
        "NumOfProducts", "HasCrCard", "IsActiveMember",
        "EstimatedSalary", "Exited"
    ]

    corr = df[numeric_cols].corr()

    fig = plt.figure(figsize=(10, 6))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Heatmap")
    save_plot(fig, "eda/charts/correlation_heatmap.png")

    # -------------------------
    # 7. Boxplots
    # -------------------------
    boxplot_cols = ["Age", "Balance", "CreditScore", "EstimatedSalary", "Tenure"]

    for col in boxplot_cols:
        fig = plt.figure(figsize=(7, 4))
        sns.boxplot(data=df, x="Exited", y=col)
        plt.title(f"{col} by Exited")
        save_plot(fig, f"eda/charts/boxplot_{col.lower()}.png")

    # -------------------------
    # 8. Geography summary for mapping
    # -------------------------
    geo_summary = build_geo_summary(df)
    geo_summary.to_csv("eda/reports/geography_summary.csv", index=False)

    print("EDA completed. Charts saved to eda/charts and reports saved to eda/reports")

if __name__ == "__main__":
    generate_eda()
