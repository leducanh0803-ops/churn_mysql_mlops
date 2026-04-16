import os
import json
import joblib
import yaml
import pandas as pd
import streamlit as st
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
from sqlalchemy import create_engine

st.set_page_config(page_title="Customer Churn MLOps Dashboard", layout="wide")

# -------------------------
# Helpers
# -------------------------
@st.cache_resource
def load_config(path="config/config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)

@st.cache_resource
def get_engine():
    cfg = load_config()
    m = cfg["mysql"]
    conn = f"mysql+mysqlconnector://{m['user']}:{m['password']}@{m['host']}:{m['port']}/{m['database']}"
    return create_engine(conn)

@st.cache_data
def load_silver():
    engine = get_engine()
    return pd.read_sql("SELECT * FROM silver_churn_clean", con=engine)

@st.cache_data
def load_gold():
    engine = get_engine()
    return pd.read_sql("SELECT * FROM gold_churn_features", con=engine)

@st.cache_resource
def load_model():
    return joblib.load("artifacts/models/churn_model.joblib")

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

    return geo_summary.merge(geo_map, on="Geography", how="left")

# -------------------------
# Load data
# -------------------------
cfg = load_config()
silver_df = load_silver()
gold_df = load_gold()

# -------------------------
# Sidebar
# -------------------------
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Overview", "EDA", "Model Performance", "Batch Prediction","Pipeline Workflow"]
)

st.title("Customer Churn Pipeline Dashboard")

# -------------------------
# Overview Page
# -------------------------
if page == "Overview":
    st.subheader("Dataset Overview")

    col1, col2, col3 = st.columns(3)
    col1.metric("Rows", f"{len(silver_df):,}")
    col2.metric("Columns", f"{silver_df.shape[1]}")
    col3.metric("Churn Rate", f"{silver_df['Exited'].mean():.2%}")

    st.markdown("### Silver Layer Preview")
    st.dataframe(silver_df.head(20), use_container_width=True)

    st.markdown("### Gold Layer Preview")
    st.dataframe(gold_df.head(20), use_container_width=True)

# -------------------------
# EDA Page
# -------------------------
elif page == "EDA":
    st.subheader("Exploratory Data Analysis")

    geography_filter = st.multiselect(
        "Filter Geography",
        options=sorted(silver_df["Geography"].dropna().unique().tolist()),
        default=sorted(silver_df["Geography"].dropna().unique().tolist())
    )

    gender_filter = st.multiselect(
        "Filter Gender",
        options=sorted(silver_df["Gender"].dropna().unique().tolist()),
        default=sorted(silver_df["Gender"].dropna().unique().tolist())
    )

    filtered_df = silver_df[
        silver_df["Geography"].isin(geography_filter) &
        silver_df["Gender"].isin(gender_filter)
    ].copy()

    # -------------------------
    # Row 1: Target Distribution + Churn by Geography
    # -------------------------
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Target Distribution")
        target_counts = filtered_df["Exited"].value_counts().reset_index()
        target_counts.columns = ["Exited", "Count"]

        fig, ax = plt.subplots(figsize=(4.5, 3))
        sns.barplot(data=target_counts, x="Exited", y="Count", ax=ax)
        ax.set_title("Exited Distribution", fontsize=11)
        ax.tick_params(axis='both', labelsize=9)
        st.pyplot(fig, clear_figure=True)

    with col2:
        st.markdown("### Churn Rate by Geography")
        geo = (
            filtered_df.groupby("Geography")["Exited"]
            .mean()
            .reset_index()
            .sort_values("Exited", ascending=False)
        )

        fig, ax = plt.subplots(figsize=(4.5, 3))
        sns.barplot(data=geo, x="Geography", y="Exited", ax=ax)
        ax.set_title("Churn Rate by Geography", fontsize=11)
        ax.tick_params(axis='x', labelrotation=20, labelsize=9)
        ax.tick_params(axis='y', labelsize=9)
        st.pyplot(fig, clear_figure=True)

    # -------------------------
    # Row 2: Churn by Gender + Correlation Heatmap
    # -------------------------
    col3, col4 = st.columns(2)

    with col3:
        st.markdown("### Churn Rate by Gender")
        gender = (
            filtered_df.groupby("Gender")["Exited"]
            .mean()
            .reset_index()
            .sort_values("Exited", ascending=False)
        )

        fig, ax = plt.subplots(figsize=(4.5, 3))
        sns.barplot(data=gender, x="Gender", y="Exited", ax=ax)
        ax.set_title("Churn Rate by Gender", fontsize=11)
        ax.tick_params(axis='both', labelsize=9)
        st.pyplot(fig, clear_figure=True)

    with col4:
        st.markdown("### Correlation Heatmap")
        numeric_cols = [
            "CreditScore", "Age", "Tenure", "Balance",
            "NumOfProducts", "HasCrCard", "IsActiveMember",
            "EstimatedSalary", "Exited"
        ]
        corr = filtered_df[numeric_cols].corr()

        fig, ax = plt.subplots(figsize=(5.2, 3.6))
        sns.heatmap(
            corr,
            annot=True,
            cmap="coolwarm",
            fmt=".2f",
            ax=ax,
            annot_kws={"size": 7}
        )
        ax.set_title("Correlation Heatmap", fontsize=11)
        ax.tick_params(axis='both', labelsize=8)
        st.pyplot(fig, clear_figure=True)

    # -------------------------
    # Row 3: Age + Balance Distributions
    # -------------------------
    col5, col6 = st.columns(2)

    with col5:
        st.markdown("### Age Distribution by Churn")
        fig, ax = plt.subplots(figsize=(5, 3))
        sns.histplot(
            data=filtered_df,
            x="Age",
            hue="Exited",
            bins=25,
            kde=True,
            stat="density",
            common_norm=False,
            ax=ax
        )
        ax.set_title("Age Distribution by Exited", fontsize=11)
        ax.tick_params(axis='both', labelsize=9)
        st.pyplot(fig, clear_figure=True)

    with col6:
        st.markdown("### Balance Distribution by Churn")
        fig, ax = plt.subplots(figsize=(5, 3))
        sns.histplot(
            data=filtered_df,
            x="Balance",
            hue="Exited",
            bins=25,
            kde=True,
            stat="density",
            common_norm=False,
            ax=ax
        )
        ax.set_title("Balance Distribution by Exited", fontsize=11)
        ax.tick_params(axis='both', labelsize=9)
        st.pyplot(fig, clear_figure=True)

    # -------------------------
    # Row 4: Boxplot + Geography Summary
    # -------------------------
    col7, col8 = st.columns(2)

    with col7:
        st.markdown("### Boxplot by Churn")
        box_feature = st.selectbox(
            "Select numeric feature for boxplot",
            ["Age", "Balance", "CreditScore", "EstimatedSalary", "Tenure"],
            key="box_feature_select"
        )

        fig, ax = plt.subplots(figsize=(4.8, 3.2))
        sns.boxplot(data=filtered_df, x="Exited", y=box_feature, ax=ax)
        ax.set_title(f"{box_feature} by Exited", fontsize=11)
        ax.tick_params(axis='both', labelsize=9)
        st.pyplot(fig, clear_figure=True)

    with col8:
        st.markdown("### Geography Summary")
        geo_summary = build_geo_summary(filtered_df)
        st.dataframe(
            geo_summary[["Geography", "customer_count", "churn_count", "churn_rate", "avg_balance", "avg_salary"]],
            use_container_width=True,
            height=250
        )

    # -------------------------
    # Row 5: Full-width Geography Map
    # -------------------------
    st.markdown("### Geography Map")
    geo_summary = build_geo_summary(filtered_df)

    fig_map = px.scatter_geo(
        geo_summary,
        lat="lat",
        lon="lon",
        size="customer_count",
        color="churn_rate",
        hover_name="Geography",
        hover_data={
            "customer_count": True,
            "churn_count": True,
            "churn_rate": ':.2%',
            "avg_balance": ':.2f',
            "avg_salary": ':.2f',
            "lat": False,
            "lon": False
        },
        color_continuous_scale="Reds",
        title="Customer Churn by Geography",
        projection="natural earth"
    )

    fig_map.update_layout(height=420, margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig_map, use_container_width=True)
# -------------------------
# Model Performance Page
# -------------------------
elif page == "Model Performance":
    st.subheader("Model Performance")

    metrics_path = os.path.join(cfg["paths"]["metrics_dir"], "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            metrics = json.load(f)

        c1, c2, c3 = st.columns(3)
        c1.metric("Accuracy", f"{metrics['accuracy']:.4f}")
        c2.metric("Precision", f"{metrics['precision']:.4f}")
        c3.metric("Recall", f"{metrics['recall']:.4f}")

        c4, c5 = st.columns(2)
        c4.metric("F1 Score", f"{metrics['f1']:.4f}")
        c5.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")

        st.json(metrics)
    else:
        st.warning("metrics.json not found. Train the model first.")

# -------------------------
# Batch Prediction Page
# -------------------------
elif page == "Batch Prediction":
    st.subheader("Batch Prediction")

    uploaded_file = st.file_uploader("Upload a CSV file for scoring", type=["csv"])

    if uploaded_file is not None:
        input_df = pd.read_csv(uploaded_file)
        st.markdown("### Uploaded Data Preview")
        st.dataframe(input_df.head(), use_container_width=True)

        model = load_model()

        required_drop_cols = ["CustomerId", "Exited", "feature_created_at"]
        X_input = input_df.copy()
        for col in required_drop_cols:
            if col in X_input.columns:

                X_input = X_input.drop(columns=[col])


        if st.button("Run Prediction"):
            probs = model.predict_proba(X_input)[:, 1]
            preds = model.predict(X_input)

            result_df = input_df.copy()
            result_df["churn_probability"] = probs
            result_df["predicted_exited"] = preds

            st.markdown("### Prediction Results")
            st.dataframe(result_df.head(20), use_container_width=True)

            csv = result_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Predictions",
                data=csv,
                file_name="churn_predictions.csv",
                mime="text/csv"
            )
elif page == "Pipeline Workflow":
    st.subheader("End-to-End Data & ML Pipeline")

    dot = r"""
    digraph Pipeline {
      rankdir=LR;
      compound=true;
      node [shape=box, style="rounded,filled", fontname="Arial", color="#444444"];

      /* ================= DATA PIPELINE ================= */
      subgraph cluster_data {
        label="Data Pipeline (Bronze → Silver → Gold)";
        style="rounded,dashed";
        color="#BBBBBB";

        Source [label="Source\nCSV (URL)", fillcolor="#E8F4FF"];
        Ingest [label="Ingestion\n(pandas → MySQL)", fillcolor="#E8F4FF"];

        Bronze [label="Bronze Layer\nRaw (append-only)", fillcolor="#FFF3CD"];

        Clean [label="Cleaning\ncast • dedup • validate", fillcolor="#E8F4FF"];
        Silver [label="Silver Layer\nClean & trusted", fillcolor="#D1F2EB"];

        Feat [label="Feature Eng.\nGold features", fillcolor="#E8F4FF"];
        Gold [label="Gold Layer\nML-ready", fillcolor="#D6EAF8"];
      }

      /* ================= ANALYTICS ================= */
      subgraph cluster_eda {
        label="EDA & Reporting";
        style="rounded,dashed";
        color="#BBBBBB";

        EDA [label="EDA Engine\ncharts + stats", fillcolor="#E8F4FF"];
        EDAOut [label="EDA Outputs\nPNG • JSON • CSV", fillcolor="#FDE2E2"];
      }

      /* ================= ML PIPELINE ================= */
      subgraph cluster_ml {
        label="ML Pipeline";
        style="rounded,dashed";
        color="#BBBBBB";

        Train [label="Training\nLR • RF • XGB", fillcolor="#E8F4FF"];
        Artifacts [label="Artifacts\nmodel + metrics", fillcolor="#E2F0CB"];
      }

      /* ================= APPLICATION ================= */
      subgraph cluster_app {
        label="Application Layer";
        style="rounded,dashed";
        color="#BBBBBB";

        App [label="Streamlit App\nEDA • Insights • Predict", fillcolor="#E8F4FF"];
        Predict [label="Batch Scoring\nUpload → Download", fillcolor="#E8F4FF"];
      }

      /* ================= FLOW ================= */
      Source -> Ingest -> Bronze -> Clean -> Silver -> Feat -> Gold;

      Silver -> EDA -> EDAOut;
      Gold -> Train -> Artifacts;

      /* App connections */
      Silver -> App;
      Gold -> App;
      EDAOut -> App;
      Artifacts -> App;

      App -> Predict;
    }
    """

    st.graphviz_chart(dot, use_container_width=True)

    st.markdown("""
    ### How to read this workflow
    - **Bronze** → raw, immutable ingestion layer (audit + replay).
    - **Silver** → cleaned, validated, reliable dataset.
    - **Gold** → feature-engineered data for ML + analytics.
    - **ML Pipeline** → trains multiple models and selects the best.
    - **App Layer** → central interface for EDA, insights, and predictions.
    """)