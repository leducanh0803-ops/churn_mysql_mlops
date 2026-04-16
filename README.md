# 📊 Customer Churn Prediction with MySQL & MLOps

## 🚀 Overview

This project builds an **end-to-end machine learning pipeline** to predict customer churn. It integrates **MySQL for data storage**, **data processing modules**, and **ML model training + evaluation**, following an **MLOps-style workflow**.

The system covers:

* Data ingestion from SQL
* Data cleaning & feature engineering
* Exploratory Data Analysis (EDA)
* Model training & evaluation
* Batch inference
* Simple deployment interface

---

## 🏗️ Project Structure

```
churn_mysql_mlops/
│
├── app/                  # Application layer (API / interface)
├── artifacts/            # Saved models & evaluation results
│   ├── models/
│   └── metrics/
│
├── config/               # Configuration files (YAML)
├── eda/                  # EDA scripts, charts, reports
├── interference/         # Batch prediction pipeline
├── logs/                 # Pipeline logs
│
├── sql/                  # SQL scripts (tables, views)
├── training/             # Model training & evaluation
│
├── module_1_ingestion.py
├── module_2_cleaning.py
├── module_3_features.py
├── main.py               # Main pipeline entry point
├── requirements.txt
└── README.md
```

---

## ⚙️ Pipeline Workflow

### 1. Data Ingestion

* Extract data from **MySQL database**
* Load into processing pipeline

### 2. Data Cleaning

* Handle missing values
* Normalize formats
* Remove inconsistencies

### 3. Feature Engineering

* Encode categorical variables
* Scale numerical features
* Create derived features

### 4. EDA (Exploratory Data Analysis)

* Distribution plots
* Correlation heatmap
* Churn segmentation analysis

### 5. Model Training

* Train multiple ML models
* Compare performance
* Select best model automatically

### 6. Evaluation

* Metrics stored in:

  * `metrics.json`
  * `model_comparison.csv`

### 7. Inference

* Batch prediction using trained model
* Output predictions for new data

---

## 📈 Results

* Best model saved in:

```
artifacts/models/best_model.joblib
```

* Evaluation metrics stored in:

```
artifacts/metrics/
```

---

## 🛠️ Tech Stack

* **Python**
* **MySQL**
* **Pandas, NumPy**
* **Scikit-learn**
* **Matplotlib / Seaborn**
* **Joblib**
* **YAML (config management)**

---

## ▶️ How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set up database

Run SQL scripts:

```sql
sql/01_create_tables.sql
sql/02_views.sql
```

### 3. Configure project

Edit:

```
config/config.yaml
```

---

### 4. Run full pipeline

```bash
python main.py
```

---

### 5. Run training separately

```bash
python training/train_model.py
```

---

### 6. Run batch prediction

```bash
python interference/batch_predict.py
```

---

## 📊 EDA Outputs

EDA charts are saved in:

```
eda/charts/
```

Includes:

* Churn distribution
* Feature distributions
* Correlation heatmap

---

## 🔍 Key Features

* Modular pipeline design
* Config-driven workflow
* Model comparison & automatic selection
* Reproducible ML pipeline
* Separation of concerns (data, training, inference)

---

## 📌 Future Improvements

* Add API deployment (FastAPI / Flask)
* Dockerize the pipeline
* Add CI/CD pipeline
* Real-time prediction system
* Model monitoring

---

## 👤 Author

**Duc Anh Le**

---

## 📄 License

This project is licensed under the MIT License.

