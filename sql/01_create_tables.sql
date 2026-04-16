CREATE DATABASE IF NOT EXISTS churn_mlops;
USE churn_mlops;


CREATE TABLE IF NOT EXISTS bronze_churn_raw (
    bronze_id BIGINT AUTO_INCREMENT PRIMARY KEY,
    batch_id VARCHAR(64),
    source_file VARCHAR(255),
    ingested_at DATETIME,

    RowNumber TEXT,
    CustomerId TEXT,
    Surname TEXT,
    CreditScore TEXT,
    Geography TEXT,
    Gender TEXT,
    Age TEXT,
    Tenure TEXT,
    Balance TEXT,
    NumOfProducts TEXT,
    HasCrCard TEXT,
    IsActiveMember TEXT,
    EstimatedSalary TEXT,
    Exited TEXT
);


CREATE TABLE IF NOT EXISTS bronze_ingestion_log (
    log_id BIGINT AUTO_INCREMENT PRIMARY KEY,
    batch_id VARCHAR(64),
    source_file VARCHAR(255),
    ingested_at DATETIME,
    row_count INT,
    column_count INT,
    notes TEXT
);

-- Silver: typed and cleaned
CREATE TABLE IF NOT EXISTS silver_churn_clean (
    CustomerId BIGINT PRIMARY KEY,
    RowNumber INT,
    Surname VARCHAR(255),
    CreditScore INT,
    Geography VARCHAR(50),
    Gender VARCHAR(20),
    Age INT,
    Tenure INT,
    Balance DECIMAL(15,2),
    NumOfProducts INT,
    HasCrCard TINYINT,
    IsActiveMember TINYINT,
    EstimatedSalary DECIMAL(15,2),
    Exited TINYINT,
    cleaned_at DATETIME
);

-- Gold: feature engineered
CREATE TABLE IF NOT EXISTS gold_churn_features (
    CustomerId BIGINT PRIMARY KEY,
    CreditScore INT,
    Geography VARCHAR(50),
    Gender VARCHAR(20),
    Age INT,
    Tenure INT,
    Balance DECIMAL(15,2),
    NumOfProducts INT,
    HasCrCard TINYINT,
    IsActiveMember TINYINT,
    EstimatedSalary DECIMAL(15,2),
    balance_zero_flag TINYINT,
    is_senior TINYINT,
    tenure_group VARCHAR(20),
    Exited TINYINT,
    feature_created_at DATETIME
);


