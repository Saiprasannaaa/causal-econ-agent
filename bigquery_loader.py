"""
Day 2 - BigQuery Loader
------------------------
Loads your economic indicator data into BigQuery (GCP's cloud data warehouse).
After this, your data lives in the cloud — not just on your laptop.

Run with: python3 bigquery_loader.py
"""

import pandas as pd
from google.cloud import bigquery
from datetime import datetime
from loguru import logger
import os
from dotenv import load_dotenv

load_dotenv()

GCP_PROJECT_ID = os.getenv("GCP_PROJECT_ID", "causal-econ-agent")
DATASET_ID = "causal_econ"
TABLE_ID = "indicators"
FULL_TABLE_ID = f"{GCP_PROJECT_ID}.{DATASET_ID}.{TABLE_ID}"


def create_dataset(client):
    """Create BigQuery dataset if it doesn't exist."""
    dataset_ref = client.dataset(DATASET_ID)
    try:
        client.get_dataset(dataset_ref)
        logger.info(f"Dataset '{DATASET_ID}' already exists")
    except Exception:
        dataset = bigquery.Dataset(dataset_ref)
        dataset.location = "US"
        client.create_dataset(dataset)
        logger.success(f"✓ Created dataset '{DATASET_ID}'")


def create_table(client):
    """Create indicators table with schema."""
    schema = [
        bigquery.SchemaField("date", "DATE", mode="REQUIRED"),
        bigquery.SchemaField("inflation_rate", "FLOAT"),
        bigquery.SchemaField("federal_funds_rate", "FLOAT"),
        bigquery.SchemaField("unemployment_rate", "FLOAT"),
        bigquery.SchemaField("gdp_growth", "FLOAT"),
        bigquery.SchemaField("consumer_sentiment", "FLOAT"),
        bigquery.SchemaField("treasury_yield_10y", "FLOAT"),
        bigquery.SchemaField("m2_money_supply", "FLOAT"),
        bigquery.SchemaField("loaded_at", "TIMESTAMP"),
    ]

    table_ref = client.dataset(DATASET_ID).table(TABLE_ID)
    try:
        client.get_table(table_ref)
        logger.info(f"Table '{TABLE_ID}' already exists")
    except Exception:
        table = bigquery.Table(table_ref, schema=schema)
        client.create_table(table)
        logger.success(f"✓ Created table '{TABLE_ID}'")


def load_data(client, df):
    """Load pandas DataFrame into BigQuery."""
    df = df.reset_index()
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["loaded_at"] = datetime.utcnow()

    # Drop rows where all indicators are null
    indicator_cols = [c for c in df.columns if c not in ["date", "loaded_at"]]
    df = df.dropna(subset=indicator_cols, how="all")

    job_config = bigquery.LoadJobConfig(
        write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
    )

    job = client.load_table_from_dataframe(df, FULL_TABLE_ID, job_config=job_config)
    job.result()
    logger.success(f"✓ Loaded {len(df)} rows into BigQuery: {FULL_TABLE_ID}")


def query_data(client, months=6):
    """Query recent data back from BigQuery to verify it's there."""
    query = f"""
        SELECT *
        FROM `{FULL_TABLE_ID}`
        WHERE date >= DATE_SUB(CURRENT_DATE(), INTERVAL {months} MONTH)
        ORDER BY date DESC
        LIMIT 5
    """
    df = client.query(query).to_dataframe()
    return df


if __name__ == "__main__":
    logger.info("Starting BigQuery setup...")

    # Initialize client
    client = bigquery.Client(project=GCP_PROJECT_ID)
    logger.success(f"✓ Connected to GCP project: {GCP_PROJECT_ID}")

    # Setup dataset and table
    create_dataset(client)
    create_table(client)

    # Load your existing data
    try:
        df = pd.read_csv("data/indicators_raw.csv", index_col="date", parse_dates=True)
        df = df.dropna(how="all")
        logger.info(f"Loaded {len(df)} rows from local CSV")
    except FileNotFoundError:
        logger.error("data/indicators_raw.csv not found! Run fred_fetcher.py first.")
        exit(1)

    load_data(client, df)

    # Verify by querying back
    logger.info("Verifying data in BigQuery...")
    result = query_data(client)
    print("\n✅ Data in BigQuery (latest 5 rows):")
    print(result[["date", "inflation_rate", "federal_funds_rate", "unemployment_rate"]].to_string())
    print(f"\n🎉 Your data is now in the cloud at: {FULL_TABLE_ID}")
