"""
FRED API Fetcher
----------------
Fetches macroeconomic indicators from the Federal Reserve (FRED).
All data is FREE. No credit card needed.

Get your free API key at: https://fred.stlouisfed.org/docs/api/api_key.html
"""

import pandas as pd
from fredapi import Fred
from datetime import datetime, timedelta
from loguru import logger
import sys

sys.path.append(".")
from config import FRED_API_KEY, FRED_INDICATORS

# ─── Setup logging ───────────────────────────────────────────
logger.add("logs/fred_fetcher.log", rotation="1 day")


class FREDFetcher:
    def __init__(self):
        self.fred = Fred(api_key=FRED_API_KEY)
        self.indicators = FRED_INDICATORS

    def fetch_single(self, series_id: str, start_date: str = None, end_date: str = None) -> pd.Series:
        """Fetch a single FRED series."""
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=365 * 5)).strftime("%Y-%m-%d")
        if end_date is None:
            end_date = datetime.now().strftime("%Y-%m-%d")

        logger.info(f"Fetching {series_id} from {start_date} to {end_date}")
        data = self.fred.get_series(series_id, start_date, end_date)
        return data

    def fetch_all(self, start_date: str = None, lookback_years: int = 5) -> pd.DataFrame:
        """
        Fetch all configured indicators and return as a single DataFrame.
        Handles different frequencies (monthly, quarterly, daily) by resampling to monthly.
        """
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=365 * lookback_years)).strftime("%Y-%m-%d")

        all_series = {}
        for name, series_id in self.indicators.items():
            try:
                series = self.fetch_single(series_id, start_date=start_date)
                # Resample everything to monthly frequency, forward fill gaps
                series = series.resample("MS").last().ffill()
                all_series[name] = series
                logger.success(f"✓ Fetched {name} ({series_id}): {len(series)} observations")
            except Exception as e:
                logger.error(f"✗ Failed to fetch {name} ({series_id}): {e}")

        # Combine into single DataFrame
        df = pd.DataFrame(all_series)
        df.index.name = "date"
        df = df.dropna(how="all")

        logger.success(f"Fetched {len(df)} monthly observations across {len(df.columns)} indicators")
        return df

    def fetch_latest(self) -> dict:
        """Fetch only the most recent value for each indicator (for streaming)."""
        latest = {}
        for name, series_id in self.indicators.items():
            try:
                series = self.fred.get_series_latest_release(series_id)
                latest[name] = {
                    "series_id": series_id,
                    "value": float(series.iloc[-1]),
                    "date": str(series.index[-1].date()),
                    "fetched_at": datetime.utcnow().isoformat()
                }
            except Exception as e:
                logger.error(f"Failed to fetch latest {name}: {e}")

        return latest

    def compute_yoy_changes(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute year-over-year percentage changes.
        More meaningful for causal analysis than raw levels.
        """
        df_changes = df.pct_change(periods=12) * 100  # 12 months = 1 year
        df_changes.columns = [f"{col}_yoy_pct" for col in df_changes.columns]
        return df_changes


# ─── Run standalone ──────────────────────────────────────────
if __name__ == "__main__":
    import os
    os.makedirs("logs", exist_ok=True)
    os.makedirs("data", exist_ok=True)

    fetcher = FREDFetcher()

    # Fetch 5 years of data
    logger.info("Starting FRED data fetch...")
    df = fetcher.fetch_all(lookback_years=5)

    # Compute YoY changes
    df_changes = fetcher.compute_yoy_changes(df)

    # Save locally first (before BigQuery setup)
    df.to_csv("data/indicators_raw.csv")
    df_changes.to_csv("data/indicators_yoy.csv")

    logger.success(f"Saved to data/indicators_raw.csv and data/indicators_yoy.csv")

    # Preview
    print("\n📊 Latest values:")
    print(df.tail(3).to_string())
    print("\n📈 YoY Changes (last 3 months):")
    print(df_changes.tail(3).to_string())

    # Fetch latest for streaming
    latest = fetcher.fetch_latest()
    print("\n🔴 Live latest values:")
    for name, info in latest.items():
        print(f"  {name}: {info['value']:.2f} (as of {info['date']})")
