import os
from dotenv import load_dotenv

load_dotenv()

# API Keys
FRED_API_KEY = os.getenv("FRED_API_KEY")

# Economic Indicators (FRED Series IDs)
FRED_INDICATORS = {
    "inflation_rate":       "CPIAUCSL",
    "federal_funds_rate":   "FEDFUNDS",
    "unemployment_rate":    "UNRATE",
    "gdp_growth":           "A191RL1Q225SBEA",
    "consumer_sentiment":   "UMCSENT",
    "treasury_yield_10y":   "DGS10",
    "m2_money_supply":      "M2SL",
}