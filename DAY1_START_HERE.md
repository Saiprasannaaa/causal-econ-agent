# 🚀 Week 1, Day 1 — Getting Started Guide

## Your goal today: Get real economic data flowing on your machine

---

## Step 0: Prerequisites (30 mins)

### Get your free API keys:
1. **FRED API Key** (Federal Reserve data — completely free)
   - Go to: https://fred.stlouisfed.org/docs/api/api_key.html
   - Sign up → Request API key → Instant approval
   
2. **Alpha Vantage** (financial data — free tier)
   - Go to: https://www.alphavantage.co/support/#api-key
   - One-click free key

3. **GCP Setup**
   - Go to: https://console.cloud.google.com
   - Create new project: "causal-econ-agent"
   - Enable APIs: Pub/Sub, BigQuery, Vertex AI, Cloud Run
   - Create service account → Download JSON key

---

## Step 1: Setup Environment (15 mins)

```bash
# Clone/create project
cd causal-econ-agent

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Mac/Linux
# venv\Scripts\activate   # Windows

# Install dependencies (start with core ones first)
pip install pandas fredapi requests python-dotenv loguru networkx plotly streamlit

# Copy and fill .env
cp .env.example .env
# Edit .env with your API keys
```

---

## Step 2: Fetch Your First Real Economic Data (10 mins)

```bash
python data_pipeline/fred_fetcher.py
```

**Expected output:**
```
✓ Fetched inflation_rate (CPIAUCSL): 60 observations
✓ Fetched federal_funds_rate (FEDFUNDS): 60 observations
✓ Fetched unemployment_rate (UNRATE): 60 observations
...
Saved to data/indicators_raw.csv

📊 Latest values:
                    inflation_rate  federal_funds_rate  unemployment_rate ...
date
2024-09-01              314.686             5.33              4.1
2024-10-01              315.664             5.33              4.1
2024-11-01              316.440             4.83              4.2
```

---

## Step 3: Run Basic Causal Discovery (20 mins)

```bash
# Install causal libraries
pip install statsmodels scipy

python causal_engine/causal_discovery.py
```

**Expected output:**
```
Running causal discovery on 60 observations, 7 variables

📊 Discovered Causal Relationships:
==================================================
  federal_funds_rate → inflation_rate  ████████ (0.821)
  m2_money_supply → inflation_rate     ██████ (0.643)
  inflation_rate → treasury_yield_10y  █████ (0.511)
  ...

🔍 What causes inflation_rate?
  → ['federal_funds_rate', 'm2_money_supply']

Graph saved to data/causal_graph.json
```

---

## Step 4: Run the Dashboard (5 mins)

```bash
pip install streamlit plotly
streamlit run dashboard/app.py
```

Open browser → `http://localhost:8501`

You'll see:
- Live economic indicator trends
- Interactive causal graph network
- Counterfactual simulator in sidebar

---

## Step 5: Test Counterfactual Simulation (10 mins)

```bash
python causal_engine/counterfactual.py
```

**Expected output:**
```
🧪 Counterfactual Simulation Result
==================================================
  Intervention: federal_funds_rate 5.33 → 5.83 (Δ+0.500)
  Target: unemployment_rate
  Estimated Effect: +0.3821
  New Estimated Value: 4.4821
  Confidence: medium
  Interpretation: A 0.50 unit increase in federal_funds_rate is estimated 
                  to moderately increase unemployment_rate by 0.382 units...
  Causal Path: federal_funds_rate → unemployment_rate
```

---

## Today's Success Criteria ✅

- [ ] FRED API key obtained
- [ ] `data/indicators_raw.csv` created with 5 years of data
- [ ] `data/causal_graph.json` created with discovered causal relationships
- [ ] Dashboard running locally showing indicator charts
- [ ] At least one counterfactual simulation ran successfully

---

## Week 1 Goals

| Day | Goal |
|-----|------|
| Day 1 | ✅ Data fetching + basic causal graph (TODAY) |
| Day 2 | BigQuery setup + data loading to cloud |
| Day 3 | Pub/Sub streaming pipeline |
| Day 4 | Causal drift detection working |
| Day 5 | Full Week 1 integration + GCP data flowing |

---

## Papers to Read This Week (while code runs)

1. **NOTEARS** (30 mins): https://arxiv.org/abs/1803.01422
   - The algorithm that discovers causal graphs from data
   - Read Abstract + Section 1 + Section 3

2. **DoWhy intro** (20 mins): https://www.pywhy.org/dowhy/v0.11.1/
   - The library for counterfactual simulation
   - Read the "Getting Started" guide

3. **Granger Causality** (15 mins): Wikipedia article
   - The simpler fallback method we use
   - Good for understanding the difference between correlation and causation

---

## If You Get Stuck

Common issues:
- **FRED API rate limit**: Add `time.sleep(0.5)` between fetches
- **Causal graph has no edges**: Try `threshold=0.3` in `_correlation_fallback()`
- **BigQuery auth error**: Make sure `GOOGLE_APPLICATION_CREDENTIALS` points to your JSON key

---

## Day 2 Preview

Tomorrow you'll connect to GCP:
```bash
# Enable BigQuery
python data_pipeline/bigquery_loader.py

# This stores your data in the cloud
# Then you can query it from anywhere
```
