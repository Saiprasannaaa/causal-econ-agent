# 🧠 Causal Economic Policy Intelligence Agent

> An autonomous AI agent that streams real-time macroeconomic indicators, discovers causal relationships, simulates policy interventions counterfactually, and reasons about economic outcomes — before policies are enacted.

---

## 🚨 The Problem

Governments and central banks make trillion-dollar decisions based on **correlational economics**.

- Did inflation drop because of the rate hike — or because supply chains recovered?
- Will a tax cut stimulate growth — or just inflate asset prices?
- Nobody knows *causally*. They find out years later.

**This system answers those questions in real-time.**

---

## 🏗️ Architecture

```
FRED API + World Bank API + Alpha Vantage
            ↓
      GCP Pub/Sub (streaming)
            ↓
      BigQuery (feature store)
            ↓
  Causal Discovery Engine (NOTEARS / DoWhy)
  → Live causal graph (updates every hour)
  → Causal drift detection
            ↓
  Agentic Reasoning Core (LangChain + Gemini)
  → Tool 1: query_causal_graph()
  → Tool 2: run_counterfactual()
  → Tool 3: fetch_latest_indicators()
            ↓
  Autonomous Hypothesis Generation
  → "Rate hike will increase unemployment by 0.8%"
  → "Causal link between inflation→spending has weakened"
            ↓
  Streamlit Dashboard (live graph + agent feed)
            ↓
  Cloud Run (deployed, public URL)
```

---

## 📦 Tech Stack

| Layer | Tool |
|---|---|
| Data Sources | FRED API, World Bank, Alpha Vantage |
| Streaming | GCP Pub/Sub |
| Storage | BigQuery |
| Causal Discovery | NOTEARS via gCastle, CausalNex |
| Counterfactual | DoWhy |
| Agent Framework | LangChain + Gemini (Vertex AI) |
| Visualization | Streamlit + Plotly + NetworkX |
| Deployment | Cloud Run + Docker |
| Monitoring | GCP Cloud Monitoring |

---

## 📁 Project Structure

```
causal-econ-agent/
├── data_pipeline/
│   ├── fred_fetcher.py        # Fetch from FRED API
│   ├── worldbank_fetcher.py   # Fetch from World Bank
│   ├── pubsub_publisher.py    # Stream to GCP Pub/Sub
│   └── bigquery_loader.py     # Load into BigQuery
├── causal_engine/
│   ├── causal_discovery.py    # NOTEARS causal graph
│   ├── drift_detector.py      # Detect causal drift
│   └── counterfactual.py      # DoWhy interventions
├── agent/
│   ├── tools.py               # Agent tool definitions
│   ├── agent_core.py          # LangChain agent setup
│   └── hypothesis_logger.py   # Log agent reasoning
├── dashboard/
│   └── app.py                 # Streamlit dashboard
├── deployment/
│   ├── Dockerfile
│   └── cloudbuild.yaml
├── notebooks/
│   └── 01_exploration.ipynb   # EDA + causal baseline
├── config.py                  # All config + API keys
├── main.py                    # Entry point
└── requirements.txt
```

---

## 🗓️ Build Plan

| Week | Focus | Deliverable |
|---|---|---|
| 1 | Data pipeline + causal baseline | Live data in BigQuery + static causal graph |
| 2 | Live causal graph engine | Graph updating in real-time + drift detection |
| 3 | Agentic reasoning core | Agent autonomously generating hypotheses |
| 4 | Integration + polish + deploy | Live deployed system + demo video |

---

## 🚀 Quick Start

```bash
# 1. Clone and install
git clone <your-repo>
cd causal-econ-agent
pip install -r requirements.txt

# 2. Set up environment variables
cp .env.example .env
# Fill in your API keys

# 3. Run data pipeline
python data_pipeline/fred_fetcher.py

# 4. Run causal discovery
python causal_engine/causal_discovery.py

# 5. Start agent
python agent/agent_core.py

# 6. Launch dashboard
streamlit run dashboard/app.py
```

---

## 📊 Indicators Tracked

- **Inflation Rate** (CPI) — FRED: CPIAUCSL
- **Federal Funds Rate** — FRED: FEDFUNDS
- **Unemployment Rate** — FRED: UNRATE
- **GDP Growth Rate** — FRED: A191RL1Q225SBEA
- **Consumer Sentiment** — FRED: UMCSENT
- **10Y Treasury Yield** — FRED: DGS10
- **M2 Money Supply** — FRED: M2SL

---

## 💡 Example Agent Output

```
[AGENT - 14:32:01] Monitoring causal graph...
[AGENT - 14:32:03] ANOMALY DETECTED: Causal link FEDFUNDS→UNRATE has weakened by 34% over last 30 days
[AGENT - 14:32:05] HYPOTHESIS: Possible supply-side shock decoupling rate-unemployment relationship
[AGENT - 14:32:08] Running counterfactual: What if FEDFUNDS increases by 0.5%?
[AGENT - 14:32:11] RESULT: Under current causal structure, 0.5% rate hike → inflation -0.2%, unemployment +0.4%
[AGENT - 14:32:11] WARNING: Effect weaker than historical average. Supply shock likely dominant driver.
```
