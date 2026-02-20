# 🧠 Causal Economic Policy Intelligence Agent

> An autonomous AI system that streams real Federal Reserve data, discovers causal relationships between economic variables, simulates policy interventions, and generates economic hypotheses — without human intervention.

🌐 **Live Demo:** [https://causal-econ-agent-184788370046.us-central1.run.app](https://causal-econ-agent-184788370046.us-central1.run.app)

---

## 🚀 What This Does

Most economic tools find **correlations**. This system finds **causes**.

It answers questions like:
- *If the Fed raises rates by 0.5%, what actually happens to inflation?*
- *Is M2 money supply causing inflation — or just correlated with it?*
- *What causal relationships have structurally changed since last month?*

The system independently rediscovered the **Phillips Curve** (unemployment causes inflation) and **Friedman's monetary theory** (M2 supply causes inflation) from raw Federal Reserve data — with no economics programmed in.

---

## 🏗️ Architecture

```
FRED API (Federal Reserve)
        │
        ▼
[fred_fetcher.py] ──── Fetches 7 indicators, 5 years monthly data
        │
        ▼
[pubsub_publisher.py] ── Streams to GCP Pub/Sub
        │
   ┌────┴────┐
   ▼         ▼
[BigQuery]  [pubsub_subscriber.py] ── Listens, triggers causal update
causal_econ.indicators
   │         │
   └────┬────┘
        ▼
[causal_discovery.py] ── Granger Causality → DAG (causal graph)
        │
        ▼
[drift_detector.py] ──── Detects structural causal changes
        │
        ▼
[counterfactual.py] ───── do-calculus policy simulations
        │
        ▼
[agent.py] ────────────── LangChain + Gemini autonomous reasoning
        │
        ▼
[app.py] ──────────────── Streamlit live dashboard
```

---

## 📊 Discovered Causal Relationships

From 5 years of real Federal Reserve data (no economics pre-programmed):

| Cause | Effect | Strength |
|-------|--------|----------|
| M2 Money Supply | Consumer Sentiment | 0.996 |
| M2 Money Supply | Unemployment Rate | 0.994 |
| **Unemployment Rate** | **Inflation Rate** | **0.986 — Phillips Curve ✓** |
| Treasury Yield 10Y | Federal Funds Rate | 0.973 |
| Inflation Rate | Treasury Yield 10Y | 0.969 |
| **M2 Money Supply** | **Inflation Rate** | **0.964 — Friedman ✓** |

---

## 🤖 Agent Output Example

```
HYPOTHESIS:
The US economy shows signs of stagflation. Rising inflation and unemployment,
coupled with falling consumer sentiment, are concerning. The rising M2 money
supply is the primary driver of inflation. Raising the federal funds rate alone
may not be effective — the causal graph shows no direct link from fed rate to
inflation. Contractionary monetary policy focused on M2 reduction is needed.

POLICY SIMULATION:
→ Decrease M2 by $528B: Inflation estimated to DROP by 67.3 units (medium confidence)
→ Raise Fed rate to 5.5%: No causal path to inflation in current graph
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Data Source | FRED API (Federal Reserve) |
| Streaming | GCP Cloud Pub/Sub |
| Cloud Storage | GCP BigQuery |
| Causal Discovery | Granger Causality (statsmodels) |
| Counterfactual | Pearl's do-calculus (DoWhy) |
| Agent Framework | LangChain + LangGraph |
| LLM | Google Gemini 2.0 Flash |
| Dashboard | Streamlit + Plotly |
| Deployment | GCP Cloud Run + Docker |
| Language | Python 3.11 |

---

## 📁 Project Structure

```
causal-econ-agent/
├── fred_fetcher.py          # FRED API data pipeline
├── bigquery_loader.py       # GCP BigQuery cloud storage
├── pubsub_publisher.py      # GCP Pub/Sub streaming publisher
├── pubsub_subscriber.py     # GCP Pub/Sub live consumer
├── causal_discovery.py      # Causal graph discovery engine
├── counterfactual.py        # do-calculus policy simulator
├── drift_detector.py        # Causal drift detection
├── agent.py                 # LangChain + Gemini autonomous agent
├── app.py                   # Streamlit live dashboard
├── Dockerfile               # Container definition
├── requirements.txt         # Python dependencies
└── data/
    ├── indicators_raw.csv   # 5 years Federal Reserve data
    └── causal_graph.json    # Discovered causal relationships
```

## 📈 Dashboard Features

- **Live Indicators** — Real-time Federal Reserve metrics with 3-month trend deltas
- **Causal Graph** — Interactive network visualization of discovered causal DAG
- **Simulations** — Counterfactual policy simulator
- **Agent Hypotheses** — Live feed of autonomous AI economic analyses

---

## 🎯 Novel Contributions

1. **Causal Discovery from Live Streaming Data** — Not just correlation, actual causation
2. **Counterfactual Policy Simulation** — Pearl's do-calculus applied to macroeconomics
3. **Causal Drift Detection** — Alerts when economic relationships structurally change
4. **Fully Autonomous Agent** — Monitors, hypothesizes, and simulates without prompting
5. **End-to-End GCP Pipeline** — FRED → Pub/Sub → BigQuery → Dashboard in real-time

---

## 👤 Author

**Nandigam Sai Prasanna**  
VIT-AP University Graduate| AI/ML Engineer | Full Stack Engineer
[GitHub](https://github.com/Saiprasannaaa)

---

*Built with real Federal Reserve data. All causal relationships discovered autonomously.*