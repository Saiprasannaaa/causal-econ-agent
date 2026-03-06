# Causal Economic Policy Intelligence Agent

> An autonomous AI system that streams live Federal Reserve data, discovers causal relationships between macroeconomic variables, simulates policy interventions, and generates economic hypotheses — without human prompting.

🌐 **Live Demo:** [causal-econ-agent-184788370046.us-central1.run.app](https://causal-econ-agent-184788370046.us-central1.run.app)

---

## Overview

Most economic tools find correlations. This system finds **causes**.

By combining real-time data streaming, causal graph discovery, and an autonomous LLM-powered agent, the system independently rediscovered two foundational macroeconomic theories — the **Phillips Curve** and **Friedman's monetary theory** — from raw Federal Reserve data, with no economics pre-programmed.

**Key questions the system answers autonomously:**
- If the Fed raises rates by 0.5%, what actually happens to inflation?
- Is M2 money supply causing inflation — or just correlated with it?
- What causal relationships have structurally changed since last month?

---

## Architecture

```
FRED API (Federal Reserve)
        │
        ▼
[fred_fetcher.py]         →  Fetches 7 macroeconomic indicators, 5 years of monthly data
        │
        ▼
[pubsub_publisher.py]     →  Streams to GCP Pub/Sub
        │
   ┌────┴────┐
   ▼         ▼
[BigQuery]  [pubsub_subscriber.py]  →  Listens, triggers causal pipeline update
        │
        ▼
[causal_discovery.py]     →  Granger Causality → DAG (causal graph)
        │
        ▼
[drift_detector.py]       →  Detects structural causal changes over time
        │
        ▼
[counterfactual.py]       →  Pearl's do-calculus policy simulations
        │
        ▼
[agent.py]                →  LangChain + Gemini autonomous reasoning engine
        │
        ▼
[app.py]                  →  Streamlit live dashboard
```

---

## Discovered Causal Relationships

Autonomously discovered from 5 years of real Federal Reserve data — no economic theory pre-programmed:

| Cause | Effect | Causal Strength |
|---|---|---|
| M2 Money Supply | Consumer Sentiment | 0.996 |
| M2 Money Supply | Unemployment Rate | 0.994 |
| Unemployment Rate | Inflation Rate | **0.986** — Phillips Curve ✓ |
| Treasury Yield 10Y | Federal Funds Rate | 0.973 |
| Inflation Rate | Treasury Yield 10Y | 0.969 |
| M2 Money Supply | Inflation Rate | **0.964** — Friedman ✓ |

---

## Agent Output — Example Hypothesis

```
HYPOTHESIS:
The US economy shows signs of stagflation. Rising inflation and unemployment,
coupled with falling consumer sentiment, are concerning. The rising M2 money
supply is the primary driver of inflation. Raising the federal funds rate alone
may not be effective — the causal graph shows no direct link from fed rate to
inflation. Contractionary monetary policy focused on M2 reduction is needed.

POLICY SIMULATION:
→ Decrease M2 by $528B    →  Inflation estimated to DROP by 67.3 units (medium confidence)
→ Raise Fed rate to 5.5%  →  No causal path to inflation found in current graph
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Data Source | FRED API (Federal Reserve Economic Data) |
| Streaming | GCP Cloud Pub/Sub |
| Cloud Storage | GCP BigQuery |
| Causal Discovery | Granger Causality (statsmodels) |
| Counterfactual Simulation | Pearl's do-calculus (DoWhy) |
| Agent Framework | LangChain + LangGraph |
| LLM | Google Gemini 2.0 Flash |
| Dashboard | Streamlit + Plotly |
| Deployment | GCP Cloud Run + Docker |
| Language | Python 3.11 |

---

## Dashboard Features

- **Live Indicators** — Real-time Federal Reserve metrics with 3-month trend deltas
- **Causal Graph** — Interactive network visualization of the discovered causal DAG
- **Policy Simulator** — Counterfactual intervention simulator using do-calculus
- **Agent Hypotheses** — Live feed of autonomous AI-generated economic analyses

---

## Project Structure

```
causal-econ-agent/
├── fred_fetcher.py          # FRED API data ingestion pipeline
├── bigquery_loader.py       # GCP BigQuery cloud storage layer
├── pubsub_publisher.py      # GCP Pub/Sub streaming publisher
├── pubsub_subscriber.py     # GCP Pub/Sub live consumer
├── causal_discovery.py      # Causal graph discovery engine (Granger)
├── counterfactual.py        # do-calculus policy simulator (DoWhy)
├── drift_detector.py        # Structural causal drift detection
├── agent.py                 # LangChain + Gemini autonomous agent
├── app.py                   # Streamlit live dashboard
├── tools.py                 # Custom agent tool definitions
├── config.py                # Configuration and environment setup
├── Dockerfile               # Container definition for GCP Cloud Run
├── requirements.txt         # Python dependencies
└── data/
    ├── indicators_raw.csv   # 5 years of Federal Reserve data
    └── causal_graph.json    # Discovered causal relationships (JSON)
```

---

## Novel Contributions

1. **Causal Discovery from Live Streaming Data** — Moves beyond correlation to identify true causal direction from real-time economic data
2. **Counterfactual Policy Simulation** — Applies Pearl's do-calculus to simulate macroeconomic policy interventions
3. **Causal Drift Detection** — Alerts when structural economic relationships change over time
4. **Fully Autonomous Agent** — Monitors, hypothesizes, and simulates without human prompting
5. **End-to-End GCP Pipeline** — FRED API → Pub/Sub → BigQuery → Dashboard in real-time

---

## Author

**Nandigam Sai Prasanna**  
M.Tech Computer Science, VIT-AP University  
AI/ML Intern @ Intel Corporation | Causal Inference | Agentic AI Systems  
[GitHub](https://github.com/Saiprasannaaa) · [LinkedIn](https://linkedin.com/in/nandigam-sai-prasanna)

---

*All causal relationships discovered autonomously from real Federal Reserve data. No economic theory was pre-programmed into the system.*
