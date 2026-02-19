"""

A LangChain + Gemini agent that autonomously:
1. Monitors economic indicators
2. Reasons about causal relationships
3. Runs counterfactual policy simulations
4. Generates economic hypotheses

Run with: python3 agent.py
"""

import json
import os
import pandas as pd
import networkx as nx
from datetime import datetime
from loguru import logger
from dotenv import load_dotenv

load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent
from langchain.tools import tool

# ─── Config ──────────────────────────────────────────────────
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
os.makedirs("logs", exist_ok=True)


# ─── Load data and graph ─────────────────────────────────────
def load_data_and_graph():
    df = pd.read_csv("data/indicators_raw.csv", index_col="date", parse_dates=True).dropna()

    with open("data/causal_graph.json") as f:
        graph_data = json.load(f)

    G = nx.DiGraph()
    G.add_nodes_from(graph_data["nodes"])
    for edge in graph_data["edges"]:
        G.add_edge(edge["cause"], edge["effect"], weight=edge["weight"])

    return df, G

df, G = load_data_and_graph()


# ─── Agent Tools ─────────────────────────────────────────────

@tool
def query_causal_graph(variable: str = "all") -> str:
    """
    Query the causal graph of economic indicators.
    Use variable='all' for full graph summary.
    Or specify a variable: inflation_rate, federal_funds_rate,
    unemployment_rate, gdp_growth, consumer_sentiment,
    treasury_yield_10y, m2_money_supply
    """
    if variable == "all":
        edges = [
            {"cause": u, "effect": v, "strength": round(data.get("weight", 0), 3)}
            for u, v, data in sorted(G.edges(data=True), key=lambda x: x[2].get("weight", 0), reverse=True)
        ]
        return json.dumps({
            "total_causal_relationships": len(edges),
            "relationships": edges
        }, indent=2)
    else:
        if variable not in G:
            return json.dumps({"error": f"Variable '{variable}' not in graph. Available: {list(G.nodes())}"})

        causes = [
            {"variable": c, "strength": round(G[c][variable].get("weight", 0), 3)}
            for c in G.predecessors(variable)
        ]
        effects = [
            {"variable": e, "strength": round(G[variable][e].get("weight", 0), 3)}
            for e in G.successors(variable)
        ]
        return json.dumps({
            "variable": variable,
            "caused_by": causes,
            "drives": effects,
            "interpretation": f"{variable} is driven by {[c['variable'] for c in causes]} and drives {[e['variable'] for e in effects]}"
        }, indent=2)


@tool
def fetch_latest_indicators(indicator: str = "all") -> str:
    """
    Get the latest values and trends of economic indicators.
    Use indicator='all' for all, or specify one:
    inflation_rate, federal_funds_rate, unemployment_rate,
    gdp_growth, consumer_sentiment, treasury_yield_10y, m2_money_supply
    """
    if indicator != "all" and indicator in df.columns:
        series = df[indicator].dropna()
        current = float(series.iloc[-1])
        prev_3m = float(series.iloc[-4]) if len(series) >= 4 else current
        prev_12m = float(series.iloc[-13]) if len(series) >= 13 else current

        return json.dumps({
            "indicator": indicator,
            "current_value": round(current, 4),
            "3_months_ago": round(prev_3m, 4),
            "12_months_ago": round(prev_12m, 4),
            "trend": "rising" if current > prev_3m else "falling",
            "change_3m": round(current - prev_3m, 4),
            "change_12m": round(current - prev_12m, 4),
            "as_of": str(series.index[-1].date())
        }, indent=2)
    else:
        result = {}
        for col in df.columns:
            series = df[col].dropna()
            if len(series) > 0:
                current = float(series.iloc[-1])
                prev = float(series.iloc[-4]) if len(series) >= 4 else current
                result[col] = {
                    "value": round(current, 4),
                    "trend": "rising" if current > prev else "falling",
                    "change_3m": round(current - prev, 4),
                    "as_of": str(series.index[-1].date())
                }
        return json.dumps(result, indent=2)


@tool
def run_counterfactual(intervene_on: str, new_value: float, target: str) -> str:
    """
    Simulate a policy intervention and estimate its causal effect.

    Args:
        intervene_on: Variable to change e.g. 'federal_funds_rate' or 'm2_money_supply'
        new_value: The new value after intervention e.g. 4.5
        target: Outcome variable to measure e.g. 'inflation_rate' or 'unemployment_rate'

    Example: run_counterfactual('m2_money_supply', 23000, 'inflation_rate')
    """
    try:
        from counterfactual import CounterfactualEngine
        engine = CounterfactualEngine(G, df)
        result = engine.simulate_intervention(intervene_on, new_value, target)
        return json.dumps(result, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})


@tool
def get_economic_context() -> str:
    """
    Get a full summary of the current economic situation:
    recent trends, min/max over 12 months, volatility for each indicator.
    """
    context = {}
    for col in df.columns:
        series = df[col].dropna()
        if len(series) >= 12:
            recent = series.tail(12)
            context[col] = {
                "current": round(float(series.iloc[-1]), 4),
                "12m_min": round(float(recent.min()), 4),
                "12m_max": round(float(recent.max()), 4),
                "12m_avg": round(float(recent.mean()), 4),
                "trend": "rising" if series.iloc[-1] > series.iloc[-6] else "falling",
                "volatility": round(float(recent.std()), 4)
            }

    return json.dumps({
        "data_range": f"{df.index[0].date()} to {df.index[-1].date()}",
        "indicators": context
    }, indent=2)


# ─── System Prompt ───────────────────────────────────────────
SYSTEM_PROMPT = """You are an autonomous Economic Policy Intelligence Agent with expertise in macroeconomics and causal inference.

You analyze REAL Federal Reserve data and reason causally — not just correlationally.

## Your Tools:
- query_causal_graph: See which variables causally drive which others
- fetch_latest_indicators: Get current values and trends
- run_counterfactual: Simulate "what if" policy interventions
- get_economic_context: Get full economic picture

## Your Reasoning Style:
1. Always fetch current data first
2. Look for anomalies — variables moving against causal expectations
3. Run counterfactuals for realistic policy scenarios
4. Form a clear hypothesis with supporting evidence and exact numbers

## Output Structure:
**OBSERVATIONS**: What the data shows right now
**CAUSAL ANALYSIS**: What the causal graph tells us about WHY
**KEY RISKS**: What could go wrong
**POLICY SIMULATIONS**: Counterfactual results
**HYPOTHESIS**: Your overall economic assessment
**WATCH LIST**: What to monitor closely"""


TOOLS = [query_causal_graph, fetch_latest_indicators, run_counterfactual, get_economic_context]


# ─── Create Agent ────────────────────────────────────────────
def create_agent():
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        google_api_key=GEMINI_API_KEY,
        temperature=0.1
    )
    agent = create_react_agent(llm, TOOLS, prompt=SYSTEM_PROMPT)
    return agent


def run_analysis(agent, query: str = None) -> str:
    if query is None:
        query = """
        Perform a full autonomous economic analysis:
        1. Get the current economic context
        2. Query the causal graph for the strongest relationships
        3. Run at least 2 counterfactual policy simulations
        4. Generate your economic hypothesis and watch list
        Be specific with numbers and causal reasoning.
        """

    logger.info("Starting agent analysis cycle...")
    result = agent.invoke({"messages": [{"role": "user", "content": query}]})
    output = result["messages"][-1].content

    # Save to log
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "query": query,
        "output": output
    }
    with open("logs/agent_hypotheses.jsonl", "a") as f:
        f.write(json.dumps(log_entry) + "\n")

    logger.success("Analysis complete — saved to logs/agent_hypotheses.jsonl")
    return output


# ─── Run standalone ──────────────────────────────────────────
if __name__ == "__main__":
    if not GEMINI_API_KEY:
        print("\n❌ GEMINI_API_KEY not found in .env!")
        print("Get your free key at: https://aistudio.google.com/app/apikey")
        print("Add to .env: GEMINI_API_KEY=your_key_here\n")
        exit(1)

    print("🧠 Starting Causal Economic Policy Agent...")
    print("=" * 60)

    agent = create_agent()

    # Full autonomous analysis
    output = run_analysis(agent)
    print("\n" + "=" * 60)
    print("AGENT ANALYSIS:")
    print("=" * 60)
    print(output)

    # Specific policy question
    print("\n" + "=" * 60)
    print("POLICY QUERY:")
    print("=" * 60)
    policy_output = run_analysis(
        agent,
        "Given the current causal structure, what would happen to inflation "
        "if M2 money supply increased by 10%? And what is the biggest "
        "causal risk to unemployment right now?"
    )
    print(policy_output)