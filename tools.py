"""
Agent Tools
-----------
These are the tools the AI agent can call autonomously.
The agent decides WHEN to call them based on its reasoning.

Tool 1: query_causal_graph   → Read current causal structure
Tool 2: run_counterfactual   → Simulate a policy intervention
Tool 3: fetch_latest_indicators → Get current economic data
Tool 4: detect_drift         → Check for causal relationship changes
"""

import json
import pandas as pd
import networkx as nx
from langchain.tools import tool
from typing import Optional
from loguru import logger


# ─── Global state (shared between tools and agent) ───────────
_graph: Optional[nx.DiGraph] = None
_data: Optional[pd.DataFrame] = None
_drift_detector = None


def initialize_tools(graph: nx.DiGraph, data: pd.DataFrame, drift_detector=None):
    """Initialize global state for tools. Call this before starting the agent."""
    global _graph, _data, _drift_detector
    _graph = graph
    _data = data
    _drift_detector = drift_detector
    logger.info("Agent tools initialized")


# ─── Tool Definitions ─────────────────────────────────────────

@tool
def query_causal_graph(variable: str = None) -> str:
    """
    Query the current causal graph of economic indicators.
    
    Args:
        variable: Optional. If provided, returns causes and effects of this specific variable.
                  If None, returns full graph summary.
    
    Returns:
        JSON string with causal relationships.
    """
    if _graph is None:
        return json.dumps({"error": "Causal graph not initialized"})

    if variable:
        causes = list(_graph.predecessors(variable)) if variable in _graph else []
        effects = list(_graph.successors(variable)) if variable in _graph else []

        # Get edge weights
        cause_details = [
            {"variable": c, "strength": round(_graph[c][variable].get("weight", 0), 3)}
            for c in causes
        ]
        effect_details = [
            {"variable": e, "strength": round(_graph[variable][e].get("weight", 0), 3)}
            for e in effects
        ]

        return json.dumps({
            "variable": variable,
            "causal_parents": cause_details,
            "causal_children": effect_details,
            "interpretation": f"{variable} is influenced by {causes} and in turn influences {effects}"
        }, indent=2)
    else:
        edges = [
            {"cause": u, "effect": v, "strength": round(data.get("weight", 0), 3)}
            for u, v, data in sorted(_graph.edges(data=True), key=lambda x: x[2].get("weight", 0), reverse=True)
        ]
        return json.dumps({
            "n_nodes": _graph.number_of_nodes(),
            "n_edges": _graph.number_of_edges(),
            "strongest_causal_links": edges[:10]  # Top 10
        }, indent=2)


@tool
def run_counterfactual(intervene_on: str, new_value: float, target_variable: str) -> str:
    """
    Simulate a policy intervention and estimate its causal effect.
    
    Args:
        intervene_on: The variable being changed (e.g., "federal_funds_rate")
        new_value: The new value after intervention (e.g., 5.5)
        target_variable: The outcome variable to measure (e.g., "unemployment_rate")
    
    Returns:
        JSON string with estimated causal effect and interpretation.
    
    Example:
        run_counterfactual("federal_funds_rate", 5.5, "unemployment_rate")
        → "A 0.25 unit increase in federal_funds_rate will increase unemployment by 0.3%"
    """
    if _graph is None or _data is None:
        return json.dumps({"error": "Engine not initialized"})

    try:
        import sys
        sys.path.append("..")
        from causal_engine.counterfactual import CounterfactualEngine

        engine = CounterfactualEngine(_graph, _data)
        result = engine.simulate_intervention(
            intervene_on=intervene_on,
            new_value=new_value,
            target=target_variable
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e), "note": "Counterfactual simulation failed"})


@tool
def fetch_latest_indicators(indicator: str = None) -> str:
    """
    Fetch the current values of economic indicators.
    
    Args:
        indicator: Optional specific indicator name. If None, returns all.
                   Options: inflation_rate, federal_funds_rate, unemployment_rate,
                            gdp_growth, consumer_sentiment, treasury_yield_10y, m2_money_supply
    
    Returns:
        JSON string with current indicator values and recent trends.
    """
    if _data is None:
        return json.dumps({"error": "Data not initialized"})

    if indicator and indicator in _data.columns:
        series = _data[indicator].dropna()
        recent = series.tail(12)  # Last 12 months
        trend = "rising" if series.iloc[-1] > series.iloc[-3] else "falling"

        return json.dumps({
            "indicator": indicator,
            "current_value": round(float(series.iloc[-1]), 4),
            "3_month_ago": round(float(series.iloc[-4]), 4) if len(series) >= 4 else None,
            "12_month_ago": round(float(series.iloc[-13]), 4) if len(series) >= 13 else None,
            "trend": trend,
            "as_of": str(series.index[-1].date())
        }, indent=2)
    else:
        latest = {}
        for col in _data.columns:
            series = _data[col].dropna()
            if len(series) > 0:
                latest[col] = {
                    "value": round(float(series.iloc[-1]), 4),
                    "trend": "rising" if len(series) >= 3 and series.iloc[-1] > series.iloc[-3] else "falling",
                    "as_of": str(series.index[-1].date())
                }
        return json.dumps(latest, indent=2)


@tool
def detect_causal_drift(check_variables: str = "all") -> str:
    """
    Check if any causal relationships have recently changed significantly.
    Causal drift means the economic structure itself has shifted.
    
    Args:
        check_variables: "all" to check all relationships, or a specific variable name.
    
    Returns:
        JSON string with any detected drift alerts.
    """
    if _drift_detector is None:
        return json.dumps({"status": "Drift detector not initialized", "alerts": []})

    summary = _drift_detector.get_alert_summary()
    
    if summary["total_alerts"] == 0:
        return json.dumps({
            "status": "stable",
            "message": "No significant causal drift detected. Economic relationships are stable.",
            "alerts": []
        }, indent=2)
    else:
        return json.dumps({
            "status": "drift_detected",
            "total_alerts": summary["total_alerts"],
            "recent_alerts": summary["recent_alerts"]
        }, indent=2)


# Export all tools as a list
ALL_TOOLS = [query_causal_graph, run_counterfactual, fetch_latest_indicators, detect_causal_drift]
