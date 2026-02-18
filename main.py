"""
Main Entry Point
-----------------
Runs the full Causal Economic Policy Intelligence system.

Usage:
    python main.py --mode pipeline    # Run data pipeline only
    python main.py --mode discover    # Run causal discovery
    python main.py --mode agent       # Run agent (one cycle)
    python main.py --mode loop        # Run full autonomous loop
    python main.py --mode all         # Run everything end-to-end
"""

import argparse
import os
import json
import pandas as pd
import networkx as nx
from loguru import logger
from pathlib import Path

# ─── Setup ───────────────────────────────────────────────────
Path("logs").mkdir(exist_ok=True)
Path("data").mkdir(exist_ok=True)
logger.add("logs/main.log", rotation="1 day")


def run_pipeline():
    """Fetch and store economic data."""
    logger.info("=== STEP 1: Running Data Pipeline ===")
    from data_pipeline.fred_fetcher import FREDFetcher
    fetcher = FREDFetcher()
    df = fetcher.fetch_all(lookback_years=5)
    df.to_csv("data/indicators_raw.csv")
    logger.success(f"Data pipeline complete: {len(df)} observations saved")
    return df


def run_discovery(df=None):
    """Discover causal graph from data."""
    logger.info("=== STEP 2: Running Causal Discovery ===")
    if df is None:
        df = pd.read_csv("data/indicators_raw.csv", index_col="date", parse_dates=True).dropna()

    from causal_engine.causal_discovery import CausalDiscoveryEngine
    engine = CausalDiscoveryEngine()
    graph = engine.discover_causal_graph(df)
    engine.save_graph("data/causal_graph.json")
    logger.success("Causal discovery complete")
    return graph, df


def load_graph():
    """Load saved causal graph."""
    with open("data/causal_graph.json") as f:
        graph_data = json.load(f)
    G = nx.DiGraph()
    G.add_nodes_from(graph_data["nodes"])
    for edge in graph_data["edges"]:
        G.add_edge(edge["cause"], edge["effect"], weight=edge["weight"])
    return G


def run_agent(loop=False):
    """Run the autonomous agent."""
    logger.info("=== STEP 3: Running Agent ===")
    df = pd.read_csv("data/indicators_raw.csv", index_col="date", parse_dates=True).dropna()
    graph = load_graph()

    from causal_engine.drift_detector import CausalDriftDetector
    drift_detector = CausalDriftDetector()
    drift_detector.set_baseline(graph)

    from agent.agent_core import CausalEconAgent
    agent = CausalEconAgent(graph=graph, data=df, drift_detector=drift_detector)

    if loop:
        agent.start_autonomous_loop()
    else:
        result = agent.run_analysis_cycle()
        print("\n" + "=" * 60)
        print(result["output"])


def main():
    parser = argparse.ArgumentParser(description="Causal Economic Policy Intelligence Agent")
    parser.add_argument("--mode", choices=["pipeline", "discover", "agent", "loop", "all"],
                        default="all", help="Which component to run")
    args = parser.parse_args()

    if args.mode == "pipeline":
        run_pipeline()

    elif args.mode == "discover":
        run_discovery()

    elif args.mode == "agent":
        run_agent(loop=False)

    elif args.mode == "loop":
        run_agent(loop=True)

    elif args.mode == "all":
        logger.info("Running full pipeline end-to-end...")
        df = run_pipeline()
        graph, df = run_discovery(df)
        run_agent(loop=False)
        logger.success("Full pipeline complete! Launch dashboard with: streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
