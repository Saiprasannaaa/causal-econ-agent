"""
Causal Discovery Engine
-----------------------
Discovers causal relationships between economic indicators using NOTEARS algorithm.
Builds a live causal graph that updates as new data arrives.

Key concept: We don't ASSUME which variables cause which.
             The algorithm DISCOVERS the causal structure from data.

Papers to read (Week 1):
- NOTEARS: https://arxiv.org/abs/1803.01422
- Elements of Causal Inference: https://mitpress.mit.edu/9780262037310/ (free PDF)
"""

import numpy as np
import pandas as pd
import networkx as nx
import json
from datetime import datetime
from typing import Dict, Tuple, Optional
from loguru import logger

# Causal discovery
try:
    from castle.algorithms import Notears
    CASTLE_AVAILABLE = True
except ImportError:
    CASTLE_AVAILABLE = False
    logger.warning("gCastle not available. Using correlation-based fallback.")

# Causal inference
import dowhy
from dowhy import CausalModel


class CausalDiscoveryEngine:
    def __init__(self):
        self.current_graph: Optional[nx.DiGraph] = None
        self.graph_history: list = []  # Track how graph evolves over time
        self.last_updated: Optional[datetime] = None

    def preprocess(self, df: pd.DataFrame) -> np.ndarray:
        """
        Normalize data for causal discovery.
        NOTEARS works on standardized continuous variables.
        """
        # Use percentage changes for stationarity (important for economic data)
        df_pct = df.pct_change().dropna()

        # Standardize
        df_normalized = (df_pct - df_pct.mean()) / df_pct.std()
        df_normalized = df_normalized.dropna()

        self.feature_names = list(df_normalized.columns)
        return df_normalized.values, self.feature_names

    def discover_causal_graph(self, df: pd.DataFrame) -> nx.DiGraph:
        """
        Run NOTEARS causal discovery on economic indicators.
        Returns a directed acyclic graph (DAG) of causal relationships.
        """
        logger.info(f"Running causal discovery on {len(df)} observations, {len(df.columns)} variables")

        X, feature_names = self.preprocess(df)

        if CASTLE_AVAILABLE:
            graph = self._notears_discovery(X, feature_names)
        else:
            graph = self._correlation_fallback(df)

        self.current_graph = graph
        self.last_updated = datetime.utcnow()

        # Store in history
        self.graph_history.append({
            "timestamp": self.last_updated.isoformat(),
            "edges": list(graph.edges(data=True)),
            "n_observations": len(df)
        })

        logger.success(f"Causal graph discovered: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")
        self._log_causal_relationships(graph)

        return graph

    def _notears_discovery(self, X: np.ndarray, feature_names: list) -> nx.DiGraph:
        """Run NOTEARS algorithm for causal discovery."""
        notears = Notears()
        notears.learn(X)

        # Convert adjacency matrix to NetworkX graph
        adj_matrix = notears.causal_matrix
        G = nx.DiGraph()
        G.add_nodes_from(feature_names)

        for i, cause in enumerate(feature_names):
            for j, effect in enumerate(feature_names):
                if adj_matrix[i, j] != 0 and i != j:
                    weight = abs(float(adj_matrix[i, j]))
                    G.add_edge(cause, effect, weight=weight)

        return G

    def _correlation_fallback(self, df: pd.DataFrame, threshold: float = 0.4) -> nx.DiGraph:
        """
        Fallback: Use Granger causality as a simpler causal proxy.
        Not as rigorous as NOTEARS but works without gCastle.
        """
        from statsmodels.tsa.stattools import grangercausalitytests

        G = nx.DiGraph()
        G.add_nodes_from(df.columns)

        df_pct = df.pct_change().dropna()

        for cause in df.columns:
            for effect in df.columns:
                if cause == effect:
                    continue
                try:
                    test_data = df_pct[[effect, cause]].dropna()
                    results = grangercausalitytests(test_data, maxlag=3, verbose=False)

                    # Check if any lag is significant (p < 0.05)
                    p_values = [results[lag][0]['ssr_ftest'][1] for lag in range(1, 4)]
                    min_p = min(p_values)

                    if min_p < 0.05:
                        strength = 1 - min_p  # Higher = stronger
                        G.add_edge(cause, effect, weight=round(strength, 3), p_value=round(min_p, 4))
                except Exception:
                    pass

        return G

    def _log_causal_relationships(self, G: nx.DiGraph):
        """Log discovered causal relationships in human-readable form."""
        print("\n📊 Discovered Causal Relationships:")
        print("=" * 50)

        # Sort edges by weight
        edges = sorted(G.edges(data=True), key=lambda x: x[2].get("weight", 0), reverse=True)

        for cause, effect, data in edges:
            weight = data.get("weight", 0)
            bar = "█" * int(weight * 10)
            print(f"  {cause} → {effect}  {bar} ({weight:.3f})")

        if not edges:
            print("  No significant causal relationships found.")

    def get_graph_summary(self) -> dict:
        """Return a JSON-serializable summary of the current causal graph."""
        if not self.current_graph:
            return {"error": "No graph discovered yet"}

        G = self.current_graph
        return {
            "nodes": list(G.nodes()),
            "edges": [
                {
                    "cause": u,
                    "effect": v,
                    "weight": round(data.get("weight", 0), 3)
                }
                for u, v, data in G.edges(data=True)
            ],
            "n_nodes": G.number_of_nodes(),
            "n_edges": G.number_of_edges(),
            "last_updated": self.last_updated.isoformat() if self.last_updated else None
        }

    def get_causes_of(self, variable: str) -> list:
        """What variables causally influence this variable?"""
        if not self.current_graph or variable not in self.current_graph:
            return []
        return list(self.current_graph.predecessors(variable))

    def get_effects_of(self, variable: str) -> list:
        """What variables does this variable causally influence?"""
        if not self.current_graph or variable not in self.current_graph:
            return []
        return list(self.current_graph.successors(variable))

    def save_graph(self, path: str = "data/causal_graph.json"):
        """Save current graph to disk."""
        import os
        os.makedirs("data", exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.get_graph_summary(), f, indent=2)
        logger.info(f"Graph saved to {path}")

    def load_graph(self, path: str = "data/causal_graph.json") -> nx.DiGraph:
        """Load a previously saved graph."""
        with open(path) as f:
            summary = json.load(f)

        G = nx.DiGraph()
        G.add_nodes_from(summary["nodes"])
        for edge in summary["edges"]:
            G.add_edge(edge["cause"], edge["effect"], weight=edge["weight"])

        self.current_graph = G
        logger.info(f"Loaded graph: {G.number_of_edges()} causal edges")
        return G


# ─── Run standalone ──────────────────────────────────────────
if __name__ == "__main__":
    import os
    os.makedirs("data", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    # Load historical data (run fred_fetcher.py first)
    try:
        df = pd.read_csv("data/indicators_raw.csv", index_col="date", parse_dates=True)
        df = df.dropna()
        print(f"Loaded {len(df)} observations")
    except FileNotFoundError:
        print("Run data_pipeline/fred_fetcher.py first to fetch data!")
        exit(1)

    # Discover causal graph
    engine = CausalDiscoveryEngine()
    graph = engine.discover_causal_graph(df)

    # Save it
    engine.save_graph()

    # Show what causes inflation
    print(f"\n🔍 What causes inflation_rate?")
    causes = engine.get_causes_of("inflation_rate")
    print(f"  → {causes if causes else 'No causal parents found'}")

    print(f"\n🔍 What does federal_funds_rate affect?")
    effects = engine.get_effects_of("federal_funds_rate")
    print(f"  → {effects if effects else 'No causal children found'}")
