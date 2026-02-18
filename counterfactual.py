"""
Counterfactual Simulation Engine
---------------------------------
Answers "what if" questions about policy interventions.

Example:
  "What happens to unemployment if we raise interest rates by 0.5%?"
  → Runs a do-calculus intervention and estimates the causal effect.

This is the core differentiator of this project.
Most ML systems predict. This one simulates interventions.

Key concept: do(X=x) notation from Pearl's causal hierarchy
  - Level 1: Observation  → P(Y | X=x)        "what usually happens when X is x?"
  - Level 2: Intervention → P(Y | do(X=x))     "what happens if we SET X to x?"  ← We do this
  - Level 3: Counterfactual → P(Y_x | X=x')    "what would have happened if...?"
"""

import pandas as pd
import numpy as np
import networkx as nx
from loguru import logger
from typing import Optional
import warnings
warnings.filterwarnings("ignore")


class CounterfactualEngine:
    def __init__(self, causal_graph: nx.DiGraph, data: pd.DataFrame):
        self.graph = causal_graph
        self.data = data
        self.models = {}  # Cache fitted models per target variable

    def simulate_intervention(
        self,
        intervene_on: str,       # Which variable we're changing (e.g., "federal_funds_rate")
        new_value: float,        # New value after intervention
        target: str,             # What outcome we want to measure (e.g., "unemployment_rate")
        method: str = "linear"   # "linear" or "dowhy"
    ) -> dict:
        """
        Simulate a policy intervention and estimate causal effect on target.

        Returns:
            dict with estimated effect, confidence interval, and interpretation
        """
        logger.info(f"Running counterfactual: do({intervene_on}={new_value}) → effect on {target}")

        current_value = float(self.data[intervene_on].iloc[-1])
        delta = new_value - current_value

        if method == "linear":
            result = self._linear_intervention(intervene_on, new_value, target, delta)
        else:
            result = self._dowhy_intervention(intervene_on, new_value, target)

        result["intervention"] = {
            "variable": intervene_on,
            "current_value": round(current_value, 4),
            "new_value": round(new_value, 4),
            "delta": round(delta, 4)
        }
        result["target"] = target

        self._log_result(result)
        return result

    def _linear_intervention(self, cause: str, new_value: float, effect: str, delta: float) -> dict:
        """
        Simple linear causal effect estimation.
        Uses OLS regression along causal paths in the graph.
        """
        from sklearn.linear_model import LinearRegression
        import numpy as np

        # Check if causal path exists
        try:
            path = nx.shortest_path(self.graph, cause, effect)
        except nx.NetworkXNoPath:
            return {
                "estimated_effect": 0.0,
                "confidence": "low",
                "interpretation": f"No causal path from {cause} to {effect} in current graph.",
                "causal_path": []
            }

        # Estimate effect along the causal path
        df_pct = self.data.pct_change().dropna()
        total_effect = 0.0
        path_effects = []

        for i in range(len(path) - 1):
            c, e = path[i], path[i+1]
            X = df_pct[[c]].values
            y = df_pct[e].values
            reg = LinearRegression().fit(X, y)
            coef = reg.coef_[0]
            path_effects.append({"from": c, "to": e, "coefficient": round(float(coef), 4)})
            total_effect = coef if i == 0 else total_effect * coef  # chain rule

        # Scale effect by delta
        current_target = float(self.data[effect].iloc[-1])
        estimated_change = total_effect * delta
        estimated_new_value = current_target + estimated_change

        return {
            "estimated_effect": round(float(estimated_change), 4),
            "current_target_value": round(current_target, 4),
            "estimated_new_target_value": round(estimated_new_value, 4),
            "causal_path": path,
            "path_effects": path_effects,
            "confidence": "medium",
            "interpretation": self._interpret(cause, effect, estimated_change, delta)
        }

    def _dowhy_intervention(self, cause: str, new_value: float, effect: str) -> dict:
        """
        Full DoWhy causal effect estimation with identification and estimation.
        More rigorous but requires DoWhy to be installed.
        """
        try:
            import dowhy
            from dowhy import CausalModel

            # Build DoWhy graph from our NetworkX graph
            gml_graph = self._nx_to_gml(self.graph)

            model = CausalModel(
                data=self.data.pct_change().dropna(),
                treatment=cause,
                outcome=effect,
                graph=gml_graph
            )

            identified_estimand = model.identify_effect(proceed_when_unidentifiable=True)
            estimate = model.estimate_effect(
                identified_estimand,
                method_name="backdoor.linear_regression"
            )

            effect_value = float(estimate.value)
            delta = new_value - float(self.data[cause].iloc[-1])
            estimated_change = effect_value * delta

            return {
                "estimated_effect": round(estimated_change, 4),
                "causal_estimand": str(identified_estimand),
                "confidence": "high",
                "interpretation": self._interpret(cause, effect, estimated_change, delta)
            }
        except Exception as e:
            logger.warning(f"DoWhy estimation failed, falling back to linear: {e}")
            return self._linear_intervention(cause, new_value, effect, new_value - float(self.data[cause].iloc[-1]))

    def _nx_to_gml(self, G: nx.DiGraph) -> str:
        """Convert NetworkX graph to GML string for DoWhy."""
        lines = ["graph [", "  directed 1"]
        for i, node in enumerate(G.nodes()):
            lines.append(f'  node [ id {i} label "{node}" ]')
        nodes = list(G.nodes())
        for u, v in G.edges():
            lines.append(f'  edge [ source {nodes.index(u)} target {nodes.index(v)} ]')
        lines.append("]")
        return "\n".join(lines)

    def _interpret(self, cause: str, effect: str, change: float, delta: float) -> str:
        """Generate human-readable interpretation of the counterfactual result."""
        direction = "increase" if delta > 0 else "decrease"
        effect_direction = "increase" if change > 0 else "decrease"
        magnitude = abs(change)

        severity = "marginally" if magnitude < 0.1 else "moderately" if magnitude < 0.5 else "significantly"

        return (
            f"A {abs(delta):.2f} unit {direction} in {cause} is estimated to "
            f"{severity} {effect_direction} {effect} by {magnitude:.3f} units "
            f"based on the current causal structure."
        )

    def _log_result(self, result: dict):
        """Pretty print counterfactual result."""
        iv = result["intervention"]
        print(f"\n🧪 Counterfactual Simulation Result")
        print(f"{'='*50}")
        print(f"  Intervention: {iv['variable']} {iv['current_value']} → {iv['new_value']} (Δ{iv['delta']:+.3f})")
        print(f"  Target: {result['target']}")
        print(f"  Estimated Effect: {result['estimated_effect']:+.4f}")
        if 'estimated_new_target_value' in result:
            print(f"  New Estimated Value: {result['estimated_new_target_value']:.4f}")
        print(f"  Confidence: {result['confidence']}")
        print(f"  Interpretation: {result['interpretation']}")
        if 'causal_path' in result:
            print(f"  Causal Path: {' → '.join(result['causal_path'])}")


# ─── Run standalone ──────────────────────────────────────────
if __name__ == "__main__":
    import json

    # Load data and graph
    try:
        df = pd.read_csv("data/indicators_raw.csv", index_col="date", parse_dates=True).dropna()
        with open("data/causal_graph.json") as f:
            graph_data = json.load(f)
    except FileNotFoundError:
        print("Run fred_fetcher.py and causal_discovery.py first!")
        exit(1)

    # Rebuild graph
    G = nx.DiGraph()
    G.add_nodes_from(graph_data["nodes"])
    for edge in graph_data["edges"]:
        G.add_edge(edge["cause"], edge["effect"], weight=edge["weight"])

    engine = CounterfactualEngine(G, df)

    # Simulate: What happens to unemployment if Fed raises rates by 0.5%?
    current_m2 = float(df["m2_money_supply"].iloc[-1])
    result = engine.simulate_intervention(
        intervene_on="m2_money_supply",
        new_value=current_m2 * 1.05,
        target="inflation_rate"
    )

    print("\n\n💡 Second simulation: Unemployment effect on inflation")
    result2 = engine.simulate_intervention(
        intervene_on="unemployment_rate",
        new_value=float(df["unemployment_rate"].iloc[-1]) + 1.0,
        target="inflation_rate"
    )