"""
Causal Drift Detector
---------------------
Detects when causal relationships between economic variables CHANGE.

This is more powerful than traditional data drift detection.
Data drift: "the distribution of X changed"
Causal drift: "the RELATIONSHIP between X and Y changed"

Example: During COVID, the normal causal link between interest rates
and inflation BROKE DOWN because supply shocks dominated.
A causal drift detector would have caught this.
"""

import numpy as np
import pandas as pd
import networkx as nx
from typing import Dict, List, Optional
from dataclasses import dataclass
from datetime import datetime
from loguru import logger


@dataclass
class DriftAlert:
    timestamp: str
    cause: str
    effect: str
    old_strength: float
    new_strength: float
    change_pct: float
    severity: str  # "low", "medium", "high", "critical"
    interpretation: str


class CausalDriftDetector:
    def __init__(self, drift_threshold: float = 0.30):
        """
        Args:
            drift_threshold: Alert if causal strength changes by this fraction (0.30 = 30%)
        """
        self.drift_threshold = drift_threshold
        self.baseline_graph: Optional[nx.DiGraph] = None
        self.alert_history: List[DriftAlert] = []

    def set_baseline(self, graph: nx.DiGraph):
        """Set the reference causal graph (built on historical data)."""
        self.baseline_graph = graph
        logger.info(f"Baseline causal graph set: {graph.number_of_edges()} edges")

    def detect_drift(self, new_graph: nx.DiGraph) -> List[DriftAlert]:
        """
        Compare new causal graph against baseline.
        Returns list of DriftAlerts for any significant changes.
        """
        if not self.baseline_graph:
            logger.warning("No baseline set. Call set_baseline() first.")
            return []

        alerts = []

        # Check all edges in baseline
        for cause, effect, baseline_data in self.baseline_graph.edges(data=True):
            baseline_strength = baseline_data.get("weight", 0)

            if new_graph.has_edge(cause, effect):
                new_strength = new_graph[cause][effect].get("weight", 0)
                change_pct = abs(new_strength - baseline_strength) / (baseline_strength + 1e-8)

                if change_pct >= self.drift_threshold:
                    alert = self._create_alert(cause, effect, baseline_strength, new_strength, change_pct)
                    alerts.append(alert)
                    self.alert_history.append(alert)
            else:
                # Edge disappeared — relationship no longer causal
                alert = DriftAlert(
                    timestamp=datetime.utcnow().isoformat(),
                    cause=cause,
                    effect=effect,
                    old_strength=baseline_strength,
                    new_strength=0.0,
                    change_pct=1.0,
                    severity="critical",
                    interpretation=f"Causal relationship {cause}→{effect} has DISAPPEARED. This may indicate a structural break in the economy."
                )
                alerts.append(alert)
                self.alert_history.append(alert)

        # Check for NEW edges (new causal relationships emerging)
        for cause, effect, new_data in new_graph.edges(data=True):
            if not self.baseline_graph.has_edge(cause, effect):
                new_strength = new_data.get("weight", 0)
                alert = DriftAlert(
                    timestamp=datetime.utcnow().isoformat(),
                    cause=cause,
                    effect=effect,
                    old_strength=0.0,
                    new_strength=new_strength,
                    change_pct=1.0,
                    severity="high",
                    interpretation=f"NEW causal relationship detected: {cause}→{effect}. An economic structural shift may be occurring."
                )
                alerts.append(alert)
                self.alert_history.append(alert)

        if alerts:
            logger.warning(f"⚠️  {len(alerts)} causal drift alerts detected!")
            self._print_alerts(alerts)
        else:
            logger.info("✓ No significant causal drift detected")

        return alerts

    def _create_alert(self, cause: str, effect: str, old: float, new: float, change_pct: float) -> DriftAlert:
        """Create a DriftAlert with appropriate severity."""
        if change_pct >= 0.75:
            severity = "critical"
        elif change_pct >= 0.50:
            severity = "high"
        elif change_pct >= 0.30:
            severity = "medium"
        else:
            severity = "low"

        direction = "strengthened" if new > old else "weakened"
        interpretation = (
            f"Causal link {cause}→{effect} has {direction} by {change_pct*100:.1f}%. "
            f"Strength: {old:.3f} → {new:.3f}. "
            f"{'This may indicate a structural economic shift. Counterfactual estimates are less reliable.' if severity in ['high', 'critical'] else 'Monitor closely.'}"
        )

        return DriftAlert(
            timestamp=datetime.utcnow().isoformat(),
            cause=cause,
            effect=effect,
            old_strength=round(old, 4),
            new_strength=round(new, 4),
            change_pct=round(change_pct, 4),
            severity=severity,
            interpretation=interpretation
        )

    def _print_alerts(self, alerts: List[DriftAlert]):
        """Pretty print alerts."""
        severity_emoji = {"low": "🟡", "medium": "🟠", "high": "🔴", "critical": "🚨"}
        print("\n⚠️  CAUSAL DRIFT ALERTS")
        print("=" * 60)
        for alert in alerts:
            emoji = severity_emoji.get(alert.severity, "⚠️")
            print(f"{emoji} [{alert.severity.upper()}] {alert.cause} → {alert.effect}")
            print(f"   Strength: {alert.old_strength:.3f} → {alert.new_strength:.3f} (Δ{alert.change_pct*100:+.1f}%)")
            print(f"   {alert.interpretation}")
            print()

    def get_alert_summary(self) -> dict:
        """Return JSON-serializable alert summary."""
        return {
            "total_alerts": len(self.alert_history),
            "recent_alerts": [
                {
                    "timestamp": a.timestamp,
                    "cause": a.cause,
                    "effect": a.effect,
                    "severity": a.severity,
                    "interpretation": a.interpretation
                }
                for a in self.alert_history[-10:]  # Last 10 alerts
            ]
        }
