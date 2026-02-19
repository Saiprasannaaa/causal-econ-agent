"""
Day 3 - Pub/Sub Subscriber + Live Causal Graph Updater
--------------------------------------------------------
Listens to the Pub/Sub stream in real-time.
Every time a new economic snapshot arrives:
  1. Stores it in BigQuery
  2. Rebuilds the causal graph with new data
  3. Checks for causal drift
  4. Logs any changes

This is the "live" part of your system.

Run with: python3 pubsub_subscriber.py
(Keep this running in one terminal, run publisher in another)
"""

import json
import pandas as pd
import networkx as nx
from datetime import datetime
from google.cloud import pubsub_v1, bigquery
from loguru import logger
import os
from dotenv import load_dotenv
import threading

load_dotenv()

GCP_PROJECT_ID = os.getenv("GCP_PROJECT_ID", "causal-econ-agent")
TOPIC_ID = "econ-indicators-stream"
SUBSCRIPTION_ID = "econ-indicators-sub"
DATASET_ID = "causal_econ"
TABLE_ID = "indicators"


class LiveCausalUpdater:
    """
    Listens to Pub/Sub stream and updates causal graph in real-time.
    This is the core of your Day 3 system.
    """

    def __init__(self):
        self.bq_client = bigquery.Client(project=GCP_PROJECT_ID)
        self.subscriber = pubsub_v1.SubscriberClient()
        self.subscription_path = self.subscriber.subscription_path(
            GCP_PROJECT_ID, SUBSCRIPTION_ID
        )
        self.current_graph = None
        self.message_count = 0

        logger.success("✓ LiveCausalUpdater initialized")

    def create_subscription(self):
        """Create Pub/Sub subscription if it doesn't exist."""
        publisher = pubsub_v1.PublisherClient()
        topic_path = publisher.topic_path(GCP_PROJECT_ID, TOPIC_ID)

        try:
            self.subscriber.create_subscription(
                request={
                    "name": self.subscription_path,
                    "topic": topic_path,
                    "ack_deadline_seconds": 60
                }
            )
            logger.success(f"✓ Created subscription: {SUBSCRIPTION_ID}")
        except Exception as e:
            if "already exists" in str(e).lower():
                logger.info(f"Subscription '{SUBSCRIPTION_ID}' already exists")
            else:
                raise e

    def process_snapshot(self, message_data: dict):
        """
        Process an incoming economic snapshot:
        1. Store in BigQuery
        2. Rebuild causal graph
        3. Check for drift
        """
        indicators = message_data.get("indicators", {})
        timestamp = message_data.get("timestamp", datetime.utcnow().isoformat())

        logger.info(f"Processing snapshot from {timestamp}")
        logger.info(f"  Indicators: {list(indicators.keys())}")

        # Store in BigQuery
        self._store_to_bigquery(indicators, timestamp)

        # Rebuild causal graph with latest data
        self._update_causal_graph()

    def process_policy_event(self, message_data: dict):
        """
        Process a policy change event.
        Immediately runs counterfactual simulation.
        """
        policy = message_data.get("policy", {})
        logger.warning(f"🚨 POLICY EVENT: {policy.get('name')} → {policy.get('new_value')}")
        logger.info(f"   Description: {policy.get('description')}")

        # Run counterfactual if graph exists
        if self.current_graph:
            self._run_counterfactual(policy)
        else:
            logger.warning("No causal graph yet — skipping counterfactual")

    def _store_to_bigquery(self, indicators: dict, timestamp: str):
        """Store new indicator values to BigQuery."""
        try:
            row = {
                "date": timestamp[:10],  # Just the date part
                "loaded_at": datetime.utcnow().isoformat(),
                **{k: float(v) for k, v in indicators.items() if v is not None}
            }

            table_ref = f"{GCP_PROJECT_ID}.{DATASET_ID}.{TABLE_ID}"
            errors = self.bq_client.insert_rows_json(table_ref, [row])

            if errors:
                logger.error(f"BigQuery insert error: {errors}")
            else:
                logger.success("✓ Stored snapshot to BigQuery")
        except Exception as e:
            logger.error(f"Failed to store to BigQuery: {e}")

    def _update_causal_graph(self):
        """Rebuild causal graph with latest data from BigQuery."""
        try:
            query = f"""
                SELECT * FROM `{GCP_PROJECT_ID}.{DATASET_ID}.{TABLE_ID}`
                WHERE date >= DATE_SUB(CURRENT_DATE(), INTERVAL 365 DAY)
                ORDER BY date ASC
            """
            df = self.bq_client.query(query).to_dataframe()
            df = df.set_index("date").drop(columns=["loaded_at"], errors="ignore")
            df = df.ffill().dropna()

            if len(df) < 12:
                logger.warning(f"Not enough data for causal discovery ({len(df)} rows, need 12+)")
                return

            # Import and run causal discovery
            import sys
            sys.path.append(".")
            from causal_discovery import CausalDiscoveryEngine

            engine = CausalDiscoveryEngine()
            new_graph = engine.discover_causal_graph(df)

            # Check for drift if we have a previous graph
            if self.current_graph:
                self._check_drift(self.current_graph, new_graph)

            self.current_graph = new_graph
            logger.success(f"✓ Causal graph updated: {new_graph.number_of_edges()} edges")

        except Exception as e:
            logger.error(f"Failed to update causal graph: {e}")

    def _check_drift(self, old_graph: nx.DiGraph, new_graph: nx.DiGraph):
        """Check if causal relationships have changed significantly."""
        logger.info("Checking for causal drift...")

        for u, v, old_data in old_graph.edges(data=True):
            old_weight = old_data.get("weight", 0)
            if new_graph.has_edge(u, v):
                new_weight = new_graph[u][v].get("weight", 0)
                change = abs(new_weight - old_weight) / (old_weight + 1e-8)
                if change > 0.3:
                    logger.warning(f"⚠️  CAUSAL DRIFT: {u}→{v} changed by {change*100:.1f}%")
            else:
                logger.warning(f"⚠️  RELATIONSHIP DISAPPEARED: {u}→{v}")

        for u, v in new_graph.edges():
            if not old_graph.has_edge(u, v):
                logger.warning(f"🆕 NEW RELATIONSHIP: {u}→{v}")

    def _run_counterfactual(self, policy: dict):
        """Run counterfactual simulation for a policy event."""
        try:
            from counterfactual import CounterfactualEngine

            df = pd.read_csv("data/indicators_raw.csv", index_col="date", parse_dates=True).dropna()
            engine = CounterfactualEngine(self.current_graph, df)

            policy_name = policy.get("name")
            new_value = policy.get("new_value")

            for target in ["inflation_rate", "unemployment_rate"]:
                result = engine.simulate_intervention(policy_name, new_value, target)
                effect = result.get("estimated_effect", 0)
                logger.info(f"  Counterfactual: {policy_name}={new_value} → {target} effect: {effect:+.4f}")

        except Exception as e:
            logger.error(f"Counterfactual failed: {e}")

    def message_callback(self, message):
        """Called automatically when a new Pub/Sub message arrives."""
        self.message_count += 1
        logger.info(f"\n📨 Message #{self.message_count} received")

        try:
            data = json.loads(message.data.decode("utf-8"))
            event_type = data.get("event_type")

            if event_type == "indicator_snapshot":
                self.process_snapshot(data)
            elif event_type == "policy_change":
                self.process_policy_event(data)
            else:
                logger.warning(f"Unknown event type: {event_type}")

            message.ack()  # Acknowledge message so it's not redelivered
            logger.success(f"✓ Message acknowledged")

        except Exception as e:
            logger.error(f"Error processing message: {e}")
            message.nack()  # Negative ack — will be redelivered

    def start_listening(self):
        """Start listening to Pub/Sub stream."""
        logger.info(f"👂 Listening for messages on: {SUBSCRIPTION_ID}")
        logger.info("   (Run pubsub_publisher.py in another terminal to send messages)")
        logger.info("   Press Ctrl+C to stop\n")

        streaming_pull = self.subscriber.subscribe(
            self.subscription_path,
            callback=self.message_callback
        )

        with self.subscriber:
            try:
                streaming_pull.result()
            except KeyboardInterrupt:
                streaming_pull.cancel()
                logger.info(f"\nStopped. Processed {self.message_count} messages total.")


if __name__ == "__main__":
    updater = LiveCausalUpdater()
    updater.create_subscription()
    updater.start_listening()
