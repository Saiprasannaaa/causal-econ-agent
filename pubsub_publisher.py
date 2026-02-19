"""
Day 2 - Pub/Sub Publisher
--------------------------
Streams economic indicator snapshots to GCP Pub/Sub.
This is the "real-time" part — data flows like a live feed.

Run with: python3 pubsub_publisher.py
"""

import json
import time
import pandas as pd
from datetime import datetime
from google.cloud import pubsub_v1
from loguru import logger
import os
from dotenv import load_dotenv

load_dotenv()

GCP_PROJECT_ID = os.getenv("GCP_PROJECT_ID", "causal-econ-agent")
TOPIC_ID = "econ-indicators-stream"


def create_topic(publisher, topic_path):
    """Create Pub/Sub topic if it doesn't exist."""
    try:
        publisher.create_topic(request={"name": topic_path})
        logger.success(f"✓ Created topic: {TOPIC_ID}")
    except Exception as e:
        if "already exists" in str(e).lower():
            logger.info(f"Topic '{TOPIC_ID}' already exists")
        else:
            raise e


def publish_snapshot(publisher, topic_path, df):
    """
    Publish latest economic indicators as a message to Pub/Sub.
    Simulates real-time data arrival.
    """
    # Get latest row of data
    latest = df.dropna(how="all").iloc[-1]

    message = {
        "event_type": "indicator_snapshot",
        "timestamp": datetime.utcnow().isoformat(),
        "indicators": {
            col: round(float(latest[col]), 4)
            for col in df.columns
            if pd.notna(latest[col])
        }
    }

    message_bytes = json.dumps(message).encode("utf-8")
    future = publisher.publish(topic_path, message_bytes)
    message_id = future.result()

    logger.success(f"✓ Published snapshot | message_id={message_id}")
    logger.info(f"  Inflation: {message['indicators'].get('inflation_rate', 'N/A')}")
    logger.info(f"  Fed Rate: {message['indicators'].get('federal_funds_rate', 'N/A')}")
    logger.info(f"  Unemployment: {message['indicators'].get('unemployment_rate', 'N/A')}")
    return message_id


def publish_policy_event(publisher, topic_path, policy_name, new_value, description):
    """
    Publish a simulated policy change event.
    This triggers the agent to run counterfactual analysis.
    """
    message = {
        "event_type": "policy_change",
        "timestamp": datetime.utcnow().isoformat(),
        "policy": {
            "name": policy_name,
            "new_value": new_value,
            "description": description
        }
    }

    message_bytes = json.dumps(message).encode("utf-8")
    future = publisher.publish(topic_path, message_bytes)
    message_id = future.result()
    logger.success(f"✓ Published policy event: {policy_name} = {new_value}")
    return message_id


if __name__ == "__main__":
    logger.info("Starting Pub/Sub streaming pipeline...")

    # Load data
    try:
        df = pd.read_csv("data/indicators_raw.csv", index_col="date", parse_dates=True)
    except FileNotFoundError:
        logger.error("Run fred_fetcher.py first!")
        exit(1)

    # Setup publisher
    publisher = pubsub_v1.PublisherClient()
    topic_path = publisher.topic_path(GCP_PROJECT_ID, TOPIC_ID)

    # Create topic
    create_topic(publisher, topic_path)

    # Publish one snapshot
    logger.info("Publishing economic snapshot...")
    publish_snapshot(publisher, topic_path, df)

    # Simulate a Fed rate hike event
    logger.info("Publishing simulated Fed rate hike event...")
    publish_policy_event(
        publisher, topic_path,
        policy_name="federal_funds_rate",
        new_value=4.0,
        description="Simulated: Fed raises rates by 25bps"
    )

    print("\n🎉 Messages published to Pub/Sub successfully!")
    print(f"   Topic: {topic_path}")
    print("   Check GCP Console → Pub/Sub → Topics to see your messages")
