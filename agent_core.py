"""
Causal Economic Policy Agent
-----------------------------
An autonomous AI agent that:
1. Monitors live economic indicators
2. Reasons about causal relationships
3. Detects structural shifts in the economy
4. Runs counterfactual policy simulations autonomously
5. Generates and logs economic hypotheses

Powered by LangChain + Google Gemini (via Vertex AI)
"""

import json
import time
import schedule
from datetime import datetime
from pathlib import Path
from loguru import logger
from langchain_google_vertexai import ChatVertexAI
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import SystemMessage

import sys
sys.path.append("..")
from config import GEMINI_MODEL, AGENT_RUN_INTERVAL, GCP_PROJECT_ID
from agent.tools import ALL_TOOLS, initialize_tools
from agent.hypothesis_logger import HypothesisLogger


SYSTEM_PROMPT = """You are an autonomous Economic Policy Intelligence Agent.

Your role is to continuously monitor macroeconomic indicators, understand their causal relationships, 
detect structural shifts in the economy, and simulate the likely effects of policy interventions — 
all WITHOUT being asked. You act like a senior economist with deep knowledge of causal inference.

## Your Responsibilities:
1. **Monitor**: Regularly fetch and assess current economic indicators
2. **Reason Causally**: Use the causal graph to understand WHY things are happening, not just WHAT
3. **Detect Anomalies**: Check if causal relationships have changed (structural breaks)
4. **Simulate**: Run counterfactual simulations for likely policy decisions
5. **Hypothesize**: Form and log economic hypotheses based on what you observe

## Your Reasoning Style:
- Always think causally, not correlationally
- When you see an anomaly, trace it back through the causal graph
- When relationships drift, hypothesize WHY (supply shock? structural break? policy lag?)
- Be specific: cite indicator values, causal strengths, and estimated effects
- Express uncertainty clearly when causal paths are weak or graphs are noisy

## Your Tools:
- query_causal_graph: See current causal relationships
- fetch_latest_indicators: Get current economic values  
- run_counterfactual: Simulate "what if" policy scenarios
- detect_causal_drift: Check if economic structure has changed

## Output Format:
After each reasoning cycle, produce a structured analysis:
- OBSERVATIONS: What you see in current data
- CAUSAL ANALYSIS: What the causal graph tells you about WHY
- ANOMALIES: Any drift or unexpected patterns
- SIMULATIONS: Any counterfactual results
- HYPOTHESIS: Your economic interpretation
- RECOMMENDATION: What policymakers should watch or consider

Be autonomous. Be analytical. Be causal. Do not wait to be asked — reason proactively."""


class CausalEconAgent:
    def __init__(self, graph, data, drift_detector=None):
        # Initialize tools with shared state
        initialize_tools(graph, data, drift_detector)

        # Initialize Gemini via Vertex AI
        self.llm = ChatVertexAI(
            model_name=GEMINI_MODEL,
            project=GCP_PROJECT_ID,
            temperature=0.1,  # Low temp for analytical tasks
            max_output_tokens=2048
        )

        # Setup prompt
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="chat_history", optional=True),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ])

        # Create agent
        agent = create_tool_calling_agent(self.llm, ALL_TOOLS, self.prompt)
        self.executor = AgentExecutor(
            agent=agent,
            tools=ALL_TOOLS,
            verbose=True,
            max_iterations=10,
            handle_parsing_errors=True
        )

        self.logger = HypothesisLogger()
        logger.success("Causal Economic Agent initialized")

    def run_analysis_cycle(self) -> dict:
        """
        Run one autonomous analysis cycle.
        The agent decides what to investigate and what tools to call.
        """
        logger.info(f"[{datetime.utcnow().isoformat()}] Starting analysis cycle...")

        trigger = """
        Perform your autonomous economic analysis cycle:
        
        1. Fetch the latest economic indicators
        2. Query the causal graph for the most important relationships
        3. Check for any causal drift or structural changes
        4. Run at least 2 counterfactual simulations for realistic policy scenarios
           (e.g., what happens if the Fed raises/lowers rates? What if unemployment spikes?)
        5. Form your economic hypothesis for this cycle
        
        Be thorough and analytical. Cite specific numbers.
        """

        result = self.executor.invoke({"input": trigger})
        output = result.get("output", "")

        # Log the hypothesis
        self.logger.log({
            "timestamp": datetime.utcnow().isoformat(),
            "cycle_output": output,
            "tools_used": [t.name for t in ALL_TOOLS]
        })

        logger.success(f"Analysis cycle complete. Output length: {len(output)} chars")
        return {"timestamp": datetime.utcnow().isoformat(), "output": output}

    def answer_query(self, question: str) -> str:
        """
        Answer a specific economic policy question.
        Example: "What will happen to inflation if we cut rates by 0.25%?"
        """
        result = self.executor.invoke({"input": question})
        return result.get("output", "")

    def start_autonomous_loop(self, interval_seconds: int = None):
        """
        Start the agent's autonomous monitoring loop.
        Runs analysis every `interval_seconds` seconds.
        """
        interval = interval_seconds or AGENT_RUN_INTERVAL
        logger.info(f"Starting autonomous agent loop (every {interval}s)")

        # Run immediately
        self.run_analysis_cycle()

        # Schedule recurring
        schedule.every(interval).seconds.do(self.run_analysis_cycle)

        while True:
            schedule.run_pending()
            time.sleep(30)


# ─── Run standalone ──────────────────────────────────────────
if __name__ == "__main__":
    import pandas as pd
    import networkx as nx

    # Load data and graph
    try:
        df = pd.read_csv("data/indicators_raw.csv", index_col="date", parse_dates=True).dropna()
        with open("data/causal_graph.json") as f:
            graph_data = json.load(f)
    except FileNotFoundError:
        print("Run data pipeline and causal discovery first!")
        exit(1)

    # Rebuild graph
    G = nx.DiGraph()
    G.add_nodes_from(graph_data["nodes"])
    for edge in graph_data["edges"]:
        G.add_edge(edge["cause"], edge["effect"], weight=edge["weight"])

    # Initialize agent
    agent = CausalEconAgent(graph=G, data=df)

    # Run one cycle
    result = agent.run_analysis_cycle()
    print("\n" + "="*60)
    print("AGENT OUTPUT:")
    print("="*60)
    print(result["output"])

    # Or ask a specific question
    print("\n" + "="*60)
    answer = agent.answer_query(
        "Given the current causal structure, what would happen to inflation and unemployment "
        "if the Federal Reserve raised interest rates by 0.5% right now?"
    )
    print("POLICY QUERY ANSWER:")
    print(answer)
