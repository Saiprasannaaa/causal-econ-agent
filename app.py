"""
Streamlit Dashboard
--------------------
Live visualization of:
1. Economic indicator trends
2. Causal graph (interactive network)
3. Agent hypothesis feed
4. Counterfactual simulation interface

Run with: streamlit run dashboard/app.py
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import networkx as nx
import json
from datetime import datetime
from pathlib import Path
import sys
sys.path.append("..")

# ─── Page Config ─────────────────────────────────────────────
st.set_page_config(
    page_title="Causal Economic Intelligence Agent",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ──────────────────────────────────────────────
st.markdown("""
<style>
    .main-header { font-size: 2rem; font-weight: 700; color: #1a1a2e; }
    .metric-card { background: #f8f9fa; border-radius: 8px; padding: 1rem; }
    .alert-critical { background: #ff4444; color: white; padding: 0.5rem; border-radius: 4px; }
    .alert-high { background: #ff8800; color: white; padding: 0.5rem; border-radius: 4px; }
    .hypothesis-card { background: #e8f4f8; border-left: 4px solid #0066cc; padding: 1rem; margin: 0.5rem 0; }
</style>
""", unsafe_allow_html=True)


# ─── Load Data ───────────────────────────────────────────────
@st.cache_data(ttl=300)  # Refresh every 5 minutes
def load_indicators():
    try:
        df = pd.read_csv("data/indicators_raw.csv", index_col="date", parse_dates=True)
        return df.dropna(how="all")
    except FileNotFoundError:
        return None

@st.cache_data(ttl=300)
def load_causal_graph():
    try:
        with open("data/causal_graph.json") as f:
            return json.load(f)
    except FileNotFoundError:
        return None

def load_hypotheses():
    log_file = Path("logs/agent_hypotheses.jsonl")
    if not log_file.exists():
        return []
    entries = []
    with open(log_file) as f:
        for line in f:
            try:
                entries.append(json.loads(line.strip()))
            except:
                pass
    return entries[-20:]  # Last 20


# ─── Sidebar ─────────────────────────────────────────────────
with st.sidebar:
    st.title("🧠 Causal Econ Agent")
    st.caption("Autonomous Economic Policy Intelligence")
    st.divider()

    st.subheader("📊 System Status")
    df = load_indicators()
    graph_data = load_causal_graph()

    if df is not None:
        st.success(f"✓ Data loaded: {len(df)} observations")
        st.info(f"Latest: {df.index[-1].strftime('%b %Y')}")
    else:
        st.error("✗ No data. Run fred_fetcher.py first.")

    if graph_data:
        st.success(f"✓ Causal graph: {graph_data['n_edges']} edges")
    else:
        st.error("✗ No graph. Run causal_discovery.py first.")

    st.divider()
    st.subheader("🔧 Counterfactual Simulator")
    intervention_var = st.selectbox("Intervene on:", [
        "federal_funds_rate", "m2_money_supply", "gdp_growth"
    ])
    new_value = st.number_input("New value:", value=5.5, step=0.25)
    target_var = st.selectbox("Measure effect on:", [
        "unemployment_rate", "inflation_rate", "consumer_sentiment", "treasury_yield_10y"
    ])
    run_sim = st.button("▶ Run Simulation", type="primary")


# ─── Main Content ─────────────────────────────────────────────
st.markdown('<p class="main-header">🧠 Causal Economic Policy Intelligence</p>', unsafe_allow_html=True)
st.caption(f"Last refreshed: {datetime.now().strftime('%H:%M:%S')} | Autonomous causal reasoning over macroeconomic data")

if df is None:
    st.warning("⚠️ No data loaded. Please run the data pipeline first: `python data_pipeline/fred_fetcher.py`")
    st.stop()

# ─── Key Metrics Row ─────────────────────────────────────────
st.subheader("📈 Current Economic Indicators")
cols = st.columns(4)
indicator_labels = {
    "inflation_rate": ("Inflation Rate", "%"),
    "federal_funds_rate": ("Fed Funds Rate", "%"),
    "unemployment_rate": ("Unemployment", "%"),
    "treasury_yield_10y": ("10Y Treasury", "%"),
}

for i, (col_name, (label, unit)) in enumerate(indicator_labels.items()):
    if col_name in df.columns:
        current = df[col_name].dropna().iloc[-1]
        prev = df[col_name].dropna().iloc[-4] if len(df[col_name].dropna()) >= 4 else current
        delta = current - prev
        cols[i].metric(label, f"{current:.2f}{unit}", f"{delta:+.2f} vs 3mo ago")

st.divider()

# ─── Two Column Layout ───────────────────────────────────────
col_left, col_right = st.columns([3, 2])

with col_left:
    st.subheader("📉 Indicator Trends (5 Years)")

    indicators_to_plot = [c for c in ["inflation_rate", "federal_funds_rate", "unemployment_rate"] if c in df.columns]
    fig = go.Figure()

    colors = {"inflation_rate": "#e63946", "federal_funds_rate": "#2196F3", "unemployment_rate": "#4CAF50"}
    for ind in indicators_to_plot:
        series = df[ind].dropna()
        fig.add_trace(go.Scatter(
            x=series.index,
            y=series.values,
            name=ind.replace("_", " ").title(),
            line=dict(color=colors.get(ind, "#666"), width=2),
            mode="lines"
        ))

    fig.update_layout(
        height=350,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        hovermode="x unified",
        plot_bgcolor="white",
        xaxis=dict(showgrid=True, gridcolor="#f0f0f0"),
        yaxis=dict(showgrid=True, gridcolor="#f0f0f0"),
    )
    st.plotly_chart(fig, use_container_width=True)

with col_right:
    st.subheader("🕸️ Causal Graph")
    if graph_data:
        # Build NetworkX graph for visualization
        G = nx.DiGraph()
        G.add_nodes_from(graph_data["nodes"])
        for edge in graph_data["edges"]:
            G.add_edge(edge["cause"], edge["effect"], weight=edge["weight"])

        # Create Plotly network visualization
        pos = nx.spring_layout(G, seed=42)

        edge_x, edge_y = [], []
        for u, v in G.edges():
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            edge_x += [x0, x1, None]
            edge_y += [y0, y1, None]

        node_x = [pos[n][0] for n in G.nodes()]
        node_y = [pos[n][1] for n in G.nodes()]
        node_labels = [n.replace("_", "\n") for n in G.nodes()]

        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=edge_x, y=edge_y, mode="lines",
                                   line=dict(color="#aaa", width=1.5), hoverinfo="none"))
        fig2.add_trace(go.Scatter(x=node_x, y=node_y, mode="markers+text",
                                   text=node_labels, textposition="top center",
                                   marker=dict(size=20, color="#2196F3", line=dict(width=2, color="white")),
                                   hoverinfo="text"))

        fig2.update_layout(
            height=350,
            showlegend=False,
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            plot_bgcolor="white",
        )
        st.plotly_chart(fig2, use_container_width=True)
        st.caption(f"Edges = causal relationships | {graph_data['n_edges']} discovered")
    else:
        st.info("Run causal_discovery.py to generate the causal graph")

st.divider()

# ─── Counterfactual Results ───────────────────────────────────
if run_sim:
    st.subheader("🧪 Counterfactual Simulation Result")
    with st.spinner("Running causal simulation..."):
        try:
            from causal_engine.counterfactual import CounterfactualEngine
            G = nx.DiGraph()
            G.add_nodes_from(graph_data["nodes"])
            for edge in graph_data["edges"]:
                G.add_edge(edge["cause"], edge["effect"], weight=edge["weight"])

            engine = CounterfactualEngine(G, df)
            result = engine.simulate_intervention(intervention_var, new_value, target_var)

            col1, col2, col3 = st.columns(3)
            col1.metric("Current Value", f"{result['intervention']['current_value']:.3f}")
            col2.metric("Intervention Value", f"{result['intervention']['new_value']:.3f}")
            col3.metric(f"Effect on {target_var}", f"{result.get('estimated_effect', 0):+.4f}")

            st.info(f"💡 **Interpretation:** {result.get('interpretation', 'N/A')}")
            if "causal_path" in result:
                st.caption(f"Causal path: {' → '.join(result['causal_path'])}")
        except Exception as e:
            st.error(f"Simulation failed: {e}. Make sure causal graph is loaded.")

# ─── Agent Hypothesis Feed ────────────────────────────────────
st.subheader("🤖 Agent Hypothesis Feed")
hypotheses = load_hypotheses()

if hypotheses:
    for h in reversed(hypotheses[-5:]):
        ts = h.get("timestamp", h.get("logged_at", "unknown"))
        output = h.get("cycle_output", h.get("hypothesis", ""))
        st.markdown(f"""
        <div class="hypothesis-card">
            <small>🕐 {ts}</small><br>
            {output[:500]}{'...' if len(output) > 500 else ''}
        </div>
        """, unsafe_allow_html=True)
else:
    st.info("No agent hypotheses yet. Run `python agent/agent_core.py` to start the agent.")

st.divider()
st.caption("Built with LangChain + Gemini + DoWhy + GCP | Causal Economic Intelligence Agent")
