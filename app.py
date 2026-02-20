"""
Causal Economic Policy Intelligence Dashboard
----------------------------------------------
Full Streamlit dashboard with:
- Live economic indicators
- Interactive causal graph
- Counterfactual simulator
- Agent hypothesis feed (NEW - Session 5)
- Real-time agent analysis trigger (NEW - Session 5)

Run with: python3 -m streamlit run app.py
"""
import pandas as pd
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import networkx as nx
import json
import os
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

# ─── Page Config ─────────────────────────────────────────────
st.set_page_config(
    page_title="Causal Economic Policy Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ──────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0f0f1a; }
    .stApp { background-color: #0f0f1a; }
    h1, h2, h3 { color: #60a5fa; }
    .metric-card {
        background: linear-gradient(135deg, #1e1e3f, #16213e);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 16px;
        margin: 4px;
    }
    .agent-card {
        background: #1a1a2e;
        border-left: 4px solid #60a5fa;
        border-radius: 8px;
        padding: 16px;
        margin: 8px 0;
    }
    .hypothesis-box {
        background: linear-gradient(135deg, #1e3a5f, #1a2744);
        border: 1px solid #3b82f6;
        border-radius: 12px;
        padding: 20px;
        margin: 8px 0;
    }
    .risk-high { border-left: 4px solid #ef4444; }
    .risk-medium { border-left: 4px solid #f59e0b; }
    .risk-low { border-left: 4px solid #22c55e; }
    .stButton > button {
        background: linear-gradient(135deg, #3b82f6, #1d4ed8);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 8px 20px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)


# ─── Data Loading ────────────────────────────────────────────
# ─── Data Loading ────────────────────────────────────────────
@st.cache_data(ttl=300)
def load_data():
    try:
        df = pd.read_csv("data/indicators_raw.csv", index_col="date", parse_dates=True)
        return df.dropna(how="all")
    except FileNotFoundError:
        return None
    
@st.cache_data(ttl=60)
def load_causal_graph():
    try:
        with open("data/causal_graph.json") as f:
            data = json.load(f)
        G = nx.DiGraph()
        G.add_nodes_from(data["nodes"])
        for edge in data["edges"]:
            G.add_edge(edge["cause"], edge["effect"], weight=edge["weight"])
        return G, data
    except FileNotFoundError:
        return None, None


def load_agent_hypotheses():
    """Load agent reasoning logs."""
    hypotheses = []
    log_path = "logs/agent_hypotheses.jsonl"
    if os.path.exists(log_path):
        with open(log_path) as f:
            for line in f:
                try:
                    hypotheses.append(json.loads(line.strip()))
                except:
                    pass
    return list(reversed(hypotheses))  # Most recent first


# ─── Visualizations ──────────────────────────────────────────
def plot_indicators(df):
    fig = go.Figure()
    colors = {"inflation_rate": "#ef4444", "federal_funds_rate": "#3b82f6",
              "unemployment_rate": "#22c55e", "treasury_yield_10y": "#f59e0b"}
    labels = {"inflation_rate": "Inflation (CPI)", "federal_funds_rate": "Fed Funds Rate %",
               "unemployment_rate": "Unemployment %", "treasury_yield_10y": "10Y Treasury %"}

    for col, color in colors.items():
        if col in df.columns:
            series = df[col].dropna()
            fig.add_trace(go.Scatter(
                x=series.index, y=series.values,
                name=labels.get(col, col), line=dict(color=color, width=2),
                hovertemplate=f"<b>{labels.get(col, col)}</b><br>%{{y:.2f}}<br>%{{x}}<extra></extra>"
            ))

    fig.update_layout(
        plot_bgcolor="#0f0f1a", paper_bgcolor="#0f0f1a",
        font=dict(color="#94a3b8"), legend=dict(bgcolor="#1e1e3f", bordercolor="#334155"),
        xaxis=dict(gridcolor="#1e293b", title="Date"),
        yaxis=dict(gridcolor="#1e293b"),
        hovermode="x unified", height=350,
        margin=dict(l=40, r=40, t=20, b=40)
    )
    return fig


def plot_causal_graph(G):
    if G is None or G.number_of_edges() == 0:
        return go.Figure()

    pos = nx.spring_layout(G, seed=42, k=2)

    edge_traces = []
    for u, v, data in G.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        weight = data.get("weight", 0.5)
        edge_traces.append(go.Scatter(
            x=[x0, x1, None], y=[y0, y1, None],
            mode="lines",
            line=dict(width=weight * 4, color=f"rgba(96, 165, 250, {weight * 0.8})"),
            hoverinfo="none"
        ))

    node_x, node_y, node_text, node_labels = [], [], [], []
    for node in G.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        causes = list(G.predecessors(node))
        effects = list(G.successors(node))
        node_text.append(f"<b>{node}</b><br>Caused by: {causes}<br>Drives: {effects}")
        node_labels.append(node.replace("_", "<br>"))

    node_trace = go.Scatter(
        x=node_x, y=node_y, mode="markers+text",
        text=node_labels, textposition="top center",
        textfont=dict(size=9, color="#e2e8f0"),
        hovertext=node_text, hoverinfo="text",
        marker=dict(size=20, color="#3b82f6", line=dict(width=2, color="#60a5fa"))
    )

    fig = go.Figure(data=edge_traces + [node_trace])
    fig.update_layout(
        plot_bgcolor="#0f0f1a", paper_bgcolor="#0f0f1a",
        showlegend=False, height=420,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        margin=dict(l=20, r=20, t=20, b=20)
    )
    return fig


# ─── Sidebar ─────────────────────────────────────────────────
def render_sidebar(df, G):
    st.sidebar.markdown("## 🧠 Causal Econ Agent")
    st.sidebar.markdown("*Autonomous Economic Policy Intelligence*")
    st.sidebar.divider()

    # System Status
    st.sidebar.markdown("### 📊 System Status")
    if df is not None:
        st.sidebar.success(f"✓ Data loaded: {len(df)} observations")
        latest_date = df.index[-1].strftime("%b %Y")
        st.sidebar.info(f"Latest: {latest_date}")
    if G is not None:
        st.sidebar.success(f"✓ Causal graph: {G.number_of_edges()} edges")

    hypotheses = load_agent_hypotheses()
    if hypotheses:
        st.sidebar.success(f"✓ Agent logs: {len(hypotheses)} analyses")

    st.sidebar.divider()

    # Counterfactual Simulator
    st.sidebar.markdown("### 🔬 Counterfactual Simulator")
    indicators = ["federal_funds_rate", "m2_money_supply", "unemployment_rate",
                  "inflation_rate", "treasury_yield_10y"]
    intervene_on = st.sidebar.selectbox("Intervene on:", indicators)

    if df is not None and intervene_on in df.columns:
        current = float(df[intervene_on].dropna().iloc[-1])
        new_value = st.sidebar.number_input("New value:", value=round(current * 1.05, 2), step=0.1)
        target = st.sidebar.selectbox("Measure effect on:", [i for i in indicators if i != intervene_on])

        if st.sidebar.button("▶ Run Simulation"):
            with st.spinner("Running causal simulation..."):
                try:
                    from counterfactual import CounterfactualEngine
                    engine = CounterfactualEngine(G, df)
                    result = engine.simulate_intervention(intervene_on, new_value, target)
                    st.session_state["sim_result"] = result
                    st.session_state["sim_params"] = {
                        "intervene_on": intervene_on,
                        "current": current,
                        "new_value": new_value,
                        "target": target
                    }
                except Exception as e:
                    st.session_state["sim_result"] = {"error": str(e)}

    st.sidebar.divider()

    # Run Agent Button
    st.sidebar.markdown("### 🤖 Agent Analysis")
    if st.sidebar.button("🧠 Run Agent Now"):
        st.session_state["run_agent"] = True

    return intervene_on


# ─── Main Dashboard ──────────────────────────────────────────
def main():
    df = load_data()
    G, graph_data = load_causal_graph()

    render_sidebar(df, G)

    # Header
    st.markdown("# 🧠 Causal Economic Policy Intelligence")
    st.markdown(f"*Last refreshed: {datetime.now().strftime('%H:%M:%S')} | Autonomous causal reasoning over macroeconomic data*")
    st.divider()

    # ── TABS ──
    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 Live Indicators",
        "🕸️ Causal Graph",
        "🔬 Simulations",
        "🤖 Agent Hypotheses"
    ])

    # ─────────────────────────────────────────────
    # TAB 1: LIVE INDICATORS
    # ─────────────────────────────────────────────
    with tab1:
        if df is not None:
            st.markdown("### Current Economic Indicators")

            col1, col2, col3, col4 = st.columns(4)
            indicators_display = [
                ("inflation_rate", "Inflation Rate (CPI)", col1, "normal"),
                ("federal_funds_rate", "Fed Funds Rate", col2, "inverse"),
                ("unemployment_rate", "Unemployment", col3, "inverse"),
                ("treasury_yield_10y", "10Y Treasury", col4, "normal"),
            ]

            for col_name, label, col, delta_color in indicators_display:
                if col_name in df.columns:
                    series = df[col_name].dropna()
                    current = series.iloc[-1]
                    prev_3m = series.iloc[-4] if len(series) >= 4 else current
                    delta = current - prev_3m
                    with col:
                        st.metric(
                            label=label,
                            value=f"{current:.2f}{'%' if col_name != 'inflation_rate' else ''}",
                            delta=f"{delta:+.2f} vs 3mo ago",
                            delta_color=delta_color
                        )

            st.markdown("### Indicator Trends (5 Years)")
            st.plotly_chart(plot_indicators(df), use_container_width=True)

            st.markdown("### Additional Indicators")
            col1, col2, col3 = st.columns(3)
            for col_name, label, col in [
                ("m2_money_supply", "M2 Money Supply ($B)", col1),
                ("consumer_sentiment", "Consumer Sentiment", col2),
                ("gdp_growth", "GDP Growth (%)", col3),
            ]:
                if col_name in df.columns:
                    series = df[col_name].dropna()
                    current = series.iloc[-1]
                    prev = series.iloc[-4] if len(series) >= 4 else current
                    with col:
                        st.metric(label=label, value=f"{current:.2f}",
                                  delta=f"{current - prev:+.2f} vs 3mo ago")

    # ─────────────────────────────────────────────
    # TAB 2: CAUSAL GRAPH
    # ─────────────────────────────────────────────
    with tab2:
        st.markdown("### 🕸️ Discovered Causal Relationships")
        st.markdown("*Edges = statistically significant causal links discovered from 5 years of Federal Reserve data*")

        if G is not None:
            st.plotly_chart(plot_causal_graph(G), use_container_width=True)

            st.markdown("### Causal Relationships Table")
            if graph_data and "edges" in graph_data:
                edges_df = pd.DataFrame(graph_data["edges"])
                edges_df = edges_df.sort_values("weight", ascending=False)
                edges_df["strength_bar"] = edges_df["weight"].apply(
                    lambda w: "█" * int(w * 10)
                )
                edges_df.columns = ["Cause", "Effect", "Strength Score", "Visual"]
                st.dataframe(edges_df, use_container_width=True, hide_index=True)

            st.markdown("### Query Causal Graph")
            col1, col2 = st.columns(2)
            with col1:
                selected = st.selectbox("Select variable:", list(G.nodes()))
                causes = list(G.predecessors(selected))
                effects = list(G.successors(selected))
                st.markdown(f"**{selected}** is caused by: `{causes}`")
                st.markdown(f"**{selected}** drives: `{effects}`")
        else:
            st.warning("Run python3 causal_discovery.py first!")

    # ─────────────────────────────────────────────
    # TAB 3: SIMULATIONS
    # ─────────────────────────────────────────────
    with tab3:
        st.markdown("### 🔬 Counterfactual Policy Simulations")
        st.markdown("*Use the sidebar simulator to run a new simulation*")

        if "sim_result" in st.session_state:
            result = st.session_state["sim_result"]
            params = st.session_state.get("sim_params", {})

            if "error" in result:
                st.error(f"Simulation error: {result['error']}")
            else:
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("#### Intervention")
                    st.info(f"**{params.get('intervene_on', '')}**: {params.get('current', 0):.2f} → {params.get('new_value', 0):.2f}")

                with col2:
                    st.markdown("#### Estimated Effect")
                    effect = result.get("estimated_effect", 0)
                    confidence = result.get("confidence", "unknown")
                    color = "🟢" if abs(effect) < 1 else "🟡" if abs(effect) < 10 else "🔴"
                    st.metric(
                        label=f"Effect on {params.get('target', '')}",
                        value=f"{effect:+.4f}",
                        delta=f"Confidence: {confidence}"
                    )

                st.markdown("#### Interpretation")
                st.markdown(f"> {result.get('interpretation', 'No interpretation available')}")

                causal_path = result.get("causal_path", [])
                if causal_path:
                    path_str = " → ".join(causal_path)
                    st.markdown(f"**Causal Path:** `{path_str}`")
        else:
            st.info("👈 Use the Counterfactual Simulator in the sidebar to run a policy simulation")

            st.markdown("### Example Simulations to Try")
            examples = [
                ("M2 Money Supply", "m2_money_supply", "inflation_rate", "What happens to inflation if money supply increases by 5%?"),
                ("Unemployment", "unemployment_rate", "inflation_rate", "What happens to inflation if unemployment rises by 1%? (Phillips Curve)"),
                ("Treasury Yield", "treasury_yield_10y", "federal_funds_rate", "How do bond yields affect the Fed rate?"),
            ]
            for name, intervene, target, question in examples:
                with st.expander(f"📊 {name} Simulation"):
                    st.markdown(f"*{question}*")
                    st.markdown(f"- **Intervene on:** `{intervene}`")
                    st.markdown(f"- **Measure effect on:** `{target}`")

    # ─────────────────────────────────────────────
    # TAB 4: AGENT HYPOTHESES (NEW - SESSION 5)
    # ─────────────────────────────────────────────
    with tab4:
        st.markdown("### 🤖 Agent Autonomous Analysis Feed")
        st.markdown("*Hypotheses generated by the Gemini-powered causal reasoning agent*")

        # Run agent if triggered from sidebar
        if st.session_state.get("run_agent"):
            st.session_state["run_agent"] = False
            gemini_key = os.getenv("GEMINI_API_KEY")
            if not gemini_key:
                st.error("GEMINI_API_KEY not found in .env file!")
            else:
                with st.spinner("🧠 Agent is analyzing economic data... (30-60 seconds)"):
                    try:
                        from agent import create_agent, run_analysis
                        agent = create_agent()
                        output = run_analysis(agent)
                        st.success("✅ Agent analysis complete!")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Agent error: {e}")

        # Load and display hypotheses
        hypotheses = load_agent_hypotheses()

        if not hypotheses:
            st.info("No agent analyses yet. Click **🧠 Run Agent Now** in the sidebar to generate the first analysis.")
        else:
            st.markdown(f"**{len(hypotheses)} analyses logged** | Most recent first")
            st.divider()

            for i, entry in enumerate(hypotheses[:10]):  # Show last 10
                timestamp = entry.get("timestamp", "Unknown time")
                output = entry.get("output", "")

                try:
                    dt = datetime.fromisoformat(timestamp)
                    time_str = dt.strftime("%b %d, %Y at %H:%M")
                except:
                    time_str = timestamp

                with st.expander(f"📋 Analysis #{len(hypotheses) - i} — {time_str}", expanded=(i == 0)):
                    # Parse and display sections nicely
                    sections = ["OBSERVATIONS", "CAUSAL ANALYSIS", "KEY RISKS",
                                "POLICY SIMULATIONS", "HYPOTHESIS", "WATCH LIST"]

                    current_section = None
                    current_content = []
                    parsed = {}

                    for line in output.split("\n"):
                        matched = False
                        for section in sections:
                            if f"**{section}" in line or f"## {section}" in line or line.strip().startswith(f"**{section}"):
                                if current_section:
                                    parsed[current_section] = "\n".join(current_content)
                                current_section = section
                                current_content = []
                                matched = True
                                break
                        if not matched and current_section:
                            current_content.append(line)

                    if current_section:
                        parsed[current_section] = "\n".join(current_content)

                    if parsed:
                        col1, col2 = st.columns(2)
                        with col1:
                            if "OBSERVATIONS" in parsed:
                                st.markdown("**📊 Observations**")
                                st.markdown(parsed["OBSERVATIONS"])
                            if "CAUSAL ANALYSIS" in parsed:
                                st.markdown("**🕸️ Causal Analysis**")
                                st.markdown(parsed["CAUSAL ANALYSIS"])
                        with col2:
                            if "KEY RISKS" in parsed:
                                st.markdown("**⚠️ Key Risks**")
                                st.markdown(parsed["KEY RISKS"])
                            if "POLICY SIMULATIONS" in parsed:
                                st.markdown("**🔬 Policy Simulations**")
                                st.markdown(parsed["POLICY SIMULATIONS"])

                        if "HYPOTHESIS" in parsed:
                            st.markdown("---")
                            st.markdown("**🧠 Agent Hypothesis**")
                            st.info(parsed["HYPOTHESIS"])

                        if "WATCH LIST" in parsed:
                            st.markdown("**👁️ Watch List**")
                            st.markdown(parsed["WATCH LIST"])
                    else:
                        st.markdown(output)

    # Handle auto-refresh
    if st.button("🔄 Refresh Data", key="refresh"):
        st.cache_data.clear()
        st.rerun()


if __name__ == "__main__":
    main()