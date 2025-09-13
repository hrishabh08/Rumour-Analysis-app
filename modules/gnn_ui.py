# modules/gnn_ui.py
import streamlit as st
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np

from modules.visualize import plot_rumor_spread

# from modules.visualize import build_graph, get_top_influencers


from core.db import get_connection

# from core.logger import logger
from modules.gnn_engine import run_ic_trials  # IC baseline
from modules.gnn_model import train_gcn_on_graph, should_use_gcn, TORCH_AVAILABLE

# st.set_option("deprecation.showPyplotGlobalUse", False)


def load_datasets():
    try:
        with get_connection() as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT id, name FROM tdatasetmaster ORDER BY dateofcreation DESC"
            )
            rows = cur.fetchall()
            return [(r[0], r[1]) for r in rows]
    except Exception as e:
        # logger.exception("Failed loading dataset list")
        st.error("Failed to load datasets. Check logs.")
        return []


def load_dataset_graph(dataset_id: int):
    try:
        with get_connection() as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT from_node, to_node FROM tdatasetdata WHERE dataset_id=?",
                (dataset_id,),
            )
            edges = cur.fetchall()
            cur.execute(
                "SELECT rumour_node FROM trumourpoints WHERE dataset_id=?",
                (dataset_id,),
            )
            seeds = [str(r[0]) for r in cur.fetchall()]

        G = nx.DiGraph()
        for u, v in edges:
            u_s, v_s = str(u), str(v)
            if not G.has_node(u_s):
                G.add_node(u_s)
            if not G.has_node(v_s):
                G.add_node(v_s)
            if G.has_edge(u_s, v_s):
                pass
            else:
                G.add_edge(u_s, v_s, weight=0.1)
        return G, seeds
    except Exception as e:
        # logger.exception("Failed to load dataset graph")
        st.error("Failed to load dataset from DB. Check logs.")
        return nx.DiGraph(), []


def show_predict_page():
    st.title("🔮 Predict Rumour Spread — GCN prototype or IC baseline")

    left, right = st.columns([1, 3])
    with left:
        st.markdown("### Controls")
        datasets = load_datasets()
        if not datasets:
            st.info("No datasets available. Upload a dataset first.")
            return

        dataset_map = {str(d[0]): d[1] for d in datasets}
        selection = st.selectbox(
            "Select dataset",
            options=list(dataset_map.keys()),
            format_func=lambda x: dataset_map[x],
        )
        dataset_id = int(selection)

        method = st.radio(
            "Method", options=["IC baseline (fast)", "GCN (trainable prototype)"]
        )
        p = st.slider(
            "Per-edge transmission probability (IC p or sim p for training)",
            min_value=0.01,
            max_value=1.0,
            value=0.1,
            step=0.01,
        )
        trials = st.number_input(
            "Number of IC trials / training sim trials",
            min_value=10,
            max_value=2000,
            value=200,
            step=10,
        )
        max_steps = st.number_input(
            "Max steps per trial", min_value=5, max_value=500, value=100, step=5
        )

        # GCN params
        st.markdown("#### GCN params (ignored if IC chosen)")
        epochs = st.number_input(
            "GCN epochs", min_value=1, max_value=500, value=30, step=1
        )
        lr = st.number_input(
            "GCN learning rate",
            min_value=1e-5,
            max_value=1.0,
            value=1e-2,
            format="%.5f",
        )
        hidden = st.number_input(
            "GCN hidden dim", min_value=8, max_value=512, value=32, step=8
        )
        run = st.button("Predict Spread")

    if run:
        try:
            with st.spinner("Loading dataset..."):
                G, seeds = load_dataset_graph(dataset_id)

            if G.number_of_nodes() == 0:
                st.error("Empty graph.")
                return

            st.subheader("Dataset stats")
            st.write(
                {
                    "nodes": G.number_of_nodes(),
                    "edges": G.number_of_edges(),
                    "seed_count": len(seeds),
                }
            )

            ## Visualize the dataset and spread of rumours
            # edges_df, rumor_df = load_dataset(dataset_id)
            # G_nx = build_graph(edges_df)
            # rumor_spreaders = simulate_rumor_spread(
            #     G_nx, rumor_df["node"].astype(str).tolist()
            # )
            # top_influencers = get_top_influencers(G_nx)

            # st.pyplot(plot_rumor_spread(dataset_id))

            if method == "IC baseline":
                with st.spinner("Running IC simulations..."):
                    results = run_ic_trials(
                        G,
                        seeds,
                        p=float(p),
                        max_steps=int(max_steps),
                        trials=int(trials),
                    )
                final_sizes = results["final_sizes"]
                avg_curve = results["avg_curve"]
                trials_ran = results["trials"]
                st.success("IC simulation done.")
                # show same visualizations as previous (metrics table, plots)
                show_results_ic(G, seeds, final_sizes, avg_curve, trials_ran)

            else:
                # Decide whether to use GCN (size + torch available)
                use_gcn = should_use_gcn(G.number_of_nodes())
                if not TORCH_AVAILABLE:
                    st.warning("PyTorch not installed — falling back to IC baseline.")
                    use_gcn = False
                if not use_gcn:
                    st.warning(
                        "Graph too large or GCN not recommended — running IC baseline instead."
                    )
                    results = run_ic_trials(
                        G,
                        seeds,
                        p=float(p),
                        max_steps=int(max_steps),
                        trials=int(trials),
                    )
                    final_sizes = results["final_sizes"]
                    avg_curve = results["avg_curve"]
                    trials_ran = results["trials"]
                    show_results_ic(G, seeds, final_sizes, avg_curve, trials_ran)
                    return

                # Train small GCN
                with st.spinner("Training GCN (this may take a moment)..."):
                    gcn_res = train_gcn_on_graph(
                        G,
                        seeds,
                        epochs=int(epochs),
                        lr=float(lr),
                        hidden_dim=int(hidden),
                        trials_for_training=int(trials),
                        p_sim=float(p),
                    )
                pred_probs = gcn_res["pred_probs"]
                nodes = gcn_res["nodes"]
                node_to_idx = gcn_res["node_to_idx"]

                # Metrics from GCN predictions
                avg_pred = float(np.mean(pred_probs))
                median_pred = float(np.median(pred_probs))
                std_pred = float(np.std(pred_probs))

                metrics = {
                    "Metric": [
                        "Avg predicted infection prob",
                        "Median predicted prob",
                        "Stddev predicted prob",
                        "Graph nodes",
                        "Graph edges",
                        "Seed count",
                    ],
                    "Value": [
                        avg_pred,
                        median_pred,
                        std_pred,
                        G.number_of_nodes(),
                        G.number_of_edges(),
                        len(seeds),
                    ],
                }
                st.subheader("GCN Metrics")
                st.table(pd.DataFrame(metrics))

                # Visualize predictions on graph (color by pred prob)
                prob_map = {n: float(pred_probs[node_to_idx[n]]) for n in nodes}
                show_graph_prediction(G, prob_map, top_k=10)

        except Exception as e:
            # logger.exception("Prediction failure")
            st.error(f"Prediction failed: {e}")


# -------------------------
# Helper visual functions
# -------------------------
def show_results_ic(G, seeds, final_sizes, avg_curve, trials_ran):
    import matplotlib.pyplot as plt

    # metrics table
    import numpy as np

    metrics = {
        "Metric": [
            "Trials run",
            "Average final spread",
            "Median final spread",
            "Stddev final spread",
            "Graph nodes",
            "Graph edges",
            "Seed nodes",
        ],
        "Value": [
            trials_ran,
            float(np.mean(final_sizes)),
            float(np.median(final_sizes)),
            float(np.std(final_sizes)),
            G.number_of_nodes(),
            G.number_of_edges(),
            len(seeds),
        ],
    }
    st.subheader("IC Summary Metrics")
    st.table(pd.DataFrame(metrics))

    # avg curve
    fig1, ax1 = plt.subplots()
    ax1.plot(range(len(avg_curve)), avg_curve)
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Average cumulative infected")
    ax1.set_title("Average spread curve (IC)")
    st.pyplot(fig1)
    plt.close(fig1)

    # histogram
    fig2, ax2 = plt.subplots()
    ax2.hist(final_sizes, bins=20)
    ax2.set_xlabel("Final infected nodes")
    ax2.set_ylabel("Frequency")
    ax2.set_title("Distribution of final spread sizes (IC)")
    st.pyplot(fig2)
    plt.close(fig2)

    # sample infected set (not provided here) -> skip graph coloring


def show_graph_prediction(G: nx.DiGraph, prob_map: dict[str, float], top_k: int = 10):
    import matplotlib.pyplot as plt
    import numpy as np

    # node colors by probability
    nodes = list(G.nodes())
    probs = np.array([prob_map.get(n, 0.0) for n in nodes])
    # normalize to color scale
    cmap = plt.get_cmap("Reds")
    node_colors = [cmap(p) for p in probs]
    deg = dict(G.degree())
    node_sizes = [200 + 100 * deg.get(n, 0) for n in nodes]

    fig, ax = plt.subplots(figsize=(8, 6))
    pos = nx.spring_layout(G, seed=42)
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes, ax=ax)
    nx.draw_networkx_edges(G, pos, alpha=0.3, ax=ax)
    # label top_k nodes by predicted prob
    top_nodes = sorted(prob_map.items(), key=lambda x: x[1], reverse=True)[:top_k]
    labels = {n: f"{n}\n{p:.2f}" for n, p in top_nodes}
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=8, ax=ax)
    ax.set_title("Predicted infection probability (GCN)")
    ax.axis("off")
    st.pyplot(fig)
    plt.close(fig)
