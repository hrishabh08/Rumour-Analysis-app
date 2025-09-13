import matplotlib.pyplot as plt
import networkx as nx
import streamlit as st
import pandas as pd
from core.db import get_connection
import random


def plot_rumor_spread(dataset_id):
    """
    Visualize rumor spread on a graph inside Streamlit.
    - Red: Rumor spreaders
    - Blue: Non-spreaders
    - Yellow: Top influencers
    """
    edges_df, rumor_df = load_dataset(dataset_id)
    G_nx = build_graph(edges_df)
    rumor_spreaders = simulate_rumor_spread(
        G_nx, rumor_df["rumour_node"].astype(str).tolist()
    )
    top_influencers = get_top_influencers(G_nx)

    fig, ax = plt.subplots(figsize=(10, 7))
    pos = nx.spring_layout(G_nx, seed=42)  # fixed layout for consistency

    # Draw nodes (spreaders red, non-spreaders blue)
    nx.draw_networkx_nodes(
        G_nx,
        pos,
        ax=ax,
        node_size=40,
        node_color=["red" if n in rumor_spreaders else "blue" for n in G_nx.nodes],
    )

    # Draw edges (light gray for visibility)
    nx.draw_networkx_edges(G_nx, pos, ax=ax, alpha=0.2)

    # Highlight top influencers
    if not top_influencers.empty:
        nx.draw_networkx_nodes(
            G_nx,
            pos,
            ax=ax,
            nodelist=top_influencers["Node"].tolist(),
            node_color="yellow",
            node_size=80,
            label="Top Spreaders",
        )

    # Rumor spread percentage
    spread_percent = (len(rumor_spreaders) / G_nx.number_of_nodes()) * 100

    ax.set_title(
        f"Rumor Spread Visualization\n"
        f"Red = Spreaders, Blue = Non-Spreaders, Yellow = Top Influencers\n"
        f"Spread Coverage: {spread_percent:.2f}%",
        fontsize=12,
    )
    ax.axis("off")
    ax.legend()

    # Streamlit display
    return fig


def load_dataset(dataset_id):
    with get_connection() as conn:
        cursor = conn.cursor()

        # Edges
        cursor.execute(
            "SELECT from_node, to_node FROM tdatasetdata WHERE dataset_id=?",
            (dataset_id,),
        )
        edges = cursor.fetchall()
        edges_df = pd.DataFrame(edges, columns=["from_node", "to_node"])

        # Rumor points
        cursor.execute(
            "SELECT rumour_node FROM trumourpoints WHERE dataset_id=?", (dataset_id,)
        )
        rumors = cursor.fetchall()
        rumor_df = pd.DataFrame(rumors, columns=["rumour_node"])

    return edges_df, rumor_df


def build_graph(edges_df):
    G_nx = nx.DiGraph()  # directed rumor flow
    for _, row in edges_df.iterrows():
        G_nx.add_edge(str(row["from_node"]), str(row["to_node"]))
    return G_nx


def simulate_rumor_spread(G_nx, initial_nodes, p=0.2, steps=5):
    active = set(initial_nodes)
    newly_active = set(initial_nodes)

    for _ in range(steps):
        next_active = set()
        for node in newly_active:
            for neighbor in G_nx.neighbors(node):
                if neighbor not in active and random.random() < p:
                    next_active.add(neighbor)
        if not next_active:
            break
        active |= next_active
        newly_active = next_active

    return list(active)


def get_top_influencers(G_nx, k=10):
    centrality = nx.degree_centrality(G_nx)
    top_nodes = sorted(centrality.items(), key=lambda x: x[1], reverse=True)[:k]
    return pd.DataFrame(top_nodes, columns=["Node", "Centrality"])
