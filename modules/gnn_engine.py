# modules/gnn_engine.py
import random
import numpy as np
import networkx as nx
from typing import List, Dict, Tuple

# from core.logger import logger


def run_ic_once(
    G: nx.DiGraph, seeds: List[str], p: float = 0.1, max_steps: int = 100
) -> Tuple[List[int], List[set]]:
    """
    Run a single Independent Cascade (IC) simulation.
    - G: directed graph (NetworkX) where edges can optionally have 'weight' but we use p default
    - seeds: list of seed node ids (strings)
    - p: transmission probability per edge
    Returns:
    - infected_counts: list of cumulative infected counts per step
    - infected_sets: list of sets of currently infected nodes per step (including previous)
    """
    active = set(seeds)
    infected = set(seeds)
    infected_counts = [len(infected)]
    infected_sets = [set(infected)]

    step = 0
    while active and step < max_steps:
        new_active = set()
        for u in active:
            for v in G.successors(u):
                if v in infected:
                    continue
                # If edge has explicit success probability weight, use it; else use p
                edge_p = G[u][v].get("weight", p)
                if random.random() <= edge_p:
                    new_active.add(v)
                    infected.add(v)
        active = new_active
        infected_counts.append(len(infected))
        infected_sets.append(set(infected))
        step += 1
    return infected_counts, infected_sets


def run_ic_trials(
    G: nx.DiGraph,
    seeds: List[str],
    p: float = 0.1,
    max_steps: int = 100,
    trials: int = 200,
) -> Dict:
    """
    Run many IC trials and aggregate results.
    Returns a dict with:
      - avg_curve: average cumulative infected per step (numpy array)
      - final_sizes: list of final infected sizes (ints)
      - sample_infected_sets: sample infected set from one trial for visualization
      - trials: number of trials run
    """
    try:
        all_curves = []
        final_sizes = []
        sample_sets = None
        max_len = 0

        for t in range(trials):
            curve, sets = run_ic_once(G, seeds, p=p, max_steps=max_steps)
            all_curves.append(curve)
            final_sizes.append(curve[-1])
            if sample_sets is None:
                sample_sets = sets
            max_len = max(max_len, len(curve))

        # pad curves to same length
        padded = np.zeros((trials, max_len), dtype=float)
        for i, curve in enumerate(all_curves):
            padded[i, : len(curve)] = curve

        avg_curve = padded.mean(axis=0)

        return {
            "avg_curve": avg_curve,
            "final_sizes": final_sizes,
            "sample_infected_sets": sample_sets,
            "trials": trials,
            "p": p,
        }
    except Exception as e:
        # logger.exception("Error in run_ic_trials")
        raise
