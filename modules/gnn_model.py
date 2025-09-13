# modules/gnn_model.py
import math
import random
import numpy as np
from typing import Tuple, List, Dict
import networkx as nx

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False

# from core.logger import logger


# -------------------------
# Simple dense GCN layer
# -------------------------
class DenseGCNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, bias: bool = True):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=bias)

    def forward(self, A_hat: torch.Tensor, X: torch.Tensor):
        # A_hat: (N,N) normalized adjacency (torch.float32)
        # X: (N, in_dim)
        # return (N, out_dim)
        return self.linear(A_hat @ X)


class DenseGCN(nn.Module):
    def __init__(
        self, in_dim: int, hidden_dim: int = 64, out_dim: int = 1, dropout: float = 0.0
    ):
        super().__init__()
        self.gcn1 = DenseGCNLayer(in_dim, hidden_dim)
        self.gcn2 = DenseGCNLayer(hidden_dim, out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, A_hat: torch.Tensor, X: torch.Tensor):
        h = self.gcn1(A_hat, X)
        h = F.relu(h)
        h = self.dropout(h)
        out = self.gcn2(A_hat, h)
        return torch.sigmoid(out).squeeze(-1)  # (N,)


# -------------------------
# Helpers: adjacency normalization
# -------------------------
def normalized_adjacency_matrix(G: nx.Graph) -> np.ndarray:
    """
    Return symmetric normalized adjacency A_hat = D^{-1/2} (A + I) D^{-1/2}
    as a numpy array (float32).
    Works for directed graphs by treating as undirected for propagation.
    """
    A = nx.to_numpy_array(G, dtype=float)
    N = A.shape[0]
    A = A + np.eye(N, dtype=float)  # add self-loops
    deg = A.sum(axis=1)
    # avoid divide-by-zero
    deg_inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0)
    D_inv_sqrt = np.diag(deg_inv_sqrt)
    A_hat = D_inv_sqrt @ A @ D_inv_sqrt
    return A_hat.astype(np.float32)


# -------------------------
# Simulate IC cascade (used for synthetic training labels)
# -------------------------
def run_ic_once_numpy(
    adj_list: Dict[int, List[int]],
    seeds: List[int],
    p: float = 0.1,
    max_steps: int = 100,
):
    active = set(seeds)
    infected = set(seeds)
    step = 0
    while active and step < max_steps:
        new_active = set()
        for u in list(active):
            for v in adj_list.get(u, []):
                if v in infected:
                    continue
                if random.random() <= p:
                    infected.add(v)
                    new_active.add(v)
        active = new_active
        step += 1
    return infected


def build_adj_list_from_nx(G: nx.DiGraph) -> Dict[int, List[int]]:
    adj = {}
    for u, v in G.edges():
        u_idx = int(u) if isinstance(u, (int, np.integer)) else None
        v_idx = int(v) if isinstance(v, (int, np.integer)) else None
        # we will map nodes externally; this function is kept generic
        pass
    # We'll not use this generic version; mapping is handled in prepare_data


# -------------------------
# Prepare dense matrices and features
# -------------------------
def prepare_graph_for_model(
    G: nx.DiGraph,
) -> Tuple[np.ndarray, List[str], Dict[str, int]]:
    """
    Create node list (ordered), adjacency normalized matrix A_hat (numpy), and node->idx map.
    Returns (A_hat, nodes_list, node_to_idx)
    """
    nodes = list(G.nodes())
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    # Build undirected adjacency for propagation (treat edges as given direction but allow propagation via adjacency)
    A = np.zeros((len(nodes), len(nodes)), dtype=float)
    for u, v, data in G.edges(data=True):
        ui, vi = node_to_idx[u], node_to_idx[v]
        A[ui, vi] = data.get("weight", 0.1)
    # convert to undirected by symmetricizing: A_sym = A + A.T (this helps propagation)
    A_sym = A + A.T
    # build normalized adjacency
    A_hat = normalized_adjacency_matrix(nx.from_numpy_array(A_sym))
    return A_hat, nodes, node_to_idx


def build_feature_matrix(
    G: nx.DiGraph, nodes: List[str], node_to_idx: Dict[str, int]
) -> np.ndarray:
    """
    Create a simple feature matrix:
     - degree (in + out)
     - one-hot seed indicator is provided at inference/training time as additional column
    For offline training we will generate features without seed column; seed indicator is added dynamically.
    """
    N = len(nodes)
    degs = np.zeros((N, 1), dtype=float)
    for n in nodes:
        idx = node_to_idx[n]
        degs[idx, 0] = G.in_degree(n) + G.out_degree(n)
    # normalize degree
    if degs.max() > 0:
        degs = degs / (degs.max())
    # base features (degree)
    X_base = degs.astype(np.float32)
    return X_base  # shape (N, in_dim) => in_dim=1


# -------------------------
# Create synthetic training data by simulating cascades
# -------------------------
def generate_training_pairs(
    G: nx.DiGraph,
    node_to_idx: Dict[str, int],
    trials: int = 200,
    p: float = 0.1,
    seed_fraction: float = 0.01,
):
    """
    For each trial:
      - sample random seed set (random nodes by fraction)
      - run IC to get final infected set
      - label each node 1/0 if infected
    Returns list of (seed_indicator_vector, label_vector)
    """
    nodes = list(node_to_idx.keys())
    N = len(nodes)
    adj_list = {
        node_to_idx[n]: [node_to_idx[v] for v in G.successors(n)] for n in nodes
    }

    pairs = []
    for t in range(trials):
        # sample seeds: choose k nodes
        k = max(1, int(max(1, seed_fraction * N)))
        seeds = random.sample(range(N), k)
        infected = run_ic_once_numpy(adj_list, seeds, p=p, max_steps=100)
        y = np.zeros(N, dtype=np.float32)
        for idx in infected:
            y[idx] = 1.0
        seed_indicator = np.zeros(N, dtype=np.float32)
        for s in seeds:
            seed_indicator[s] = 1.0
        pairs.append((seed_indicator, y))
    return pairs


# -------------------------
# High-level train + predict function
# -------------------------
def train_gcn_on_graph(
    G: nx.DiGraph,
    seeds: List[str],
    epochs: int = 50,
    lr: float = 1e-2,
    hidden_dim: int = 32,
    trials_for_training: int = 200,
    p_sim: float = 0.1,
    device: str = "cpu",
) -> Dict:
    """
    Train a tiny dense GCN to predict final infection probability per node.
    Returns a dict with:
      - model (trained)
      - predict_probs (numpy array per node) using the provided 'seeds' as indicator
      - nodes (list)
    """
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch not available")

    # Prepare graph matrices
    A_hat_np, nodes, node_to_idx = prepare_graph_for_model(G)
    X_base = build_feature_matrix(G, nodes, node_to_idx)  # (N, in_dim)
    N = len(nodes)
    in_dim = X_base.shape[1] + 1  # +1 for seed indicator column

    # Convert to torch
    A_hat = torch.from_numpy(A_hat_np).to(device)
    X_base_t = torch.from_numpy(X_base).to(device)

    # Generate training pairs
    pairs = generate_training_pairs(G, node_to_idx, trials=trials_for_training, p=p_sim)
    # Build dataset tensors
    X_list = []
    Y_list = []
    for seed_vec, y in pairs:
        seed_t = torch.from_numpy(seed_vec).unsqueeze(1).to(device)  # (N,1)
        X_full = torch.cat([X_base_t, seed_t], dim=1)  # (N, in_dim)
        X_list.append(X_full)
        Y_list.append(torch.from_numpy(y).to(device))

    # Initialize model
    model = DenseGCN(in_dim=in_dim, hidden_dim=hidden_dim, out_dim=1, dropout=0.2).to(
        device
    )
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCELoss()

    model.train()
    try:
        for epoch in range(max(1, epochs)):
            epoch_loss = 0.0
            # loop over training pairs (could be batched)
            for X_full, y in zip(X_list, Y_list):
                opt.zero_grad()
                preds = model(A_hat, X_full).float()  # (N,)
                loss = loss_fn(preds, y)
                loss.backward()
                opt.step()
                epoch_loss += loss.item()
            # if (epoch + 1) % max(1, epochs // 5) == 0 or epoch == epochs - 1:
            # logger.info(
            #     "GCN training epoch %d/%d loss=%.4f",
            #     epoch + 1,
            #     epochs,
            #     epoch_loss / len(X_list),
            # )
    except Exception:
        # logger.exception("Error during GCN training")
        raise

    # Inference with provided seeds (the actual dataset seeds)
    seed_indicator = np.zeros(N, dtype=np.float32)
    for s in seeds:
        if s in node_to_idx:
            seed_indicator[node_to_idx[s]] = 1.0
    X_infer = torch.cat(
        [X_base_t, torch.from_numpy(seed_indicator).unsqueeze(1).to(device)], dim=1
    )
    model.eval()
    with torch.no_grad():
        pred_probs = model(A_hat, X_infer).cpu().numpy()  # shape (N,)

    return {
        "model": model,
        "nodes": nodes,
        "node_to_idx": node_to_idx,
        "pred_probs": pred_probs,
        "A_hat": A_hat_np,
    }


# -------------------------
# Safety: fallback decision helper
# -------------------------
def should_use_gcn(num_nodes: int, threshold: int = 2000) -> bool:
    """
    Return True if GCN is reasonable for this graph size. Default threshold 5000 nodes.
    """
    return TORCH_AVAILABLE and (num_nodes <= threshold)
