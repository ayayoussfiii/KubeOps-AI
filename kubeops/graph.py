"""Build the as-is behavioral graph of each incident and convert it to PyG."""
import networkx as nx
import numpy as np
import torch
from torch_geometric.data import Data

from kubeops.topology import CALLS, SERVICES

FEATURES = ["cpu", "latency_p90", "error_rate", "warn_rate"]
IDX = {s: i for i, s in enumerate(SERVICES)}


def behavior_graph(events):
    """Nodes = services, edges = caller -> callee observed in the logs."""
    g = nx.DiGraph()
    for s in SERVICES:
        e = events[events["service"] == s]
        cpu = e["cpu"].mean()
        g.add_node(s,
                   cpu=0.0 if np.isnan(cpu) else float(cpu),
                   latency_p90=float(e["latency_ms"].quantile(0.9)) if len(e) else 0.0,
                   error_rate=float((e["level"] == "ERROR").mean()) if len(e) else 0.0,
                   warn_rate=float((e["level"] == "WARN").mean()) if len(e) else 0.0)
    for (parent, child), n in events.groupby(["parent", "service"]).size().items():
        if parent in IDX:
            g.add_edge(parent, child, calls=int(n))
    return g


def to_pyg(g, label=None):
    x = torch.tensor([[g.nodes[s][f] for f in FEATURES] for s in SERVICES], dtype=torch.float)
    x[:, 0] /= 100
    x[:, 1] = torch.log1p(x[:, 1]) / np.log1p(5000)
    edges = [(IDX[a], IDX[b]) for a, b in g.edges] or [(IDX[a], IDX[b]) for a, b in CALLS]
    ei = torch.tensor(edges, dtype=torch.long).t()
    data = Data(x=x, edge_index=torch.cat([ei, ei.flip(0)], dim=1))
    if label is not None:
        data.y = torch.tensor(IDX[label])
    return data
