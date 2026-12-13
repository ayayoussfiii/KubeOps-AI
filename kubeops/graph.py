"""Build the as-is behavioral graph of each incident and its GNN metrics."""
import networkx as nx
import numpy as np

from common.graph import FEATURES, NODES


def behavior_graph(events):
    """Nodes = services, edges = caller -> callee observed in the logs."""
    g = nx.DiGraph()
    for s in NODES:
        e = events[events["service"] == s]
        cpu = e["cpu"].mean()
        errors = (e["level"] == "ERROR").mean() if len(e) else 0.0
        warns = (e["level"] == "WARN").mean() if len(e) else 0.0
        memory = e["memory"].mean()
        g.add_node(s,
                   memory=0.0 if np.isnan(memory) else float(memory),
                   cpu=0.0 if np.isnan(cpu) else float(cpu),
                   latency=float(e["latency_ms"].quantile(0.9)) if len(e) else 0.0,
                   # same 0-10 scale as data/make_mini_csv.py; warnings count half
                   error=float(10 * (errors + 0.5 * warns)))
    for (parent, child), n in events.groupby(["parent", "service"]).size().items():
        if parent in NODES:
            g.add_edge(parent, child, calls=int(n))
    return g


def flat_metrics(g):
    """{"Frontend_cpu": ..., ...}, the format expected by predict_root_cause."""
    return {f"{n}_{f}": g.nodes[n][f] for n in NODES for f in FEATURES}
