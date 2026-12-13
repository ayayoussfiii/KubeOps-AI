"""Right-sizing advice from observed usage. Advice only: nothing is changed."""
import math

from common.graph import NODES
from kubeops.patch import BOUNDS, CURRENT

TARGET = 70  # desired CPU utilisation in percent


def recommend(events):
    rows = []
    for s in NODES:
        e = events[events["service"] == s]
        if not len(e):
            continue
        cpu = float(e["cpu"].quantile(0.95))
        memory = float(e["memory"].quantile(0.95)) if e["memory"].notna().any() else None
        low, high = BOUNDS["replicas"]
        replicas = min(max(math.ceil(CURRENT["replicas"] * cpu / TARGET), low), high)
        change = replicas - CURRENT["replicas"]
        rows.append({"service": s, "cpu_p95": round(cpu, 1),
                     "memory_p95": None if memory is None else round(memory, 1),
                     "current_replicas": CURRENT["replicas"], "suggested_replicas": replicas,
                     "advice": "scale up" if change > 0 else "scale down" if change < 0 else "keep"})
    return rows
