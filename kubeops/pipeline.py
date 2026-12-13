"""python -m kubeops.pipeline --input data/raw --output results"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from kubeops import agents, conformal
from kubeops.graph import IDX, behavior_graph, to_pyg
from kubeops.ingest import load_events
from kubeops.model import probabilities, train
from kubeops.topology import SERVICES


def baseline(data):
    """No learning: blame the service with the highest sum of scaled anomalies."""
    return int((data.x * torch.tensor([1.0, 1.0, 2.0, 1.0])).sum(1).argmax())


def run(input_dir, output_dir, epochs=60, examples=10, confidence=0.9, seed=0):
    events = load_events(input_dir)
    labels = pd.read_csv(Path(input_dir) / "labels.csv").set_index("incident_id")["root_cause"]
    ids, nxg, graphs = [], [], []
    for iid, e in events.groupby("incident_id"):
        if iid in labels.index:
            g = behavior_graph(e)
            ids.append(iid)
            nxg.append(g)
            graphs.append(to_pyg(g, labels[iid]))
    if len(ids) < 100:
        raise ValueError("need at least 100 labelled incidents")

    # one graph per incident, split by incident
    order = np.random.default_rng(seed).permutation(len(ids))
    tr, cal, te = np.split(order, [int(.6 * len(ids)), int(.8 * len(ids))])
    model = train([graphs[i] for i in tr], epochs, seed)
    y = np.array([IDX[labels[i]] for i in ids])
    mapie = conformal.calibrate(probabilities(model, [graphs[i] for i in cal]), y[cal], confidence)
    p = probabilities(model, [graphs[i] for i in te])
    sets = conformal.prediction_sets(mapie, p)

    metrics = {
        "incidents": len(ids), "train": len(tr), "calibration": len(cal), "test": len(te),
        "gnn_accuracy": float((p.argmax(1) == y[te]).mean()),
        "baseline_accuracy": float(np.mean([baseline(graphs[i]) == y[i] for i in te])),
        "target_coverage": confidence,
        "empirical_coverage": float(sets[np.arange(len(te)), y[te]].mean()),
        "mean_set_size": float(sets.sum(1).mean()),
    }

    app, reports = agents.build(), []
    # show both confident and ambiguous cases
    size = sets.sum(1)
    half = max(examples // 2, 1)
    chosen = [*np.flatnonzero(size == 1)[:half], *np.flatnonzero(size > 1)[:half]]
    for k in chosen:
        i = te[k]
        cands = sorted(({"service": SERVICES[c], "probability": round(float(p[k, c]), 3)}
                        for c in np.flatnonzero(sets[k])), key=lambda c: -c["probability"])
        state = app.invoke({"incident_id": ids[i], "candidates": cands,
                            "features": dict(nxg[i].nodes(data=True))})
        reports.append({"incident_id": ids[i], "true_root_cause": labels[ids[i]],
                        "candidates": cands, "remediation": state["remediation"],
                        "review": state["review"]})

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "reports.json").write_text(json.dumps(reports, indent=2))
    torch.save(model.state_dict(), out / "gnn.pt")
    return metrics, reports


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/raw")
    ap.add_argument("--output", default="results")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--confidence", type=float, default=0.9)
    a = ap.parse_args()
    metrics, reports = run(a.input, a.output, a.epochs, confidence=a.confidence)
    print(json.dumps(metrics, indent=2))
    if reports:
        print(json.dumps(reports[0], indent=2))


if __name__ == "__main__":
    main()
