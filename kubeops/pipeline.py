"""python -m kubeops.pipeline --input data/raw --output results

logs -> metrics CSV -> gnn/train.py -> gnn/calibrate.py -> predict_root_cause -> agents
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common.graph import NODES
from gnn.predict import needs_human, predict_root_cause
from kubeops import agents, costs
from kubeops.graph import behavior_graph, flat_metrics
from kubeops.ingest import load_events

ROOT = Path(__file__).resolve().parents[1]


def baseline(row):
    """No learning: blame the service with the highest sum of scaled anomalies."""
    return max(NODES, key=lambda n: row[f"{n}_cpu"] / 100 + row[f"{n}_latency"] / 2000
               + row[f"{n}_error"] / 5)


def build_csv(input_dir, path):
    events = load_events(input_dir)
    labels = pd.read_csv(Path(input_dir) / "labels.csv").set_index("incident_id")["root_cause"]
    rows, graphs = [], {}
    for iid, e in events.groupby("incident_id"):
        if iid in labels.index:
            graphs[iid] = behavior_graph(e)
            rows.append({"scenario_id": iid, "Root_Cause": labels[iid],
                         **flat_metrics(graphs[iid])})
    if len(rows) < 100:
        raise ValueError("need at least 100 labelled incidents")
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df, graphs


def analyze(app, iid, graph, best, ensemble):
    """Run the agents on one incident."""
    state = app.invoke({"incident_id": iid, "best": best, "prediction_set": ensemble,
                        "features": dict(graph.nodes(data=True))})
    return {"incident_id": iid, "prediction_set": ensemble,
            "past_incidents": state.get("past_incidents", []),
            "remediation": state["remediation"], "review": state["review"]}


def run(input_dir, output_dir, examples=10, alpha=0.01):
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    csv = out / "incidents.csv"
    df, graphs = build_csv(input_dir, csv)
    for script in ["train.py", "calibrate.py"]:
        subprocess.run([sys.executable, str(ROOT / "gnn" / script), str(csv), str(out)],
                       check=True, cwd=ROOT)

    test = np.load(out / "splits.npz")["test"]
    results = []
    for i in test:
        row = df.iloc[i].to_dict()
        results.append((row, *predict_root_cause(row, alpha=alpha, model_dir=out)))

    metrics = {
        "incidents": len(df), "test": len(results),
        "gnn_accuracy": float(np.mean([best == r["Root_Cause"] for r, best, _, _ in results])),
        "baseline_accuracy": float(np.mean([baseline(r) == r["Root_Cause"] for r, *_ in results])),
        "target_coverage": 1 - alpha,
        "empirical_coverage": float(np.mean([r["Root_Cause"] in s for r, _, _, s in results])),
        "mean_set_size": float(np.mean([len(s) for *_, s in results])),
        "empty_sets": float(np.mean([not s for *_, s in results])),
        "escalated_to_human": float(np.mean([needs_human(s) for *_, s in results])),
    }

    app, reports = agents.build(), []
    half = max(examples // 2, 1)
    chosen = ([x for x in results if not needs_human(x[3])][:half]
              + [x for x in results if needs_human(x[3])][:half])
    for row, best, _, ensemble in chosen:
        iid = row["scenario_id"]
        reports.append({"true_root_cause": row["Root_Cause"],
                        **analyze(app, iid, graphs[iid], best, ensemble)})

    (out / "costs.json").write_text(json.dumps(costs.recommend(load_events(input_dir)), indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "reports.json").write_text(json.dumps(reports, indent=2))
    return metrics, reports


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/raw")
    ap.add_argument("--output", default="results")
    ap.add_argument("--alpha", type=float, default=0.01, choices=[0.1, 0.05, 0.01])
    a = ap.parse_args()
    metrics, reports = run(a.input, a.output, alpha=a.alpha)
    print(json.dumps(metrics, indent=2))
    for r in (reports[:1] + reports[-1:]):
        print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
