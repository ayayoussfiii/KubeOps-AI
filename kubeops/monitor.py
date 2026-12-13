"""Continuous monitoring: analyse new log files dropped into a folder.

    python run.py                      # once, to train
    python -m kubeops.monitor --watch data/live
"""
import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

from gnn.predict import predict_root_cause
from kubeops import agents
from kubeops.graph import behavior_graph, flat_metrics
from kubeops.ingest import load_events
from kubeops.pipeline import analyze


def alerting(events):
    """An incident is analysed only if something looks wrong."""
    levels = events["level"].isin(["WARN", "ERROR"]).mean()
    return levels > 0.1 or events["latency_ms"].quantile(0.9) > 500


def process(path, model_dir, app, alpha=0.01):
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(path, tmp)
        events = load_events(tmp)
    for iid, e in events.groupby("incident_id"):
        if alerting(e):
            graph = behavior_graph(e)
            best, _, ensemble = predict_root_cause(flat_metrics(graph), alpha=alpha,
                                                   model_dir=model_dir)
            yield analyze(app, iid, graph, best, ensemble)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", default="data/live")
    ap.add_argument("--model", default="results")
    ap.add_argument("--interval", type=float, default=5)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    folder, app, seen = Path(a.watch), agents.build(), set()
    folder.mkdir(parents=True, exist_ok=True)
    print("watching", folder, "(Ctrl+C to stop)")
    while True:
        for path in sorted(folder.iterdir()):
            stamp = (path.name, path.stat().st_mtime)
            if path.suffix not in (".csv", ".json", ".jsonl") or stamp in seen:
                continue
            seen.add(stamp)
            try:
                for report in process(path, a.model, app):
                    print(json.dumps(report, indent=2), flush=True)
            except Exception as exc:  # one bad file must not stop the monitoring
                print(f"{path.name}: {type(exc).__name__}: {exc}")
        if a.once:
            return
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
