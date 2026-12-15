"""Advanced continuous monitoring for KubeOps-AI."""

import argparse
import json
import math
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from gnn.predict import predict_root_cause
from kubeops import agents
from kubeops.graph import behavior_graph, flat_metrics
from kubeops.ingest import load_events
from kubeops.pipeline import analyze

SUPPORTED = {".csv", ".json", ".jsonl"}


def assess_incident(events):
    if events.empty:
        return {
            "score": 0.0,
            "severity": "healthy",
            "triggered": False,
            "signals": [],
            "metrics": {},
        }

    signals = []
    score = 0.0

    error_rate = float((events["level"] == "ERROR").mean())
    warning_rate = float((events["level"] == "WARN").mean())

    latency = events["latency_ms"].dropna()
    p50 = float(latency.median()) if not latency.empty else 0.0
    p90 = float(latency.quantile(0.90)) if not latency.empty else 0.0
    p99 = float(latency.quantile(0.99)) if not latency.empty else 0.0

    if error_rate >= 0.05:
        score += 35
        signals.append("high_error_rate")

    if warning_rate >= 0.10:
        score += 15
        signals.append("high_warning_rate")

    if p90 > 500:
        score += 25
        signals.append("high_p90_latency")

    if p99 > 1500:
        score += 15
        signals.append("critical_p99_latency")

    if p50 > 500:
        score += 10
        signals.append("high_median_latency")

    cpu_mean = None
    if "cpu" in events.columns:
        cpu = events["cpu"].dropna()
        if not cpu.empty:
            cpu_mean = float(cpu.mean())
            if cpu_mean >= 85:
                score += 20
                signals.append("high_cpu_usage")

    memory_mean = None
    if "memory" in events.columns:
        memory = events["memory"].dropna()
        if not memory.empty:
            memory_mean = float(memory.mean())
            if memory_mean >= 90:
                score += 20
                signals.append("high_memory_usage")

    score = min(score, 100)

    if score >= 60:
        severity = "critical"
    elif score >= 35:
        severity = "high"
    elif score >= 20:
        severity = "medium"
    else:
        severity = "healthy"

    return {
        "score": score,
        "severity": severity,
        "triggered": score >= 20,
        "signals": signals,
        "metrics": {
            "event_count": int(len(events)),
            "error_rate": round(error_rate, 4),
            "warning_rate": round(warning_rate, 4),
            "latency_p50_ms": round(p50, 2),
            "latency_p90_ms": round(p90, 2),
            "latency_p99_ms": round(p99, 2),
            "cpu_mean": round(cpu_mean, 2) if cpu_mean is not None else None,
            "memory_mean": round(memory_mean, 2) if memory_mean is not None else None,
        },
    }


def alerting(events):
    return assess_incident(events)["triggered"]


def process(path, model_dir, app, alpha=0.01):
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy2(path, tmp)
        events = load_events(tmp)

    for iid, incident_events in events.groupby("incident_id"):
        assessment = assess_incident(incident_events)

        if not assessment["triggered"]:
            continue

        graph = behavior_graph(incident_events)
        metrics = flat_metrics(graph)

        best, probability, ensemble = predict_root_cause(
            metrics,
            alpha=alpha,
            model_dir=model_dir,
        )

        report = analyze(app, str(iid), graph, best, ensemble)

        report["monitoring"] = {
            **assessment,
            "detected_at": datetime.now(timezone.utc).isoformat(),
            "predicted_root_cause": best,
            "prediction_probability": round(float(probability), 4),
            "human_review_required": len(ensemble) != 1,
        }

        yield report


def append_jsonl(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(report, ensure_ascii=False, default=str) + "\n")


def file_signature(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def main():
    parser = argparse.ArgumentParser(
        description="KubeOps-AI advanced continuous monitoring"
    )
    parser.add_argument("--watch", default="data/live")
    parser.add_argument("--model", default="results")
    parser.add_argument("--interval", type=float, default=5)
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--output", default="results/monitoring")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    if args.interval <= 0:
        parser.error("--interval must be positive")

    if args.alpha not in (0.1, 0.05, 0.01):
        parser.error("--alpha must be 0.1, 0.05 or 0.01")

    folder = Path(args.watch)
    model_dir = Path(args.model)
    output_dir = Path(args.output)
    history_file = output_dir / "incidents.jsonl"

    folder.mkdir(parents=True, exist_ok=True)

    if not (model_dir / "model.pt").exists():
        raise FileNotFoundError(f"Missing model: {model_dir / 'model.pt'}")

    if not (model_dir / "conformal.json").exists():
        raise FileNotFoundError(f"Missing conformal configuration: {model_dir / 'conformal.json'}")

    app = agents.build()
    observations = {}
    processed = set()

    print(f"[MONITOR] Watching: {folder.resolve()}", flush=True)
    print(f"[MONITOR] Model: {model_dir.resolve()}", flush=True)
    print(f"[MONITOR] History: {history_file.resolve()}", flush=True)

    try:
        while True:
            for path in sorted(folder.iterdir()):
                if not path.is_file() or path.suffix.lower() not in SUPPORTED:
                    continue

                try:
                    signature = file_signature(path)
                except OSError:
                    continue

                key = (str(path.resolve()), signature)

                if key in processed:
                    continue

                if not args.once:
                    previous = observations.get(str(path.resolve()))
                    if previous != signature:
                        observations[str(path.resolve())] = signature
                        continue

                try:
                    print(f"[MONITOR] Processing {path.name}", flush=True)

                    reports = list(
                        process(path, model_dir, app, alpha=args.alpha)
                    )

                    if file_signature(path) != signature:
                        observations.pop(str(path.resolve()), None)
                        continue

                    for report in reports:
                        append_jsonl(history_file, report)
                        print(
                            json.dumps(
                                report,
                                indent=2,
                                ensure_ascii=False,
                                default=str,
                            ),
                            flush=True,
                        )

                    if not reports:
                        print(
                            f"[MONITOR] No anomaly detected in {path.name}",
                            flush=True,
                        )

                    processed.add(key)
                    observations.pop(str(path.resolve()), None)

                except Exception as exc:
                    print(
                        f"[ERROR] {path.name}: {type(exc).__name__}: {exc}",
                        flush=True,
                    )

            if args.once:
                break

            time.sleep(args.interval)

    except KeyboardInterrupt:
        print("\n[MONITOR] Stopped by user.", flush=True)


if __name__ == "__main__":
    main()
