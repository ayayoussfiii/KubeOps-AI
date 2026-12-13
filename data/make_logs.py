"""Simulate noisy span-like event logs with injected faults."""
import argparse
import csv
import random
from datetime import datetime, timedelta
from pathlib import Path

PATHS = [["Frontend", "APIGateway", "Auth", "Database"],
         ["Frontend", "APIGateway", "Payment", "Database"]]
SERVICES = ["Frontend", "APIGateway", "Auth", "Payment", "Database"]
FAULTS = ["cpu_saturation", "slow_dependency", "errors"]
FIELDS = ["timestamp", "incident_id", "trace_id", "service", "parent", "level",
          "latency_ms", "cpu", "memory", "message"]


def incident(rng, iid, root, fault, start):
    rows = []
    mem = random.Random(iid)
    noisy = rng.choice([s for s in SERVICES if s != root]) if rng.random() < 0.6 else None
    strength = rng.uniform(0.05, 1.0)
    for t in range(16):
        path = rng.choice(PATHS)
        hit = root in path and rng.random() < 0.15 + 0.5 * strength
        for depth, svc in enumerate(path):
            latency = max(1, rng.gauss(40, 12))
            cpu = rng.gauss(40, 10)
            level, msg = "INFO", "request handled"
            upstream = hit and depth < path.index(root)
            if hit and svc == root:
                if fault == "cpu_saturation":
                    cpu = rng.gauss(55 + 40 * strength, 6)
                    latency += 700 * strength
                    level, msg = "WARN", "cpu throttling detected"
                elif fault == "slow_dependency":
                    latency += 1800 * strength
                    level, msg = "WARN", "slow response"
                else:
                    level, msg = "ERROR", "unhandled exception"
            elif upstream:
                latency += {"cpu_saturation": 600, "slow_dependency": 1600, "errors": 30}[fault] * strength
                if rng.random() < 0.6:
                    level, msg = ("ERROR" if fault == "errors" else "WARN"), "downstream call failed or slow"
            if svc == noisy and rng.random() < 0.45:
                cpu, level, msg = rng.gauss(85, 8), "WARN", "transient spike"
            if rng.random() < 0.08:
                level, msg = "ERROR", "sporadic timeout"
            rows.append({
                "timestamp": (start + timedelta(seconds=t * 2, milliseconds=depth * 5)).isoformat(),
                "incident_id": iid, "trace_id": f"{iid}-{t}", "service": svc,
                "parent": path[depth - 1] if depth else "", "level": level,
                "latency_ms": round(latency, 1),
                "cpu": "" if rng.random() < 0.05 else round(min(max(cpu, 0), 100), 1),
                "memory": round(min(max(mem.gauss(55, 9), 5), 100), 1),
                "message": msg})
    rows += rng.sample(rows, 4)  # duplicates
    rng.shuffle(rows)            # out of order
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--incidents", type=int, default=1500)
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    labels = []
    with open(out / "events.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        for i in range(a.incidents):
            root, fault = rng.choice(SERVICES), rng.choice(FAULTS)
            start = datetime(2026, 1, 1) + timedelta(minutes=5 * i)
            w.writerows(incident(rng, f"INC{i:05d}", root, fault, start))
            labels.append((f"INC{i:05d}", root, fault))
    with open(out / "labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["incident_id", "root_cause", "fault"])
        w.writerows(labels)
    print(f"{a.incidents} incidents -> {out}")


if __name__ == "__main__":
    main()
