"""Parse and clean raw event logs (.csv or .json / .jsonl)."""
from pathlib import Path

import pandas as pd

from common.graph import NODES as SERVICES

REQUIRED = ["timestamp", "incident_id", "trace_id", "service", "parent", "level", "latency_ms"]


def _read(path):
    if path.suffix == ".csv":
        return pd.read_csv(path, on_bad_lines="skip")
    return pd.read_json(path, lines=path.suffix == ".jsonl")


def load_events(folder):
    files = [p for p in sorted(Path(folder).iterdir())
             if p.suffix in (".csv", ".json", ".jsonl") and p.stem != "labels"]
    if not files:
        raise FileNotFoundError(f"no log files in {folder}")
    df = pd.concat([_read(p) for p in files], ignore_index=True)
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["latency_ms"] = pd.to_numeric(df["latency_ms"], errors="coerce")
    df["cpu"] = pd.to_numeric(df.get("cpu"), errors="coerce")
    df["memory"] = pd.to_numeric(df["memory"], errors="coerce") if "memory" in df else float("nan")
    df["level"] = df["level"].astype(str).str.upper().replace({"WARNING": "WARN", "FATAL": "ERROR"})
    df["parent"] = df["parent"].fillna("")
    df = df.dropna(subset=["timestamp", "incident_id", "service", "latency_ms"])
    df = df[df["service"].isin(SERVICES)].drop_duplicates()
    return df.sort_values(["incident_id", "timestamp"]).reset_index(drop=True)
