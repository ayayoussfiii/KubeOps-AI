"""Prepare QLoRA data from public RCAEval results.

Input:
    experiments/rcaeval/outputs/column_scores.csv

The prompt contains only telemetry-derived features.
The completion contains the RCAEval ground-truth root-cause service.

Repeated runs of the same (system, target, fault) case are kept in
the same split to prevent repetition leakage.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_CSV = HERE.parent / "experiments" / "rcaeval" / "outputs" / "column_scores.csv"


def as_bool(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def stable_split(fam, target, fault):
    """Deterministic group split: 70% train, 15% validation, 15% test."""
    key = f"{fam}|{target}|{fault}"
    bucket = int(hashlib.sha1(key.encode("utf-8")).hexdigest()[:8], 16) % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "validation"
    return "test"


def build_prompt(fam, fault, candidates):
    lines = [
        "You are an incident root-cause analysis assistant.",
        "Identify the single root-cause service from the candidates.",
        "Use the telemetry-derived metric scores as evidence.",
        "Do not assume that the first candidate is necessarily correct.",
        "Return only a valid JSON object with this format:",
        '{"root_cause": "service_name"}',
        "",
        f"RCAEval system: {fam}",
        f"Fault type: {fault}",
        "",
        "Candidates, ordered by the E0 baseline score:",
    ]

    for i, c in enumerate(candidates, 1):
        lines.append(
            f"{i}. service={c['service']} | "
            f"E0_score={c['e0_score']:.3f} | "
            f"reliable_metrics={c['n_metrics']} | "
            f"top_metric_scores={c['top_scores']} | "
            f"strongest_categories={c['categories']}"
        )

    lines += ["", "Return the root cause as JSON:"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(DEFAULT_CSV))
    ap.add_argument("--out", default=str(HERE))
    args = ap.parse_args()

    csv_path = Path(args.csv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not csv_path.exists():
        raise FileNotFoundError(f"RCAEval score file not found: {csv_path}")

    df = pd.read_csv(csv_path)

    required = {
        "name", "fam", "target", "fault", "rep",
        "service", "category", "score", "reliable"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in column_scores.csv: {sorted(missing)}")

    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    df["reliable_bool"] = df["reliable"].map(as_bool)
    df["service"] = df["service"].astype(str)
    df["category"] = df["category"].fillna("unknown").astype(str)

    records = []
    skipped_unreliable = 0
    skipped_missing_target = 0

    for name, scenario in df.groupby("name", sort=True):
        meta = scenario.iloc[0]
        fam = str(meta["fam"])
        target = str(meta["target"])
        fault = str(meta["fault"])
        rep = str(meta["rep"])

        valid = scenario[
            scenario["reliable_bool"] & np.isfinite(scenario["score"])
        ].copy()

        if valid.empty:
            skipped_unreliable += 1
            continue

        candidates = []

        for service, h in valid.groupby("service"):
            scores = np.sort(
                np.minimum(h["score"].to_numpy(dtype=float), 100.0)
            )[::-1]

            if len(scores) == 0:
                continue

            top3 = scores[:3]
            e0_score = float(top3.mean())

            category_scores = (
                h.groupby("category")["score"]
                .max()
                .sort_values(ascending=False)
                .head(3)
            )

            candidates.append({
                "service": str(service),
                "e0_score": e0_score,
                "n_metrics": int(len(scores)),
                "top_scores": [round(float(x), 2) for x in scores[:3]],
                "categories": {
                    str(k): round(float(v), 2)
                    for k, v in category_scores.items()
                },
            })

        candidates.sort(key=lambda x: x["e0_score"], reverse=True)
        candidate_names = [c["service"] for c in candidates]

        # Do not train the model to predict a service absent from its evidence.
        if target not in candidate_names:
            skipped_missing_target += 1
            continue

        prompt = build_prompt(fam, fault, candidates)
        completion = json.dumps(
            {"root_cause": target},
            ensure_ascii=False
        )

        case_group = f"{fam}|{target}|{fault}"

        records.append({
            "name": str(name),
            "fam": fam,
            "fault": fault,
            "rep": rep,
            "case_group": case_group,
            "split": stable_split(fam, target, fault),
            "prompt": prompt,
            "completion": completion,
            "target": target,
            "candidates": candidate_names,
            "e0_top1": candidate_names[0] == target,
            "e0_top3": target in candidate_names[:3],
        })

    if not records:
        raise RuntimeError("No usable RCAEval examples were generated.")

    # Verify that no repeated case group crosses dataset splits.
    group_splits = {}
    for row in records:
        group_splits.setdefault(row["case_group"], set()).add(row["split"])

    leakage = [g for g, splits in group_splits.items() if len(splits) > 1]
    if leakage:
        raise RuntimeError(f"Split leakage detected for {len(leakage)} groups.")

    for split in ("train", "validation", "test"):
        subset = [r for r in records if r["split"] == split]
        path = out_dir / f"{split}.jsonl"

        with path.open("w", encoding="utf-8") as f:
            for row in subset:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        print(f"{split:10s}: {len(subset):4d} examples -> {path}")

    summary = {
        "source": str(csv_path),
        "total_usable": len(records),
        "skipped_no_reliable_metrics": skipped_unreliable,
        "skipped_target_not_in_candidates": skipped_missing_target,
        "groups": len(group_splits),
        "split_counts": {
            split: sum(r["split"] == split for r in records)
            for split in ("train", "validation", "test")
        },
        "e0_top1_all_usable": float(np.mean([r["e0_top1"] for r in records])),
        "e0_top3_all_usable": float(np.mean([r["e0_top3"] for r in records])),
        "split_leakage": len(leakage),
    }

    with (out_dir / "dataset_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== DATASET RCAEval ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
