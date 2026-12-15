from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "results" / "dataset_manifest.csv"
OUTPUT = ROOT / "results" / "temporal_alignment_validation.csv"

manifest = pd.read_csv(MANIFEST)

results = []

def inspect_modality(path, column, injection, modality, scenario_id):
    df = pd.read_parquet(path, columns=[column])
    values = pd.to_numeric(df[column], errors="coerce").dropna()

    if modality == "traces":
        values = values / 1000.0

    relative = values - injection

    return {
        "scenario_id": scenario_id,
        "modality": modality,
        "rows": len(values),
        "missing_timestamps": len(df) - len(values),
        "min_relative_s": relative.min() if len(relative) else np.nan,
        "max_relative_s": relative.max() if len(relative) else np.nan,
        "before_injection": int((relative < 0).sum()),
        "at_after_injection": int((relative >= 0).sum()),
        "unique_timestamps": values.nunique(),
        "duplicate_timestamps": len(values) - values.nunique(),
    }


for _, row in manifest.iterrows():
    scenario_id = row["scenario_id"]
    injection = float(row["injection_time"])

    modalities = [
        ("metrics", "time"),
        ("logs", "timestamp"),
        ("traces", "startTimeMillis"),
    ]

    for modality, column in modalities:
        available = str(row[f"has_{modality}"]).lower() == "true"

        if not available:
            continue

        path = ROOT / row[f"{modality}_path"]

        try:
            result = inspect_modality(
                path, column, injection, modality, scenario_id
            )
            results.append(result)

        except Exception as exc:
            print(
                f"[ERROR] {scenario_id} / {modality}: {exc}"
            )

validation = pd.DataFrame(results)
validation.to_csv(OUTPUT, index=False, encoding="utf-8-sig")

print("\n========== TEMPORAL VALIDATION ==========")
print("Scenarios in manifest:", len(manifest))
print("Modality checks completed:", len(validation))

print("\nChecks by modality:")
print(
    validation.groupby("modality")["scenario_id"]
    .count()
    .to_string()
)

print("\nRelative time ranges by modality:")
print(
    validation.groupby("modality")[
        ["min_relative_s", "max_relative_s"]
    ].agg(["min", "median", "max"]).round(3).to_string()
)

print("\nTimestamp quality:")
print(
    validation.groupby("modality")[
        ["missing_timestamps", "duplicate_timestamps"]
    ].sum().to_string()
)

print("\nMetrics scenarios outside expected [-720, +720] range:")
metrics = validation[validation["modality"] == "metrics"]
bad_metrics = metrics[
    (metrics["min_relative_s"] < -720.001)
    | (metrics["max_relative_s"] > 720.001)
    | (metrics["rows"] != 1441)
]

print(len(bad_metrics))
if not bad_metrics.empty:
    print(bad_metrics.to_string(index=False))

print("\nOutput:", OUTPUT)
