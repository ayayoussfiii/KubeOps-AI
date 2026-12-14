from pathlib import Path
import pandas as pd

ROOT = Path("data/external/RCAEval")
rows = []

for folder in sorted(ROOT.iterdir()):
    if not folder.is_dir() or not folder.name.startswith("re2"):
        continue

    case = folder.name
    row = {"scenario": case}

    inject_file = folder / "inject_time.txt"
    row["injection"] = (
        int(inject_file.read_text().strip())
        if inject_file.exists() else None
    )

    for filename, column, prefix in [
        ("metrics.parquet", "time", "metrics"),
        ("logs.parquet", "timestamp", "logs"),
        ("traces.parquet", "startTimeMillis", "traces"),
    ]:
        path = folder / filename

        if not path.exists():
            row[f"{prefix}_rows"] = None
            row[f"{prefix}_min"] = None
            row[f"{prefix}_max"] = None
            continue

        try:
            df = pd.read_parquet(path, columns=[column])
            values = df[column].dropna()

            if prefix == "traces":
                values = values / 1000

            row[f"{prefix}_rows"] = len(df)
            row[f"{prefix}_min"] = values.min() if len(values) else None
            row[f"{prefix}_max"] = values.max() if len(values) else None

        except Exception as e:
            row[f"{prefix}_error"] = str(e)

    rows.append(row)

result = pd.DataFrame(rows)

for prefix in ["metrics", "logs", "traces"]:
    start = f"{prefix}_min"
    end = f"{prefix}_max"

    result[f"{prefix}_injection_offset"] = (
        result["injection"] - result[start]
    )

    result[f"{prefix}_after_injection"] = (
        result[end] - result["injection"]
    )

result.to_csv("global_temporal_audit.csv", index=False)

print("Scenarios audites :", len(result))
print("\nNombre de traces absentes :",
      result["traces_rows"].isna().sum())

print("\nOffsets d'injection dans les métriques :")
print(result["metrics_injection_offset"].describe())

print("\nOffsets d'injection dans les logs :")
print(result["logs_injection_offset"].describe())

print("\nOffsets d'injection dans les traces :")
print(result["traces_injection_offset"].describe())

print("\nRapport cree : global_temporal_audit.csv")
