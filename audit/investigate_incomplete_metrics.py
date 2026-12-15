from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
MANIFEST = pd.read_csv(ROOT / "results" / "dataset_manifest.csv")

TARGETS = [
    "re2ob_checkoutservice_cpu_1",
    "re2ob_checkoutservice_cpu_2",
    "re2ob_checkoutservice_cpu_3",
    "re2ob_checkoutservice_mem_1",
    "re2ob_checkoutservice_mem_2",
    "re2ob_checkoutservice_mem_3",
]


def inspect_scenario(scenario_id):
    match = MANIFEST[
        MANIFEST["scenario_id"] == scenario_id
    ]

    if match.empty:
        print(f"[NOT FOUND] {scenario_id}")
        return

    row = match.iloc[0]
    path = ROOT / row["metrics_path"]
    injection = float(row["injection_time"])

    df = pd.read_parquet(path)
    timestamps = pd.to_numeric(
        df["time"], errors="coerce"
    ).dropna().sort_values()

    relative = timestamps - injection
    diffs = timestamps.diff().dropna()

    expected = np.arange(
        injection - 720,
        injection + 721,
        1
    )

    observed = set(timestamps.astype("int64"))
    missing = sorted(set(expected.astype("int64")) - observed)

    print("\n" + "=" * 75)
    print("SCENARIO:", scenario_id)
    print("File size:", round(path.stat().st_size / 1024, 2), "KB")
    print("Rows:", len(df))
    print("Columns:", len(df.columns))
    print("Injection:", injection)

    print("\n--- TEMPORAL COVERAGE ---")
    print("First timestamp:", timestamps.min())
    print("Last timestamp:", timestamps.max())
    print("Relative start:", relative.min())
    print("Relative end:", relative.max())
    print("Unique timestamps:", timestamps.nunique())
    print("Duplicate timestamps:", timestamps.duplicated().sum())

    print("\n--- SAMPLING INTERVALS ---")
    print("Minimum interval:", diffs.min() if len(diffs) else None)
    print("Median interval:", diffs.median() if len(diffs) else None)
    print("Maximum interval:", diffs.max() if len(diffs) else None)
    print("Intervals different from 1 second:", int((diffs != 1).sum()))

    print("\n--- EXPECTED TIMESTAMPS ---")
    print("Expected timestamps:", len(expected))
    print("Missing timestamps:", len(missing))

    if missing:
        print("First missing timestamps:", missing[:15])
        print("Last missing timestamps:", missing[-15:])

    print("\n--- DATA QUALITY ---")
    null_counts = df.isna().sum()
    columns_with_nulls = null_counts[null_counts > 0]

    print("Columns with missing values:", len(columns_with_nulls))
    if not columns_with_nulls.empty:
        print(columns_with_nulls.sort_values(ascending=False).head(10).to_string())
    else:
        print("No missing values in metric columns.")

    print("\n--- FIRST / LAST ROWS ---")
    print(df[["time"]].head(3).to_string(index=False))
    print(df[["time"]].tail(3).to_string(index=False))


if __name__ == "__main__":
    for scenario_id in TARGETS:
        inspect_scenario(scenario_id)
