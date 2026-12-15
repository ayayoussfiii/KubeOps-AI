from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
MANIFEST = pd.read_csv(ROOT / "results" / "dataset_manifest.csv")


def inspect_column(df, column):
    if column not in df.columns:
        print(f"  {column}: ABSENT")
        return

    s = df[column]

    print(f"\n  Colonne : {column}")
    print(f"  Type    : {s.dtype}")
    print(f"  Valeurs manquantes : {s.isna().sum():,}")

    print("  Exemples :")
    print(s.dropna().head(5).to_string(index=False))

    if pd.api.types.is_numeric_dtype(s):
        print(f"  Min : {s.min()}")
        print(f"  Max : {s.max()}")
    else:
        print("  Première valeur :", s.dropna().iloc[0] if s.notna().any() else None)


def inspect_scenario(scenario_id):
    row = MANIFEST.loc[
        MANIFEST["scenario_id"] == scenario_id
    ].iloc[0]

    print("\n" + "=" * 70)
    print("SCENARIO :", scenario_id)
    print("INJECTION :", row["injection_time"])

    # Metrics
    if row["has_metrics"]:
        path = ROOT / row["metrics_path"]
        df = pd.read_parquet(path, columns=["time"])
        print("\n--- METRICS ---")
        inspect_column(df, "time")

    # Logs
    if row["has_logs"]:
        path = ROOT / row["logs_path"]
        df = pd.read_parquet(path, columns=["timestamp"])
        print("\n--- LOGS ---")
        inspect_column(df, "timestamp")

    # Traces : lecture des seules colonnes temporelles
    if row["has_traces"]:
        path = ROOT / row["traces_path"]
        available = pd.read_parquet(path).columns.tolist()

        temporal_columns = [
            c for c in [
                "time",
                "startTimeMillis",
                "startTime",
                "duration"
            ]
            if c in available
        ]

        df = pd.read_parquet(
            path,
            columns=temporal_columns
        )

        print("\n--- TRACES ---")

        for column in temporal_columns:
            inspect_column(df, column)


if __name__ == "__main__":
    scenarios = [
        "re2ob_checkoutservice_cpu_1",
        "re2tt_ts-auth-service_cpu_1",
        "re2ss_carts_cpu_1",
    ]

    for scenario_id in scenarios:
        inspect_scenario(scenario_id)
