from pathlib import Path
import pandas as pd

ROOT = Path("data/external/RCAEval")

samples = [
    "re2ob_checkoutservice_cpu_1",
    "re2ss_carts_cpu_1",
    "re2tt_ts-auth-service_cpu_2",
]

for case in samples:
    folder = ROOT / case

    print("\n" + "=" * 70)
    print("SCENARIO:", case)
    print("=" * 70)

    inject = folder / "inject_time.txt"
    if inject.exists():
        print("INJECTION:", inject.read_text().strip())

    for filename in ["logs.parquet", "metrics.parquet", "traces.parquet"]:
        path = folder / filename

        print(f"\n--- {filename} ---")

        if not path.exists():
            print("ABSENT")
            continue

        df = pd.read_parquet(path)

        print("Dimensions:", df.shape)
        print("Colonnes:", df.columns.tolist())

        print("\nValeurs manquantes:")
        missing = df.isna().sum()
        print(missing[missing > 0].to_string())

        print("\nColonnes temporelles:")
        for col in df.columns:
            if any(x in col.lower() for x in ["time", "timestamp", "date"]):
                print(f"\n{col}:")
                print("Type:", df[col].dtype)
                print("Exemples:", df[col].dropna().head(3).tolist())

                if pd.api.types.is_numeric_dtype(df[col]):
                    print("Min:", df[col].min())
                    print("Max:", df[col].max())

        if filename == "traces.parquet" and "duration" in df:
            print("\nDurations:")
            print(df["duration"].describe().to_string())

