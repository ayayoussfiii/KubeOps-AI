from pathlib import Path
import pandas as pd

ROOT = Path("data/external/RCAEval")

samples = [
    "re2ob_checkoutservice_cpu_1",
    "re2ss_carts_cpu_1",
    "re2tt_ts-auth-service_cpu_2",
]

files = ["logs.parquet", "metrics.parquet", "traces.parquet"]

output = []

def log(message=""):
    output.append(str(message))

for case_name in samples:
    case_dir = ROOT / case_name

    log("\n" + "=" * 80)
    log(f"SCENARIO : {case_name}")
    log("=" * 80)

    inject_file = case_dir / "inject_time.txt"

    if inject_file.exists():
        log("Injection time : " + inject_file.read_text().strip())

    for filename in files:
        path = case_dir / filename

        log(f"\n--- {filename} ---")

        if not path.exists():
            log("FICHIER ABSENT")
            continue

        try:
            df = pd.read_parquet(path)

            log(f"Dimensions : {df.shape}")
            log(f"Colonnes : {df.columns.tolist()}")
            log("\nTypes :")
            log(df.dtypes.to_string())

            log("\nPremières lignes :")
            log(df.head(3).to_string(index=False))

            log("\nValeurs manquantes :")
            log(df.isnull().sum().to_string())

        except Exception as e:
            log(f"ERREUR : {e}")

output_file = Path("results_rcaeval_inspection.txt")
output_file.write_text("\n".join(output), encoding="utf-8")

print(f"Inspection terminee : {output_file}")
