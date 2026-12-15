import pandas as pd

manifest = pd.read_csv("results/benchmark_manifest.csv")
catalog = pd.read_csv("results/metric_catalog.csv")

print("========== COUVERTURE DES SERVICES CIBLES ==========")

for system in sorted(manifest["system_id"].unique()):

    targets = set(
        manifest.loc[
            manifest["system_id"] == system,
            "target_service"
        ].dropna()
    )

    available = set(
        catalog.loc[
            catalog["system_id"] == system,
            "service"
        ].dropna()
    )

    covered = targets & available
    missing = targets - available

    print(f"\nSYSTEME : {system}")
    print(f"Services cibles : {len(targets)}")
    print(f"Services couverts : {len(covered)}")
    print(f"Couverture : {len(covered)}/{len(targets)}")

    print("Services sans métriques :")
    print(sorted(missing) if missing else "Aucun")

print("\nVerification terminee.")
