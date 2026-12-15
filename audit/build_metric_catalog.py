import pandas as pd
from rca.rca_data_loader import load_scenario

manifest = pd.read_csv("results/benchmark_manifest.csv")

suffixes = [
    "_latency-50",
    "_latency-90",
    "_diskio",
    "_workload",
    "_socket",
    "_error",
    "_cpu",
    "_mem",
]

catalog = {}

for _, row in manifest.iterrows():
    scenario_id = row["scenario_id"]
    system = row["system_id"]

    scenario = load_scenario(scenario_id)
    metrics = scenario["metrics"]

    for column in metrics.columns:
        if column == "time":
            continue

        metric_type = "other"
        service = column

        for suffix in suffixes:
            if column.endswith(suffix):
                metric_type = suffix.lstrip("_")
                service = column[:-len(suffix)]
                break

        key = (system, column)

        if key not in catalog:
            catalog[key] = {
                "system_id": system,
                "metric_name": column,
                "service": service,
                "metric_type": metric_type,
                "scenario_count": 0,
            }

        catalog[key]["scenario_count"] += 1

df = pd.DataFrame(catalog.values())
df = df.sort_values(["system_id", "metric_type", "service"])

df.to_csv("results/metric_catalog.csv", index=False)

print("\n========== CATALOGUE STRUCTURE ==========")
print("Scenarios :", len(manifest))
print("Metriques distinctes :", len(df))

print("\n--- Par systeme ---")
print(df.groupby("system_id")["metric_name"].count())

print("\n--- Par systeme et type ---")
print(df.groupby(["system_id", "metric_type"])["metric_name"].count())

print("\n--- Metriques non classees ---")
other = df[df["metric_type"] == "other"]["metric_name"].drop_duplicates()
print(other.to_string(index=False) if not other.empty else "Aucune")

print("\nFichier genere : results/metric_catalog.csv")
