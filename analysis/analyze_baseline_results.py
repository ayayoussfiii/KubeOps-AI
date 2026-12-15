import pandas as pd

results = pd.read_csv("results/baseline_metric_change.csv")
manifest = pd.read_csv("results/benchmark_manifest.csv")

df = results.merge(
    manifest[["scenario_id", "fault_type", "target_service"]],
    on="scenario_id",
    how="left",
    validate="one_to_one",
    suffixes=("", "_manifest")
)

print("\n========== RESULTATS PAR TYPE DE PANNE ==========")

fault_summary = df.groupby(
    ["system_id", "fault_type"]
).agg(
    scenarios=("scenario_id", "count"),
    top1=("top1_correct", "mean"),
    top3=("top3_correct", "mean"),
    mrr=("reciprocal_rank", "mean"),
)

print(fault_summary.round(4).to_string())

print("\n========== RESULTATS PAR SERVICE CIBLE ==========")

service_summary = df.groupby(
    ["system_id", "target_service"]
).agg(
    scenarios=("scenario_id", "count"),
    top1=("top1_correct", "mean"),
    top3=("top3_correct", "mean"),
    mrr=("reciprocal_rank", "mean"),
)

print(service_summary.round(4).to_string())

print("\n========== DISTRIBUTION DES RANGS ==========")
print(df.groupby(
    ["system_id", "target_rank"]
).size().to_string())

print("\n========== ERREURS TOP-1 ==========")

errors = df[df["top1_correct"] == 0][
    [
        "scenario_id",
        "system_id",
        "fault_type",
        "target_service",
        "predicted_top1",
        "target_rank",
    ]
]

print(errors.to_string(index=False))

df.to_csv("results/baseline_detailed_analysis.csv", index=False)

print("\nRapport sauvegarde : results/baseline_detailed_analysis.csv")
