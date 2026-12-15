import pandas as pd

baseline = pd.read_csv("results/baseline_metric_change.csv")
new = pd.read_csv("results/baseline_fixed_candidates.csv")
manifest = pd.read_csv("results/benchmark_manifest.csv")

# Récupérer uniquement le rang du service cible
target_rows = new[
    new["service"] == new["target_service"]
][[
    "scenario_id", "rank", "top1", "top3", "rr"
]].copy()

target_rows = target_rows.rename(columns={
    "rank": "new_rank",
    "top1": "new_top1",
    "top3": "new_top3",
    "rr": "new_rr"
})

# Construire la table comparative
df = baseline.merge(
    target_rows,
    on="scenario_id",
    how="inner",
    validate="one_to_one"
)

df = df.merge(
    manifest[["scenario_id", "fault_type", "repetition"]],
    on="scenario_id",
    how="left",
    validate="one_to_one"
)

df["rank_gain"] = df["target_rank"] - df["new_rank"]
df["evolution"] = df.apply(
    lambda r: "ameliore"
    if r["new_top1"] and not r["top1_correct"]
    else "degrade"
    if not r["new_top1"] and r["top1_correct"]
    else "inchange",
    axis=1
)

print("\n========== CONTROLE ==========")
print("Scénarios :", len(df))
print("Types de faute manquants :", df["fault_type"].isna().sum())

print("\n========== PERFORMANCE PAR TYPE DE FAUTE ==========")
summary = df.groupby("fault_type").agg(
    scenarios=("scenario_id", "count"),
    old_top1=("top1_correct", "mean"),
    new_top1=("new_top1", "mean"),
    old_top3=("top3_correct", "mean"),
    new_top3=("new_top3", "mean"),
    old_mrr=("reciprocal_rank", "mean"),
    new_mrr=("new_rr", "mean"),
    mean_rank_gain=("rank_gain", "mean")
).round(4)

print(summary.to_string())

print("\n========== EVOLUTION PAR TYPE DE FAUTE ==========")
print(pd.crosstab(
    df["fault_type"], df["evolution"]
).to_string())

print("\n========== DETAIL DES 7 REGRESSIONS ==========")
print(df[df["evolution"] == "degrade"][
    ["scenario_id", "fault_type", "target_service",
     "target_rank", "new_rank"]
].to_string(index=False))

print("\n========== RESULTATS PAR SYSTEME ET FAUTE ==========")
print(df.groupby(["system_id", "fault_type"]).agg(
    scenarios=("scenario_id", "count"),
    old_top1=("top1_correct", "mean"),
    new_top1=("new_top1", "mean"),
    old_mrr=("reciprocal_rank", "mean"),
    new_mrr=("new_rr", "mean")
).round(4).to_string())

df.to_csv(
    "results/fault_type_comparison.csv",
    index=False
)

summary.to_csv("results/fault_type_summary.csv")

print("\nFichiers créés :")
print("- results/fault_type_comparison.csv")
print("- results/fault_type_summary.csv")
