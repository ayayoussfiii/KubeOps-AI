import pandas as pd

baseline = pd.read_csv("results/baseline_metric_change.csv")
new = pd.read_csv("results/baseline_fixed_candidates.csv")

# Garder uniquement la ligne correspondant au service cible
target_rows = new[
    new["service"] == new["target_service"]
][[
    "scenario_id",
    "rank",
    "top1",
    "top3",
    "rr"
]].copy()

target_rows = target_rows.rename(
    columns={"rank": "new_target_rank"}
)

# Vérifier qu'on a exactement une ligne par scénario
if target_rows["scenario_id"].duplicated().any():
    raise ValueError("Plusieurs lignes trouvées pour un même scénario.")

df = baseline.merge(
    target_rows,
    on="scenario_id",
    how="inner",
    validate="one_to_one"
)

df["evolution"] = df.apply(
    lambda r: "ameliore"
    if bool(r["top1"]) and not bool(r["top1_correct"])
    else "degrade"
    if not bool(r["top1"]) and bool(r["top1_correct"])
    else "inchange",
    axis=1
)

print("\n========== CONTROLE ==========")
print("Scénarios baseline :", len(baseline))
print("Scénarios nouvelle méthode :", len(target_rows))
print("Scénarios comparés :", len(df))

print("\n========== EVOLUTION GLOBALE ==========")
print(df["evolution"].value_counts().to_string())

print("\n========== EVOLUTION PAR SYSTEME ==========")
print(pd.crosstab(
    df["system_id"], df["evolution"]
).to_string())

print("\n========== EVOLUTION PAR FAUTE ==========")
print("La colonne fault_type n'est pas présente dans les deux fichiers.")

print("\n========== SCENARIOS AMELIORES ==========")
print(df[df["evolution"] == "ameliore"][
    ["scenario_id", "system_id", "target_service",
     "target_rank", "new_target_rank"]
].to_string(index=False))

print("\n========== SCENARIOS DEGRADES ==========")
print(df[df["evolution"] == "degrade"][
    ["scenario_id", "system_id", "target_service",
     "target_rank", "new_target_rank"]
].to_string(index=False))

df.to_csv(
    "results/baseline_evolution_analysis.csv",
    index=False
)

print("\nFichier créé : results/baseline_evolution_analysis.csv")
