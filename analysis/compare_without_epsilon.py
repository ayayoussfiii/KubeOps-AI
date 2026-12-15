import pandas as pd

scores = pd.read_csv("results/baseline_stability_audit.csv")
baseline = pd.read_csv("results/baseline_metric_change.csv")

# Retirer les métriques utilisant le fallback epsilon.
reliable = scores[
    scores["method"].isin(["MAD", "IQR"])
].copy()

# Calculer le score de chaque service avec ses 3 meilleures
# métriques fiables disponibles.
top_metrics = (
    reliable.sort_values(
        ["scenario_id", "system_id", "service", "score", "metric"],
        ascending=[True, True, True, False, True]
    )
    .groupby(
        ["scenario_id", "system_id", "service"],
        as_index=False
    )
    .head(3)
)

service_scores = (
    top_metrics.groupby(
        ["scenario_id", "system_id", "service"]
    )
    .agg(
        service_score=("score", "mean"),
        reliable_metrics=("metric", "count"),
    )
    .reset_index()
)

# Reclasser les services.
service_scores = service_scores.sort_values(
    ["scenario_id", "system_id", "service_score", "service"],
    ascending=[True, True, False, True]
)

service_scores["new_rank"] = (
    service_scores.groupby(["scenario_id", "system_id"])
    .cumcount() + 1
)

# Récupérer les véritables services cibles.
targets = baseline[
    ["scenario_id", "system_id", "target_service", "predicted_top1"]
].copy()

# Déterminer si la cible possède encore des métriques fiables.
target_availability = service_scores[
    ["scenario_id", "system_id", "service"]
].rename(columns={"service": "target_service"})

targets = targets.merge(
    target_availability.assign(target_available=True),
    on=["scenario_id", "system_id", "target_service"],
    how="left"
)

targets["target_available"] = (
    targets["target_available"].fillna(False)
)

# Rang de la cible dans le nouveau classement.
target_ranks = service_scores[
    ["scenario_id", "system_id", "service", "new_rank"]
].rename(columns={
    "service": "target_service",
    "new_rank": "new_target_rank"
})

targets = targets.merge(
    target_ranks,
    on=["scenario_id", "system_id", "target_service"],
    how="left"
)

# Métriques d'évaluation sur les cibles encore évaluables.
evaluated = targets[targets["target_available"]].copy()

evaluated["top1"] = evaluated["new_target_rank"] == 1
evaluated["top3"] = evaluated["new_target_rank"] <= 3
evaluated["rr"] = 1 / evaluated["new_target_rank"]

print("\n========== COUVERTURE ==========")
print("Scenarios initiaux :", len(targets))
print("Cibles encore evaluables :", len(evaluated))
print("Cibles non evaluables :", int((~targets["target_available"]).sum()))

print("\n========== RESULTATS SANS EPSILON ==========")
print(
    evaluated.groupby("system_id")
    .agg(
        scenarios=("scenario_id", "count"),
        top1=("top1", "mean"),
        top3=("top3", "mean"),
        mrr=("rr", "mean"),
    )
    .round(4)
    .to_string()
)

print("\n========== RESULTAT GLOBAL ==========")
print("Top-1 :", round(evaluated["top1"].mean(), 4))
print("Top-3 :", round(evaluated["top3"].mean(), 4))
print("MRR   :", round(evaluated["rr"].mean(), 4))

print("\n========== COMPARAISON AVEC LE BASELINE INITIAL ==========")
print(
    "Baseline initial - Top-1 :",
    round(baseline["top1_correct"].mean(), 4)
)
print(
    "Baseline initial - Top-3 :",
    round(baseline["top3_correct"].mean(), 4)
)
print(
    "Baseline initial - MRR   :",
    round(baseline["reciprocal_rank"].mean(), 4)
)

# Sauvegarder les résultats détaillés.
targets.to_csv(
    "results/baseline_without_epsilon.csv",
    index=False
)

print("\nFichier : results/baseline_without_epsilon.csv")
