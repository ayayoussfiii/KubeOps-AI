import numpy as np
import pandas as pd

scores = pd.read_csv("results/baseline_stability_audit.csv")
baseline = pd.read_csv("results/baseline_metric_change.csv")
catalog = pd.read_csv("results/metric_catalog.csv")

# Conserver uniquement MAD et IQR.
reliable = scores[
    scores["method"].isin(["MAD", "IQR"])
].copy()

# Calculer le score par service à partir des 3 meilleures métriques.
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
        reliable_metrics=("metric", "count")
    )
    .reset_index()
)

# Univers complet de candidats issu du catalogue.
candidate_universe = (
    catalog[["system_id", "service"]]
    .drop_duplicates()
)

# Construire toutes les combinaisons scénario x candidat.
scenarios = baseline[["scenario_id", "system_id"]].drop_duplicates()

all_candidates = scenarios.merge(
    candidate_universe,
    on="system_id",
    how="inner"
)

# Ajouter les scores fiables.
rankings = all_candidates.merge(
    service_scores,
    on=["scenario_id", "system_id", "service"],
    how="left"
)

rankings["reliable_metrics"] = (
    rankings["reliable_metrics"].fillna(0).astype(int)
)

rankings["has_reliable_score"] = rankings["service_score"].notna()

# Les candidats sans score restent présents, mais en dernière position.
rankings["ranking_score"] = rankings["service_score"].fillna(-np.inf)

rankings = rankings.sort_values(
    ["scenario_id", "system_id", "ranking_score", "service"],
    ascending=[True, True, False, True]
)

rankings["rank"] = (
    rankings.groupby(["scenario_id", "system_id"])
    .cumcount() + 1
)

# Récupérer le rang de la vraie cible.
targets = baseline[
    ["scenario_id", "system_id", "target_service"]
].copy()

evaluation = targets.merge(
    rankings[
        ["scenario_id", "system_id", "service", "rank",
         "reliable_metrics", "has_reliable_score"]
    ],
    left_on=["scenario_id", "system_id", "target_service"],
    right_on=["scenario_id", "system_id", "service"],
    how="left",
    validate="one_to_one"
)

evaluation["top1"] = evaluation["rank"] == 1
evaluation["top3"] = evaluation["rank"] <= 3
evaluation["rr"] = 1 / evaluation["rank"]

print("\n========== UNIVERS DE CANDIDATS ==========")
print(
    candidate_universe.groupby("system_id")["service"]
    .nunique()
    .to_string()
)

print("\n========== COUVERTURE DES CANDIDATS ==========")
print(
    rankings.groupby("system_id")
    .agg(
        candidats=("service", "count"),
        sans_score=("has_reliable_score", lambda x: (~x).sum()),
        avec_score=("has_reliable_score", "sum")
    )
    .to_string()
)

print("\n========== NOMBRE DE METRIQUES FIABLES PAR CANDIDAT ==========")
print(
    rankings.groupby(["system_id", "reliable_metrics"])
    .size()
    .unstack(fill_value=0)
    .to_string()
)

print("\n========== RESULTATS SANS EPSILON, UNIVERS FIXE ==========")
print(
    evaluation.groupby("system_id")
    .agg(
        scenarios=("scenario_id", "count"),
        top1=("top1", "mean"),
        top3=("top3", "mean"),
        mrr=("rr", "mean")
    )
    .round(4)
    .to_string()
)

print("\n========== RESULTAT GLOBAL ==========")
print("Top-1 :", round(evaluation["top1"].mean(), 4))
print("Top-3 :", round(evaluation["top3"].mean(), 4))
print("MRR   :", round(evaluation["rr"].mean(), 4))

print("\n========== COMPARAISON ==========")
print(
    "Baseline initial Top-1 :",
    round(baseline["top1_correct"].mean(), 4)
)
print(
    "Baseline initial Top-3 :",
    round(baseline["top3_correct"].mean(), 4)
)
print(
    "Baseline initial MRR   :",
    round(baseline["reciprocal_rank"].mean(), 4)
)

evaluation.to_csv(
    "results/baseline_fixed_candidates.csv",
    index=False
)

rankings.to_csv(
    "results/baseline_fixed_candidate_rankings.csv",
    index=False
)

print("\nFichiers generes :")
print("- results/baseline_fixed_candidates.csv")
print("- results/baseline_fixed_candidate_rankings.csv")
