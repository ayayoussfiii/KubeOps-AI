import pandas as pd

scores = pd.read_csv("results/baseline_stability_audit.csv")
baseline = pd.read_csv("results/baseline_metric_change.csv")

# Reconstituer le score de chaque service :
# moyenne des trois meilleurs scores de ses métriques.
top_metrics = (
    scores.sort_values(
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
        epsilon_in_top3=(
            "method",
            lambda x: (x == "epsilon_fallback").sum()
        ),
        metrics_in_top3=("metric", "count"),
    )
    .reset_index()
)

service_scores["epsilon_used"] = (
    service_scores["epsilon_in_top3"] > 0
)

service_scores["epsilon_dominant"] = (
    service_scores["epsilon_in_top3"] >= 2
)

# Reconstituer le classement des services.
service_scores = service_scores.sort_values(
    ["scenario_id", "system_id", "service_score", "service"],
    ascending=[True, True, False, True]
)

service_scores["reconstructed_rank"] = (
    service_scores.groupby(["scenario_id", "system_id"])
    .cumcount() + 1
)

service_scores.to_csv(
    "results/baseline_service_score_audit.csv",
    index=False
)

# Examiner les trois métriques du service prédit en Top-1.
predictions = baseline[
    ["scenario_id", "system_id", "predicted_top1", "target_service"]
].copy()

top1_details = service_scores.merge(
    predictions,
    left_on=["scenario_id", "system_id", "service"],
    right_on=["scenario_id", "system_id", "predicted_top1"],
    how="inner"
)

print("\n========== IMPACT DU FALLBACK DANS LES TOP-3 ==========")
print("Services analyses :", len(service_scores))
print(
    "Services avec au moins un epsilon dans leur top-3 :",
    int(service_scores["epsilon_used"].sum())
)
print(
    "Services avec au moins deux epsilon dans leur top-3 :",
    int(service_scores["epsilon_dominant"].sum())
)

print("\n========== IMPACT SUR LES PREDICTIONS TOP-1 ==========")
print("Predictions examinees :", len(top1_details))
print(
    "Top-1 avec epsilon dans ses trois metriques :",
    int(top1_details["epsilon_used"].sum())
)
print(
    "Top-1 avec au moins deux epsilon :",
    int(top1_details["epsilon_dominant"].sum())
)

print("\n--- Par systeme ---")
print(
    top1_details.groupby("system_id")
    .agg(
        predictions=("scenario_id", "count"),
        epsilon_present=("epsilon_used", "sum"),
        epsilon_dominant=("epsilon_dominant", "sum"),
    )
    .to_string()
)

print("\n========== COMPARAISON AVEC LE BASELINE ==========")

comparison = service_scores[
    service_scores["reconstructed_rank"] == 1
].merge(
    predictions,
    on=["scenario_id", "system_id"],
    how="left"
)

comparison["same_prediction"] = (
    comparison["service"] == comparison["predicted_top1"]
)

print(
    "Predictions identiques :",
    int(comparison["same_prediction"].sum()),
    "/",
    len(comparison)
)

print(
    "Taux de concordance :",
    round(comparison["same_prediction"].mean(), 4)
)

print("\nFichiers generes :")
print("- results/baseline_service_score_audit.csv")
