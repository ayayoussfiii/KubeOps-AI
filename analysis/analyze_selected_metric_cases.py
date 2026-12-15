import pandas as pd

audit = pd.read_csv("results/baseline_stability_audit.csv")
comparison = pd.read_csv("results/fault_type_comparison.csv")
rankings = pd.read_csv("results/baseline_fixed_candidate_rankings.csv")

# Sélectionner les cas les plus instructifs
memory_cases = comparison[
    (comparison["fault_type"] == "mem") &
    (comparison["evolution"] == "ameliore")
]

regression_cases = comparison[
    comparison["evolution"] == "degrade"
]

cases = pd.concat([
    memory_cases.assign(case_group="MEMORY_AMELIORE"),
    regression_cases.assign(case_group="REGRESSION")
])

print("\n========== CONTROLE ==========")
print("Cas mémoire améliorés :", len(memory_cases))
print("Régressions :", len(regression_cases))
print("Total étudié :", len(cases))

for _, case in cases.iterrows():
    scenario = case["scenario_id"]
    target = case["target_service"]

    old_prediction = comparison.loc[
        comparison["scenario_id"] == scenario,
        "predicted_top1"
    ].iloc[0]

    new_top = rankings[
        (rankings["scenario_id"] == scenario)
    ].sort_values("rank")

    new_prediction = (
        new_top.iloc[0]["service"] if len(new_top) else "INCONNU"
    )

    print("\n" + "=" * 75)
    print(case["case_group"], "|", scenario)
    print("Cible :", target)
    print("Ancienne prédiction :", old_prediction)
    print("Nouvelle prédiction :", new_prediction)
    print("Ancien rang cible :", case["target_rank"])
    print("Nouveau rang cible :", case["new_rank"])

    print("\n--- Classement nouvelle méthode ---")
    print(new_top.head(5)[
        ["service", "ranking_score", "reliable_metrics", "rank"]
    ].to_string(index=False))

    relevant_services = list(dict.fromkeys([
        target, old_prediction, new_prediction
    ]))

    for service in relevant_services:
        if pd.isna(service):
            continue

        metric_rows = audit[
            (audit["scenario_id"] == scenario) &
            (audit["service"] == service)
        ].copy()

        print("\n--- Service :", service, "---")

        if metric_rows.empty:
            print("Aucune métrique trouvée.")
            continue

        print("Méthodes utilisées :")
        print(metric_rows["method"].value_counts().to_string())

        print("\nMeilleurs scores par méthode :")
        for method in ["MAD", "IQR", "epsilon_fallback"]:
            subset = metric_rows[
                metric_rows["method"] == method
            ].sort_values("score", ascending=False)

            if not subset.empty:
                print("\n", method)
                print(subset.head(5)[
                    ["metric", "raw_score", "score",
                     "n_pre", "n_post", "scale"]
                ].to_string(index=False))

# Sauvegarder les scénarios analysés
cases.to_csv(
    "results/selected_cases_for_metric_analysis.csv",
    index=False
)

print("\nFichier créé : results/selected_cases_for_metric_analysis.csv")
