import pandas as pd

scores = pd.read_csv("results/baseline_stability_audit.csv")
catalog = pd.read_csv("results/metric_catalog.csv")
baseline = pd.read_csv("results/baseline_metric_change.csv")

reliable = scores[scores["method"].isin(["MAD", "IQR"])].copy()

service_scores = (
    reliable.groupby(["scenario_id", "system_id", "service"])
    .agg(
        reliable_metrics=("score", "count"),
        ranking_score=("score", lambda x: x.nlargest(3).mean())
    )
    .reset_index()
)

universe = catalog[["system_id", "service"]].drop_duplicates()

results = []

for minimum in [1, 2, 3]:
    rows = []

    for scenario in baseline["scenario_id"].unique():
        base_row = baseline[baseline["scenario_id"] == scenario].iloc[0]
        system = base_row["system_id"]
        target = base_row["target_service"]

        candidates = universe[universe["system_id"] == system].copy()
        current = service_scores[
            (service_scores["scenario_id"] == scenario) &
            (service_scores["system_id"] == system)
        ]

        candidates = candidates.merge(
            current, on=["system_id", "service"], how="left"
        )

        candidates["ranking_score"] = candidates.apply(
            lambda r: r["ranking_score"]
            if pd.notna(r["reliable_metrics"]) and
               r["reliable_metrics"] >= minimum
            else float("-inf"),
            axis=1
        )

        candidates = candidates.sort_values(
            ["ranking_score", "service"],
            ascending=[False, True]
        ).reset_index(drop=True)

        positions = candidates.index[
            candidates["service"] == target
        ].tolist()

        rank = positions[0] + 1 if positions else None

        rows.append({
            "scenario_id": scenario,
            "system_id": system,
            "minimum_metrics": minimum,
            "target_rank": rank,
            "top1": rank == 1 if rank is not None else False,
            "top3": rank <= 3 if rank is not None else False,
            "rr": 1 / rank if rank is not None else 0
        })

    df = pd.DataFrame(rows)

    print(f"\n========== MINIMUM {minimum} METRIQUES ==========")
    print("Scénarios :", len(df))
    print("Cibles classables :", df["target_rank"].notna().sum())
    print("Top-1 :", round(df["top1"].mean(), 4))
    print("Top-3 :", round(df["top3"].mean(), 4))
    print("MRR :", round(df["rr"].mean(), 4))

    print(df.groupby("system_id").agg(
        scenarios=("scenario_id", "count"),
        top1=("top1", "mean"),
        top3=("top3", "mean"),
        mrr=("rr", "mean")
    ).round(4).to_string())

    results.append(df)

pd.concat(results).to_csv(
    "results/reliable_metric_threshold_experiment.csv",
    index=False
)

print("\nFichier créé : results/reliable_metric_threshold_experiment.csv")
