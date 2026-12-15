import pandas as pd
import numpy as np

audit = pd.read_csv("results/baseline_stability_audit.csv")
catalog = pd.read_csv("results/metric_catalog.csv")
manifest = pd.read_csv("results/benchmark_manifest.csv")

# Conserver uniquement les méthodes robustes
data = audit[audit["method"].isin(["MAD", "IQR"])].copy()

# Vérification des valeurs brutes
data["raw_score"] = pd.to_numeric(
    data["raw_score"], errors="coerce"
)

universe = catalog[
    ["system_id", "service"]
].drop_duplicates()

caps = [10, 25, 50, 100, None]
all_results = []

for cap in caps:

    current = data.copy()

    if cap is not None:
        current["adjusted_score"] = current["raw_score"].clip(
            upper=cap
        )
        label = f"cap_{cap}"
    else:
        current["adjusted_score"] = current["raw_score"]
        label = "no_cap"

    # Score par service : moyenne des trois meilleurs scores
    service_scores = (
        current.groupby(
            ["scenario_id", "system_id", "service"]
        )
        .agg(
            ranking_score=(
                "adjusted_score",
                lambda x: x.nlargest(3).mean()
            ),
            reliable_metrics=("metric", "nunique")
        )
        .reset_index()
    )

    scenario_results = []

    for _, scenario in manifest.iterrows():

        sid = scenario["scenario_id"]
        system = scenario["system_id"]
        target = scenario["target_service"]

        candidates = universe[
            universe["system_id"] == system
        ].copy()

        scores = service_scores[
            (service_scores["scenario_id"] == sid) &
            (service_scores["system_id"] == system)
        ]

        candidates = candidates.merge(
            scores,
            on=["system_id", "service"],
            how="left"
        )

        candidates["ranking_score"] = candidates[
            "ranking_score"
        ].fillna(-np.inf)

        candidates = candidates.sort_values(
            ["ranking_score", "service"],
            ascending=[False, True]
        ).reset_index(drop=True)

        positions = candidates.index[
            candidates["service"] == target
        ].tolist()

        rank = positions[0] + 1 if positions else np.nan

        scenario_results.append({
            "scenario_id": sid,
            "system_id": system,
            "fault_type": scenario["fault_type"],
            "target_rank": rank,
            "top1": rank == 1,
            "top3": rank <= 3,
            "rr": 1 / rank if pd.notna(rank) else 0,
            "cap": label
        })

    result = pd.DataFrame(scenario_results)
    all_results.append(result)

    print(f"\n========== {label} ==========")
    print("Top-1 :", round(result["top1"].mean(), 4))
    print("Top-3 :", round(result["top3"].mean(), 4))
    print("MRR :", round(result["rr"].mean(), 4))

    print("\nPar type de panne :")
    print(result.groupby("fault_type").agg(
        scenarios=("scenario_id", "count"),
        top1=("top1", "mean"),
        top3=("top3", "mean"),
        mrr=("rr", "mean")
    ).round(4).to_string())

combined = pd.concat(all_results, ignore_index=True)

combined.to_csv(
    "results/score_cap_sensitivity.csv",
    index=False
)

print("\nFichier créé : results/score_cap_sensitivity.csv")
