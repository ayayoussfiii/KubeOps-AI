import pandas as pd
import numpy as np

audit = pd.read_csv("results/baseline_stability_audit.csv")
manifest = pd.read_csv("results/benchmark_manifest.csv")
catalog = pd.read_csv("results/metric_catalog.csv")

data = audit[audit["method"].isin(["MAD", "IQR"])].copy()
data["raw_score"] = pd.to_numeric(data["raw_score"], errors="coerce")
data = data.dropna(subset=["raw_score"])

# Scénarios réellement disponibles dans l'audit
available = set(data["scenario_id"])
manifest = manifest[manifest["scenario_id"].isin(available)].copy()

universe = catalog[["system_id", "service"]].drop_duplicates()

caps = [10, 25, 50, 100, None]
labels = ["cap_10", "cap_25", "cap_50", "cap_100", "no_cap"]

all_results = []

for cap, label in zip(caps, labels):

    current = data.copy()

    if cap is not None:
        current["adjusted_score"] = current["raw_score"].clip(upper=cap)
    else:
        current["adjusted_score"] = current["raw_score"]

    service_scores = (
        current.groupby(["scenario_id", "system_id", "service"])
        .agg(
            ranking_score=("adjusted_score",
                           lambda x: x.nlargest(3).mean())
        )
        .reset_index()
    )

    for _, scenario in manifest.iterrows():
        sid = scenario["scenario_id"]
        system = scenario["system_id"]
        target = scenario["target_service"]

        candidates = universe[universe["system_id"] == system].copy()

        scores = service_scores[
            (service_scores["scenario_id"] == sid) &
            (service_scores["system_id"] == system)
        ]

        candidates = candidates.merge(
            scores, on=["system_id", "service"], how="left"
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

        all_results.append({
            "scenario_id": sid,
            "system_id": system,
            "target_service": target,
            "fault_type": scenario["fault_type"],
            "repetition": scenario["repetition"],
            "cap": label,
            "rank": rank,
            "top1": rank == 1,
            "top3": rank <= 3,
            "rr": 1 / rank if pd.notna(rank) else 0
        })

results = pd.DataFrame(all_results)

# Validation croisée : une répétition entière est tenue à l'écart.
fold_results = []

for heldout in sorted(results["repetition"].unique()):

    train = results[results["repetition"] != heldout]
    test = results[results["repetition"] == heldout]

    train_summary = train.groupby("cap").agg(
        train_mrr=("rr", "mean"),
        train_top1=("top1", "mean")
    ).reset_index()

    # MRR prioritaire, Top-1 en cas d'égalité.
    selected = train_summary.sort_values(
        ["train_mrr", "train_top1"],
        ascending=False
    ).iloc[0]["cap"]

    selected_test = test[test["cap"] == selected].copy()

    selected_test["heldout_repetition"] = heldout
    selected_test["selected_cap"] = selected

    fold_results.append(selected_test)

    print(f"\n========== FOLD REPETITION {heldout} ==========")
    print("Plafond sélectionné :", selected)
    print("Scénarios test :", len(selected_test))
    print("Test Top-1 :", round(selected_test["top1"].mean(), 4))
    print("Test Top-3 :", round(selected_test["top3"].mean(), 4))
    print("Test MRR :", round(selected_test["rr"].mean(), 4))

cv = pd.concat(fold_results, ignore_index=True)

print("\n========== RESULTAT CROSS-VALIDATION ==========")
print("Scénarios test :", len(cv))
print("Top-1 :", round(cv["top1"].mean(), 4))
print("Top-3 :", round(cv["top3"].mean(), 4))
print("MRR :", round(cv["rr"].mean(), 4))

print("\n========== PLAFONDS SELECTIONNES ==========")
print(cv.groupby("heldout_repetition")["selected_cap"].first().to_string())

print("\n========== COMPARAISON DES PLAFONDS FIXES ==========")
print(results.groupby("cap").agg(
    top1=("top1", "mean"),
    top3=("top3", "mean"),
    mrr=("rr", "mean")
).round(4).to_string())

cv.to_csv("results/cap_cross_validation.csv", index=False)
results.to_csv("results/cap_all_scenarios.csv", index=False)

print("\nFichiers créés :")
print("- results/cap_cross_validation.csv")
print("- results/cap_all_scenarios.csv")
