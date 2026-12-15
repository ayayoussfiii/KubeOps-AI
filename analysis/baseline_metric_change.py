import numpy as np
import pandas as pd

from rca.rca_data_loader import load_scenario

PRE_START = -300
PRE_END = -1
POST_START = 1
POST_END = 300

MIN_SAMPLES = 30
TOP_K_METRICS = 3
MAX_METRIC_SCORE = 50.0

manifest = pd.read_csv("results/benchmark_manifest.csv")
catalog = pd.read_csv("results/metric_catalog.csv")

metric_to_service = {
    (row.system_id, row.metric_name): row.service
    for row in catalog.itertuples(index=False)
}

candidates_by_system = {
    system: sorted(
        catalog.loc[
            catalog["system_id"] == system, "service"
        ].dropna().unique()
    )
    for system in manifest["system_id"].unique()
}


def robust_metric_score(pre, post):
    pre = np.asarray(pre, dtype=float)
    post = np.asarray(post, dtype=float)

    pre = pre[np.isfinite(pre)]
    post = post[np.isfinite(post)]

    if len(pre) < MIN_SAMPLES or len(post) < MIN_SAMPLES:
        return None

    pre_median = np.median(pre)
    post_median = np.median(post)

    mad = np.median(np.abs(pre - pre_median))
    scale = 1.4826 * mad

    if scale <= 1e-12:
        q25, q75 = np.percentile(pre, [25, 75])
        scale = (q75 - q25) / 1.349

    if scale <= 1e-12:
        scale = max(abs(pre_median) * 1e-6, 1e-9)

    score = abs(post_median - pre_median) / scale

    return float(min(score, MAX_METRIC_SCORE))


results = []
unmapped_metrics = set()

for index, row in manifest.iterrows():

    scenario_id = row["scenario_id"]
    system = row["system_id"]
    target = row["target_service"]
    injection_time = row["injection_time"]

    scenario = load_scenario(scenario_id)
    metrics = scenario["metrics"]

    if metrics is None or "time" not in metrics.columns:
        print(f"ATTENTION : metriques absentes : {scenario_id}")
        continue

    relative_time = pd.to_numeric(
        metrics["time"], errors="coerce"
    ) - injection_time

    pre_mask = (
        (relative_time >= PRE_START) &
        (relative_time <= PRE_END)
    )

    post_mask = (
        (relative_time >= POST_START) &
        (relative_time <= POST_END)
    )

    service_metric_scores = {
        service: [] for service in candidates_by_system[system]
    }

    for column in metrics.columns:

        if column == "time":
            continue

        service = metric_to_service.get((system, column))

        if service is None:
            unmapped_metrics.add((system, column))
            continue

        values = pd.to_numeric(metrics[column], errors="coerce")

        score = robust_metric_score(
            values[pre_mask],
            values[post_mask]
        )

        if score is not None:
            service_metric_scores[service].append(score)

    service_scores = {}

    for service in candidates_by_system[system]:

        scores = sorted(
            service_metric_scores.get(service, []),
            reverse=True
        )

        service_scores[service] = (
            float(np.mean(scores[:TOP_K_METRICS]))
            if scores else 0.0
        )

    ranking = sorted(
        service_scores.items(),
        key=lambda item: (-item[1], item[0])
    )

    ranked_services = [service for service, score in ranking]

    if target not in ranked_services:
        print(f"ATTENTION : cible absente : {scenario_id}")
        continue

    target_rank = ranked_services.index(target) + 1

    results.append({
        "scenario_id": scenario_id,
        "system_id": system,
        "target_service": target,
        "predicted_top1": ranked_services[0],
        "target_rank": target_rank,
        "top1_correct": int(ranked_services[0] == target),
        "top3_correct": int(target in ranked_services[:3]),
        "reciprocal_rank": 1.0 / target_rank,
        "candidate_count": len(ranked_services),
        "target_score": service_scores[target],
        "top3_services": ";".join(ranked_services[:3]),
    })

    if (index + 1) % 25 == 0:
        print(f"Scenarios traites : {index + 1}/{len(manifest)}")


df = pd.DataFrame(results)

if df.empty:
    raise RuntimeError("Aucun resultat genere.")

df.to_csv(
    "results/baseline_metric_change.csv",
    index=False
)

print("\n========== RESULTATS BASELINE ==========")
print("Scenarios evalues :", len(df))

print("\n--- Resultats globaux ---")
print("Top-1 :", round(df["top1_correct"].mean(), 4))
print("Top-3 :", round(df["top3_correct"].mean(), 4))
print("MRR   :", round(df["reciprocal_rank"].mean(), 4))

print("\n--- Resultats par systeme ---")

summary = df.groupby("system_id").agg(
    scenarios=("scenario_id", "count"),
    top1=("top1_correct", "mean"),
    top3=("top3_correct", "mean"),
    mrr=("reciprocal_rank", "mean"),
)

print(summary.round(4).to_string())

print("\n--- Services les plus souvent predits ---")
print(df.groupby(["system_id", "predicted_top1"]).size().to_string())

print("\nMetriques non mappees :", len(unmapped_metrics))

if unmapped_metrics:
    for system, metric in sorted(unmapped_metrics):
        print(system, metric)

print("\nFichier genere : results/baseline_metric_change.csv")
