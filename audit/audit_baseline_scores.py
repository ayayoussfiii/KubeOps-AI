import numpy as np
import pandas as pd

from rca.rca_data_loader import load_scenario

manifest = pd.read_csv("results/benchmark_manifest.csv")
catalog = pd.read_csv("results/metric_catalog.csv")

metric_to_service = {
    (r.system_id, r.metric_name): r.service
    for r in catalog.itertuples(index=False)
}

MIN_SAMPLES = 30
CAP = 50.0

diagnostics = []


def calculate_score(pre, post):
    pre = np.asarray(pre, dtype=float)
    post = np.asarray(post, dtype=float)

    pre = pre[np.isfinite(pre)]
    post = post[np.isfinite(post)]

    if len(pre) < MIN_SAMPLES or len(post) < MIN_SAMPLES:
        return None

    med_pre = np.median(pre)
    med_post = np.median(post)

    mad = np.median(np.abs(pre - med_pre))
    scale = 1.4826 * mad

    if scale <= 1e-12:
        q25, q75 = np.percentile(pre, [25, 75])
        scale = (q75 - q25) / 1.349

    if scale <= 1e-12:
        scale = max(abs(med_pre) * 1e-6, 1e-9)

    raw_score = abs(med_post - med_pre) / scale

    return min(float(raw_score), CAP), raw_score


for _, row in manifest.iterrows():

    scenario_id = row["scenario_id"]
    system = row["system_id"]
    injection = row["injection_time"]

    metrics = load_scenario(scenario_id)["metrics"]

    relative_time = pd.to_numeric(
        metrics["time"], errors="coerce"
    ) - injection

    pre_mask = relative_time.between(-300, -1)
    post_mask = relative_time.between(1, 300)

    for column in metrics.columns:

        if column == "time":
            continue

        service = metric_to_service.get((system, column))

        if service is None:
            continue

        values = pd.to_numeric(metrics[column], errors="coerce")

        result = calculate_score(
            values[pre_mask],
            values[post_mask]
        )

        if result is None:
            continue

        score, raw_score = result

        diagnostics.append({
            "scenario_id": scenario_id,
            "system_id": system,
            "service": service,
            "metric": column,
            "score": score,
            "raw_score": raw_score,
            "saturated": score >= CAP,
        })


df = pd.DataFrame(diagnostics)

df.to_csv("results/baseline_metric_score_audit.csv", index=False)

print("\n========== AUDIT DES SCORES ==========")
print("Scores calcules :", len(df))
print("Scores plafonnes :", int(df["saturated"].sum()))
print("Proportion plafonnee :", round(df["saturated"].mean(), 4))

print("\n--- Scores plafonnes par systeme ---")
print(
    df.groupby("system_id")["saturated"]
    .agg(["sum", "count", "mean"])
    .round(4)
    .to_string()
)

print("\n--- Nombre de scores disponibles par service ---")
print(
    df.groupby(["system_id", "service"])
    .agg(
        metric_observations=("score", "count"),
        saturated=("saturated", "sum"),
        median_score=("score", "median"),
    )
    .round(3)
    .to_string()
)

print("\nFichier : results/baseline_metric_score_audit.csv")
