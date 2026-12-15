import numpy as np
import pandas as pd

from rca.rca_data_loader import load_scenario

manifest = pd.read_csv("results/benchmark_manifest.csv")
catalog = pd.read_csv("results/metric_catalog.csv")

metric_to_service = {
    (r.system_id, r.metric_name): r.service
    for r in catalog.itertuples(index=False)
}

records = []

for i, row in manifest.iterrows():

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

        pre = values[pre_mask].dropna().to_numpy(dtype=float)
        post = values[post_mask].dropna().to_numpy(dtype=float)

        if len(pre) < 30 or len(post) < 30:
            continue

        med_pre = np.median(pre)
        med_post = np.median(post)

        mad = np.median(np.abs(pre - med_pre))
        scale = 1.4826 * mad

        if scale > 1e-12:
            method = "MAD"

        else:
            q25, q75 = np.percentile(pre, [25, 75])
            scale = (q75 - q25) / 1.349

            if scale > 1e-12:
                method = "IQR"
            else:
                scale = max(abs(med_pre) * 1e-6, 1e-9)
                method = "epsilon_fallback"

        raw_score = abs(med_post - med_pre) / scale

        records.append({
            "scenario_id": scenario_id,
            "system_id": system,
            "service": service,
            "metric": column,
            "method": method,
            "n_pre": len(pre),
            "n_post": len(post),
            "pre_median": med_pre,
            "post_median": med_post,
            "scale": scale,
            "raw_score": raw_score,
            "score": min(raw_score, 50.0),
        })


df = pd.DataFrame(records)

df.to_csv("results/baseline_stability_audit.csv", index=False)

print("\n========== METHODES DE NORMALISATION ==========")
print(
    df.groupby(["system_id", "method"])
    .size()
    .unstack(fill_value=0)
    .to_string()
)

print("\n========== SCORES EXTREMES PAR METHODE ==========")
print(
    df.groupby("method")["raw_score"]
    .agg(["count", "median", "mean", "max"])
    .round(3)
    .to_string()
)

print("\n========== COUVERTURE DES METRIQUES PAR SERVICE ==========")

coverage = (
    df.groupby(["system_id", "service", "scenario_id"])
    .size()
    .groupby(["system_id", "service"])
    .agg(["count", "median", "min", "max"])
)

print(coverage.to_string())

print("\n========== SCORES AVEC FALLBACK EPSILON ==========")

fallback = df[df["method"] == "epsilon_fallback"]

print("Nombre :", len(fallback))

if not fallback.empty:
    print(
        fallback.groupby("system_id")["raw_score"]
        .agg(["count", "median", "max"])
        .round(3)
        .to_string()
    )

print("\nFichier : results/baseline_stability_audit.csv")
