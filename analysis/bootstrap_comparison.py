import numpy as np
import pandas as pd

baseline = pd.read_csv("results/baseline_metric_change.csv")
new = pd.read_csv("results/baseline_fixed_candidates.csv")

data = baseline[["scenario_id", "top1_correct"]].merge(
    new[["scenario_id", "top1"]],
    on="scenario_id",
    how="inner",
    validate="one_to_one"
)

data["gain"] = (
    data["top1"].astype(float) -
    data["top1_correct"].astype(float)
)

values = data["gain"].to_numpy()
rng = np.random.default_rng(42)

bootstrap = np.array([
    rng.choice(values, size=len(values), replace=True).mean()
    for _ in range(10000)
])

print("Scénarios comparés :", len(data))
print("Baseline Top-1 :", round(
    data["top1_correct"].mean(), 4
))
print("Nouvelle méthode Top-1 :", round(
    data["top1"].mean(), 4
))
print("Gain observé :", round(values.mean(), 4))
print("IC 95 % inférieur :", round(
    np.percentile(bootstrap, 2.5), 4
))
print("IC 95 % supérieur :", round(
    np.percentile(bootstrap, 97.5), 4
))
print("Scénarios améliorés :", int((values > 0).sum()))
print("Scénarios inchangés :", int((values == 0).sum()))
print("Scénarios dégradés :", int((values < 0).sum()))
