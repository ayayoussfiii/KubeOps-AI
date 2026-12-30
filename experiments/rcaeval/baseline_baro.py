"""Baseline de type BARO (RobustScorer) sur les memes 268 scenarios et fenetres que E0.
Reimplementation simplifiee, pas le code officiel RCAEval.
Lancer depuis la racine : python experiments/rcaeval/baseline_baro.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("data/external/RCAEval")
EXCLUDED = {"re2ob_checkoutservice_cpu_2", "re2ob_checkoutservice_mem_2"}

rows = []
for fam in ("re2ob", "re2ss", "re2tt"):
    for d in sorted(ROOT.rglob(f"{fam}_*")):
        if ".cache" in d.parts or d.name in EXCLUDED or not (d / "metrics.parquet").exists():
            continue
        _, target, fault, _ = d.name.split("_")
        m = pd.read_parquet(d / "metrics.parquet")
        t0 = int(float((d / "inject_time.txt").read_text().strip()))
        rel = m["time"].to_numpy().astype("int64") - t0
        x = m.drop(columns="time").replace([np.inf, -np.inf], np.nan)
        pre, post = x[(rel >= -300) & (rel <= -1)], x[(rel >= 1) & (rel <= 300)]
        iqr = pre.quantile(0.75) - pre.quantile(0.25)
        z = ((post - pre.median()) / iqr.where(iqr > 0, 1.0)).max()
        ok = (pre.notna().sum() >= 30) & (post.notna().sum() >= 30)
        ranking = z[ok].dropna().sort_values(ascending=False, kind="stable")
        services = list(dict.fromkeys(c.split("_", 1)[0] for c in ranking.index))
        rank = services.index(target) + 1 if target in services else np.inf
        rows.append((fam, fault, rank))

if not rows:
    raise SystemExit(f"Aucune donnee trouvee dans {ROOT}")
r = pd.DataFrame(rows, columns=["system", "fault", "rank"])


def summary(g):
    return pd.Series({"n": len(g), "top1": 100 * (g["rank"] <= 1).mean(),
                      "top3": 100 * (g["rank"] <= 3).mean(), "mrr": (1 / g["rank"]).mean()})


print(summary(r).round(4).to_string())
for key in ("system", "fault"):
    print(pd.DataFrame({k: summary(g) for k, g in r.groupby(key)}).T.round(3).to_string())