"""E9 : prediction conforme robuste aux types de panne.
Seuil standard : un quantile global. Seuil robuste : le maximum des quantiles calcules
par type de panne en calibration ; il n'exige pas de connaitre la panne au test.
Memes decoupages que E4. Lancer depuis la racine :
python experiments/rcaeval/e9_robust_conformal.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

df = pd.read_csv(Path("experiments/rcaeval/outputs/column_scores.csv"))
meta = df.groupby("name")[["fam", "target", "fault"]].first()
univ = {f: sorted(set(g.service)) for f, g in df.groupby("fam")}
rel = df[df.reliable].copy()
rel["capped"] = np.minimum(rel.score, 100)
e0 = rel.groupby(["name", "service"])["capped"].apply(lambda v: np.sort(v.values)[::-1][:3].mean())

nc, truth = [], []
for name, m in meta.iterrows():
    d = e0.xs(name, level=0).to_dict()
    s = np.array([d.get(u, 0.0) for u in univ[m.fam]])
    x = 1 - s / s.max() if s.max() > 0 else np.ones(len(s))
    nc.append(x)
    truth.append(x[univ[m.fam].index(m.target)])
truth, fault = np.array(truth), meta.fault.to_numpy()
group = meta[["fam", "target", "fault"]].astype(str).agg("|".join, axis=1).to_numpy()
G = np.unique(group)


def quantile(values, alpha):
    k = int(np.ceil((len(values) + 1) * (1 - alpha)))
    return np.sort(values)[k - 1] if k <= len(values) else np.inf


for alpha in (0.10, 0.05):
    rng, rows = np.random.default_rng(0), []
    for split in range(200):
        cal = np.isin(group, rng.permutation(G)[: len(G) // 2])
        q = {"standard": quantile(truth[cal], alpha),
             "robuste": max(quantile(truth[cal & (fault == f)], alpha) for f in np.unique(fault))}
        for method, t in q.items():
            for i in np.flatnonzero(~cal):
                size = int((nc[i] <= t).sum())
                rows.append((method, fault[i], truth[i] <= t, size, size == 1))
    r = pd.DataFrame(rows, columns=["method", "fault", "covered", "size", "single"])
    print(f"\n=== cible {100 * (1 - alpha):.0f}% ===")
    print(r.groupby("method")[["covered", "size", "single"]].mean().round(3).to_string())
    print(r.pivot_table(index="fault", columns="method", values="covered").round(3).to_string())