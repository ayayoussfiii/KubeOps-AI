"""E4: prediction conforme sur E0. Calibration/test separes par groupe (systeme, service, faute)."""
from pathlib import Path
import numpy as np, pandas as pd

OUT = Path("experiments/rcaeval/outputs")
df = pd.read_csv(OUT / "column_scores.csv")
meta = df.groupby("name")[["fam", "target", "fault"]].first()
univ = {f: sorted(set(g.service)) for f, g in df.groupby("fam")}
rel = df[df.reliable].copy()
rel["capped"] = np.minimum(rel.score, 100)
e0 = rel.groupby(["name", "service"])["capped"].apply(lambda v: np.sort(v.values)[::-1][:3].mean())
have = set(e0.index.get_level_values(0))

nc, truth = [], []
for n, m in meta.iterrows():
    d = e0.xs(n, level=0).to_dict() if n in have else {}
    s = np.clip([d.get(u, 0.0) for u in univ[m.fam]], 0, None)
    x = 1 - s / s.max() if s.max() > 0 else np.ones(len(s))
    nc.append(x)
    truth.append(x[univ[m.fam].index(m.target)])
truth = np.array(truth)
group = meta[["fam", "target", "fault"]].astype(str).agg("|".join, axis=1).to_numpy()
G = np.unique(group)

for alpha in (0.10, 0.05, 0.01):
    rng, rows = np.random.default_rng(0), []
    for split in range(200):
        cal = np.isin(group, rng.permutation(G)[: len(G) // 2])
        k = int(np.ceil((cal.sum() + 1) * (1 - alpha)))
        q = np.sort(truth[cal])[k - 1] if k <= cal.sum() else np.inf
        for i in np.flatnonzero(~cal):
            rows.append((split, meta.fam.iat[i], meta.fault.iat[i], truth[i] <= q, int((nc[i] <= q).sum())))
    r = pd.DataFrame(rows, columns=["split", "fam", "fault", "covered", "size"])
    one = r[r["size"] == 1]
    cov = r.groupby("split").covered.mean()
    print(f"\n=== cible {100*(1-alpha):.0f}% ===")
    print(f"couverture {cov.mean():.3f} +/- {cov.std():.3f} | taille moyenne {r['size'].mean():.2f}")
    print(f"un seul suspect: {100*len(one)/len(r):.1f}% des cas, correct dans {100*one.covered.mean():.1f}%")
    print(r.groupby("fam")[["covered", "size"]].mean().round(3).to_string())
    print(r.groupby("fault")[["covered", "size"]].mean().round(3).to_string())
