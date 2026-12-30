"""E10 (exploratoire) : score de non-conformite sensible a la latence et aux erreurs.
score = 1 - ((1 - w) * ratio_toutes_metriques + w * ratio_latence_erreurs)
w = 0 correspond a la methode actuelle. Tous les poids testes sont affiches.
"""
import numpy as np
import pandas as pd

df = pd.read_csv("experiments/rcaeval/outputs/column_scores.csv")
meta = df.groupby("name")[["fam", "target", "fault"]].first()
univ = {f: sorted(set(g.service)) for f, g in df.groupby("fam")}
rel = df[df.reliable].copy()
rel["c"] = rel.score.clip(upper=100)


def ratios(sub, k):
    s = sub.groupby(["name", "service"]).c.apply(lambda v: np.sort(v.values)[::-1][:k].mean())
    out = []
    for name, m in meta.iterrows():
        d = s.xs(name, level=0).to_dict() if name in s.index.get_level_values(0) else {}
        a = np.array([d.get(x, 0.0) for x in univ[m.fam]])
        out.append(a / a.max() if a.max() > 0 else np.zeros(len(a)))
    return out


every = ratios(rel, 3)
net = ratios(rel[rel.category.str.contains("latency|error")], 2)
true_i = [univ[m.fam].index(m.target) for m in meta.itertuples()]
fault = meta.fault.to_numpy()
group = meta.astype(str).agg("|".join, axis=1).to_numpy()
G = np.unique(group)


def quantile(v, alpha=0.10):
    k = int(np.ceil((len(v) + 1) * (1 - alpha)))
    return np.sort(v)[k - 1] if k <= len(v) else np.inf


print("cible 90 % ; 200 decoupages")
for w in (0.0, 0.25, 0.5, 0.75):
    nc = [1 - ((1 - w) * a + w * b) for a, b in zip(every, net)]
    truth = np.array([x[i] for x, i in zip(nc, true_i)])
    for method in ("standard", "robuste"):
        rng, rows = np.random.default_rng(0), []
        for _ in range(200):
            cal = np.isin(group, rng.permutation(G)[: len(G) // 2])
            if method == "standard":
                t = quantile(truth[cal])
            else:
                t = max(quantile(truth[cal & (fault == f)]) for f in np.unique(fault))
            for i in np.flatnonzero(~cal):
                size = int((nc[i] <= t).sum())
                rows.append((fault[i], truth[i] <= t, size, size == 1))
        r = pd.DataFrame(rows, columns=["fault", "cov", "size", "single"])
        f = r.groupby("fault")["cov"].mean()
        print(f"w={w:<4} {method:8s} couverture={r['cov'].mean():.3f} taille={r['size'].mean():.2f} "
              f"un_seul={r.single.mean():.3f} delay={f['delay']:.3f} loss={f['loss']:.3f}")