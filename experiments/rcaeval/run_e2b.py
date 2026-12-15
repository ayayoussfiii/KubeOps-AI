"""E2b: normalisation par scenario + perte de classement listwise. Leave-one-system-out.
Entree: experiments/rcaeval/outputs/column_scores.csv. Labels = entrainement du scoreur (train) et evaluation (test)."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import minimize

OUT = Path("experiments/rcaeval/outputs")
CATS = ["cpu", "diskio", "error", "latency-50", "latency-90", "mem", "socket", "workload"]
CAP, SEED, NBOOT, LAM = 100, 0, 10000, 1.0
FAMS = ["re2ob", "re2ss", "re2tt"]

df = pd.read_csv(OUT / "column_scores.csv")
meta = df.groupby("name")[["fam", "target"]].first()
univ = {f: sorted(set(g.service)) for f, g in df.groupby("fam")}
rel = df[df.reliable].copy()
rel["capped"] = np.minimum(rel.score, CAP)
rel["s"] = np.log1p(rel["capped"])

wide = rel.pivot_table(index=["name", "service"], columns="category", values="s").reindex(columns=CATS)
top3 = wide.apply(lambda r: np.sort(r.dropna().values)[::-1][:3].mean(), axis=1)
RAW = pd.concat([wide.fillna(0.0), top3.rename("top3"), wide.max(axis=1).rename("max")], axis=1)
feats = list(RAW.columns)
names_idx = RAW.index.get_level_values(0)

def per_scenario(fn):
    out = RAW.copy()
    for n, g in RAW.groupby(level=0, sort=False):
        out.loc[g.index, feats] = fn(g[feats])
    return out

Z = per_scenario(lambda g: (g - g.mean()) / (g.std(ddof=0) + 1e-6))
R = per_scenario(lambda g: g.rank(pct=True))
fam_of = pd.Series(names_idx.map(meta["fam"]), index=RAW.index)
tgt_of = pd.Series(names_idx.map(meta["target"]), index=RAW.index)
is_t = pd.Series(RAW.index.get_level_values(1) == tgt_of.values, index=RAW.index)

e0 = rel.groupby(["name", "service"])["capped"].apply(lambda v: np.sort(v.values)[::-1][:3].mean())

def rank_of(d, name):
    fam, tgt = meta.loc[name, "fam"], meta.loc[name, "target"]
    s = np.array([d.get(u, -np.inf) for u in univ[fam]])
    i = univ[fam].index(tgt)
    return 1 + int((s > s[i]).sum()) + int((s == s[i]).sum()) - 1

def ranks_from(series, names):
    present = set(series.index.get_level_values(0))
    return np.array([rank_of(series.xs(n, level=0).to_dict() if n in present else {}, n) for n in names])

def metrics(r):
    return {"top1": float((r <= 1).mean()), "top3": float((r <= 3).mean()), "mrr": float((1 / r).mean()), "n": int(len(r))}

def fit_listwise(D, mask, lam=LAM):
    groups = []
    for n, g in D[mask].groupby(level=0, sort=False):
        t = np.flatnonzero(is_t.loc[g.index].to_numpy())
        if len(t) == 1:
            groups.append((g.to_numpy(float), int(t[0])))
    G = len(groups)
    def fun(w):
        loss, grad = 0.5 * lam * w @ w, lam * w
        for X, t in groups:
            s = X @ w
            m = s.max(); e = np.exp(s - m); p = e / e.sum()
            loss += (m + np.log(e.sum()) - s[t]) / G
            grad = grad + (X.T @ p - X[t]) / G
        return loss, grad
    return minimize(fun, np.zeros(D.shape[1]), jac=True, method="L-BFGS-B").x, G

rng = np.random.default_rng(SEED)
res, allr = {}, {}
for held in FAMS:
    names = sorted(meta.index[meta.fam == held])
    tr_m, te_m = (fam_of != held).to_numpy(), (fam_of == held).to_numpy()
    r = {"E0_stat_baseline": ranks_from(e0, names),
         "random": np.array([rng.integers(1, len(univ[held]) + 1) for _ in names])}
    for label, D in [("listwise_raw", RAW), ("listwise_zscore", Z), ("listwise_rank", R)]:
        w, G = fit_listwise(D, tr_m)
        sc = pd.Series(D[te_m].to_numpy(float) @ w, index=D[te_m].index)
        r[label] = ranks_from(sc, names)
    allr[held] = r
    res[held] = {k: metrics(v) for k, v in r.items()}
    print(f"\n=== test sur {held} (train: {G} scenarios des 2 autres), n={len(names)} ===")
    for k, v in res[held].items():
        print(f"  {k:18s} Top1={100*v['top1']:.2f}% Top3={100*v['top3']:.2f}% MRR={v['mrr']:.4f}")

print("\n=== agrege (3 folds) ===")
agg = {k: metrics(np.concatenate([allr[f][k] for f in FAMS])) for k in allr[FAMS[0]]}
for k, v in agg.items():
    print(f"  {k:18s} Top1={100*v['top1']:.2f}% Top3={100*v['top3']:.2f}% MRR={v['mrr']:.4f}")

h0 = np.concatenate([allr[f]["E0_stat_baseline"] for f in FAMS]) <= 1
boot = {}
for k in ("listwise_raw", "listwise_zscore", "listwise_rank"):
    hk = np.concatenate([allr[f][k] for f in FAMS]) <= 1
    idx = np.random.default_rng(SEED).integers(0, len(h0), (NBOOT, len(h0)))
    d = hk[idx].mean(1) - h0[idx].mean(1)
    boot[k] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    print(f"  Top1 {k} - E0: {100*(hk.mean()-h0.mean()):+.2f} pts, IC95% [{100*boot[k][0]:.2f} ; {100*boot[k][1]:.2f}]")
w_all, _ = fit_listwise(Z, np.ones(len(Z), bool))
print("\npoids (zscore, entraine sur les 3 systemes, INFORMATIF seulement):", dict(zip(feats, np.round(w_all, 3))))
(OUT / "e2b_results.json").write_text(json.dumps({"per_fold": res, "aggregate": agg, "bootstrap_top1_vs_E0": boot,
    "protocol": {"cap": CAP, "lambda": LAM, "features": feats, "loss": "listwise softmax per scenario",
                 "tie_rule": "pessimistic", "split": "leave-one-system-out"}}, indent=2))
print("\necrit:", OUT / "e2b_results.json")
