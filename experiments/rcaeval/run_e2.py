"""E2: leave-one-system-out. Scoreur partage, sans identite de service ni indicateur de presence.
Entree: experiments/rcaeval/outputs/column_scores.csv. Les labels ne servent qu'a l'evaluation."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = Path("experiments/rcaeval/outputs")
CATS = ["cpu", "diskio", "error", "latency-50", "latency-90", "mem", "socket", "workload"]
CAP, SEED, NBOOT = 100, 0, 10000
FAMS = ["re2ob", "re2ss", "re2tt"]

df = pd.read_csv(OUT / "column_scores.csv")
meta = df.groupby("name")[["fam", "target"]].first()
univ = {f: sorted(set(g.service)) for f, g in df.groupby("fam")}
rel = df[df.reliable].copy()
rel["capped"] = np.minimum(rel.score, CAP)
rel["s"] = np.log1p(rel["capped"])

# features par (scenario, service): 8 categories, top3, max. Absent -> 0 (convention).
wide = rel.pivot_table(index=["name", "service"], columns="category", values="s").reindex(columns=CATS)
top3 = wide.apply(lambda r: np.sort(r.dropna().values)[::-1][:3].mean(), axis=1)
X = pd.concat([wide.fillna(0.0), top3.rename("top3"), wide.max(axis=1).rename("max")], axis=1)
feats = list(X.columns)
X["name"] = X.index.get_level_values(0)
X["svc"] = X.index.get_level_values(1)
X["fam"] = X["name"].map(meta["fam"])
X["is_target"] = X["svc"].values == X["name"].map(meta["target"]).values

# score E0 par (scenario, service): moyenne des 3 meilleurs scores plafonnes
e0 = rel.groupby(["name", "service"])["capped"].apply(lambda v: np.sort(v.values)[::-1][:3].mean())

def rank_of(score_by_svc, name):
    fam, tgt = meta.loc[name, "fam"], meta.loc[name, "target"]
    s = np.array([score_by_svc.get(u, -np.inf) for u in univ[fam]])
    i = univ[fam].index(tgt)
    return 1 + int((s > s[i]).sum()) + int((s == s[i]).sum()) - 1   # departage pessimiste

def ranks_from(series, names):
    out = []
    for n in names:
        d = series.xs(n, level=0).to_dict() if n in series.index.get_level_values(0) else {}
        out.append(rank_of(d, n))
    return np.array(out)

def metrics(r):
    return {"top1": float((r <= 1).mean()), "top3": float((r <= 3).mean()),
            "mrr": float((1 / r).mean()), "n": int(len(r))}

rng = np.random.default_rng(SEED)
res, allr = {}, {}
for held in FAMS:
    names = sorted(meta.index[meta.fam == held])
    tr, te = X[X.fam != held], X[X.fam == held]
    r = {"E0_stat_baseline": ranks_from(e0, names),
         "random": np.array([rng.integers(1, len(univ[held]) + 1) for _ in names])}
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
    lr.fit(tr[feats].to_numpy(), tr["is_target"].to_numpy())
    r["logreg"] = ranks_from(pd.Series(lr.decision_function(te[feats].to_numpy()), index=te.index), names)
    mlp = make_pipeline(StandardScaler(), MLPClassifier((32,), max_iter=2000, random_state=SEED))
    mlp.fit(tr[feats].to_numpy(), tr["is_target"].to_numpy())
    r["mlp"] = ranks_from(pd.Series(mlp.predict_proba(te[feats].to_numpy())[:, 1], index=te.index), names)
    allr[held] = r
    res[held] = {k: metrics(v) for k, v in r.items()}
    print(f"\n=== test sur {held} (train sur les 2 autres), n={len(names)} ===")
    for k, v in res[held].items():
        print(f"  {k:18s} Top1={100*v['top1']:.2f}% Top3={100*v['top3']:.2f}% MRR={v['mrr']:.4f}")

print("\n=== agrege (3 folds) ===")
agg = {}
for k in allr[FAMS[0]]:
    agg[k] = metrics(np.concatenate([allr[f][k] for f in FAMS]))
    print(f"  {k:18s} Top1={100*agg[k]['top1']:.2f}% Top3={100*agg[k]['top3']:.2f}% MRR={agg[k]['mrr']:.4f}")

h0 = np.concatenate([allr[f]["E0_stat_baseline"] for f in FAMS]) <= 1
boot = {}
for k in ("logreg", "mlp"):
    hk = np.concatenate([allr[f][k] for f in FAMS]) <= 1
    idx = np.random.default_rng(SEED).integers(0, len(h0), (NBOOT, len(h0)))
    d = hk[idx].mean(1) - h0[idx].mean(1)
    boot[k] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    print(f"  Top1 {k} - E0: {100*(hk.mean()-h0.mean()):+.2f} pts, IC95% [{100*boot[k][0]:.2f} ; {100*boot[k][1]:.2f}]")

(OUT / "e2_results.json").write_text(json.dumps(
    {"per_fold": res, "aggregate": agg, "bootstrap_top1_vs_E0": boot,
     "protocol": {"cap": CAP, "features": feats, "tie_rule": "pessimistic",
                  "split": "leave-one-system-out", "seed": SEED}}, indent=2))
print("\necrit:", OUT / "e2_results.json")
