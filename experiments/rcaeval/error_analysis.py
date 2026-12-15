"""Analyse d'erreurs E0 vs listwise_raw (leave-one-system-out). Ecrit outputs/error_analysis.csv."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import minimize

OUT = Path("experiments/rcaeval/outputs")
CATS = ["cpu", "diskio", "error", "latency-50", "latency-90", "mem", "socket", "workload"]
CAP, LAM = 100, 1.0
FAMS = ["re2ob", "re2ss", "re2tt"]

df = pd.read_csv(OUT / "column_scores.csv")
meta = df.groupby("name")[["fam", "target", "fault"]].first()
univ = {f: sorted(set(g.service)) for f, g in df.groupby("fam")}
rel = df[df.reliable].copy()
rel["capped"] = np.minimum(rel.score, CAP)
rel["s"] = np.log1p(rel["capped"])
wide = rel.pivot_table(index=["name", "service"], columns="category", values="s").reindex(columns=CATS)
top3 = wide.apply(lambda r: np.sort(r.dropna().values)[::-1][:3].mean(), axis=1)
RAW = pd.concat([wide.fillna(0.0), top3.rename("top3"), wide.max(axis=1).rename("max")], axis=1)
nm = RAW.index.get_level_values(0)
fam_of = pd.Series(nm.map(meta["fam"]), index=RAW.index)
is_t = pd.Series(RAW.index.get_level_values(1) == nm.map(meta["target"]).values, index=RAW.index)
e0 = rel.groupby(["name", "service"])["capped"].apply(lambda v: np.sort(v.values)[::-1][:3].mean())

def fit(D, mask):
    groups = []
    for n, g in D[mask].groupby(level=0, sort=False):
        t = np.flatnonzero(is_t.loc[g.index].to_numpy())
        if len(t) == 1:
            groups.append((g.to_numpy(float), int(t[0])))
    G = len(groups)
    def fun(w):
        loss, grad = 0.5 * LAM * w @ w, LAM * w
        for X, t in groups:
            s = X @ w; m = s.max(); e = np.exp(s - m); p = e / e.sum()
            loss += (m + np.log(e.sum()) - s[t]) / G
            grad = grad + (X.T @ p - X[t]) / G
        return loss, grad
    return minimize(fun, np.zeros(D.shape[1]), jac=True, method="L-BFGS-B").x

def analyse(d, fam, tgt):
    s = np.array([d.get(u, -np.inf) for u in univ[fam]])
    i = univ[fam].index(tgt)
    gt, eq = int((s > s[i]).sum()), int((s == s[i]).sum()) - 1
    best = univ[fam][int(np.argmax(s))]
    return 1 + gt + eq, 1 + gt, best, eq

rows = []
for held in FAMS:
    w = fit(RAW, (fam_of != held).to_numpy())
    te = RAW[(fam_of == held).to_numpy()]
    lw = pd.Series(te.to_numpy(float) @ w, index=te.index)
    for n in sorted(meta.index[meta.fam == held]):
        tgt, fault = meta.loc[n, "target"], meta.loc[n, "fault"]
        d0 = e0.xs(n, level=0).to_dict() if n in e0.index.get_level_values(0) else {}
        dl = lw.xs(n, level=0).to_dict() if n in lw.index.get_level_values(0) else {}
        rp0, ro0, b0, _ = analyse(d0, held, tgt)
        rpl, rol, bl, _ = analyse(dl, held, tgt)
        rows.append(dict(name=n, fam=held, fault=fault, target=tgt, e0_rank=rp0, e0_rank_opt=ro0, e0_top=b0,
                         lw_rank=rpl, lw_top=bl, n_reliable_cols=int(((rel.name == n)).sum())))
r = pd.DataFrame(rows)
r["e0_ok"], r["lw_ok"] = r.e0_rank <= 1, r.lw_rank <= 1
r.to_csv(OUT / "error_analysis.csv", index=False)

print("== Top-1 par famille x faute (E0 / listwise) ==")
t = r.groupby(["fam", "fault"]).agg(n=("name", "size"), e0=("e0_ok", "mean"), lw=("lw_ok", "mean")).round(2)
print(t.to_string())
print("\n== Top-1 par faute (toutes familles) ==")
print(r.groupby("fault").agg(n=("name", "size"), e0=("e0_ok", "mean"), lw=("lw_ok", "mean")).round(3).to_string())
print("\n== Recouvrement des erreurs ==")
print("E0 faux:", int((~r.e0_ok).sum()), "| LW faux:", int((~r.lw_ok).sum()),
      "| les deux faux:", int((~r.e0_ok & ~r.lw_ok).sum()),
      "| seulement E0:", int((~r.e0_ok & r.lw_ok).sum()), "| seulement LW:", int((r.e0_ok & ~r.lw_ok).sum()))
print("\n== Erreurs E0 causees par des ex aequo (rang optimiste = 1) ==")
print(int(((~r.e0_ok) & (r.e0_rank_opt == 1)).sum()), "sur", int((~r.e0_ok).sum()))
print("\n== Services qui prennent le rang 1 a tort (E0) ==")
print(r[~r.e0_ok].groupby(["fam", "e0_top"]).size().sort_values(ascending=False).head(15).to_string())
print("\n== Erreurs E0 par (fam, cible) ==")
print(r[~r.e0_ok].groupby(["fam", "target"]).size().sort_values(ascending=False).to_string())
print("\n== Rang du vrai service quand E0 se trompe ==")
print(r[~r.e0_ok].e0_rank.describe().round(2).to_string())
print("\necrit:", OUT / "error_analysis.csv")
