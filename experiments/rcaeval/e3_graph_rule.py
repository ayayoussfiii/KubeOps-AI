"""E3 exploratoire: E0 + regle appelant/appele tiree des traces (re2ob, re2tt). ALPHA fige a 0.5."""
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path("data/external/RCAEval")
OUT = Path("experiments/rcaeval/outputs")
ALPHA, CAP, NBOOT, SEED = 0.5, 100, 10000, 0

df = pd.read_csv(OUT / "column_scores.csv")
meta = df.groupby("name")[["fam", "target", "fault"]].first()
univ = {f: sorted(set(g.service)) for f, g in df.groupby("fam")}
rel = df[df.reliable].copy()
rel["capped"] = np.minimum(rel.score, CAP)
e0 = rel.groupby(["name", "service"])["capped"].apply(lambda v: np.sort(v.values)[::-1][:3].mean())
with_e0 = set(e0.index.get_level_values(0))

def rank_of(d, fam, tgt):
    s = np.array([d.get(u, -np.inf) for u in univ[fam]])
    i = univ[fam].index(tgt)
    return int((s >= s[i]).sum())

def canon(x, known):
    for c in (x, x.removesuffix("service"), x.removesuffix("-service"), x + "service"):
        if c in known:
            return c
    return None

rows, unknown = [], set()
for n in sorted(meta.index[meta.fam.isin(["re2ob", "re2tt"])]):
    fam, tgt, fault = meta.loc[n, ["fam", "target", "fault"]]
    t = pd.read_parquet(ROOT / n / "traces.parquet", columns=["traceID", "spanID", "parentSpanID", "serviceName"])
    names = {x: canon(x, set(univ[fam])) for x in t.serviceName.dropna().unique()}
    unknown |= {(fam, x) for x, c in names.items() if c is None}
    t["svc"] = t.serviceName.map(names)
    parents = t[["traceID", "spanID", "svc"]].drop_duplicates(["traceID", "spanID"])
    m = t[["traceID", "parentSpanID", "svc"]].merge(
        parents, left_on=["traceID", "parentSpanID"], right_on=["traceID", "spanID"], suffixes=("_child", "_parent"))
    m = m.dropna(subset=["svc_child", "svc_parent"])
    edges = set(map(tuple, m.loc[m.svc_child != m.svc_parent, ["svc_parent", "svc_child"]].drop_duplicates().values))
    d0 = e0.xs(n, level=0).to_dict() if n in with_e0 else {}
    d1 = dict(d0)
    for c in d0:
        q = [d0[b] for a, b in edges if a == c and b in d0 and d0[b] >= ALPHA * d0[c]]
        if q:
            d1[c] = min(d0[c], max(q) * (1 - 1e-9))
    rows.append(dict(name=n, fam=fam, target=tgt, fault=fault, n_edges=len(edges),
                     e0_rank=rank_of(d0, fam, tgt), graph_rank=rank_of(d1, fam, tgt)))
    print(".", end="", flush=True)

r = pd.DataFrame(rows)
r["e0_ok"], r["g_ok"] = r.e0_rank <= 1, r.graph_rank <= 1
r.to_csv(OUT / "e3_graph_rule.csv", index=False)

prev = pd.read_csv(OUT / "error_analysis.csv").set_index("name")
print("\n\ncontrole E0 identique a error_analysis.csv:", bool((prev.loc[r.name, "e0_rank"].values == r.e0_rank.values).all()))
print("noms de services non reconnus:", sorted(unknown))
print("aretes par scenario:", r.groupby("fam").n_edges.median().to_dict())
for label, g in [("re2ob", r[r.fam == "re2ob"]), ("re2tt", r[r.fam == "re2tt"]), ("total", r)]:
    print(f"{label:6s} n={len(g)}  Top1 E0={100*g.e0_ok.mean():.2f}%  regle={100*g.g_ok.mean():.2f}%  "
          f"Top3 E0={100*(g.e0_rank<=3).mean():.2f}%  regle={100*(g.graph_rank<=3).mean():.2f}%")
print(r.groupby("fault")[["e0_ok", "g_ok"]].mean().round(3).to_string())
print("corriges:", int((~r.e0_ok & r.g_ok).sum()), "| casses:", int((r.e0_ok & ~r.g_ok).sum()))

def ci(frame, a, b):
    g = frame.assign(d=frame[b].astype(int) - frame[a].astype(int)).groupby(["fam", "target", "fault"])["d"].agg(["sum", "size"])
    idx = np.random.default_rng(SEED).integers(0, len(g), (NBOOT, len(g)))
    v = g["sum"].to_numpy()[idx].sum(1) / g["size"].to_numpy()[idx].sum(1)
    return f"{100*(frame[b].mean()-frame[a].mean()):+.2f} pts, IC95% [{100*np.percentile(v,2.5):.2f} ; {100*np.percentile(v,97.5):.2f}]"

print("regle - E0 (bootstrap par groupe):", ci(r, "e0_ok", "g_ok"))
print("E2b listwise - E0 (bootstrap par groupe):", ci(prev.reset_index(), "e0_ok", "lw_ok"))
