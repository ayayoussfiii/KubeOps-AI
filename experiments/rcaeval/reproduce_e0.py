"""E0: reproduction de la baseline statistique + scores par colonne.
Lecture seule sur data/external. Ecrit dans experiments/rcaeval/outputs/."""
import warnings
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("data/external/RCAEval")
OUT = Path("experiments/rcaeval/outputs")
OUT.mkdir(parents=True, exist_ok=True)
FAMS = ("re2ob", "re2ss", "re2tt")
EXCLUDED = {"re2ob_checkoutservice_cpu_2", "re2ob_checkoutservice_mem_2"}
MIN_FINITE = 30


def scenarios():
    for fam in FAMS:
        for d in sorted(ROOT.rglob(f"{fam}_*")):
            if d.is_dir() and ".cache" not in d.parts and (d / "metrics.parquet").exists():
                _, tgt, fault, rep = d.name.split("_")
                yield {"name": d.name, "fam": fam, "target": tgt, "fault": fault, "rep": rep, "path": d}


def column_scores(path):
    m = pd.read_parquet(path / "metrics.parquet")
    t0 = int(float((path / "inject_time.txt").read_text().strip()))
    rel = m["time"].to_numpy().astype("int64") - t0
    cols = [c for c in m.columns if c != "time"]
    v = m[cols].to_numpy(dtype=float, copy=True)
    v[~np.isfinite(v)] = np.nan
    pre = v[(rel >= -300) & (rel <= -1)]
    post = v[(rel >= 1) & (rel <= 300)]
    ok = (np.isfinite(pre).sum(0) >= MIN_FINITE) & (np.isfinite(post).sum(0) >= MIN_FINITE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        med_pre, med_post = np.nanmedian(pre, 0), np.nanmedian(post, 0)
        mad = 1.4826 * np.nanmedian(np.abs(pre - med_pre), 0)
        q75, q25 = np.nanpercentile(pre, [75, 25], axis=0)
    disp = np.where(mad > 0, mad, (q75 - q25) / 1.349)
    reliable = ok & np.isfinite(disp) & (disp > 0)
    raw = np.where(reliable, np.abs(med_post - med_pre) / np.where(reliable, disp, 1.0), np.nan)
    return cols, raw, reliable


sc = [s for s in scenarios() if s["name"] not in EXCLUDED]
print(len(sc), "scenarios eligibles (attendu 268)")
rows = []
for s in sc:
    cols, raw, rel = column_scores(s["path"])
    for c, r, k in zip(cols, raw, rel):
        svc, cat = c.split("_", 1)
        rows.append((s["name"], s["fam"], s["target"], s["fault"], s["rep"], svc, cat, r, bool(k)))
df = pd.DataFrame(rows, columns=["name", "fam", "target", "fault", "rep", "service", "category", "score", "reliable"])
df.to_csv(OUT / "column_scores.csv", index=False)
print("colonnes totales:", len(df), "| fiables:", int(df.reliable.sum()))

univ = {f: sorted(set(g.service)) for f, g in df.groupby("fam")}
print("univers de candidats par famille (attendu 14/16/69):", {f: len(u) for f, u in univ.items()})


def evaluate(cap, min_rel):
    out = []
    for name, g in df[df.reliable].groupby("name"):
        fam = g.fam.iloc[0]
        sco = {}
        for svc, h in g.groupby("service"):
            top = np.sort(np.minimum(h.score.to_numpy(), cap))[::-1][:3]
            if len(top) >= min_rel:
                sco[svc] = top.mean()
        s = np.array([sco.get(u, -np.inf) for u in univ[fam]])
        tgt = df.loc[df.name == name, "target"].iloc[0]
        i = univ[fam].index(tgt)
        gt, eq = int((s > s[i]).sum()), int((s == s[i]).sum()) - 1
        out.append((fam, 1 + gt, 1 + gt + eq))
    return pd.DataFrame(out, columns=["fam", "rank_opt", "rank_pess"])


def summary(r, col):
    x = r[col]
    return f"Top1={100*(x<=1).mean():.2f}% Top3={100*(x<=3).mean():.2f}% MRR={(1/x).mean():.4f}"


print("\nReference a retrouver: Top1=88.43% Top3=97.01% MRR=0.9264 (cap=100)")
for cap in (100, 25):
    for mr in (1, 2, 3):
        r = evaluate(cap, mr)
        print(f"\ncap={cap} min_fiables={mr} n={len(r)}")
        print("  optimiste  :", summary(r, "rank_opt"))
        print("  pessimiste :", summary(r, "rank_pess"))
        if cap == 100 and mr == 1:
            for f, g in r.groupby("fam"):
                print(f"    {f} (n={len(g)}) pess:", summary(g, "rank_pess"))
print("\necrit:", OUT / "column_scores.csv")

