"""E8 : diagnostic des erreurs de E0, ou et pourquoi se trompe-t-on ?

Lecture seule sur experiments/rcaeval/outputs/column_scores.csv (sortie de E0).
Affiche :
  1. le Top-1 de E0 par type de panne et par systeme ;
  2. pour les pannes delay/loss puis pour les autres : quelles CATEGORIES de
     metriques designent la vraie cause quand on les utilise seules ;
  3. la liste des erreurs de E0 (cause vraie, service predit, rang de la cause).
Ecrit e8_category_diagnosis.csv et e8_errors.csv dans experiments/rcaeval/outputs/.

Usage (depuis la racine du depot) :
  python experiments/rcaeval/e8_delay_loss_diagnosis.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("experiments/rcaeval/outputs")
CAP = 100.0


def e0_table(ok):
    """Score E0 par (scenario, service) : moyenne des 3 meilleurs scores plafonnes."""
    rows = []
    for (name, svc), h in ok.groupby(["name", "service"]):
        s = np.sort(h.s.to_numpy())[::-1]
        top = h.loc[h.s.idxmax(), "category"]
        rows.append((name, svc, float(s[:3].mean()), top))
    return pd.DataFrame(rows, columns=["name", "service", "e0", "top_category"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(OUT / "column_scores.csv"))
    ap.add_argument("--min-n", type=int, default=15, help="scenarios minimum pour afficher une categorie")
    a = ap.parse_args()

    df = pd.read_csv(a.csv)
    meta = df.drop_duplicates("name").set_index("name")[["fam", "target", "fault", "rep"]]
    n_univ = df.groupby("fam")["service"].nunique().to_dict()
    ok = df[df.reliable.astype(bool) & np.isfinite(df.score)].copy()
    ok["s"] = np.minimum(ok.score, CAP)
    ok["service"] = ok["service"].astype(str)
    tb = e0_table(ok)

    # rang de la vraie cause pour E0 (rang pessimiste, cause absente = dernier)
    res = []
    for name, m in meta.iterrows():
        g = tb[tb.name == name]
        tgt = str(m.target)
        if tgt not in set(g.service):
            rank, pred, ts, ps, pc = n_univ[m.fam], "(cause sans metrique fiable)", np.nan, np.nan, ""
            if len(g):
                b = g.loc[g.e0.idxmax()]
                pred, ps, pc = b.service, b.e0, b.top_category
        else:
            ts = float(g.loc[g.service == tgt, "e0"].iloc[0])
            rank = int(1 + (g.e0 > ts).sum() + ((g.e0 == ts).sum() - 1))
            b = g.loc[g.e0.idxmax()]
            pred, ps, pc = b.service, b.e0, b.top_category
        res.append({"name": name, "fam": m.fam, "fault": m.fault, "rep": m.rep, "target": tgt, "rank": rank,
                    "predit": pred, "score_cause": ts, "score_predit": ps, "categorie_predit": pc})
    R = pd.DataFrame(res)
    R["top1"] = R["rank"] <= 1
    R["groupe"] = np.where(R.fault.isin(["delay", "loss"]), "delay_loss", "autres")

    print(f"Top-1 de E0 : {R.top1.mean():.4f} ({int(R.top1.sum())}/{len(R)}) | erreurs : {int((~R.top1).sum())}")
    print("\n=== Top-1 par type de panne ===")
    print(R.groupby("fault").agg(n=("top1", "size"), top1=("top1", "mean"), erreurs=("top1", lambda x: int((~x).sum()))).round(4).to_string())
    print("\n=== Top-1 par systeme et groupe ===")
    print(R.groupby(["fam", "groupe"]).agg(n=("top1", "size"), top1=("top1", "mean"), erreurs=("top1", lambda x: int((~x).sum()))).round(4).to_string())

    # categories : que donne chaque categorie de metriques utilisee seule ?
    out = []
    for grp in ("delay_loss", "autres"):
        names = set(R.loc[R.groupe == grp, "name"])
        sub = ok[ok.name.isin(names)]
        for cat, h in sub.groupby("category"):
            best = h.groupby(["name", "service"]).s.max().reset_index()
            n = wins = 0
            ratios = []
            for name, b in best.groupby("name"):
                tgt = str(meta.loc[name, "target"])
                if tgt not in set(b.service) or len(b) < 2:
                    continue
                sc = b.set_index("service").s
                n += 1
                wins += int((sc > sc[tgt]).sum() == 0 and (sc == sc[tgt]).sum() == 1)
                ratios.append(sc[tgt] / (sc.drop(tgt).max() + 1e-9))
            if n >= a.min_n:
                out.append({"groupe": grp, "categorie": cat, "scenarios": n, "top1_categorie_seule": wins / n,
                            "ratio_median_cause_vs_meilleur_autre": float(np.median(ratios))})
    C = pd.DataFrame(out).sort_values(["groupe", "top1_categorie_seule"], ascending=[True, False])
    for grp in ("delay_loss", "autres"):
        print(f"\n=== Categories utilisees seules, groupe {grp} (top 15, au moins {a.min_n} scenarios) ===")
        print(C[C.groupe == grp].head(15).round(3).to_string(index=False))

    E = R[~R.top1].sort_values(["fam", "fault", "name"])
    print(f"\n=== Les {len(E)} erreurs de E0 ===")
    print(E[["name", "target", "predit", "rank", "score_cause", "score_predit", "categorie_predit"]].round(2).to_string(index=False))
    OUT.mkdir(parents=True, exist_ok=True)
    C.to_csv(OUT / "e8_category_diagnosis.csv", index=False)
    E.to_csv(OUT / "e8_errors.csv", index=False)
    print("\necrit :", OUT / "e8_category_diagnosis.csv", "et", OUT / "e8_errors.csv")


if __name__ == "__main__":
    main()
