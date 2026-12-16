"""E7 : apprentissage continu sur les systemes RCAEval (theme 13).

Le modele de classement de E6 est entraine SUCCESSIVEMENT sur les trois
systemes (une organisation apres l'autre, sans revoir les donnees passees).
On mesure l'oubli : la precision sur les systemes deja appris apres avoir
appris les suivants.

Methodes :
  naif     : on continue l'entrainement sur le nouveau systeme (aucune protection)
  replay   : memoire de quelques exemples par systeme passe, melangee au nouvel entrainement
  ewc      : penalite quadratique ancree sur les poids precedents, ponderee par la
             diagonale de Fisher (EWC en ligne, mise a jour proximale stable) ; plusieurs lambda
  conjoint : borne haute, entrainement sur tous les systemes a la fois

Protocole : 3 plis par repetition (test = une repetition, entrainement = les autres)
x 6 ordres possibles des systemes = 18 sequences par methode.
Metriques (Top-1) : ACC = precision moyenne finale sur les 3 systemes ;
OUBLI = moyenne, sur les systemes non derniers, de (meilleure precision apres leur
apprentissage - precision finale) ; BWT = moyenne de (precision finale - precision
juste apres leur apprentissage).

Usage (depuis la racine du depot, apres E0 et E6) :
  python experiments/rcaeval/e7_continual.py
"""
import argparse
import itertools

import numpy as np
import pandas as pd

from e6_federated import FAMS, D, OUT, build, grad, pairs, rank_of, softmax


def fisher(w, data):
    F = np.zeros(D)
    for X, t in data:
        p = softmax(X @ w)
        p[t] -= 1.0
        F += (X.T @ p) ** 2
    return F / max(len(data), 1)


def fit(w0, data, steps, lr, l2, anchor=None, F=None, lam=0.0):
    """Descente de gradient ; si anchor est donne, pas proximal pour la penalite EWC."""
    w = w0.copy()
    stiff = None
    if anchor is not None and F is not None and lam > 0:
        stiff = lr * lam * F / (F.max() + 1e-12)
    for _ in range(steps):
        w -= lr * grad(w, data, l2)
        if stiff is not None:
            w = (w + stiff * anchor) / (1.0 + stiff)
    return w


def top1(w, scens):
    return float(np.mean([rank_of(s, w) <= 1 for s in scens])) if scens else float("nan")


def run_sequence(order, method, lam, tr, te, a, rng):
    w = np.zeros(D)
    anchor, F, buffer = None, None, []
    R = np.zeros((len(order), len(order)))
    for i, f in enumerate(order):
        data = tr[f] + (buffer if method == "replay" else [])
        w = fit(w, data, a.steps, a.lr, a.l2, anchor, F, lam if method == "ewc" else 0.0)
        if method == "ewc":
            Fi = fisher(w, tr[f])
            F = Fi if F is None else F + Fi
            anchor = w.copy()
        if method == "replay":
            k = min(a.buffer, len(tr[f]))
            buffer += [tr[f][j] for j in rng.choice(len(tr[f]), size=k, replace=False)]
        for j, g in enumerate(order):
            R[i, j] = top1(w, te[g])
    return R


def metrics(R):
    T = len(R)
    acc = R[-1].mean()
    bwt = np.mean([R[-1, j] - R[j, j] for j in range(T - 1)])
    forg = np.mean([max(R[i, j] for i in range(j, T - 1)) - R[-1, j] for j in range(T - 1)])
    return acc, forg, bwt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(OUT / "column_scores.csv"))
    ap.add_argument("--steps", type=int, default=300, help="pas de gradient par systeme")
    ap.add_argument("--lr", type=float, default=2.0)
    ap.add_argument("--l2", type=float, default=1e-3)
    ap.add_argument("--buffer", type=int, default=20, help="exemples gardes par systeme passe (replay)")
    ap.add_argument("--lams", default="1,10,100", help="valeurs de lambda pour EWC")
    a = ap.parse_args()
    lams = [float(x) for x in a.lams.split(",")]

    S = build(pd.read_csv(a.csv))
    methods = [("naif", "naif", 0.0), ("replay", "replay", 0.0)] + [(f"ewc(lambda={l:g})", "ewc", l) for l in lams]
    rows = []
    rng = np.random.default_rng(0)
    for test_rep in ("1", "2", "3"):
        tr = {f: pairs([s for s in S if s["fam"] == f and s["rep"] != test_rep]) for f in FAMS}
        te = {f: [s for s in S if s["fam"] == f and s["rep"] == test_rep] for f in FAMS}
        w_joint = fit(np.zeros(D), [p for f in FAMS for p in tr[f]], a.steps * len(FAMS), a.lr, a.l2)
        joint = np.mean([top1(w_joint, te[f]) for f in FAMS])
        rows.append({"methode": "conjoint (borne haute)", "pli": test_rep, "ordre": "tous", "acc": joint, "oubli": 0.0, "bwt": 0.0})
        for order in itertools.permutations(FAMS):
            for name, m, lam in methods:
                acc, forg, bwt = metrics(run_sequence(order, m, lam, tr, te, a, rng))
                rows.append({"methode": name, "pli": test_rep, "ordre": ">".join(order), "acc": acc, "oubli": forg, "bwt": bwt})
        print(f"pli {test_rep} fait", flush=True)

    r = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    r.to_csv(OUT / "e7_continual_runs.csv", index=False)
    g = r.groupby("methode", sort=False)
    t = pd.DataFrame({"sequences": g.size(), "ACC": g["acc"].mean(), "ACC_ecart_type": g["acc"].std(),
                      "OUBLI": g["oubli"].mean(), "BWT": g["bwt"].mean()}).round(4)
    t.to_csv(OUT / "e7_continual_summary.csv")
    print("\n=== Apprentissage continu (Top-1, moyenne sur plis et ordres) ===")
    print(t.to_string())
    seq = r[r.ordre != "tous"]
    first = seq[seq.ordre.str.startswith("re2tt")]
    print("\n=== Quand Train Ticket (le plus grand systeme) est appris en premier ===")
    gg = first.groupby("methode", sort=False)
    print(pd.DataFrame({"ACC": gg["acc"].mean(), "OUBLI": gg["oubli"].mean()}).round(4).to_string())
    print("\necrit :", OUT / "e7_continual_summary.csv", "et", OUT / "e7_continual_runs.csv")


if __name__ == "__main__":
    main()
