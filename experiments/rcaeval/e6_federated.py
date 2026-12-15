"""E6 : apprentissage federe (FedAvg) pour classer les services suspects (theme 10).

Chaque systeme RCAEval (re2ob, re2ss, re2tt) joue le role d'un CLIENT : une
organisation qui garde ses donnees de telemetrie chez elle. Seuls les poids
du modele (7 nombres) sont echanges avec le serveur, jamais les mesures.

Modele : regression softmax listwise (un score lineaire par service candidat,
softmax sur les candidats d'un scenario, perte = -log p(vraie cause)).
Les caracteristiques sont communes a tous les systemes : les 5 meilleurs
scores de metriques du service, la moyenne des 3 meilleurs, et le nombre de
metriques fiables. Entree : experiments/rcaeval/outputs/column_scores.csv (E0).

Deux protocoles :
  A "repetition"      : entrainement sur 2 repetitions, test sur la 3e (3 plis).
                        Methodes : E0, local (chaque client seul), federe, centralise.
  B "nouveau systeme" : entrainement sur 2 systemes, test sur le 3e (jamais vu).
                        Methodes : E0, federe, centralise.
Rang pessimiste en cas d'egalite ; cause absente des candidats = dernier rang.

Usage (depuis la racine du depot) :
  python experiments/rcaeval/e6_federated.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("experiments/rcaeval/outputs")
FAMS = ("re2ob", "re2ss", "re2tt")
CAP = 100.0
K = 5
D = K + 2


def build(df):
    """Une entree par scenario : candidats, caracteristiques, score E0 brut."""
    meta = df.drop_duplicates("name").set_index("name")[["fam", "target", "fault", "rep"]]
    n_univ = df.groupby("fam")["service"].nunique().to_dict()
    ok = df[df.reliable.astype(bool) & np.isfinite(df.score)]
    groups = {n: g for n, g in ok.groupby("name")}
    out = []
    for name, m in meta.iterrows():
        services, X, e0 = [], [], []
        g = groups.get(name)
        if g is not None:
            for svc, h in g.groupby("service"):
                s = np.sort(np.minimum(h.score.to_numpy(float), CAP))[::-1]
                top = np.zeros(K)
                k = min(K, len(s))
                top[:k] = np.log1p(s[:k]) / np.log1p(CAP)
                m3 = float(s[:3].mean())
                services.append(str(svc))
                X.append(np.concatenate([top, [np.log1p(m3) / np.log1p(CAP), np.log1p(len(s)) / 6.0]]))
                e0.append(m3)
        out.append({"name": name, "fam": m.fam, "target": str(m.target), "fault": m.fault, "rep": str(m.rep),
                    "services": services, "X": np.array(X).reshape(-1, D), "e0": np.array(e0),
                    "n_univ": int(n_univ[m.fam])})
    return out


def pairs(scens):
    """Exemples supervises : (matrice des candidats, indice de la vraie cause)."""
    res = []
    for s in scens:
        if s["target"] in s["services"] and len(s["services"]) >= 2:
            res.append((s["X"], s["services"].index(s["target"])))
    return res


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def grad(w, data, l2):
    g = np.zeros_like(w)
    for X, t in data:
        p = softmax(X @ w)
        p[t] -= 1.0
        g += X.T @ p
    return g / max(len(data), 1) + l2 * w


def train(data, steps, lr, l2):
    w = np.zeros(D)
    for _ in range(steps):
        w -= lr * grad(w, data, l2)
    return w


def fedavg(clients, rounds, local_steps, lr, l2):
    """FedAvg : chaque client entraine localement, le serveur moyenne les poids."""
    w = np.zeros(D)
    for _ in range(rounds):
        ws, ns = [], []
        for data in clients:
            if not data:
                continue
            wl = w.copy()
            for _ in range(local_steps):
                wl -= lr * grad(wl, data, l2)
            ws.append(wl)
            ns.append(len(data))
        w = np.average(ws, axis=0, weights=ns)
    return w


def rank_of(s, w):
    if s["target"] not in s["services"]:
        return s["n_univ"]
    sc = s["e0"] if w is None else s["X"] @ w
    i = s["services"].index(s["target"])
    return int(1 + (sc > sc[i]).sum() + ((sc == sc[i]).sum() - 1))


def row(protocol, method, s, rank):
    return {"protocol": protocol, "method": method, "fam": s["fam"], "fault": s["fault"], "name": s["name"],
            "rep": s["rep"], "rank": rank}


def summarize(r, by):
    g = r.groupby(by)["rank"]
    t = pd.DataFrame({"n": g.size(), "top1": g.apply(lambda x: (x <= 1).mean()), "top3": g.apply(lambda x: (x <= 3).mean()),
                      "mrr": g.apply(lambda x: (1.0 / x).mean())})
    return t.round(4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(OUT / "column_scores.csv"))
    ap.add_argument("--rounds", type=int, default=40)
    ap.add_argument("--local-steps", type=int, default=15)
    ap.add_argument("--lr", type=float, default=2.0)
    ap.add_argument("--l2", type=float, default=1e-3)
    a = ap.parse_args()
    steps = a.rounds * a.local_steps

    S = build(pd.read_csv(a.csv))
    print(len(S), "scenarios |", {f: sum(s["fam"] == f for s in S) for f in FAMS})
    print(f"echange par client et par tour : {D} parametres (aucune mesure brute) | {a.rounds} tours")
    rows = []

    # Protocole A : repetitions
    for test_rep in ("1", "2", "3"):
        tr = {f: [s for s in S if s["fam"] == f and s["rep"] != test_rep] for f in FAMS}
        te = [s for s in S if s["rep"] == test_rep]
        clients = [pairs(tr[f]) for f in FAMS]
        w_fed = fedavg(clients, a.rounds, a.local_steps, a.lr, a.l2)
        w_cen = train([p for c in clients for p in c], steps, a.lr, a.l2)
        w_loc = {f: train(pairs(tr[f]), steps, a.lr, a.l2) for f in FAMS}
        for s in te:
            rows.append(row("A_repetition", "E0", s, rank_of(s, None)))
            rows.append(row("A_repetition", "local", s, rank_of(s, w_loc[s["fam"]])))
            rows.append(row("A_repetition", "federe", s, rank_of(s, w_fed)))
            rows.append(row("A_repetition", "centralise", s, rank_of(s, w_cen)))
        print(f"pli A (test = repetition {test_rep}) fait", flush=True)

    # Protocole B : systeme jamais vu
    for f in FAMS:
        others = [g for g in FAMS if g != f]
        clients = [pairs([s for s in S if s["fam"] == g]) for g in others]
        w_fed = fedavg(clients, a.rounds, a.local_steps, a.lr, a.l2)
        w_cen = train([p for c in clients for p in c], steps, a.lr, a.l2)
        for s in [x for x in S if x["fam"] == f]:
            rows.append(row("B_nouveau_systeme", "E0", s, rank_of(s, None)))
            rows.append(row("B_nouveau_systeme", "federe", s, rank_of(s, w_fed)))
            rows.append(row("B_nouveau_systeme", "centralise", s, rank_of(s, w_cen)))
        print(f"pli B (systeme laisse de cote = {f}) fait", flush=True)

    r = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    r.to_csv(OUT / "e6_federated_results.csv", index=False)
    summ = summarize(r, ["protocol", "method"])
    summ.to_csv(OUT / "e6_federated_summary.csv")
    order = {"E0": 0, "local": 1, "federe": 2, "centralise": 3}
    print("\n=== Resultats globaux ===")
    print(summ.sort_index(key=lambda ix: ix.map(lambda v: order.get(v, v))).to_string())
    print("\n=== Par systeme ===")
    print(summarize(r, ["protocol", "method", "fam"]).to_string())
    print("\n=== Pannes delay / loss (les plus difficiles) ===")
    print(summarize(r[r.fault.isin(["delay", "loss"])], ["protocol", "method"]).to_string())

    # Ecart federe - E0 (protocole A), bootstrap apparie par scenario
    A = r[r.protocol == "A_repetition"].pivot(index="name", columns="method", values="rank")
    d = ((A["federe"] <= 1).astype(float) - (A["E0"] <= 1).astype(float)).to_numpy()
    rng = np.random.default_rng(0)
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)])
    print(f"\necart de Top-1 federe - E0 (protocole A) : {100 * d.mean():+.2f} points, "
          f"IC 95 % [{100 * np.quantile(bs, 0.025):+.2f} ; {100 * np.quantile(bs, 0.975):+.2f}]")
    print("ecrit :", OUT / "e6_federated_results.csv", "et", OUT / "e6_federated_summary.csv")


if __name__ == "__main__":
    main()
