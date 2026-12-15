"""Evaluation du moniteur v2 contre la baseline v1. Depuis la racine du depot : python monitor_eval.py

Protocole fixe AVANT de regarder le test :
  - la grille ci-dessous est choisie sur la repetition 1 UNIQUEMENT : on maximise la detection sous un budget
    de fausses alertes de 5 % (FA_BUDGET), puis le Top-1 a l'alerte, sinon on prend la configuration la moins fausse-alarmiste ;
  - les repetitions 2 et 3 sont evaluees une seule fois, avec la configuration retenue ;
  - seuils et calibration conforme viennent de la repetition 1 ; le moniteur n'utilise jamais inject_time.
Ecrit : outputs/monitor_v2_results.csv et outputs/monitor_v2_config.json (lu par app_monitor.py).
"""
import argparse
import itertools
import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from monitoring.monitor_core import (AlertConformal, IncidentEngine, StreamScorer, FAMS, inject_time, load_recording,
                          nonconformity, scenarios, service_matrix)

OUT = Path("experiments/rcaeval/outputs")
WARM, WIN, STEP, PERSIST_CLEAR = 300, 60, 10, (0.5, 3)
GRID = {"floor": (0.0, 0.05), "mode": ("top3", 1, 2, 3), "persist": (2, 3, 5), "q": (0.95, 1.0), "loc": ("top3", "mode")}
BASELINE = {"floor": 0.0, "mode": "top3", "persist": 3, "rank": "last", "q": 0.95, "loc": "top3"}
FA_BUDGET = 0.05
NBOOT, SEED = 10000, 0


def build(root, floor, cache):
    f = OUT / f"monitor2_f{floor}_w{WARM}_x{WIN}_s{STEP}.pkl"
    if cache and f.exists():
        return pickle.load(open(f, "rb"))
    data = {}
    sc = list(scenarios(root))
    print(f"floor={floor} : {len(sc)} scenarios", flush=True)
    for i, s in enumerate(sc, 1):
        cols, T, V = load_recording(s["path"])
        t0, scorer, ts, Zs = inject_time(s["path"]), StreamScorer(cols, WARM, WIN, STEP, floor), [], []
        for t, row in zip(T, V):
            for te, z in scorer.push(int(t), row):
                ts.append(te - t0)
                Zs.append(z)
        if not scorer.ready or not len(scorer.keep) or not ts:
            print("  ignore (aucune metrique fiable):", s["name"])
            continue
        data[s["name"]] = {k: s[k] for k in ("name", "fam", "target", "fault", "rep")}
        data[s["name"]].update(times=np.array(ts), Z=np.array(Zs, np.float32), services=scorer.services,
                               idx=scorer.idx, mask=scorer.mask)
        if i % 20 == 0:
            print(f"  {i}/{len(sc)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pickle.dump(data, open(f, "wb"))
    return data


def S_of(d, mode):
    c = d.setdefault("_S", {})
    if mode not in c:
        c[mode] = service_matrix(d["Z"].astype(float), d["idx"], d["mask"], mode)
    return c[mode]


def row_max(S):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanmax(S, 1)


def run_min(x, k):
    x = np.where(np.isfinite(x), x, -np.inf)
    n = len(x)
    return np.min(np.stack([x[i:n - k + 1 + i] for i in range(k)]), 0) if n >= k else np.array([])


def calibrate(data, mode, persist, q):
    thr = {}
    for fam in FAMS:
        vals = []
        for d in data.values():
            if d["fam"] == fam and d["rep"] == "1":
                r = run_min(row_max(S_of(d, mode)), persist)
                h = r[d["times"][persist - 1:] < 0]
                h = h[np.isfinite(h)]
                if len(h):
                    vals.append(h.max())
        if vals:
            t = float(np.quantile(vals, q))
            thr[fam] = float(np.nextafter(t, np.inf)) if q >= 1.0 else t
    return thr


def evaluate(data, cfg, thr, only_rep1=False, full=False):
    rows, extra = [], {}
    for name, d in data.items():
        if d["fam"] not in thr or (only_rep1 and d["rep"] != "1"):
            continue
        det, S3 = row_max(S_of(d, cfg["mode"])), S_of(d, cfg["mode"] if cfg["loc"] == "mode" else "top3")
        eng = IncidentEngine(thr[d["fam"]], cfg["persist"], *PERSIST_CLEAR, rank_mode=cfg.get("rank", "mean"))
        alerts, resolved = [], 0
        for k, t in enumerate(d["times"]):
            for ev in eng.update(t, det[k], S3[k], d["services"]):
                alerts += [ev] if ev["type"] == "alert" else []
                resolved += ev["type"] == "resolved"
            if alerts and not full:
                break
        row = {k: d[k] for k in ("name", "fam", "fault", "target", "rep")}
        row.update(split="calibration" if d["rep"] == "1" else "test", thr=thr[d["fam"]], alert=bool(alerts),
                   false_alarm=False, delay=np.nan, top1_ok=np.nan, top3_ok=np.nan, suspects="")
        if alerts:
            ev = alerts[0]
            top = [s for s, _ in ev["ranking"][:3]]
            fa = ev["t"] < 0
            row.update(false_alarm=fa, delay=np.nan if fa else ev["t"], suspects="|".join(top),
                       top1_ok=np.nan if fa else float(top[:1] == [d["target"]]),
                       top3_ok=np.nan if fa else float(d["target"] in top))
            extra[name] = (d["services"], ev["vec"])
        if full:
            raw = run_min(det, cfg["persist"]) >= thr[d["fam"]]
            row.update(raw_crossings=int(raw[0]) + int((raw[1:] & ~raw[:-1]).sum()) if len(raw) else 0,
                       incidents=len(alerts), resolved=resolved)
        rows.append(row)
    return pd.DataFrame(rows), extra


def summ(x):
    det = x[x.alert & ~x.false_alarm]
    return {"n": len(x), "false_alarm": float(x.false_alarm.mean()), "detected": len(det) / max(len(x), 1),
            "delay_med": float(det.delay.median()), "delay_p90": float(det.delay.quantile(0.9)),
            "top1": float(det.top1_ok.mean()), "top3": float(det.top3_ok.mean()), "n_det": len(det)}


def pct(v):
    return "n/d" if not np.isfinite(v) else f"{100 * v:.1f}%"


def boot(a, b, col_a, col_b):
    j = a[["name", "fam", "target", "fault"]].assign(d=b[col_b].astype(int).to_numpy() - a[col_a].astype(int).to_numpy())
    g = j.groupby(["fam", "target", "fault"])["d"].agg(["sum", "size"])
    idx = np.random.default_rng(SEED).integers(0, len(g), (NBOOT, len(g)))
    v = g["sum"].to_numpy()[idx].sum(1) / g["size"].to_numpy()[idx].sum(1)
    return 100 * j.d.mean(), 100 * np.percentile(v, 2.5), 100 * np.percentile(v, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/external/RCAEval")
    ap.add_argument("--no-cache", action="store_true")
    a = ap.parse_args()
    D = {f: build(a.root, f, not a.no_cache) for f in GRID["floor"]}

    # 1. baseline v1 (doit retrouver les chiffres de monitor_rcaeval.py)
    D0 = D[BASELINE["floor"]]
    thr0 = calibrate(D0, BASELINE["mode"], BASELINE["persist"], BASELINE["q"])
    base, _ = evaluate(D0, BASELINE, thr0, full=True)
    print("seuils baseline :", {k: round(v, 2) for k, v in thr0.items()})
    s = summ(base[base.split == "test"])
    print(f"controle baseline (test) : fausses alertes {pct(s['false_alarm'])} | detectees {pct(s['detected'])} | "
          f"Top-1 {pct(s['top1'])}  [monitor_rcaeval.py donnait 11.2% / 78.7% / 86.4% sur RCAEval]")

    # 2. grille, repetition 1 uniquement
    res = []
    for floor, mode, persist, q, loc in itertools.product(*GRID.values()):
        cfg = {"floor": floor, "mode": mode, "persist": persist, "q": q, "loc": loc, "rank": "mean"}
        thr = calibrate(D[floor], mode, persist, q)
        r, _ = evaluate(D[floor], cfg, thr, only_rep1=True)
        m = summ(r)
        res.append({**cfg, "detecte": m["detected"], "fausse_alerte": m["false_alarm"], "delai_med": m["delay_med"], "top1": m["top1"],
                    "ok": m["false_alarm"] <= FA_BUDGET})
    g = pd.DataFrame(res).assign(_k=lambda x: x["mode"].map(lambda v: 9 if v == "top3" else v))
    feasible = g[g.ok] if g.ok.any() else g[g.fausse_alerte == g.fausse_alerte.min()]
    feasible = feasible.fillna({"top1": -1}).sort_values(["detecte", "top1", "delai_med", "_k", "persist"],
                                                            ascending=[False, False, True, True, True])
    print(f"\n=== grille (repetition 1 uniquement) : {int(g.ok.sum())}/{len(g)} configurations sous le budget de "
          f"{100 * FA_BUDGET:.0f}% de fausses alertes, 8 meilleures ===")
    print(feasible.drop(columns=["_k", "rank", "ok"]).head(8).round(3).to_string(index=False))
    best = feasible.iloc[0]
    cfg = {"floor": float(best.floor), "mode": best["mode"] if best["mode"] == "top3" else int(best["mode"]),
           "persist": int(best.persist), "q": float(best.q), "loc": best["loc"], "rank": "mean"}
    print("\nconfiguration retenue :", cfg)

    # 3. v2 sur toutes les repetitions
    thr = calibrate(D[cfg["floor"]], cfg["mode"], cfg["persist"], cfg["q"])
    v2, extra = evaluate(D[cfg["floor"]], cfg, thr, full=True)
    print("seuils v2 :", {k: round(v, 2) for k, v in thr.items()})
    t1, t2 = base[base.split == "test"].reset_index(drop=True), v2[v2.split == "test"].reset_index(drop=True)
    s1, s2 = summ(t1), summ(t2)
    print(f"\n=== test (repetitions 2 et 3) : {len(t2)} scenarios ===")
    print(f"{'':34s}{'baseline v1':>14s}{'moniteur v2':>14s}")
    for label, k, f in [("fausses alertes", "false_alarm", pct), ("pannes detectees", "detected", pct),
                        ("delai median (s)", "delay_med", lambda v: f"{v:.0f}"), ("delai p90 (s)", "delay_p90", lambda v: f"{v:.0f}"),
                        ("Top-1 a l'alerte", "top1", pct), ("Top-3 a l'alerte", "top3", pct)]:
        print(f"{label:34s}{f(s1[k]):>14s}{f(s2[k]):>14s}")
    t1["det"], t2["det"] = t1.alert & ~t1.false_alarm, t2.alert & ~t2.false_alarm
    for label, col in [("fausses alertes", "false_alarm"), ("pannes detectees", "det")]:
        d, lo, hi = boot(t1, t2, col, col)
        print(f"ecart v2 - v1, {label} : {d:+.1f} pts, IC95% par groupe [{lo:+.1f} ; {hi:+.1f}]")
    print("\npar type de panne (detectees v1 -> v2, fausses alertes v1 -> v2) :")
    for f, h in t2.groupby("fault"):
        h1 = t1[t1.fault == f]
        print(f"  {f:8s} {pct(h1.det.mean())} -> {pct(h.det.mean())} | {pct(h1.false_alarm.mean())} -> {pct(h.false_alarm.mean())}")
    print(f"\nalertes brutes (franchissements de seuil) : {int(t2.raw_crossings.sum())} -> incidents apres hysteresis : "
          f"{int(t2.incidents.sum())} sur {len(t2)} scenarios")

    # 4. prediction conforme a l'alerte, calibree sur la repetition 1
    cal = []
    for _, r in v2[(v2.split == "calibration") & v2.alert & ~v2.false_alarm].iterrows():
        svc, vec = extra[r["name"]]
        cal.append(float(nonconformity(vec)[svc.index(r.target)]) if r.target in svc else 1.0)
    conf, rep = AlertConformal(cal), {}
    print(f"\n=== ensemble conforme a l'alerte (calibre sur {len(cal)} alertes de la repetition 1) ===")
    det_t = t2[t2.det]
    for alpha in (0.10, 0.05, 0.01):
        cov, size = [], []
        for _, r in det_t.iterrows():
            svc, vec = extra[r["name"]]
            p = conf.predict(svc, vec, alpha)
            cov.append(r.target in p)
            size.append(len(p))
        cov, size = np.array(cov), np.array(size)
        rep[str(alpha)] = {"coverage": float(cov.mean()), "size": float(size.mean()), "single": float((size == 1).mean()),
                           "correct_single": float(cov[size == 1].mean()) if (size == 1).any() else float("nan")}
        print(f"cible {100 * (1 - alpha):.0f}% : couverture {pct(cov.mean())} | taille moyenne {size.mean():.2f} | "
              f"un seul suspect {pct((size == 1).mean())} (correct {pct(rep[str(alpha)]['correct_single'])})")
    print("(calibration et test partagent les memes couples service/panne : couverture probablement optimiste)")

    OUT.mkdir(parents=True, exist_ok=True)
    out = pd.concat([base.assign(version="v1"), v2.assign(version="v2")])
    out.to_csv(OUT / "monitor_v2_results.csv", index=False)
    (OUT / "monitor_v2_config.json").write_text(json.dumps({
        "warm": WARM, "win": WIN, "step": STEP, "q": cfg["q"], "fa_budget": FA_BUDGET, "floor": cfg["floor"], "mode": cfg["mode"], "loc": cfg["loc"],
        "persist": cfg["persist"], "clear_ratio": PERSIST_CLEAR[0], "clear_steps": PERSIST_CLEAR[1], "thr": thr,
        "cal_nc": cal, "conformal_test": rep, "test_v1": s1, "test_v2": s2,
        "raw_crossings": int(t2.raw_crossings.sum()), "incidents": int(t2.incidents.sum())}, indent=2))
    print("\necrit :", OUT / "monitor_v2_results.csv", "et", OUT / "monitor_v2_config.json")


if __name__ == "__main__":
    main()
