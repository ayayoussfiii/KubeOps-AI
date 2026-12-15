"""E5 : surveillance en flux sur RCAEval (detection causale + localisation).

Un moniteur ne sait pas quand la panne est injectee : il doit la DETECTER.
Ici chaque scenario est rejoue comme un flux (une mesure par seconde) et le
moniteur n'utilise jamais inject_time.txt (reserve a l'evaluation).

Principe (memes ingredients que E0) :
  1. Reference : les `warm` premieres secondes du flux (mediane + dispersion
     robuste 1.4826*MAD, repli IQR/1.349) pour chaque metrique fiable.
  2. Toutes les `step` secondes : score d'une metrique = |mediane(derniere
     fenetre de `win` s) - mediane reference| / dispersion, plafonne a 100.
     Score d'un service = moyenne de ses 3 meilleurs scores de metriques.
  3. Alerte : le score du pire service depasse un seuil pendant `persist`
     pas consecutifs. Le seuil est calibre PAR SYSTEME sur la periode saine
     des scenarios de repetition 1 uniquement, puis evalue sur les
     repetitions 2 et 3.
  4. A l'alerte : le service au score maximal est le suspect principal.

Lecture seule sur data/external. Ecrit dans experiments/rcaeval/outputs/.

Usage (depuis la racine du depot) :
  python experiments/rcaeval/monitor_rcaeval.py                  # evaluation
  python experiments/rcaeval/monitor_rcaeval.py --replay re2ob_checkoutservice_cpu_2
Choisir les parametres AVANT de regarder le test ; ne les regler que sur
la repetition 1.
"""
import argparse
import pickle
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("experiments/rcaeval/outputs")
FAMS = ("re2ob", "re2ss", "re2tt")
EXCLUDED = {"re2ob_checkoutservice_cpu_2", "re2ob_checkoutservice_mem_2"}
CAP = 100.0
MIN_FINITE = 30
CALIB_REP = "1"


def scenarios(root):
    for fam in FAMS:
        for d in sorted(root.rglob(f"{fam}_*")):
            if d.is_dir() and ".cache" not in d.parts and (d / "metrics.parquet").exists():
                _, tgt, fault, rep = d.name.split("_")
                yield {"name": d.name, "fam": fam, "target": tgt, "fault": fault, "rep": rep, "path": d}


def scenario_series(path, warm, win, step):
    """Scores de service par pas de temps, calcules uniquement avec le passe."""
    m = pd.read_parquet(path / "metrics.parquet")
    t0 = int(float((path / "inject_time.txt").read_text().strip()))
    rel = m["time"].to_numpy().astype("int64") - t0  # t0 sert uniquement a l'axe d'evaluation
    order = np.argsort(rel, kind="stable")
    rel = rel[order]
    cols = [c for c in m.columns if c != "time"]
    v = m[cols].to_numpy(dtype=float, copy=True)[order]
    v[~np.isfinite(v)] = np.nan

    lo = rel[0]
    base = v[(rel >= lo) & (rel < lo + warm)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        med_b = np.nanmedian(base, 0)
        mad = 1.4826 * np.nanmedian(np.abs(base - med_b), 0)
        q75, q25 = np.nanpercentile(base, [75, 25], axis=0)
    disp = np.where(mad > 0, mad, (q75 - q25) / 1.349)
    ok = (np.isfinite(base).sum(0) >= MIN_FINITE) & np.isfinite(disp) & (disp > 0)
    keep = np.flatnonzero(ok)
    if len(keep) == 0:
        return None
    v, med_b, disp = v[:, keep], med_b[keep], disp[keep]
    svc = np.array([cols[i].split("_", 1)[0] for i in keep])
    services = sorted(set(map(str, svc)))
    groups = [np.flatnonzero(svc == s) for s in services]

    times = np.arange(lo + warm + win - 1, rel[-1] + 1, step)
    S = np.full((len(times), len(services)), np.nan)
    need = max(5, win // 3)
    for k, t in enumerate(times):
        a = np.searchsorted(rel, t - win, side="right")
        b = np.searchsorted(rel, t, side="right")
        w = v[a:b]
        if len(w) == 0:
            continue
        cnt = np.isfinite(w).sum(0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            med = np.nanmedian(w, 0)
        sc = np.minimum(np.abs(med - med_b) / disp, CAP)
        sc[cnt < need] = np.nan
        for j, g in enumerate(groups):
            x = sc[g]
            x = x[np.isfinite(x)]
            if len(x):
                S[k, j] = np.sort(x)[::-1][:3].mean()
    return times, services, S


def build_series(root, warm, win, step, use_cache):
    cache = OUT / f"monitor_series_w{warm}_x{win}_s{step}.pkl"
    if use_cache and cache.exists():
        return pickle.load(open(cache, "rb"))
    sc = [s for s in scenarios(root) if s["name"] not in EXCLUDED]
    print(len(sc), "scenarios a rejouer")
    data = {}
    for i, s in enumerate(sc, 1):
        r = scenario_series(s["path"], warm, win, step)
        if r is None:
            print("  ignore (aucune metrique fiable):", s["name"])
            continue
        data[s["name"]] = {k: s[k] for k in ("name", "fam", "target", "fault", "rep")}
        data[s["name"]].update(times=r[0], services=r[1], S=r[2])
        if i % 20 == 0 or i == len(sc):
            print(f"  {i}/{len(sc)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pickle.dump(data, open(cache, "wb"))
    return data


def step_max(S):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanmax(S, 1)


def run_min(x, k):
    """Minimum glissant sur k pas consecutifs, aligne sur le dernier pas."""
    x = np.where(np.isfinite(x), x, -np.inf)
    n = len(x)
    if n < k:
        return np.array([])
    return np.min(np.stack([x[i:n - k + 1 + i] for i in range(k)]), 0)


def calibrate(data, persist, q):
    """Seuil par systeme : quantile q du plus haut seuil qui aurait declenche
    une fausse alerte sur la periode saine (t < 0) des scenarios de calibration."""
    thr = {}
    for fam in FAMS:
        vals = []
        for d in data.values():
            if d["fam"] != fam or d["rep"] != CALIB_REP:
                continue
            r = run_min(step_max(d["S"]), persist)
            te = d["times"][persist - 1:]
            h = r[te < 0]
            h = h[np.isfinite(h)]
            if len(h):
                vals.append(h.max())
        if vals:
            thr[fam] = float(np.quantile(vals, q))
    return thr


def first_alert(d, thr, persist):
    r = run_min(step_max(d["S"]), persist)
    te = d["times"][persist - 1:]
    hit = np.flatnonzero(r >= thr)
    if len(hit) == 0:
        return None
    k = hit[0] + persist - 1
    s = d["S"][k]
    order = np.argsort(-np.where(np.isfinite(s), s, -np.inf), kind="stable")
    return int(te[hit[0]]), [d["services"][i] for i in order[:3]]


def evaluate(data, thr, persist):
    rows = []
    for name, d in data.items():
        if d["fam"] not in thr:
            continue
        row = {k: d[k] for k in ("name", "fam", "fault", "target", "rep")}
        row["split"] = "calibration" if d["rep"] == CALIB_REP else "test"
        row["thr"] = thr[d["fam"]]
        res = first_alert(d, thr[d["fam"]], persist)
        if res is None:
            row.update(alert=False, false_alarm=False, delay=np.nan, top1_ok=np.nan, top3_ok=np.nan, suspects="")
        else:
            t, top = res
            fa = t < 0
            row.update(alert=True, false_alarm=fa, delay=np.nan if fa else t,
                       top1_ok=np.nan if fa else float(top[0] == d["target"]),
                       top3_ok=np.nan if fa else float(d["target"] in top), suspects="|".join(top))
        rows.append(row)
    return pd.DataFrame(rows)


def pct(x):
    return f"{100 * x:.1f}%"


def summarize(df, split):
    x = df[df.split == split]
    if not len(x):
        return
    det = x[x.alert & ~x.false_alarm]
    print(f"\n=== {split} : {len(x)} scenarios ===")
    print(f"fausses alertes (avant l'injection) : {pct(x.false_alarm.mean())}")
    print(f"pannes detectees apres l'injection  : {pct(len(det) / len(x))}")
    if len(det):
        print(f"delai de detection : mediane {det.delay.median():.0f} s | p90 {det.delay.quantile(0.9):.0f} s")
        print(f"a l'alerte : Top-1 {pct(det.top1_ok.mean())} | Top-3 {pct(det.top3_ok.mean())} (sur {len(det)} detectees)")
    g = x.groupby("fault").apply(lambda h: pd.Series({
        "n": len(h),
        "detectee": (h.alert & ~h.false_alarm).mean(),
        "fausse_alerte": h.false_alarm.mean(),
        "delai_med_s": h.loc[h.alert & ~h.false_alarm, "delay"].median(),
        "top1": h.loc[h.alert & ~h.false_alarm, "top1_ok"].mean()}), include_groups=False)
    print(g.round(3).to_string())
    g = x.groupby("fam").apply(lambda h: pd.Series({
        "n": len(h),
        "detectee": (h.alert & ~h.false_alarm).mean(),
        "fausse_alerte": h.false_alarm.mean(),
        "delai_med_s": h.loc[h.alert & ~h.false_alarm, "delay"].median(),
        "top1": h.loc[h.alert & ~h.false_alarm, "top1_ok"].mean()}), include_groups=False)
    print(g.round(3).to_string())


def replay(d, thr, persist, step, speed):
    sm = step_max(d["S"])
    print(f"rejeu de {d['name']} | seuil {thr:.2f} | persistance {persist} pas | vitesse x{speed}")
    streak = 0
    for k, t in enumerate(d["times"]):
        s = sm[k]
        streak = streak + 1 if np.isfinite(s) and s >= thr else 0
        flag = "OK   " if streak == 0 else f"HAUT {streak}/{persist}"
        print(f"t={int(t):+5d}s  score_max={s:7.2f}  {flag}", flush=True)
        if streak >= persist:
            row = d["S"][k]
            order = np.argsort(-np.where(np.isfinite(row), row, -np.inf), kind="stable")
            top = [(d["services"][i], round(float(row[i]), 1)) for i in order[:3]]
            print(f"\n*** ALERTE a t={int(t):+d}s ({'FAUSSE ALERTE, avant injection' if t < 0 else 'apres injection'}) ***")
            print("suspects :", top)
            print("vraie cause :", d["target"], "| faute :", d["fault"])
            return
        time.sleep(step / speed)
    print("\nAucune alerte pendant tout le flux.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/external/RCAEval")
    ap.add_argument("--warm", type=int, default=300, help="secondes de reference")
    ap.add_argument("--win", type=int, default=60, help="fenetre glissante (s)")
    ap.add_argument("--step", type=int, default=10, help="pas d'evaluation (s)")
    ap.add_argument("--persist", type=int, default=3, help="pas consecutifs au-dessus du seuil")
    ap.add_argument("--quantile", type=float, default=0.95, help="quantile de calibration du seuil")
    ap.add_argument("--replay", help="nom d'un scenario a rejouer en direct")
    ap.add_argument("--speed", type=float, default=60.0, help="acceleration du rejeu")
    ap.add_argument("--no-cache", action="store_true")
    a = ap.parse_args()

    data = build_series(Path(a.root), a.warm, a.win, a.step, not a.no_cache)
    thr = calibrate(data, a.persist, a.quantile)
    print("seuils calibres (repetition 1, periode saine) :", {k: round(v, 2) for k, v in thr.items()})

    if a.replay:
        if a.replay not in data:
            raise SystemExit(f"scenario inconnu : {a.replay}")
        d = data[a.replay]
        replay(d, thr[d["fam"]], a.persist, a.step, a.speed)
        return

    df = evaluate(data, thr, a.persist)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "monitor_results.csv", index=False)
    summarize(df, "test")
    summarize(df, "calibration")
    print(f"\nparametres : warm={a.warm} win={a.win} step={a.step} persist={a.persist} q={a.quantile}")
    print("ecrit :", OUT / "monitor_results.csv")


if __name__ == "__main__":
    main()
