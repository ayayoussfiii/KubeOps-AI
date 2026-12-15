"""Surveillance en flux de KubeOps-AI : meme code en direct et en evaluation.

  StreamScorer    echantillons (1 par seconde) -> score par metrique ; reference apprise
                  sur les `warm` premieres secondes, jamais sur la suite du flux
  service_matrix  scores de metriques -> scores de services
  IncidentEngine  normal -> en attente -> incident -> resolu : UNE alerte par incident
  AlertConformal  ensemble de suspects calibre sur des alertes passees
Sources : rejeu d'un enregistrement RCAEval, ou Prometheus :
  python monitor_core.py --prometheus http://localhost:9090 --queries requetes.json --thr 35
"""
import argparse
import json
import math
import os
import time
import urllib.parse
import urllib.request
import warnings
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

CAP, MIN_FINITE = 100.0, 30
FAMS = ("re2ob", "re2ss", "re2tt")
EXCLUDED = {"re2ob_checkoutservice_cpu_2", "re2ob_checkoutservice_mem_2"}
JOURNAL = Path("results/monitoring/alerts.jsonl")


def service_of(col):
    return col.split("_", 1)[0]


def category_of(col):
    return col.split("_", 1)[1] if "_" in col else col


def pad_groups(groups):
    width = max(len(g) for g in groups)
    idx, mask = np.zeros((len(groups), width), int), np.zeros((len(groups), width), bool)
    for j, g in enumerate(groups):
        idx[j, :len(g)], mask[j, :len(g)] = g, True
    return idx, mask


def service_matrix(Z, idx, mask, mode):
    """Z : (pas, metriques). mode 'top3' = moyenne des 3 meilleures metriques du service ;
    entier k = k-ieme meilleure metrique (k=2 : il faut au moins deux metriques anormales)."""
    X = Z[:, idx]
    X = np.where(mask[None] & np.isfinite(X), X, -np.inf)
    X = -np.sort(-X, axis=2)
    fin = np.isfinite(X)
    count = fin.sum(2)
    if mode == "top3":
        f3 = fin[:, :, :3]
        out = np.where(f3, X[:, :, :3], 0).sum(2) / np.maximum(f3.sum(2), 1)
    else:
        pos = np.clip(np.minimum(mode, count) - 1, 0, None)
        out = np.take_along_axis(X, pos[:, :, None], 2)[:, :, 0]
    return np.where(count > 0, out, np.nan)


class StreamScorer:
    def __init__(self, columns, warm=300, win=60, step=10, floor_rel=0.0):
        self.cols, self.warm, self.win, self.step, self.floor = list(columns), warm, win, step, floor_rel
        self.need = max(5, win // 3)
        self.buf, self.base = deque(), []
        self.t0 = self.next_eval = None
        self.ready = False
        self.keep, self.kept_cols, self.services = np.array([], int), [], []

    def _freeze(self):
        base = np.array(self.base, float)
        self.base = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            med = np.nanmedian(base, 0)
            mad = 1.4826 * np.nanmedian(np.abs(base - med), 0)
            q75, q25 = np.nanpercentile(base, [75, 25], axis=0)
        disp = np.where(mad > 0, mad, (q75 - q25) / 1.349)
        ok = (np.isfinite(base).sum(0) >= MIN_FINITE) & np.isfinite(disp) & (disp > 0)
        self.keep = np.flatnonzero(ok)
        self.med = med[self.keep]
        self.disp = np.maximum(disp[self.keep], self.floor * np.abs(self.med))
        self.kept_cols = [self.cols[i] for i in self.keep]
        svc = np.array([service_of(c) for c in self.kept_cols])
        self.services = sorted(set(svc.tolist()))
        if self.services:
            self.idx, self.mask = pad_groups([np.flatnonzero(svc == s) for s in self.services])

    def _score(self, te):
        z = np.full(len(self.keep), np.nan)
        w = [r for ts, r in self.buf if te - self.win < ts <= te]
        if w and len(self.keep):
            W = np.array(w)[:, self.keep]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                med = np.nanmedian(W, 0)
            z = np.minimum(np.abs(med - self.med) / self.disp, CAP)
            z[np.isfinite(W).sum(0) < self.need] = np.nan
        return z

    def push(self, t, row):
        """Un echantillon. Retourne [(t_evaluation, z)] : un element tous les `step` secondes."""
        row = np.asarray(row, float).copy()
        row[~np.isfinite(row)] = np.nan
        if self.t0 is None:
            self.t0 = t
        out = []
        if not self.ready:
            self.buf.append((t, row))
            if t < self.t0 + self.warm:
                self.base.append(row)
                return out
            self._freeze()
            self.ready, self.next_eval = True, self.t0 + self.warm + self.win - 1
        else:
            self.buf.append((t, row))
        while t >= self.next_eval:
            out.append((self.next_eval, self._score(self.next_eval)))
            self.next_eval += self.step
        while self.buf and self.buf[0][0] <= t - self.win - self.step:
            self.buf.popleft()
        return out

    def vector(self, z, mode):
        return service_matrix(z[None], self.idx, self.mask, mode)[0]

    def evidence(self, z, service, n=5):
        pairs = [(c, float(v)) for c, v in zip(self.kept_cols, z) if service_of(c) == service and np.isfinite(v)]
        return sorted(pairs, key=lambda p: -p[1])[:n]


class IncidentEngine:
    """Une alerte par incident : l'incident reste ouvert tant que le score ne redescend pas
    sous clear_ratio * seuil pendant clear_steps pas (hysteresis)."""

    def __init__(self, thr, persist=3, clear_ratio=0.5, clear_steps=3, rank_mode="mean"):
        self.thr, self.persist, self.clear_ratio, self.clear_steps = thr, persist, clear_ratio, clear_steps
        self.rank_mode = rank_mode
        self.state, self.streak, self.calm, self.top, self.t_alert = "normal", 0, 0, None, None
        self.recent = deque(maxlen=persist)

    def rank(self, services):
        M = np.array(self.recent, float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            v = np.nanmean(M, 0) if self.rank_mode == "mean" else M[-1]
        order = np.argsort(-np.where(np.isfinite(v), v, -np.inf), kind="stable")
        return [(services[i], float(v[i])) for i in order if np.isfinite(v[i])], v

    def update(self, t, det, loc, services):
        """det : score de detection ; loc : score de localisation par service."""
        self.recent.append(np.asarray(loc, float))
        hi = bool(np.isfinite(det) and det >= self.thr)
        events = []
        if self.state != "incident":
            self.streak = self.streak + 1 if hi else 0
            if self.streak >= self.persist:
                self.state, self.calm, self.t_alert = "incident", 0, t
                ranking, vec = self.rank(services)
                self.top = ranking[0][0] if ranking else None
                events.append({"type": "alert", "t": t, "ranking": ranking, "vec": vec.tolist(),
                               "services": list(services)})
            else:
                self.state = "pending" if self.streak else "normal"
                if self.streak:
                    events.append({"type": "pending", "t": t, "streak": self.streak})
            return events
        ranking, _ = self.rank(services)
        if ranking and ranking[0][0] != self.top:
            events.append({"type": "suspect_change", "t": t, "old": self.top, "new": ranking[0][0]})
            self.top = ranking[0][0]
        calm = (not np.isfinite(det)) or det < self.clear_ratio * self.thr
        self.calm = self.calm + 1 if calm else 0
        if self.calm >= self.clear_steps:
            events.append({"type": "resolved", "t": t, "duration": t - self.t_alert})
            self.state, self.streak = "normal", 0
        return events


def nonconformity(vec):
    s = np.clip(np.nan_to_num(np.asarray(vec, float), nan=0.0), 0, None)
    return 1 - s / s.max() if s.max() > 0 else np.ones(len(s))


class AlertConformal:
    """Ensemble de suspects a l'alerte. Calibre sur des alertes passees dont la cause est connue."""

    def __init__(self, cal):
        self.cal = np.sort(np.asarray(cal, float))

    def quantile(self, alpha):
        n = len(self.cal)
        k = math.ceil((n + 1) * (1 - alpha))
        return float(self.cal[k - 1]) if 0 < k <= n else math.inf

    def predict(self, services, vec, alpha):
        nc, q = nonconformity(vec), self.quantile(alpha)
        return [services[i] for i in np.argsort(nc, kind="stable") if nc[i] <= q]


def scenarios(root):
    for fam in FAMS:
        for d in sorted(Path(root).rglob(f"{fam}_*")):
            if d.is_dir() and ".cache" not in d.parts and (d / "metrics.parquet").exists() and d.name not in EXCLUDED:
                _, tgt, fault, rep = d.name.split("_")
                yield {"name": d.name, "fam": fam, "target": tgt, "fault": fault, "rep": rep, "path": d}


def load_recording(path):
    m = pd.read_parquet(Path(path) / "metrics.parquet")
    t = m["time"].to_numpy().astype("int64")
    order = np.argsort(t, kind="stable")
    cols = [c for c in m.columns if c != "time"]
    return cols, t[order], m[cols].to_numpy(dtype=float, copy=True)[order]


def inject_time(path):
    """Reserve a l'affichage et a l'evaluation : le moniteur ne l'utilise jamais."""
    return int(float((Path(path) / "inject_time.txt").read_text().strip()))


def journal_append(record):
    JOURNAL.parent.mkdir(parents=True, exist_ok=True)
    record = {"ts": datetime.now().isoformat(timespec="seconds"), **record}
    with open(JOURNAL, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    return record


def journal_read():
    if not JOURNAL.exists():
        return []
    return [json.loads(x) for x in JOURNAL.read_text(encoding="utf-8").splitlines() if x.strip()]


def notify(record):
    """Webhook optionnel (KUBEOPS_WEBHOOK_URL) : Slack, Teams, n8n... Retourne un texte d'etat."""
    url = os.environ.get("KUBEOPS_WEBHOOK_URL")
    if not url:
        return None
    body = json.dumps({"text": f"KubeOps-AI : alerte {record.get('scenario')} - suspects {record.get('suspects')}",
                       "record": record}, default=str).encode()
    try:
        urllib.request.urlopen(urllib.request.Request(url, body, {"Content-Type": "application/json"}), timeout=5)
        return "webhook envoye"
    except Exception as exc:
        return f"webhook en echec : {exc}"


def prometheus_samples(url, queries, interval=1.0, limit=None):
    """queries : {"service_categorie": "requete PromQL"}. Un echantillon par intervalle."""
    names, i = list(queries), 0
    while limit is None or i < limit:
        start, row = time.time(), []
        for name in names:
            try:
                u = f"{url.rstrip('/')}/api/v1/query?query={urllib.parse.quote(queries[name])}"
                with urllib.request.urlopen(u, timeout=5) as r:
                    res = json.load(r)["data"]["result"]
                row.append(float(res[0]["value"][1]) if res else np.nan)
            except Exception:
                row.append(np.nan)
        yield int(start), names, row
        i += 1
        time.sleep(max(0.0, interval - (time.time() - start)))


def watch_prometheus(url, queries, thr, persist=3, warm=300, win=60, step=10, floor=0.0, mode=3,
                     interval=1.0, limit=None, out=print):
    scorer, engine = StreamScorer(list(queries), warm, win, step, floor), IncidentEngine(thr, persist)
    for t, _, row in prometheus_samples(url, queries, interval, limit):
        for te, z in scorer.push(t, row):
            if not scorer.services:
                out("aucune metrique exploitable dans la reference")
                return
            dv, loc = scorer.vector(z, mode), scorer.vector(z, "top3")
            det = float(np.nanmax(dv)) if np.isfinite(dv).any() else np.nan
            for ev in engine.update(te, det, loc, scorer.services):
                if ev["type"] == "alert":
                    out(f"ALERTE {datetime.fromtimestamp(te):%H:%M:%S} suspects {ev['ranking'][:3]}")
                    notify(journal_append({"type": "alert", "scenario": url, "suspects": [s for s, _ in ev["ranking"][:3]]}))
                elif ev["type"] in ("suspect_change", "resolved"):
                    out(f"{ev['type']} {ev}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prometheus")
    ap.add_argument("--queries", help="JSON {service_categorie: requete PromQL}")
    ap.add_argument("--thr", type=float, required=True)
    ap.add_argument("--persist", type=int, default=3)
    ap.add_argument("--mode", default="top3", help="top3 ou k (k-ieme meilleure metrique)")
    a = ap.parse_args()
    queries = json.loads(Path(a.queries).read_text(encoding="utf-8"))
    watch_prometheus(a.prometheus, queries, a.thr, a.persist, mode="top3" if a.mode == "top3" else int(a.mode))


if __name__ == "__main__":
    main()
