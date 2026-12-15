"""KubeOps-AI : surveillance en direct, diagnostic automatique a l'alerte, historique. python app_monitor.py

Il faut avoir lance `python monitor_eval.py` (calibre les seuils et ecrit monitor_v2_config.json).
Rejeu d'un enregistrement RCAEval a la vitesse choisie : le moniteur ne voit que le flux, jamais l'heure d'injection.
Rien n'est applique a un cluster : l'humain valide, la decision est journalisee.
"""
import html
import json
import os
import time
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd

from ui import app_rcaeval as A
from ui.theme_kubeops import THEME, CSS
from ui.home_view import build_home, HOME_CSS
from ui import app_rcaeval_v7 as V
from kubeops import agents, patch
from monitoring.monitor_core import (AlertConformal, IncidentEngine, StreamScorer, category_of, inject_time, journal_append,
                          journal_read, load_recording, notify, scenarios, service_of)

OUT = Path("experiments/rcaeval/outputs")
if not (OUT / "monitor_v2_config.json").exists():
    raise SystemExit("Lancez d'abord : python monitor_eval.py")
CFG = json.loads((OUT / "monitor_v2_config.json").read_text(encoding="utf-8"))
CONF = AlertConformal(CFG["cal_nc"])
SCEN = {s["name"]: s for s in scenarios("data/external/RCAEval")}
LEVELS = A.LEVELS
DOT = {"info": "#64748b", "pending": "#d97706", "alert": "#dc2626", "change": "#7c3aed", "ok": "#16a34a"}
BADGE = {"learn": ("Apprentissage de la référence", "#64748b"), "normal": ("Normal", "#16a34a"),
         "pending": ("Dépassement en cours", "#d97706"), "incident": ("INCIDENT", "#dc2626"),
         "resolved": ("Incident résolu", "#16a34a")}


def pct(v):
    return "Non disponible" if v is None or not np.isfinite(v) else f"{100 * v:.1f} %"


def chart_svg(c):
    W, H, L, R, T, B = 920, 300, 48, 16, 28, 34
    xmin, xmax = c["xmin"], c["xmax"]
    X = lambda x: L + (x - xmin) / (xmax - xmin) * (W - L - R)
    Y = lambda y: T + (1 - max(0.0, min(float(y), 100.0)) / 100) * (H - T - B)
    s = [f'<svg viewBox="0 0 {W} {H}" width="100%" style="max-width:{W}px;background:#fff;border:1px solid #e2e8f0;'
         f'border-radius:10px;font-family:sans-serif"><text x="{L}" y="18" font-size="13" font-weight="600" fill="#0f172a">'
         f'Score d\'anomalie maximal des services (0 à 100)</text>']
    for g in (0, 25, 50, 75, 100):
        s.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(g):.0f}" y2="{Y(g):.0f}" stroke="#e2e8f0"/>'
                 f'<text x="{L - 6}" y="{Y(g) + 4:.0f}" text-anchor="end" font-size="11" fill="#64748b">{g}</text>')
    x = int(np.ceil(xmin / 100) * 100)
    while x <= xmax:
        s.append(f'<line x1="{X(x):.0f}" x2="{X(x):.0f}" y1="{T}" y2="{H - B}" stroke="#f1f5f9"/>'
                 f'<text x="{X(x):.0f}" y="{H - B + 16}" text-anchor="middle" font-size="11" fill="#64748b">{x} s</text>')
        x += 100
    pts, seg = [], ""
    for xv, yv in zip(c["xs"], c["ys"]):
        if yv is None or not np.isfinite(yv):
            seg = ""
            continue
        pts.append(f'{"L" if seg else "M"}{X(xv):.1f} {Y(yv):.1f}')
        seg = "x"
    if pts:
        s.append(f'<path d="{" ".join(pts)}" fill="none" stroke="#0369a1" stroke-width="2"/>')
    for val, color, dash, label, pos, anchor in [(c["thr"], "#ea580c", "6 4", f"seuil d'alerte {c['thr']:.1f}", W - R - 4, "end"),
                                                 (c["clear"], "#64748b", "2 4", "seuil de clôture", L + 6, "start")]:
        s.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(val):.0f}" y2="{Y(val):.0f}" stroke="{color}" stroke-dasharray="{dash}"/>'
                 f'<text x="{pos}" y="{Y(val) - 5:.0f}" text-anchor="{anchor}" font-size="11" fill="{color}">{label}</text>')
    if c["injected"]:
        s.append(f'<line x1="{X(0):.0f}" x2="{X(0):.0f}" y1="{T}" y2="{H - B}" stroke="#0f172a" stroke-dasharray="3 3"/>'
                 f'<text x="{X(0) - 5:.0f}" y="{T + 12}" text-anchor="end" font-size="11" fill="#0f172a">injection réelle (connue en rejeu seulement)</text>')
    if c["alert_t"] is not None:
        s.append(f'<line x1="{X(c["alert_t"]):.0f}" x2="{X(c["alert_t"]):.0f}" y1="{T}" y2="{H - B}" stroke="#dc2626" stroke-width="2"/>'
                 f'<text x="{X(c["alert_t"]) + 5:.0f}" y="{T + 28}" font-size="11" font-weight="600" fill="#dc2626">'
                 f'alerte à {c["alert_t"]:+d} s</text>')
    return "".join(s) + "</svg>"


def status_html(c):
    label, color = BADGE[c["state"]]
    extra = f' {c["streak"]}/{CFG["persist"]}' if c["state"] == "pending" else ""
    t = f' · t = {c["t"]:+d} s' if c["t"] is not None else ""
    return (f'<div style="display:flex;gap:14px;align-items:center;flex-wrap:wrap"><span style="background:{color};color:#fff;'
            f'padding:6px 16px;border-radius:999px;font-weight:700">{label}{extra}</span>'
            f'<span style="color:#475569">{html.escape(c["msg"])}{t}</span></div>')


def services_html(c):
    if not c["top"]:
        return "<p style='color:#64748b'>En attente des premiers scores.</p>"
    rows = ""
    for name, v in c["top"]:
        hot = name in c["pset"]
        rows += (f'<div style="display:grid;grid-template-columns:150px 1fr 54px;gap:8px;align-items:center;margin:4px 0">'
                 f'<span style="font-size:13px;{"font-weight:700;color:#c2410c" if hot else ""}">{html.escape(name)}</span>'
                 f'<div style="background:#f1f5f9;border-radius:4px;height:14px"><div style="width:{min(v, 100):.0f}%;height:14px;'
                 f'border-radius:4px;background:{"#f97316" if hot else "#94a3b8"}"></div></div><span style="font-size:12px">{v:.1f}</span></div>')
    return rows + "<p style='font-size:12px;color:#64748b'>Orange : dans l'ensemble conforme de l'alerte.</p>"


def feed_html(c):
    if not c["feed"]:
        return "<p style='color:#64748b'>Aucun événement.</p>"
    return "".join(f'<div style="margin:4px 0;font-size:13px"><span style="color:{DOT[k]}">●</span> '
                   f'<b>{t:+d} s</b> {html.escape(m)}</div>' for k, t, m in reversed(c["feed"][-14:]))


def alert_html(info):
    if not info:
        return ""
    ev = "".join(f"<li><code>{html.escape(m)}</code> : {v:.1f}</li>" for m, v in info["evidence"])
    warn = ("<p style='color:#b45309'><b>Alerte portée par une seule métrique</b> : à confirmer avant d'agir.</p>"
            if info["breadth"] <= 1 else "")
    return (f"<div style='border:2px solid #dc2626;border-radius:12px;padding:14px 18px;background:#fef2f2'>"
            f"<h3 style='margin:0 0 6px'>Alerte : {html.escape(info['decision'])}</h3>"
            f"<p style='margin:4px 0'>Niveau conforme {html.escape(info['level'])} : "
            f"<b>{html.escape(', '.join(info['pset']) or 'aucun service ne passe le seuil')}</b></p>"
            f"<p style='margin:4px 0'>Preuves ({html.escape(info['top'])}) : métriques les plus anormales, en écarts robustes</p>"
            f"<ul style='margin:4px 0'>{ev}</ul><p style='margin:4px 0'>Métriques au-dessus de 10 : {info['breadth']} "
            f"(information, pas un seuil de décision)</p>{warn}"
            f"<p style='margin:4px 0;color:#475569'>{html.escape(info['sent'] or 'Webhook non configuré (KUBEOPS_WEBHOOK_URL).')}"
            f" · Validation humaine requise avant toute action.</p></div>")


def handle_alert(name, fam, sc, z, ev, level, use_llm, t_rel):
    pset = CONF.predict(ev["services"], ev["vec"], LEVELS[level])
    ranking = ev["ranking"]
    features = {}
    for col, v in zip(sc.kept_cols, z):
        if np.isfinite(v):
            d = features.setdefault(service_of(col), {})
            d[category_of(col)] = max(d.get(category_of(col), 0.0), float(v))
    patch.NODES = agents.NODES = A.UNIV.get(fam, sc.services)
    model = A.ollama_model() if use_llm else None
    os.environ["KUBEOPS_LLM"] = "api" if model else "template"
    if model:
        os.environ.update(KUBEOPS_MODEL=model, KUBEOPS_API_URL=A.OLLAMA + "/v1")
    state = A.APP.invoke({"incident_id": name, "best": ranking[0][0], "prediction_set": pset, "features": features})
    rem, review = state["remediation"], state["review"]
    decision = ("escalade vers un humain" if len(pset) != 1 else
                "patch proposé" if review.get("patch_valid") else "diagnostic sans patch")
    shown = pset or [s for s, _ in ranking[:3]]
    pdf = A.build_pdf(name, level, shown, dict(ranking), A.call_edges(name), rem, review)
    top = ranking[0][0]
    ev_list = sc.evidence(z, top)
    rec = journal_append({"type": "alert", "scenario": name, "t_rel": t_rel, "level": level, "suspects": pset,
                          "decision": decision, "pdf": pdf})
    sent = notify(rec)
    return {"pset": pset, "rem": rem, "review": review, "pdf": pdf, "decision": decision, "level": level, "top": top,
            "evidence": ev_list, "breadth": sum(v >= 10 for _, v in ev_list), "sent": sent,
            "cur": {"name": name, "ts": rec["ts"], "suspects": pset}}


def live(name, speed, level, use_llm):
    s = SCEN[name]
    fam, thr = s["fam"], CFG["thr"].get(s["fam"])
    keep = gr.update()
    if thr is None:
        yield ("<b>Aucun seuil calibré pour ce système : relancez monitor_eval.py.</b>", "", "", "", "", keep, keep, keep, None)
        return
    cols, T, V = load_recording(s["path"])
    t0 = inject_time(s["path"])  # uniquement pour l'axe et le marqueur d'injection
    sc = StreamScorer(cols, CFG["warm"], CFG["win"], CFG["step"], CFG["floor"])
    eng = IncidentEngine(thr, CFG["persist"], CFG["clear_ratio"], CFG["clear_steps"], rank_mode="mean")
    c = {"thr": thr, "clear": thr * CFG["clear_ratio"], "xs": [], "ys": [], "alert_t": None, "injected": False,
         "state": "learn", "streak": 0, "t": None, "msg": f"référence apprise sur les {CFG['warm']} premières secondes",
         "top": [], "pset": [], "feed": [("info", int(T[0] - t0), f"Flux ouvert : {len(cols)} métriques")],
         "xmin": int(T[0] - t0 + CFG["warm"] + CFG["win"] - 1), "xmax": int(T[-1] - t0)}
    info, cur = None, None
    out = lambda *extra: (status_html(c), chart_svg(c), services_html(c), feed_html(c), alert_html(info), *extra)
    yield out(keep, keep, keep, cur)
    for ti, row in zip(T, V):
        for te, z in sc.push(int(ti), row):
            tr = int(te - t0)
            dv, loc = sc.vector(z, CFG["mode"]), sc.vector(z, CFG["mode"] if CFG["loc"] == "mode" else "top3")
            det = float(np.nanmax(dv)) if np.isfinite(dv).any() else float("nan")
            c["xs"].append(tr)
            c["ys"].append(det)
            c["t"], c["injected"] = tr, tr >= 0
            order = np.argsort(-np.where(np.isfinite(loc), loc, -np.inf))[:8]
            c["top"] = [(sc.services[i], float(loc[i])) for i in order if np.isfinite(loc[i])]
            c["msg"] = f"score {det:.1f}" if np.isfinite(det) else "pas assez de mesures"
            for ev in eng.update(te, det, loc, sc.services):
                if ev["type"] == "pending":
                    c["state"], c["streak"] = "pending", ev["streak"]
                    c["feed"].append(("pending", tr, f"score au-dessus du seuil ({ev['streak']}/{CFG['persist']})"))
                elif ev["type"] == "alert":
                    c["state"], c["alert_t"] = "incident", tr
                    c["feed"].append(("alert", tr, f"ALERTE : suspect principal {ev['ranking'][0][0]}"))
                    c["msg"] = "diagnostic des agents en cours..."
                    yield out(keep, keep, keep, cur)
                    info = handle_alert(name, fam, sc, z, ev, level, use_llm, tr)
                    cur, c["pset"] = info["cur"], info["pset"]
                    c["feed"].append(("ok", tr, f"Décision de la chaîne : {info['decision']}"))
                    c["msg"] = "incident ouvert, validation humaine requise"
                    yield out(info["rem"], info["review"], info["pdf"], cur)
                elif ev["type"] == "suspect_change":
                    c["feed"].append(("change", tr, f"le suspect principal passe de {ev['old']} à {ev['new']}"))
                elif ev["type"] == "resolved":
                    c["state"] = "resolved"
                    c["feed"].append(("ok", tr, f"incident résolu après {int(ev['duration'])} s"))
            if eng.state == "normal" and c["state"] not in ("resolved", "learn"):
                c["state"] = "normal"
            elif c["state"] == "learn":
                c["state"] = eng.state
            yield out(keep, keep, keep, cur)
            time.sleep(CFG["step"] / max(speed, 1))
    c["msg"] = "fin du flux"
    yield out(keep, keep, keep, cur)


def decide(cur, verdict, note):
    if not cur:
        return "Aucun incident à valider."
    journal_append({"type": "human_decision", "scenario": cur["name"], "incident_ts": cur["ts"],
                    "decision": verdict, "note": note, "suspects": cur["suspects"]})
    return f"Décision enregistrée : {verdict}. Aucune modification n'a été appliquée à un cluster."


def history():
    rows = journal_read()
    if not rows:
        return pd.DataFrame({"info": ["Aucun événement enregistré"]})
    df = pd.DataFrame(rows)
    if "suspects" in df:
        df["suspects"] = df["suspects"].apply(lambda v: ", ".join(v) if isinstance(v, list) else v)
    keep = [k for k in ("ts", "type", "scenario", "t_rel", "level", "suspects", "decision", "note") if k in df]
    return df[keep].iloc[::-1].reset_index(drop=True)


def perf_html():
    a, b = CFG["test_v1"], CFG["test_v2"]
    rows = [("Fausses alertes (avant l'injection)", "false_alarm"), ("Pannes détectées", "detected"),
            ("Top-1 à l'alerte", "top1"), ("Top-3 à l'alerte", "top3")]
    body = "".join(f"<tr><td>{n}</td><td>{pct(a.get(k))}</td><td><b>{pct(b.get(k))}</b></td></tr>" for n, k in rows)
    body += (f"<tr><td>Délai de détection (médiane / p90)</td><td>{a['delay_med']:.0f} s / {a['delay_p90']:.0f} s</td>"
             f"<td><b>{b['delay_med']:.0f} s / {b['delay_p90']:.0f} s</b></td></tr>")
    conf = "".join(f"<tr><td>{100 * (1 - float(k)):.0f} %</td><td>{pct(v['coverage'])}</td><td>{v['size']:.2f}</td>"
                   f"<td>{pct(v['single'])}</td></tr>" for k, v in CFG["conformal_test"].items())
    return ("<style>table.t{border-collapse:collapse}table.t td,table.t th{padding:6px 14px;border-bottom:1px solid #e2e8f0;text-align:left}</style>" + f"<h4>Moniteur v1 contre v2 (répétitions de test, {b['n']} scénarios)</h4><table class='t'>"
            f"<tr><th></th><th>v1</th><th>v2</th></tr>{body}</table>"
            f"<p>Configuration v2 : détection {CFG['mode']} · localisation {CFG['loc']} · persistance {CFG['persist']} pas · plancher de dispersion {CFG['floor']} · "
            f"budget de fausses alertes {pct(CFG['fa_budget'])} · seuils {json.dumps({k: round(v, 1) for k, v in CFG['thr'].items()})}</p>"
            f"<p>Alertes brutes : {CFG['raw_crossings']} · incidents après hystérésis : {CFG['incidents']}</p>"
            f"<h4>Ensemble conforme à l'alerte (test)</h4><table class='t'><tr><th>Niveau</th><th>Couverture</th>"
            f"<th>Taille moyenne</th><th>Un seul suspect</th></tr>{conf}</table>"
            f"<p style='color:#64748b'>Calibrage sur la répétition 1, test sur les répétitions 2 et 3, qui partagent les mêmes couples "
            f"service/panne : la couverture est probablement optimiste. Une couverture moyenne n'est pas la probabilité qu'un correctif soit bon.</p>")



def _collect_css(*mods):
    seen, out = set(), []
    for m in mods:
        for n in dir(m):
            v = getattr(m, n, None)
            if isinstance(v, str) and "CSS" in n.upper() and "{" in v and v not in seen:
                seen.add(v); out.append(v)
        c = getattr(getattr(m, "demo", None), "css", None)
        if isinstance(c, str) and c and c not in seen:
            seen.add(c); out.append(c)
    return "\n".join(out)


with gr.Blocks(title="KubeOps-AI - Monitoring") as demo:
    gr.Markdown("# KubeOps-AI : surveillance en direct\nRejeu d'enregistrements RCAEval : le moniteur ne voit que le flux "
                "de mesures. Aucun cluster n'est modifié ; chaque décision humaine est journalisée.")
    with gr.Tabs(selected="home") as tabs:
        with gr.Tab("Accueil", id="home"):
            navs = build_home()
        with gr.Tab("Monitoring live", id="live"):
            with gr.Row():
                names = sorted(SCEN)
                scen = gr.Dropdown(names, value=next((n for n in names if n.endswith("_3")), names[0]), label="Enregistrement à rejouer")
                speed = gr.Slider(10, 600, value=120, step=10, label="Vitesse du rejeu (x temps réel)")
                level = gr.Radio(list(LEVELS), value="95 %", label="Niveau conforme")
                use_llm = gr.Checkbox(value=A.ollama_model() is not None, label="Correctif rédigé par le LLM (Ollama)")
            with gr.Row():
                start, stop = gr.Button("Démarrer la surveillance", variant="primary"), gr.Button("Arrêter")
            status = gr.HTML()
            chart = gr.HTML()
            with gr.Row():
                with gr.Column():
                    gr.Markdown("**Services les plus anormaux**")
                    svc = gr.HTML()
                with gr.Column():
                    gr.Markdown("**Journal de l'incident**")
                    feed = gr.HTML()
            alert = gr.HTML()
            with gr.Tabs():
                with gr.Tab("Correctif proposé"):
                    fix = gr.JSON(label="Proposition de l'agent Codeur")
                with gr.Tab("Revue du Juge"):
                    review = gr.JSON(label="Garde-fou")
                with gr.Tab("Rapport PDF"):
                    pdf = gr.File(label="Rapport de l'incident", interactive=False)
            gr.Markdown("**Décision humaine** (rien n'est appliqué à un cluster)")
            with gr.Row():
                note = gr.Textbox(label="Commentaire", scale=3)
                ok, no = gr.Button("Approuver le correctif"), gr.Button("Rejeter")
            outcome = gr.Textbox(label="Résultat", interactive=False)
            cur = gr.State(None)
            run = start.click(live, [scen, speed, level, use_llm], [status, chart, svc, feed, alert, fix, review, pdf, cur])
            stop.click(None, None, None, cancels=[run])
            ok.click(lambda s, n: decide(s, "approuvé", n), [cur, note], outcome)
            no.click(lambda s, n: decide(s, "rejeté", n), [cur, note], outcome)
        with gr.Tab("Historique et décisions", id="hist"):
            refresh = gr.Button("Actualiser")
            table = gr.Dataframe(value=history, interactive=False)
            refresh.click(history, None, table)
        with gr.Tab("Performance mesurée", id="perf"):
            gr.HTML(perf_html())
        with gr.Tab("Diagnostic manuel", id="manual"):
            V.demo.render()
    for key, b in navs:
        b.click(lambda k=key: gr.Tabs(selected=k), None, tabs)

if __name__ == "__main__":
    demo.launch(theme=THEME, css=_collect_css(V.base, V, V.copilot_view, V.report_tech, A) + CSS + HOME_CSS)



