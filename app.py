"""Tableau de bord KubeOps-AI : python run.py, puis python app.py"""
import html
import inspect
import os
import json
from datetime import datetime
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from common.graph import EDGES, FEATURES, NODES, edge_index
from gnn.dataset import normalize
from gnn.predict import _load, needs_human, predict_root_cause
from kubeops import agents, costs, patch
from kubeops.graph import behavior_graph, flat_metrics
from kubeops.ingest import load_events
from kubeops.pipeline import analyze
from kubeops.assistant import DEFAULT_Q, ask_stream, build_context
from kubeops.ollama_status import pick_model, status_html
from reports.report_pdf import build_pdf

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
if not (RESULTS / "model.pt").exists():
    raise SystemExit("Lancez d'abord `python run.py`.")
EVENTS = load_events(ROOT / "data/raw")
APP = agents.build()
TEST_IDS = list(pd.read_csv(RESULTS / "incidents.csv")["scenario_id"])[:200]
ALPHA = 0.01
# L'agent Codeur utilise Ollama (repli automatique sur le gabarit si Ollama est absent)
os.environ.setdefault("KUBEOPS_LLM", "api")
MODEL_NAME, MODELS = pick_model(os.environ.get("KUBEOPS_MODEL", "llama3.1:8b"))
os.environ["KUBEOPS_MODEL"] = MODEL_NAME
print("Ollama :", ("modèle " + MODEL_NAME) if MODELS is not None else "injoignable")
esc = html.escape


def _auto(iid):
    g = behavior_graph(EVENTS[EVENTS["incident_id"] == iid])
    return not needs_human(predict_root_cause(flat_metrics(g), alpha=ALPHA, model_dir=RESULTS)[2])


print("Classement des incidents...")
CHOICES = [(f"{i}  -  " + ("correctif possible" if _auto(i) else "avis humain"), i) for i in TEST_IDS]
print(sum("correctif" in c[0] for c in CHOICES), "incidents sur", len(CHOICES), "donnent un correctif")

CSS = """
.gradio-container {max-width: 1320px !important; margin: 0 auto !important; background: #f5f7fa !important;}
footer {display: none !important;}
.top {display: flex; justify-content: space-between; align-items: center; padding: 6px 4px 14px;
      border-bottom: 1px solid #dde3ea; margin-bottom: 8px; flex-wrap: wrap; gap: 12px;}
.top h1 {margin: 0; font-size: 24px; font-weight: 600; color: #0f172a; letter-spacing: -0.01em;}
.top p {margin: 2px 0 0; color: #64748b; font-size: 14px;}
.pill {display: inline-block; padding: 4px 12px; border-radius: 999px; font-size: 12.5px; font-weight: 500;
       background: #fff; border: 1px solid #cbd5e1; color: #334155; margin-left: 8px;}
.pill.warn {background: #fffbeb; border-color: #fcd34d; color: #92400e;}
.card {background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 18px 20px; height: 100%;}
.card h4 {margin: 0 0 4px; font-size: 15px; font-weight: 600; color: #0f172a;}
.card .sub {margin: 0 0 12px; font-size: 13px; color: #64748b;}
.kpis {display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px;}
.kpi {background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 16px 18px;}
.kpi .l {font-size: 13px; color: #64748b;}
.kpi .v {font-size: 24px; font-weight: 600; color: #0f172a; margin-top: 4px;}
.kpi .d {font-size: 12.5px; color: #64748b; margin-top: 2px;}
.kpi.ok {border-left: 5px solid #10b981;} .kpi.human {border-left: 5px solid #f59e0b;}
.kpi.idle {border-left: 5px solid #cbd5e1;}
.banner {border-radius: 12px; padding: 14px 20px; font-size: 15px; border: 1px solid;}
.banner.ok {background: #ecfdf5; border-color: #a7f3d0; color: #064e3b;}
.banner.human {background: #fffbeb; border-color: #fde68a; color: #78350f;}
.banner.idle {background: #fff; border-color: #e2e8f0; color: #64748b;}
table.h {width: 100%; border-collapse: separate; border-spacing: 4px; font-size: 14px;}
table.h th {text-align: center; font-weight: 600; color: #475569; padding: 6px; background: transparent !important;}
table.h td {text-align: center; padding: 12px 6px; border-radius: 8px; border: none !important;
            font-variant-numeric: tabular-nums;}
table.h td.s {text-align: left; font-family: 'IBM Plex Mono', monospace; background: #f1f5f9 !important; color: #0f172a;}
table.h td.s.sus {background: #ffedd5 !important; font-weight: 600; box-shadow: inset 4px 0 0 #f97316;}
.leg {font-size: 12.5px; color: #64748b; margin-top: 8px;}
.rep {color: #0f172a; font-family: 'IBM Plex Sans', sans-serif; line-height: 1.55;}
.rep h2 {font-size: 22px; margin: 0 0 4px;} .rep h3 {font-size: 16px; margin: 26px 0 8px;}
.rep pre {background: #f1f5f9; padding: 12px; border-radius: 8px; overflow-x: auto; font-size: 12.5px; white-space: pre-wrap;}
.rep table.t {border-collapse: collapse; width: 100%; font-size: 14px;}
.rep table.t th, .rep table.t td {border-bottom: 1px solid #e2e8f0; padding: 8px 10px; text-align: left;}
.rep .meta {color: #64748b; font-size: 13px;}
.rep .warn {background: #fffbeb; border: 1px solid #fde68a; border-radius: 8px; padding: 10px 14px; font-size: 13.5px;}
.tag {display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 12.5px; font-weight: 600;}
.tag.up {background: #ffedd5; color: #9a3412;} .tag.down {background: #dbeafe; color: #1e40af;}
.tag.keep {background: #dcfce7; color: #166534;}
.bar {display: flex; align-items: center; gap: 10px;}
.bar i {display: block; height: 8px; border-radius: 4px; background: #0369a1;}
button.primary {font-weight: 600 !important;}
"""
JS = "() => { document.body.classList.remove('dark'); }"


def mix(t, a, b):
    t = max(0.0, min(1.0, t))
    return "#%02x%02x%02x" % tuple(round(a[i] + (b[i] - a[i]) * t) for i in range(3))


def probabilities(graph):
    model, _ = _load(RESULTS)
    m = flat_metrics(graph)
    x = np.array([[m[f"{n}_{f}"] for f in FEATURES] for n in NODES], dtype=np.float32)[None]
    data = Data(x=torch.tensor(normalize(x)[0]), edge_index=edge_index())
    with torch.no_grad():
        p = torch.softmax(model(data).double(), dim=1)[0].numpy()
    return {n: float(p[i]) for i, n in enumerate(NODES)}


def topo_svg(p, ens):
    pos = {"Frontend": (75, 135), "APIGateway": (240, 135), "Auth": (410, 62),
           "Payment": (410, 208), "Database": (565, 135)}
    top = max(p.values()) or 1
    s = ('<svg viewBox="0 0 640 270" width="100%" role="img" aria-label="Graphe des services" '
         'style="font-family:IBM Plex Sans,sans-serif"><defs><marker id="ar" viewBox="0 0 10 10" refX="9" '
         'refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="#94a3b8"/>'
         '</marker></defs>')
    for a, b in EDGES:
        (ax, ay), (bx, by) = pos[a], pos[b]
        s += (f'<line x1="{ax + 56}" y1="{ay}" x2="{bx - 58}" y2="{by}" stroke="#94a3b8" '
              f'stroke-width="1.6" marker-end="url(#ar)"/>')
    for n, (x, y) in pos.items():
        inside = n in ens
        s += (f'<rect x="{x - 55}" y="{y - 24}" width="110" height="48" rx="10" '
              f'fill="{mix(p[n] / top, (241, 245, 249), (251, 146, 60))}" '
              f'stroke="{"#c2410c" if inside else "#cbd5e1"}" stroke-width="{3 if inside else 1.5}"/>'
              f'<text x="{x}" y="{y - 3}" text-anchor="middle" font-size="13" font-weight="600" '
              f'fill="#0f172a">{esc(n)}</text><text x="{x}" y="{y + 14}" text-anchor="middle" '
              f'font-size="11.5" fill="#334155">{p[n] * 100:.1f} %</text>')
    return s + "</svg>"


def prob_svg(p, ens):
    rows = sorted(p.items(), key=lambda kv: -kv[1])
    s = ('<svg viewBox="0 0 560 %d" width="100%%" role="img" aria-label="Probabilités par service" '
         'style="font-family:IBM Plex Sans,sans-serif">' % (len(rows) * 42 + 6))
    for i, (n, v) in enumerate(rows):
        y = i * 42 + 6
        inside = n in ens
        s += (f'<text x="0" y="{y + 20}" font-size="13.5" fill="#0f172a">{esc(n)}</text>'
              f'<rect x="100" y="{y + 6}" width="300" height="18" rx="4" fill="#f1f5f9"/>'
              f'<rect x="100" y="{y + 6}" width="{max(2, 300 * v):.0f}" height="18" rx="4" '
              f'fill="{"#f97316" if inside else "#94a3b8"}"/>'
              f'<text x="410" y="{y + 20}" font-size="13" fill="#334155">{v * 100:.1f} %</text>')
        if inside:
            s += (f'<rect x="470" y="{y + 4}" width="86" height="22" rx="11" fill="#ffedd5"/>'
                  f'<text x="513" y="{y + 19}" text-anchor="middle" font-size="12" font-weight="600" '
                  f'fill="#9a3412">ensemble</text>')
    return s + "</svg>"


def heat_html(graph, ens):
    cols = [("cpu", "CPU %"), ("latency", "Latence ms"), ("error", "Erreurs /10"), ("memory", "RAM %")]
    peak = {c: max(float(graph.nodes[n][c]) for n in NODES) or 1.0 for c, _ in cols}
    out = "<table class='h'><tr><th></th>" + "".join(f"<th>{l}</th>" for _, l in cols) + "</tr>"
    for n in NODES:
        out += f"<tr><td class='s{' sus' if n in ens else ''}'>{esc(n)}</td>"
        for c, _ in cols:
            v = float(graph.nodes[n][c])
            t = v / peak[c]
            out += (f"<td style='background:{mix(t, (248, 250, 252), (3, 105, 161))};"
                    f"color:{'#fff' if t > .55 else '#0f172a'}'>{v:.1f}</td>")
        out += "</tr>"
    return (out + "</table><div class='leg'>Plus la case est foncée, plus la valeur est élevée par rapport "
            "aux autres services. La RAM est affichée mais n'est pas utilisée par le GNN.</div>")


def kpi_html(iid, best, p, ens):
    human = needs_human(ens)
    cls = "human" if human else "ok"
    decision = "Avis humain" if human else "Automatique"
    detail = ("Ensemble de %d services" % len(ens)) if human else "Un seul service retenu"
    cause = "Indéterminée" if human else ens[0]
    return (f"<div class='kpis'>"
            f"<div class='kpi {cls}'><div class='l'>Décision</div><div class='v'>{decision}</div>"
            f"<div class='d'>{detail}</div></div>"
            f"<div class='kpi'><div class='l'>Cause probable</div><div class='v'>{esc(cause)}</div>"
            f"<div class='d'>Service le plus suspect : {esc(best)} ({p[best] * 100:.1f} %)</div></div>"
            f"<div class='kpi'><div class='l'>Services à vérifier</div><div class='v'>{len(ens)} / {len(NODES)}</div>"
            f"<div class='d'>Niveau de sécurité {int((1 - ALPHA) * 100)} %</div></div>"
            f"<div class='kpi'><div class='l'>Incident</div><div class='v'>{esc(iid)}</div>"
            f"<div class='d'>Données simulées</div></div></div>")


IDLE_KPI = ("<div class='kpis'>" + "".join(
    f"<div class='kpi idle'><div class='l'>{l}</div><div class='v'>—</div></div>"
    for l in ["Décision", "Cause probable", "Services à vérifier", "Incident"]) + "</div>")
IDLE_CARD = "<div class='card'><h4>En attente</h4><p class='sub'>Choisissez un incident puis cliquez sur Diagnostiquer.</p></div>"


from ui.ui_kit import (CSS, IDLE_CARD, IDLE_KPI, JS, header_html, heat_html, kpi_html,
                    pipeline_html, prob_svg, topo_svg)

PIPE_STATE = [None]


def card(title, sub, body):
    return f"<div class='card'><h4>{title}</h4><p class='sub'>{sub}</p>{body}</div>"


def report_body(iid, p, ens, graph, rem, past, review):
    human = needs_human(ens)
    verdict = ("Avis humain requis : le modèle hésite entre " + ", ".join(ens) if ens else
               "Avis humain requis : aucun service ne passe le seuil") if human else \
        "Cause racine probable : " + ens[0]
    yaml_text = str(rem.get("patch_yaml") or "Aucun correctif proposé.")
    warn = ("Données, incidents passés et configuration des services simulés. Le niveau conforme "
            f"{int((1 - ALPHA) * 100)} % est une couverture moyenne, pas la probabilité que ce correctif soit bon. "
            "Tout correctif doit être validé par un humain avant application.")
    return (f"<div class='rep'><h2>Rapport d'incident {esc(iid)}</h2>"
            f"<div class='meta'>Généré le {datetime.now():%d/%m/%Y à %H:%M} par KubeOps-AI</div>"
            f"<h3>Conclusion</h3><p><b>{esc(verdict)}</b></p>"
            f"<h3>Graphe des services</h3>{topo_svg(p, ens)}"
            f"<h3>Probabilités du GNN</h3>{prob_svg(p, ens)}"
            f"<h3>Métriques observées</h3>{heat_html(graph, ens)}"
            f"<h3>Correctif proposé (YAML)</h3><pre>{esc(yaml_text)}</pre>"
            f"<h3>Revue de sécurité</h3><pre>{esc(json.dumps(review, indent=2))}</pre>"
            f"<h3>Réponse complète de l'agent Codeur</h3><pre>{esc(json.dumps(rem, indent=2))}</pre>"
            f"<h3>Incidents passés similaires (simulés)</h3><pre>{esc(json.dumps(past, indent=2))}</pre>"
            f"<h3>Limites</h3><div class='warn'>{esc(warn)}</div></div>")


def _diagnose(iid):
    graph = behavior_graph(EVENTS[EVENTS["incident_id"] == iid])
    best, _, ens = predict_root_cause(flat_metrics(graph), alpha=ALPHA, model_dir=RESULTS)
    p = probabilities(graph)
    report = analyze(APP, iid, graph, best, ens)
    rem, past, review = report["remediation"], report["past_incidents"], report["review"]
    text = str(rem.get("patch_yaml") or "")
    body = report_body(iid, p, ens, graph, rem, past, review)
    path = build_pdf(RESULTS / f"rapport_{iid}.pdf", iid, p, ens,
                     {n: {k: float(v) for k, v in graph.nodes[n].items()} for n in NODES},
                     rem, past, review, ALPHA,
                     extra={"results": RESULTS, "costs": costs.recommend(EVENTS),
                            "model": os.environ.get("KUBEOPS_MODEL", "")})
    human = needs_human(ens)
    banner = ("<div class='banner human'>Le système n'est pas assez sûr : une personne doit trancher.</div>" if human
              else f"<div class='banner ok'>Un correctif a été préparé pour <b>{esc(ens[0])}</b>.</div>")
    PIPE_STATE[0] = dict(ens=ens, rem=rem, past=past, review=review)
    return (kpi_html(iid, best, p, ens, ALPHA) + banner,
            card("Graphe des services", "Couleur = niveau de suspicion. Contour orange = service à vérifier.",
                 topo_svg(p, ens, graph)),
            card("Niveau de suspicion par service", "Part de soupçon portée par chaque service.", prob_svg(p, ens)),
            card("Métriques par service", "Ce qui a été mesuré pour cet incident.", heat_html(graph, ens)),
            json.dumps(rem, indent=2), json.dumps(past, indent=2), text or "# Aucun correctif : le système n'est pas assez sûr, avis humain requis.",
            json.dumps(review, indent=2),
            {"service": None if human else ens[0], "patch": text}, body, str(path))


def diagnose(iid):
    out = _diagnose(iid)
    return out + (pipeline_html('done', PIPE_STATE[0], os.environ.get('KUBEOPS_MODEL', '')),)


GEN = [0]  # numéro de la dernière demande : les réponses plus anciennes s'arrêtent d'elles-mêmes


def suggest(iid, question=""):
    GEN[0] += 1
    mine = GEN[0]
    graph = behavior_graph(EVENTS[EVENTS["incident_id"] == iid])
    _, _, ens = predict_root_cause(flat_metrics(graph), alpha=ALPHA, model_dir=RESULTS)
    ctx = build_context(iid, probabilities(graph), ens,
                        {n: {k: float(v) for k, v in graph.nodes[n].items()} for n in NODES}, EDGES, ALPHA)
    yield "*L'assistant analyse l'incident...*"
    for text in ask_stream(ctx, question):
        if GEN[0] != mine:
            return
        yield text


def auto_suggest(iid):
    yield from suggest(iid, "")


def refresh_status():
    global MODEL_NAME, MODELS
    MODEL_NAME, MODELS = pick_model(os.environ.get("KUBEOPS_MODEL", "llama3.1:8b"))
    os.environ["KUBEOPS_MODEL"] = MODEL_NAME
    return status_html(MODEL_NAME, MODELS)


CHAT_GEN = [0]  # une nouvelle demande arrête la réponse précédente
CHAT_KW = {"type": "messages"} if "type" in inspect.signature(gr.Chatbot.__init__).parameters else {}


def _txt(content):
    if isinstance(content, list):
        return " ".join(str(p.get("text", "")) if isinstance(p, dict) else str(p) for p in content)
    return str(content)


def _chat_context(iid):
    graph = behavior_graph(EVENTS[EVENTS["incident_id"] == iid])
    _, _, ens = predict_root_cause(flat_metrics(graph), alpha=ALPHA, model_dir=RESULTS)
    return build_context(iid, probabilities(graph), ens,
                         {n: {k: float(v) for k, v in graph.nodes[n].items()} for n in NODES}, EDGES, ALPHA)


def chat_auto(iid):
    CHAT_GEN[0] += 1
    mine = CHAT_GEN[0]
    msgs = [{"role": "assistant", "content": "*L'assistant analyse l'incident...*"}]
    yield msgs
    for text in ask_stream(_chat_context(iid), ""):
        if CHAT_GEN[0] != mine:
            return
        msgs[0] = {"role": "assistant", "content": text}
        yield msgs


def chat_ask(iid, question, history):
    question = (question or "").strip()
    history = [dict(m) for m in (history or [])]
    if not question:
        yield history, ""
        return
    CHAT_GEN[0] += 1
    mine = CHAT_GEN[0]
    past = "\n".join(("Utilisateur : " if m["role"] == "user" else "Assistant : ") + _txt(m["content"])
                     for m in history)[-3000:]
    history += [{"role": "user", "content": question}, {"role": "assistant", "content": "*L'assistant réfléchit...*"}]
    yield history, ""
    ctx = _chat_context(iid) + ("\n\nCONVERSATION PRÉCÉDENTE (pour le suivi) :\n" + past if past else "")
    for text in ask_stream(ctx, question):
        if CHAT_GEN[0] != mine:
            return
        history[-1] = {"role": "assistant", "content": text}
        yield history, ""


def approve(current):
    if not current or not current["service"] or not current["patch"]:
        return "Aucun correctif à appliquer."
    try:
        return json.dumps(patch.apply(current["patch"], current["service"], approved=True), indent=2)
    except ValueError as exc:
        return f"Refusé : {exc}"


def costs_html():
    rows = costs.recommend(EVENTS)
    top = max(r["cpu_p95"] for r in rows) or 1
    cls = {"scale up": "up", "scale down": "down", "keep": "keep"}
    lab = {"scale up": "Ajouter", "scale down": "Réduire", "keep": "Garder"}
    body = "<table class='rep t'><tr><th>Service</th><th>CPU p95</th><th>Réplicas</th><th>Conseil</th></tr>"
    for r in rows:
        body += (f"<tr><td>{esc(r['service'])}</td><td><div class='bar'><i style='width:{r['cpu_p95'] / top * 160:.0f}px'>"
                 f"</i>{r['cpu_p95']} %</div></td><td>{r['current_replicas']} → {r['suggested_replicas']}</td>"
                 f"<td><span class='tag {cls[r['advice']]}'>{lab[r['advice']]}</span></td></tr>")
    return card("Dimensionnement conseillé", "Calculé sur tous les incidents. Conseil seulement : pas d'auto-scaling.",
                body + "</table>")


theme = gr.themes.Base(primary_hue="cyan", neutral_hue="slate",
                       font=[gr.themes.GoogleFont("Inter"), "sans-serif"],
                       font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"], radius_size="lg")
STYLE = {"theme": theme, "css": CSS, "js": JS}
IN_BLOCKS = "theme" in inspect.signature(gr.Blocks.__init__).parameters
CHIP_Q = ["Pourquoi cette cause racine ?", "Quels sont les risques du correctif ?", "Que vérifier en premier ?"]

with gr.Blocks(title="KubeOps-AI", **(STYLE if IN_BLOCKS else {})) as demo:
    gr.HTML(header_html(ALPHA))
    with gr.Row(equal_height=False):
        with gr.Column(scale=1, min_width=300, elem_classes="side"):
            gr.HTML("<div class='side-title'>Incident à analyser</div>")
            incident = gr.Dropdown(CHOICES, value=TEST_IDS[0], show_label=False, container=False)
            button = gr.Button("Lancer le diagnostic", variant="primary", elem_classes="go")
            gr.HTML("<div class='side-title'>Cycle des agents</div>")
            pipe = gr.HTML(pipeline_html("idle"))
            gr.HTML("<div class='side-title'>Agent Llama</div>")
            status_box = gr.HTML(status_html(MODEL_NAME, MODELS))
        with gr.Column(scale=3, min_width=520):
            summary = gr.HTML(IDLE_KPI)
            with gr.Tabs():
                with gr.Tab("Vue d'ensemble"):
                    with gr.Row(equal_height=True):
                        topo = gr.HTML(IDLE_CARD)
                        probs = gr.HTML(IDLE_CARD)
                    heat = gr.HTML(IDLE_CARD)
                with gr.Tab("Assistant"):
                    chat = gr.Chatbot(value=[], height=500, show_label=False,
                                      placeholder="Les suggestions de l'assistant apparaissent ici après le diagnostic.",
                                      **CHAT_KW)
                    with gr.Row():
                        chips = [gr.Button(q, size="sm", elem_classes="chip") for q in CHIP_Q]
                    with gr.Row(equal_height=True):
                        question = gr.Textbox(show_label=False, lines=1, max_lines=8, scale=5,
                                              placeholder="Posez une question (Entrée pour envoyer, Maj+Entrée pour un retour à la ligne)")
                        ask_btn = gr.Button("Envoyer", variant="primary", scale=1)
                with gr.Tab("Correctif"):
                    yaml_box = gr.Code(label="Correctif proposé (YAML)", language="yaml")
                    ok = gr.Button("Approuver et appliquer", variant="secondary")
                    outcome = gr.Textbox(label="Résultat", interactive=False)
                with gr.Tab("Analyse technique"):
                    with gr.Tabs():
                        with gr.Tab("Revue de sécurité"):
                            review = gr.Code(label="Garde-fou", language="json")
                        with gr.Tab("Réponse de l'agent"):
                            fix = gr.Code(label="Proposition", language="json")
                        with gr.Tab("Incidents similaires"):
                            past = gr.Code(label="Incidents passés (simulés)", language="json")
                with gr.Tab("Rapport"):
                    gr.Markdown("Un rapport PDF est généré à chaque diagnostic, à partager avec les équipes métiers.")
                    report_file = gr.File(label="Rapport PDF", interactive=False)
                    report = gr.HTML("<div class='card'><p class='sub'>Lancez un diagnostic pour générer le rapport.</p></div>")
                with gr.Tab("Coûts"):
                    gr.HTML(costs_html())
    current = gr.State()
    incident.change(lambda _: (None, "", pipeline_html("idle")), incident, [current, outcome, pipe])
    button.click(lambda: pipeline_html("run"), None, pipe, queue=False)
    button.click(diagnose, incident, [summary, topo, probs, heat, fix, past, yaml_box, review, current,
                                      report, report_file, pipe])
    ok.click(approve, current, outcome)
    button.click(refresh_status, None, status_box).then(chat_auto, incident, chat, concurrency_limit=None)
    demo.load(refresh_status, None, status_box)
    ask_btn.click(chat_ask, [incident, question, chat], [chat, question], concurrency_limit=None)
    question.submit(chat_ask, [incident, question, chat], [chat, question], concurrency_limit=None)
    for chip, text in zip(chips, CHIP_Q):
        chip.click(chat_ask, [incident, gr.State(text), chat], [chat, question], concurrency_limit=None)

if __name__ == "__main__":
    demo.launch(**({} if IN_BLOCKS else STYLE))
