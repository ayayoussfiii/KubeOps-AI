"""KubeOps-AI sur les incidents RCAEval : schéma, agents, assistant Ollama, rapport PDF."""
import html
import inspect
import json
import os
import urllib.request
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

import gradio as gr
import networkx as nx
import numpy as np
import pandas as pd
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table

from rca import rcaeval_chain as chain

os.environ.pop("KUBEOPS_AUTO_APPLY", None)
os.environ.pop("KUBEOPS_KUBECTL", None)
DATA, APP = chain.load(), chain.build()
META, UNIV, REL = DATA[0], DATA[1], DATA[2]
TRACES = Path("data/external/RCAEval")
REPORTS = Path("results/rcaeval")
OLLAMA = "http://localhost:11434"
LEVELS = {"90 %": 0.10, "95 %": 0.05, "99 %": 0.01}


def ollama_model():
    try:
        with urllib.request.urlopen(OLLAMA + "/api/tags", timeout=3) as r:
            names = [m["name"] for m in json.load(r)["models"]]
    except Exception:
        return None
    wanted = os.environ.get("KUBEOPS_MODEL")
    if wanted in names:
        return wanted
    return next((n for n in names if "llama" in n), names[0] if names else None)


def scores_of(name):
    g = REL[REL.name == name]
    return g.groupby("service").score.apply(
        lambda v: float(np.sort(np.minimum(v.values, 100))[::-1][:3].mean())).to_dict()


def canon(x, known):
    for c in (x, x.removesuffix("service"), x.removesuffix("-service"), x + "service"):
        if c in known:
            return c
    return None


def call_edges(name):
    path = TRACES / name / "traces.parquet"
    if not path.exists():
        return []
    t = pd.read_parquet(path, columns=["traceID", "spanID", "parentSpanID", "serviceName"])
    known = set(UNIV[META.loc[name, "fam"]])
    t["svc"] = t.serviceName.map({x: canon(x, known) for x in t.serviceName.dropna().unique()})
    parents = t[["traceID", "spanID", "svc"]].drop_duplicates(["traceID", "spanID"])
    m = t[["traceID", "parentSpanID", "svc"]].merge(
        parents, left_on=["traceID", "parentSpanID"], right_on=["traceID", "spanID"],
        suffixes=("_child", "_parent")).dropna(subset=["svc_child", "svc_parent"])
    m = m[m.svc_child != m.svc_parent]
    return sorted(set(zip(m.svc_parent, m.svc_child)))


def layout(suspects, scores, edges):
    """Suspects, services les plus anormaux et voisins directs, rangés par profondeur d'appel."""
    nodes = list(suspects[:8])
    top = sorted(scores, key=scores.get, reverse=True)[:5]
    near = [x for a, b in edges for x, y in ((a, b), (b, a)) if y in suspects[:3]]
    for s in top + sorted(near, key=lambda s: -scores.get(s, 0)):
        if s not in nodes and len(nodes) < 14:
            nodes.append(s)
    g = nx.DiGraph()
    g.add_nodes_from(nodes)
    g.add_edges_from((a, b) for a, b in edges if a in nodes and b in nodes)
    c = nx.condensation(g)
    layers = [[s for k in gen for s in sorted(c.nodes[k]["members"])]
              for gen in nx.topological_generations(c)]
    height = max(len(x) for x in layers) * 70 + 20
    pos = {}
    for i, layer in enumerate(layers):
        for j, s in enumerate(layer):
            pos[s] = (90 + i * 220, height * (j + 0.5) / len(layer))
    return pos, list(g.edges), len(layers) * 220 - 40, height


def arrow(p, q):
    """Segment et pointe entre deux boîtes (160 x 44)."""
    v = np.subtract(q, p).astype(float)
    cut = min(80 / abs(v[0]) if v[0] else 9, 22 / abs(v[1]) if v[1] else 9, 0.45)
    a, b = np.add(p, v * cut), np.subtract(q, v * cut)
    u = v / np.linalg.norm(v)
    n = np.array([-u[1], u[0]])
    return a, b, [b, b - 10 * u + 5 * n, b - 10 * u - 5 * n]


def fill(score, top):
    t = max(0.0, min(1.0, score / top))
    return tuple(int(a + (b - a) * t) for a, b in zip((241, 245, 249), (251, 146, 60)))


def svg_graph(suspects, scores, edges):
    pos, shown, w, h = layout(suspects, scores, edges)
    top = max(scores.values(), default=1) or 1
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" style="background:#fff;font-family:sans-serif;'
           f'max-width:{w}px">']
    for x, y in shown:
        a, b, head = arrow(pos[x], pos[y])
        out.append(f'<line x1="{a[0]:.0f}" y1="{a[1]:.0f}" x2="{b[0]:.0f}" y2="{b[1]:.0f}" stroke="#64748b"/>')
        out.append('<polygon fill="#64748b" points="%s"/>' % " ".join(f"{p[0]:.0f},{p[1]:.0f}" for p in head))
    for s, (x, y) in pos.items():
        inside = s in suspects
        out.append(f'<rect x="{x - 80}" y="{y - 22:.0f}" width="160" height="44" rx="9" '
                   f'fill="rgb{fill(scores.get(s, 0), top)}" stroke="{"#c2410c" if inside else "#94a3b8"}" '
                   f'stroke-width="{3 if inside else 1}"/>'
                   f'<text x="{x}" y="{y - 3:.0f}" text-anchor="middle" font-size="11.5" font-weight="bold" '
                   f'fill="#0f172a">{html.escape(s)}</text><text x="{x}" y="{y + 14:.0f}" text-anchor="middle" '
                   f'font-size="11" fill="#334155">score {scores.get(s, 0):.1f}</text>')
    note = ("Flèche : appel observé dans les traces (appelant → appelé). Contour orange : suspect. "
            "La couleur suit le score d'anomalie. Le schéma ne démontre pas la propagation."
            if edges else "Pas de traces pour cet incident : les services sont affichés sans liens.")
    return "".join(out) + f'</svg><p style="font-size:13px">{note}</p>'


def pdf_graph(suspects, scores, edges):
    pos, shown, w, h = layout(suspects, scores, edges)
    k = min(480 / w, 1.0)
    top = max(scores.values(), default=1) or 1
    d = Drawing(w * k, h * k)
    d.transform = (k, 0, 0, k, 0, 0)
    for x, y in shown:
        a, b, head = arrow(pos[x], pos[y])
        d.add(Line(a[0], h - a[1], b[0], h - b[1], strokeColor=colors.grey))
        d.add(Polygon([v for p in head for v in (p[0], h - p[1])], fillColor=colors.grey))
    for s, (x, y) in pos.items():
        inside = s in suspects
        d.add(Rect(x - 80, h - y - 22, 160, 44, rx=9, ry=9,
                   fillColor=colors.Color(*[c / 255 for c in fill(scores.get(s, 0), top)]),
                   strokeColor=colors.HexColor("#c2410c" if inside else "#94a3b8"),
                   strokeWidth=3 if inside else 1))
        d.add(String(x, h - y + 3, s, textAnchor="middle", fontSize=11, fontName="Helvetica-Bold"))
        d.add(String(x, h - y - 14, f"score {scores.get(s, 0):.1f}", textAnchor="middle", fontSize=10, fontName="Helvetica"))
    return d


def agents_html(suspects):
    steps = ["1. Détective", "2. Conforme (ensemble)",
             "3. Codeur" if len(suspects) == 1 else "3. Escalade humaine", "4. Juge", "5. Validation humaine"]
    box = ('<span style="border:2px solid #ea580c;border-radius:8px;padding:6px 12px;'
           'display:inline-block;margin:3px">{}</span>')
    return " → ".join(box.format(s) for s in steps)


def build_pdf(name, level, suspects, scores, edges, rem, review):
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / f"rapport_{name}_{level.split()[0]}.pdf"
    st = getSampleStyleSheet()
    p = lambda text, style="BodyText": Paragraph(escape(str(text)), st[style])
    verdict = (f"Suspect retenu : {suspects[0]}" if len(suspects) == 1
               else f"Avis humain requis : {len(suspects)} services restent plausibles")
    rows = [["Service suspect", "Score d'anomalie"]] + [[s, f"{scores.get(s, 0):.1f}"] for s in suspects[:15]]
    story = [p(f"Rapport d'incident {name}", "Title"),
             p(f"Généré le {datetime.now():%d/%m/%Y à %H:%M}. Niveau conforme : {level}."),
             p("Conclusion", "Heading2"), p(verdict),
             Table(rows, style=[("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                                ("BACKGROUND", (0, 0), (-1, 0), colors.whitesmoke)]),
             p("Schéma des services", "Heading2"), pdf_graph(suspects, scores, edges),
             p("Flèche : appel observé (appelant vers appelé). La propagation n'est pas démontrée."
               if edges else "Pas de traces pour cet incident."),
             p("Correctif proposé", "Heading2"), p(f"{rem['action']} (source : {rem.get('source')})"),
             *[p(f"- {s}") for s in rem["steps"][:15]], Spacer(1, 6),
             Preformatted(str(rem.get("patch_yaml") or "Aucun patch."), st["Code"]),
             p("Revue du Juge", "Heading2"),
             Preformatted(json.dumps(review, indent=2), st["Code"], maxLineLength=90),
             p("Limites", "Heading2"),
             p("Pannes injectées et enregistrées, aucun cluster modifié. Le niveau conforme est une couverture "
               "moyenne, pas la probabilité que ce correctif soit bon. Les réglages actuels des services sont "
               "supposés. Toute action doit être validée par un humain.")]
    SimpleDocTemplate(str(path)).build(story)
    return str(path)


def diagnose(name, level, use_llm):
    model = ollama_model() if use_llm else None
    os.environ["KUBEOPS_LLM"] = "api" if model else "template"
    if model:
        os.environ["KUBEOPS_MODEL"] = model
        os.environ["KUBEOPS_API_URL"] = OLLAMA + "/v1"
    state = chain.run(APP, name, LEVELS[level], DATA)
    suspects, rem, review = state["prediction_set"], state["remediation"], state["review"]
    scores, edges = scores_of(name), call_edges(name)
    head = (f"## Suspect : {suspects[0]}\nValidation humaine requise avant toute action"
            if len(suspects) == 1 else f"## Avis humain requis\n{len(suspects)} services à vérifier")
    if use_llm and not model:
        head += "\n\n**Ollama injoignable : réponse issue des règles fixes.**"
    listing = "\n".join(f"{i}. {s}" for i, s in enumerate(suspects, 1))
    context = json.dumps({
        "incident": name, "niveau": level, "suspects": suspects[:10],
        "scores_anomalie": {s: round(scores.get(s, 0), 1) for s in suspects[:10]},
        "appels_appelant_appele": [e for e in edges if set(e) & set(suspects[:10])][:40],
        "correctif": rem, "revue": review}, ensure_ascii=False)
    truth = f"Cause injectée : **{META.loc[name, 'target']}** ({META.loc[name, 'fault']})"
    return (f"{head}\n\n{listing}", agents_html(suspects), svg_graph(suspects, scores, edges), rem, review,
            build_pdf(name, level, suspects, scores, edges, rem, review), context, [], truth)


def text_of(content):
    if isinstance(content, list):
        return " ".join(str(x.get("text", "")) if isinstance(x, dict) else str(x) for x in content)
    return str(content)


def ask(question, history, context):
    history = [{"role": m["role"], "content": text_of(m["content"])} for m in (history or [])]
    question = (question or "").strip()
    if not question:
        yield history, ""
        return
    model = ollama_model()
    shown = history + [{"role": "user", "content": question}]
    if not context or not model:
        why = "Lancez d'abord un diagnostic." if not context else "Ollama est injoignable."
        yield shown + [{"role": "assistant", "content": why}], ""
        return
    system = ("Tu es un assistant SRE. Réponds en français, brièvement, uniquement à partir de ces données. "
              "Si une information manque, dis-le. N'invente aucun chiffre.\n" + context)
    body = {"model": model, "stream": True,
            "messages": [{"role": "system", "content": system}, *shown[-8:]]}
    req = urllib.request.Request(OLLAMA + "/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    answer = ""
    yield shown + [{"role": "assistant", "content": "..."}], ""
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            for line in r:
                answer += json.loads(line).get("message", {}).get("content", "")
                yield shown + [{"role": "assistant", "content": answer}], ""
    except Exception as exc:
        yield shown + [{"role": "assistant", "content": f"{answer}\n\nErreur Ollama : {exc}"}], ""


CHAT_KW = {"type": "messages"} if "type" in inspect.signature(gr.Chatbot.__init__).parameters else {}

with gr.Blocks(title="KubeOps-AI - RCAEval") as demo:
    gr.Markdown("# KubeOps-AI : incidents RCAEval\n"
                "Pannes injectées et enregistrées. Aucun cluster n'est modifié. "
                "Un correctif conforme aux règles n'est pas forcément efficace.")
    with gr.Row():
        incident = gr.Dropdown(list(META.index), value=META.index[0], label="Incident")
        level = gr.Radio(list(LEVELS), value="95 %", label="Niveau conforme")
        use_llm = gr.Checkbox(value=ollama_model() is not None, label="Correctif rédigé par le LLM (Ollama)")
    button = gr.Button("Diagnostiquer", variant="primary")
    result = gr.Markdown()
    flow = gr.HTML()
    context = gr.State("")
    with gr.Tabs():
        with gr.Tab("Schéma du problème"):
            graph = gr.HTML()
        with gr.Tab("Correctif et revue"):
            with gr.Row():
                fix = gr.JSON(label="Correctif proposé")
                review = gr.JSON(label="Revue du Juge")
        with gr.Tab("Assistant LLM"):
            chat = gr.Chatbot(height=420, show_label=False, **CHAT_KW)
            question = gr.Textbox(label="Votre question", placeholder="Pourquoi ce service ?")
        with gr.Tab("Rapport PDF"):
            report = gr.File(label="Télécharger le rapport", interactive=False)
    with gr.Accordion("Vérité terrain (pour l'évaluation)", open=False):
        truth = gr.Markdown()
    button.click(diagnose, [incident, level, use_llm],
                 [result, flow, graph, fix, review, report, context, chat, truth])
    question.submit(ask, [question, chat, context], [chat, question])

if __name__ == "__main__":
    demo.launch()
