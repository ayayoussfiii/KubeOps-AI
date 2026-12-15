"""KubeOps-AI RCAEval v6 : design d'origine, responsive, options avancees, studio d'agents."""
import html
import json
import os
import time
from datetime import datetime
from pathlib import Path

import gradio as gr
import pandas as pd
import plotly.graph_objects as go

from ui import app_rcaeval as base
from reports import report_tech
from ui import copilot_view
from kubeops.ollama_status import pick_model

META = base.META
E2B = Path("experiments/rcaeval/outputs/e2b_results.json")
EXPORT = Path("results/rcaeval")
STEPS = ["1. Détective", "2. Conforme", "3. Codeur / Escalade", "4. Juge", "5. Validation humaine"]
SUGGESTIONS = ["Pourquoi ce service est-il suspect ?", "Quels services vérifier en premier ?",
               "Quels sont les risques de ce correctif ?", "Quelles informations réduiraient l'incertitude ?"]

CSS = """
.kx-kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:4px 0}
.kx-card{border:1px solid var(--border-color-primary);border-radius:12px;padding:10px 14px;
 background:var(--block-background-fill)}
.kx-card .l{font-size:11px;color:var(--body-text-color-subdued);text-transform:uppercase;letter-spacing:.5px}
.kx-card .v{font-size:clamp(18px,2.2vw,26px);font-weight:700;margin-top:2px;word-break:break-word}
.kx-card .n{font-size:12px;color:var(--body-text-color-subdued)}
.kx-note{border-left:3px solid #6366f1;border-radius:6px;padding:8px 12px;font-size:13px;
 background:var(--block-background-fill)}
.kx-light{background:#fff;border-radius:12px;padding:8px;overflow-x:auto;color:#0f172a}
.js-plotly-plot,.plot-container{max-width:100%}
/* ---- studio d'agents ---- */
.ag-flow{height:3px;border-radius:3px;margin:4px 0 12px;
 background:linear-gradient(90deg,#06b6d4,#6366f1,#a855f7,#06b6d4);background-size:300% 100%}
.ag-anim .ag-flow{animation:agflow 4s linear infinite}
@keyframes agflow{to{background-position:300% 0}}
.ag-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}
.ag-node{position:relative;border:1px solid var(--border-color-primary);border-radius:14px;padding:12px;
 background:var(--block-background-fill);transition:transform .25s,box-shadow .25s,opacity .25s}
.ag-node.todo{opacity:.45}
.ag-node.done{border-color:#22c55e55}
.ag-node.esc{border-color:#f59e0b}
.ag-node.sel{border:2px solid #6366f1;box-shadow:0 0 0 4px rgba(99,102,241,.18),0 8px 24px rgba(99,102,241,.18);
 transform:translateY(-3px)}
.ag-anim .ag-node.sel{animation:agpulse 2s ease-in-out infinite}
@keyframes agpulse{50%{box-shadow:0 0 0 7px rgba(99,102,241,.10),0 8px 28px rgba(99,102,241,.28)}}
.ag-top{display:flex;justify-content:space-between;align-items:center;gap:6px}
.ag-id{font-size:11px;color:var(--body-text-color-subdued)}
.ag-ic{font-size:16px}
.ag-name{font-weight:700;margin-top:6px}
.ag-kind{display:inline-block;font-size:11px;padding:1px 9px;border-radius:999px;margin-top:4px;
 border:1px solid var(--border-color-primary);color:var(--body-text-color-subdued)}
.ag-kind.llm{border-color:#a855f7;color:#a855f7}.ag-kind.hum{border-color:#d97706;color:#d97706}
.ag-out{font-size:12px;margin-top:8px;color:var(--body-text-color-subdued);word-break:break-word}
.ag-road{margin-top:14px;display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px}
.ag-plan{border:1px dashed var(--border-color-primary);border-radius:12px;padding:10px;opacity:.7;font-size:12px}
.ag-plan b{display:block;font-size:13px}
@media (prefers-reduced-motion:reduce){.ag-anim .ag-flow,.ag-anim .ag-node.sel{animation:none}}
@media (max-width:640px){.kx-card .v{font-size:20px}}
"""
TOGGLE_JS = "() => { document.body.classList.toggle('dark'); }"


# ---------------------------------------------------------------- utilitaires
def card(label, value, note=""):
    return (f'<div class="kx-card"><div class="l">{html.escape(label)}</div>'
            f'<div class="v">{html.escape(str(value))}</div><div class="n">{html.escape(note)}</div></div>')


def ollama_state():
    model, names = pick_model(os.environ.get("KUBEOPS_MODEL", "llama3.1:8b"))
    if names is None:
        return "injoignable", "lancez Ollama"
    if not names:
        return "aucun modèle", "ollama pull llama3.1:8b"
    return "actif", str(model)


def status_html():
    s, d = ollama_state()
    dot = {"actif": "#22c55e", "injoignable": "#ef4444"}.get(s, "#f59e0b")
    return ('<span style="display:inline-flex;gap:8px;align-items:center;border:1px solid var(--border-color-primary);'
            f'border-radius:999px;padding:4px 12px"><span style="width:9px;height:9px;border-radius:50%;background:{dot};'
            f'display:inline-block"></span>Agent Llama : {html.escape(s)} ({html.escape(d)})</span>')


def filt(fam, fault):
    m = META
    if fam != "Toutes":
        m = m[m.fam == fam]
    if fault != "Toutes":
        m = m[m.fault == fault]
    names = list(m.index)
    return gr.Dropdown(choices=names, value=names[0] if names else None)


def style(fig, title, h=380):
    fig.update_layout(title=title, height=h, autosize=True, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#94a3b8"),
                      margin=dict(l=10, r=10, t=50, b=30), legend=dict(orientation="h", y=-0.2))
    fig.update_xaxes(gridcolor="rgba(148,163,184,.25)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,.25)")
    return fig


def scores_fig(name, in_set, top_n=12, log=False, only_sus=False, title=None):
    sc = base.scores_of(name)
    items = sorted(sc.items(), key=lambda kv: -kv[1])
    if only_sus:
        items = [kv for kv in items if kv[0] in in_set]
    items = items[:int(top_n)][::-1]
    fig = go.Figure(go.Bar(x=[v for _, v in items], y=[k for k, _ in items], orientation="h",
                           marker_color=["#6366f1" if k in in_set else "#94a3b8" for k, _ in items],
                           hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
    if log:
        fig.update_xaxes(type="log")
    style(fig, title or "Score d'anomalie (violet : dans l'ensemble conforme)", max(300, 26 * len(items) + 110))
    fig.update_xaxes(title="Moyenne des 3 meilleurs scores, plafond 100")
    return fig


def margin_of(name):
    v = sorted(base.scores_of(name).values(), reverse=True)
    return (v[0] - v[1]) if len(v) > 1 else None


# ---------------------------------------------------------------- diagnostic
def run(name, level, use_llm, top_n, log, only_sus, hist):
    if not name:
        raise gr.Error("Choisissez un incident.")
    t0 = time.perf_counter()
    try:
        result, _f, graph, fix, review, report, ctx, chat, truth = base.diagnose(name, level, use_llm)
    except Exception as exc:
        raise gr.Error(f"Diagnostic impossible : {exc}")
    dt = time.perf_counter() - t0
    c = json.loads(ctx)
    n_set, univ = len(c["suspects"]), len(base.UNIV[META.loc[name, "fam"]])
    if n_set >= 10:  # le contexte est limité à 10 suspects
        n_set = sum(1 for ln in result.splitlines() if ln[:1].isdigit() and ". " in ln[:5])
    mg = margin_of(name)
    traces = (base.TRACES / name / "traces.parquet").exists()
    kpis = ('<div class="kx-kpis">'
            + card("Système", META.loc[name, "fam"], "famille RCAEval")
            + card("Ensemble conforme", f"{n_set} / {univ}", f"niveau {level} (couverture moyenne visée)")
            + card("Marge top1 − top2", "n/a" if mg is None else f"{mg:.1f}", "écart de score, pas une probabilité")
            + card("Traces", "oui" if traces else "non", "liens dans le schéma" if traces else "schéma sans liens")
            + card("Durée", f"{dt:.1f} s", "diagnostic complet (chaîne + PDF)") + '</div>')
    hist = (hist or []) + [dict(heure=f"{datetime.now():%H:%M:%S}", incident=name, niveau=level, taille=n_set,
                                tete=c["suspects"][0] if c["suspects"] else "-", duree_s=round(dt, 1),
                                dans_ensemble=META.loc[name, "target"] in c["suspects"])]
    return (kpis, result, scores_fig(name, set(c["suspects"]), top_n, log, only_sus),
            f'<div class="kx-light">{graph}</div>', fix, review, report, ctx, chat, truth, hist)


def export_json(ctx):
    if not ctx:
        raise gr.Error("Lancez d'abord un diagnostic.")
    EXPORT.mkdir(parents=True, exist_ok=True)
    c = json.loads(ctx)
    p = EXPORT / f"diagnostic_{c['incident']}_{datetime.now():%H%M%S}.json"
    p.write_text(json.dumps(c, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(p)


# ---------------------------------------------------------------- studio d'agents
def steps_of(ctx, level):
    c = json.loads(ctx)
    sus, rem, rev = c.get("suspects", []), c.get("correctif") or {}, c.get("revue")
    sc = c.get("scores_anomalie", {})
    top = ", ".join(f"{s} ({sc.get(s, 0)})" for s in sus[:3]) or "aucun"
    src = rem.get("source", "inconnu")
    rev_txt = ("; ".join(f"{k} = {str(v)[:60]}" for k, v in rev.items() if not isinstance(v, (dict, list)))
               if rev else "aucune revue renvoyée")
    one = len(sus) == 1
    if one:
        s3 = dict(n="Codeur", ic="⚙", kind="LLM Ollama" if src == "api" else "gabarit fixe",
                  kc="llm" if src == "api" else "", st="done", out=f"Action : {rem.get('action', 'n/a')}",
                  d=f"**Action :** {rem.get('action', 'n/a')}\n\n**Source :** {src}"
                    + (f"\n\n**Repli :** {rem.get('fallback_reason')}" if rem.get("fallback_reason") else "")
                    + "\n\n**Étapes proposées :**\n" + "\n".join(f"- {s}" for s in rem.get("steps", [])[:10]))
    else:
        s3 = dict(n="Escalade humaine", ic="⚑", kind="décision humaine", kc="hum", st="esc",
                  out=f"{len(sus)} services plausibles",
                  d="Plusieurs services restent plausibles : **pas de correctif automatique**.\n\n"
                    + "\n".join(f"- {s}" for s in sus[:10]))
    return [dict(n="Détective", ic="◎", kind="statistique", kc="", st="done", out=f"En tête : {top}",
                 d="Classe les services par score d'anomalie : moyenne des 3 meilleurs écarts de médiane "
                   f"post/pré normalisés (plafond 100).\n\n**Résultat :** {top}"),
            dict(n="Conforme", ic="◍", kind="statistique", kc="", st="done", out=f"{len(sus)} service(s) à {level}",
                 d=f"Ensemble de **{len(sus)}** service(s) au niveau {level}. C'est une couverture moyenne visée, "
                   "**pas** la probabilité que le service soit la cause."),
            s3,
            dict(n="Juge", ic="⚖", kind="revue", kc="", st="done" if rev else "todo", out=rev_txt[:60],
                 d=f"**Revue renvoyée par la chaîne :** {rev_txt}"),
            dict(n="Validation", ic="✔", kind="humain", kc="hum", st="done", out="Obligatoire avant toute action",
                 d="Rien n'est appliqué par cette interface. Toute action doit être validée par un humain.")]


PLANNED = [("Surveillance continue", "scénarios enregistrés, pas de flux en direct"),
           ("Recherche (RAG)", "absente de cette chaîne"),
           ("Critique indépendante", "le Juge est la seule relecture"),
           ("Planificateur multi-agents", "extension future")]


def studio(ctx, level, idx, anim, upto=None):
    if not ctx:
        return '<div class="kx-note">Lancez un diagnostic pour activer le studio d\'agents.</div>', ""
    st = steps_of(ctx, level)
    cells = []
    for i, s in enumerate(st):
        cls = s["st"]
        if upto is not None and i > upto:
            cls = "todo"
        cells.append(f'<div class="ag-node {cls}{" sel" if i == idx else ""}">'
                     f'<div class="ag-top"><span class="ag-id">ÉTAPE {i + 1}</span><span class="ag-ic">{s["ic"]}</span></div>'
                     f'<div class="ag-name">{html.escape(s["n"])}</div>'
                     f'<span class="ag-kind {s["kc"]}">{html.escape(s["kind"])}</span>'
                     f'<div class="ag-out">{html.escape(s["out"])}</div></div>')
    plan = "".join(f'<div class="ag-plan"><b>{html.escape(t)}</b>non implémenté : {html.escape(w)}</div>' for t, w in PLANNED)
    out = (f'<div class="{"ag-anim" if anim else ""}"><div class="ag-flow"></div>'
           f'<div class="ag-grid">{"".join(cells)}</div>'
           f'<div class="kx-note" style="margin-top:12px">Absents de la chaîne actuelle :</div>'
           f'<div class="ag-road">{plan}</div></div>')
    return out, f"### {STEPS[idx]}\n\n{st[idx]['d']}"


def replay(ctx, level, anim):
    if not ctx:
        yield studio(ctx, level, 0, anim)
        return
    for i in range(5):
        yield studio(ctx, level, i, anim, upto=i)
        time.sleep(0.9)
    yield studio(ctx, level, 4, anim)


# ---------------------------------------------------------------- tableau de bord et comparaison
def dashboard(hist):
    s, d = ollama_state()
    n = len(hist or [])
    hit = sum(1 for h in (hist or []) if h["dans_ensemble"])
    cards = ('<div class="kx-kpis">' + card("Scénarios", len(META), "dans l'application")
             + card("Systèmes", META.fam.nunique(), ", ".join(sorted(META.fam.unique())))
             + card("Services cibles", META.target.nunique(), "toutes familles")
             + card("Agent Llama", s, d) + card("Diagnostics (session)", n, "depuis l'ouverture")
             + card("Cause dans l'ensemble", f"{hit}/{n}" if n else "Non disponible", "session") + '</div>')
    g = META.groupby(["fam", "fault"]).size().reset_index(name="n")
    f1 = go.Figure()
    for fault in sorted(g.fault.unique()):
        h = g[g.fault == fault]
        f1.add_bar(name=fault, x=h.fam, y=h.n)
    f1.update_layout(barmode="group")
    style(f1, "Scénarios par système et par type de faute")
    f2 = go.Figure()
    if E2B.exists():
        agg = json.loads(E2B.read_text(encoding="utf-8"))["aggregate"]
        keys = [k for k in agg if k != "listwise_rank"]
        f2.add_bar(x=keys, y=[100 * agg[k]["top1"] for k in keys], name="Top-1 %", marker_color="#6366f1")
        f2.add_bar(x=keys, y=[100 * agg[k]["top3"] for k in keys], name="Top-3 %", marker_color="#06b6d4")
        f2.update_layout(barmode="group")
        style(f2, "RCAEval, leave-one-system-out (268 scénarios)")
    else:
        style(f2, "Résultats : Non disponible (lancer run_e2b.py)")
    if hist:
        tbl = pd.DataFrame(hist).rename(columns={"dans_ensemble": "cause dans l'ensemble"})
    else:
        tbl = pd.DataFrame({"Information": ["Aucun diagnostic dans cette session."]})
    return cards, f1, f2, tbl


def compare(a, b, top_n):
    out = []
    for nm in (a, b):
        if not nm:
            out.append(go.Figure())
            continue
        out.append(scores_fig(nm, set(), top_n, False, False, title=nm))
    return out


def blind_mode(on):
    return gr.update(visible=not on), gr.update(visible=not on)


def tech_report(hist):
    return report_tech.build(hist, META)


# ---------------------------------------------------------------- interface
with gr.Blocks(title="KubeOps-AI - RCAEval") as demo:
    with gr.Sidebar(width=330, open=True):
        gr.Markdown("### Contrôles")
        fam = gr.Dropdown(["Toutes", *sorted(META.fam.unique())], value="Toutes", label="Système")
        fault = gr.Dropdown(["Toutes", *sorted(META.fault.unique())], value="Toutes",
                            label="Filtre faute (révèle la réponse)")
        incident = gr.Dropdown(list(META.index), value=META.index[0], label="Incident")
        level = gr.Radio(list(base.LEVELS), value="95 %", label="Niveau conforme")
        use_llm = gr.Checkbox(value=base.ollama_model() is not None, label="Correctif rédigé par le LLM (Ollama)")
        button = gr.Button("Diagnostiquer", variant="primary")
        with gr.Accordion("Options avancées", open=False):
            top_n = gr.Slider(5, 25, value=12, step=1, label="Services affichés")
            log = gr.Checkbox(False, label="Échelle logarithmique")
            only_sus = gr.Checkbox(False, label="Afficher seulement les suspects")
            anim = gr.Checkbox(True, label="Animations")
            blind = gr.Checkbox(False, label="Mode jury aveugle (masque faute et vérité terrain)")
        theme_btn = gr.Button("Clair / sombre", size="sm")
    gr.Markdown("# KubeOps-AI : incidents RCAEval\nPannes injectées et enregistrées. Aucun cluster n'est modifié. "
                "Un correctif conforme aux règles n'est pas forcément efficace.")
    with gr.Row():
        status = gr.HTML(status_html())
        recheck = gr.Button("Revérifier Ollama", size="sm", scale=0, min_width=160)
    kpis = gr.HTML('<div class="kx-note">Choisissez un incident dans la barre latérale, puis Diagnostiquer.</div>')
    context, hist = gr.State(""), gr.State([])
    with gr.Tabs():
        with gr.Tab("Diagnostic"):
            result = gr.Markdown()
            fig = gr.Plot()
        with gr.Tab("Studio d'agents"):
            step = gr.Radio(STEPS, value=STEPS[0], label="Étape à inspecter")
            replay_btn = gr.Button("▶ Rejouer le déroulé (animation de lecture, pas un chronométrage)", size="sm")
            wf = gr.HTML()
            wf_detail = gr.Markdown()
        with gr.Tab("Schéma du problème"):
            graph = gr.HTML()
        with gr.Tab("Tableau de bord"):
            dkpis = gr.HTML()
            with gr.Row():
                p1 = gr.Plot()
                p2 = gr.Plot()
            hist_tbl = gr.Dataframe(label="Journal des diagnostics (session)", interactive=False)
            refresh = gr.Button("Actualiser", size="sm")
        with gr.Tab("Comparer deux incidents"):
            with gr.Row():
                ca = gr.Dropdown(list(META.index), value=META.index[0], label="Incident A")
                cb = gr.Dropdown(list(META.index), value=META.index[min(1, len(META) - 1)], label="Incident B")
            cmp_btn = gr.Button("Comparer les scores", size="sm")
            with gr.Row():
                pa = gr.Plot()
                pb = gr.Plot()
        with gr.Tab("Correctif et revue"):
            with gr.Row():
                fix = gr.JSON(label="Correctif proposé")
                review = gr.JSON(label="Revue du Juge")
        with gr.Tab("Copilot"):
            cp = copilot_view.build(base, context)
        with gr.Tab("Rapports et export"):
            report = gr.File(label="Rapport d'incident (PDF)", interactive=False)
            with gr.Row():
                tech_btn = gr.Button("Générer le rapport technique et fonctionnel (PDF)")
                json_btn = gr.Button("Exporter le diagnostic (JSON)")
            with gr.Row():
                tech_file = gr.File(label="Rapport technique et fonctionnel", interactive=False)
                json_file = gr.File(label="Diagnostic JSON", interactive=False)
    truth_box = gr.Accordion("Vérité terrain (pour l'évaluation)", open=False)
    with truth_box:
        truth = gr.Markdown()

    fam.change(filt, [fam, fault], incident)
    fault.change(filt, [fam, fault], incident)
    ev = button.click(run, [incident, level, use_llm, top_n, log, only_sus, hist],
                      [kpis, result, fig, graph, fix, review, report, context, cp['chat'], truth, hist])
    ev.then(studio, [context, level, gr.State(0), anim], [wf, wf_detail])
    ev.then(dashboard, hist, [dkpis, p1, p2, hist_tbl])
    ev.then(copilot_view.evidence, context, cp['evidence'])
    ev.then(copilot_view.hero, context, cp['hero'])
    step.change(lambda c, lv, s, a: studio(c, lv, STEPS.index(s), a), [context, level, step, anim], [wf, wf_detail])
    anim.change(lambda c, lv, s, a: studio(c, lv, STEPS.index(s), a), [context, level, step, anim], [wf, wf_detail])
    replay_btn.click(replay, [context, level, anim], [wf, wf_detail])
    refresh.click(dashboard, hist, [dkpis, p1, p2, hist_tbl])
    cmp_btn.click(compare, [ca, cb, top_n], [pa, pb])
    tech_btn.click(tech_report, hist, tech_file)
    json_btn.click(export_json, context, json_file)
    blind.change(blind_mode, blind, [fault, truth_box])
    theme_btn.click(None, None, None, js=TOGGLE_JS)
    recheck.click(status_html, None, status)
    demo.load(status_html, None, status)
    demo.load(dashboard, hist, [dkpis, p1, p2, hist_tbl])

if __name__ == "__main__":
    try:
        demo.launch(css=CSS + copilot_view.CSS)
    except TypeError:
        demo.launch()

