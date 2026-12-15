"""Onglet Copilot : chat contextualise, panneau de preuves, styles de reponse."""
import html, json, os
from datetime import datetime
from pathlib import Path
import gradio as gr
from kubeops.ollama_status import pick_model

EXPORT = Path("results/rcaeval")
STYLES = {"Concise": "Reponds en 3 phrases maximum.",
          "Detaillee": "Reponds en trois parties courtes : Hypothese, Preuves (uniquement issues des donnees fournies), Limites.",
          "Checklist SRE": "Reponds par une checklist numerotee de verifications en lecture seule, sans rien modifier."}
SUGGESTIONS = [("🔍", "Pourquoi ce service est-il suspect ?"), ("🧭", "Quels services vérifier en premier ?"),
               ("⚠️", "Quels sont les risques de ce correctif ?"), ("📉", "Quelles informations réduiraient l'incertitude ?"),
               ("🔗", "Quels appels entre services sont concernés ?"), ("🧪", "Comment confirmer l'hypothèse sans rien modifier ?")]

CSS = """
.kx-hero{display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between;
 border:1px solid var(--border-color-primary);border-radius:16px;padding:12px 16px;margin-bottom:8px;
 background:linear-gradient(135deg,rgba(99,102,241,.10),rgba(6,182,212,.08))}
.kx-hero .t{font-weight:700;font-size:16px}.kx-hero .s{font-size:12px;color:var(--body-text-color-subdued)}
.kx-chip{display:inline-flex;gap:6px;align-items:center;border:1px solid var(--border-color-primary);
 border-radius:999px;padding:3px 11px;font-size:12px;background:var(--block-background-fill);margin:2px}
.kx-dot{width:8px;height:8px;border-radius:50%;display:inline-block}
#kx-chat{border-radius:18px;border:1px solid var(--border-color-primary);box-shadow:0 10px 30px rgba(99,102,241,.10);overflow:hidden}
#kx-chat .message{border-radius:16px !important;padding:12px 16px !important;line-height:1.6}
#kx-chat .user .message,#kx-chat .message.user{background:linear-gradient(135deg,#6366f1,#06b6d4) !important;color:#fff !important;border:none !important}
#kx-chat .bot .message,#kx-chat .message.bot{background:var(--block-background-fill) !important;
 border:1px solid var(--border-color-primary) !important;border-left:3px solid #6366f1 !important}
.kx-sug button{text-align:left !important;justify-content:flex-start !important;white-space:normal !important;
 border-radius:14px !important;min-height:54px;transition:transform .2s,box-shadow .2s}
.kx-sug button:hover{transform:translateY(-2px);box-shadow:0 8px 20px rgba(99,102,241,.18)}
.kx-ev{border:1px solid var(--border-color-primary);border-radius:16px;padding:14px;background:var(--block-background-fill)}
.kx-ev h4{margin:0 0 8px;font-size:13px;text-transform:uppercase;letter-spacing:.6px;color:var(--body-text-color-subdued)}
.kx-bar{margin:7px 0}.kx-bar .n{font-size:12px;display:flex;justify-content:space-between;gap:8px;word-break:break-all}
.kx-bar .b{height:7px;border-radius:6px;background:rgba(148,163,184,.25);overflow:hidden;margin-top:3px}
.kx-bar .b i{display:block;height:100%;border-radius:6px;background:linear-gradient(90deg,#6366f1,#06b6d4)}
.kx-edge{font-size:12px;color:var(--body-text-color-subdued);word-break:break-all}
.kx-guard{font-size:12px;color:var(--body-text-color-subdued);border-left:3px solid #d97706;padding:4px 10px;margin-top:6px}
"""


def hero(ctx=""):
    model, names = pick_model(os.environ.get("KUBEOPS_MODEL", "llama3.1:8b"))
    if names is None:
        dot, st = "#ef4444", "Ollama injoignable"
    elif not names:
        dot, st = "#f59e0b", "aucun modèle installé"
    else:
        dot, st = "#22c55e", f"{html.escape(str(model))} actif"
    chips = f'<span class="kx-chip"><span class="kx-dot" style="background:{dot}"></span>{st}</span>'
    if ctx:
        c = json.loads(ctx)
        chips += (f'<span class="kx-chip">Incident : {html.escape(str(c.get("incident", "")))}</span>'
                  f'<span class="kx-chip">{len(c.get("suspects", []))} suspect(s) · niveau {html.escape(str(c.get("niveau", "")))}</span>')
    else:
        chips += '<span class="kx-chip">Aucun incident : lancez un diagnostic</span>'
    return ('<div class="kx-hero"><div><div class="t">KubeOps Copilot</div><div class="s">Répond uniquement à partir '
            f'du diagnostic en cours. Validation humaine obligatoire.</div></div><div>{chips}</div></div>')


def evidence(ctx):
    if not ctx:
        return '<div class="kx-ev"><h4>Preuves</h4><div class="kx-edge">Le panneau se remplit après un diagnostic.</div></div>'
    c = json.loads(ctx)
    sc = c.get("scores_anomalie", {})
    top = max(sc.values(), default=1) or 1
    bars = "".join(f'<div class="kx-bar"><div class="n"><span>{html.escape(s)}</span><b>{v}</b></div>'
                   f'<div class="b"><i style="width:{min(100, 100 * v / top):.0f}%"></i></div></div>' for s, v in list(sc.items())[:6])
    edges = c.get("appels_appelant_appele", [])[:6]
    e_html = ("".join(f'<div class="kx-edge">{html.escape(str(a))} → {html.escape(str(b))}</div>' for a, b in edges)
              or '<div class="kx-edge">Aucun appel observé (pas de traces pour ce scénario).</div>')
    rem = c.get("correctif") or {}
    return (f'<div class="kx-ev"><h4>Scores d\'anomalie des suspects</h4>{bars or "Non disponible"}'
            f'<h4 style="margin-top:12px">Appels de traces concernés</h4>{e_html}'
            f'<h4 style="margin-top:12px">Correctif</h4><div class="kx-edge">Source : {html.escape(str(rem.get("source", "n/a")))}</div>'
            '<div class="kx-guard">Score d\'anomalie ≠ probabilité. Le niveau conforme est une couverture moyenne.</div></div>')


def build(base, context):
    head = gr.HTML(hero())
    with gr.Row():
        with gr.Column(scale=3, min_width=320):
            try:
                chat = gr.Chatbot(height="58vh", show_label=False, elem_id="kx-chat", **base.CHAT_KW)
            except TypeError:
                chat = gr.Chatbot(height=460, show_label=False, elem_id="kx-chat", **base.CHAT_KW)
            style = gr.Radio(list(STYLES), value="Detaillee", label="Style de réponse")
            with gr.Row():
                question = gr.Textbox(placeholder="Ex. Pourquoi ce service est-il suspect ?", show_label=False, scale=5, container=False)
                send = gr.Button("Envoyer", variant="primary", scale=1, min_width=110)
            gr.HTML('<div class="kx-guard">Le Copilot ne modifie rien. Toute action reste soumise à validation humaine.</div>')
            with gr.Row():
                clear = gr.Button("Effacer", size="sm")
                export = gr.Button("Exporter la conversation (.md)", size="sm")
            exp_file = gr.File(label="Conversation exportée", interactive=False)
        with gr.Column(scale=2, min_width=260):
            ev = gr.HTML(evidence(""))
            gr.Markdown("**Suggestions**")
            sug = []
            with gr.Column(elem_classes="kx-sug"):
                for ic, s in SUGGESTIONS:
                    sug.append((gr.Button(f"{ic}  {s}"), s))

    def ask(q, history, ctx, st):
        q = (q or "").strip()
        if not q:
            yield history, ""
            return
        n = len(history or [])
        for h, box in base.ask(f"{STYLES[st]}\n\nQuestion : {q}", history, ctx):
            h = list(h)
            if len(h) > n and isinstance(h[n], dict) and h[n].get("role") == "user":
                h[n] = {**h[n], "content": q}
            yield h, box

    def do_export(h):
        if not h:
            raise gr.Error("Conversation vide.")
        EXPORT.mkdir(parents=True, exist_ok=True)
        p = EXPORT / f"conversation_{datetime.now():%Y%m%d_%H%M%S}.md"
        lines = ["# Conversation KubeOps Copilot", ""]
        for m in h:
            lines += [f"**{'Utilisateur' if m.get('role') == 'user' else 'Copilot'}** : {base.text_of(m.get('content', ''))}", ""]
        p.write_text("\n".join(lines), encoding="utf-8")
        return str(p)

    question.submit(ask, [question, chat, context, style], [chat, question])
    send.click(ask, [question, chat, context, style], [chat, question])
    for b, s in sug:
        b.click(lambda t=s: t, None, question).then(ask, [question, chat, context, style], [chat, question])
    clear.click(lambda: [], None, chat)
    export.click(do_export, chat, exp_file)
    return {"hero": head, "evidence": ev, "chat": chat}
