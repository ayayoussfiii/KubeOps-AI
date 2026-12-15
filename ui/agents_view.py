"""Vue workflow des etapes reelles du diagnostic RCAEval. Lit uniquement le contexte JSON."""
import html
import json

CSS = """
<style>
.ag-wrap{display:flex;flex-direction:column;gap:0;color:#e6ebf5}
.ag-step{border:1px solid #1f2a48;border-radius:12px;background:#10172b;padding:12px 16px;position:relative}
.ag-link{width:2px;height:18px;background:linear-gradient(#22d3ee,#7c3aed);margin:0 0 0 28px}
.ag-h{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.ag-n{font-weight:700;color:#22d3ee}
.ag-t{font-weight:600}
.ag-b{font-size:11px;padding:2px 9px;border-radius:999px;border:1px solid #2b3a63;color:#c9d3ea;background:#0d1324}
.ag-b.llm{border-color:#7c3aed;color:#c4b5fd}.ag-b.hum{border-color:#f59e0b;color:#fbbf24}
.ag-b.off{border-color:#475569;color:#93a0bd}
.ag-o{font-size:13px;color:#c9d3ea;margin-top:6px;word-break:break-word}
.ag-s{font-size:12px;color:#93a0bd;margin-top:4px}
.ag-off{opacity:.55;border-style:dashed}
</style>
"""


def _step(n, title, kind, kcls, out, sub=""):
    return (f'<div class="ag-step"><div class="ag-h"><span class="ag-n">{n}</span>'
            f'<span class="ag-t">{html.escape(title)}</span><span class="ag-b {kcls}">{html.escape(kind)}</span></div>'
            f'<div class="ag-o">{out}</div><div class="ag-s">{html.escape(sub)}</div></div>')


def _off(title, why):
    return (f'<div class="ag-step ag-off"><div class="ag-h"><span class="ag-t">{html.escape(title)}</span>'
            f'<span class="ag-b off">non implemente</span></div><div class="ag-s">{html.escape(why)}</div></div>')


def workflow_html(ctx, level):
    if not ctx:
        return '<div class="kx-empty">Lancez un diagnostic pour voir le workflow.</div>'
    c = json.loads(ctx)
    sus, rem, rev = c.get("suspects", []), c.get("correctif") or {}, c.get("revue")
    sc = c.get("scores_anomalie", {})
    link = '<div class="ag-link"></div>'
    steps = []
    top = ", ".join(f"{html.escape(s)} ({sc.get(s, 0)})" for s in sus[:3])
    steps.append(_step("1", "Detective", "statistique", "",
                       f"Classe les services par score d'anomalie. En tete : {top or 'aucun'}.",
                       "Score = moyenne des 3 meilleurs ecarts de mediane (post/pre), plafond 100."))
    steps.append(_step("2", "Conforme (ensemble)", "statistique", "",
                       f"{len(sus)} service(s) dans l'ensemble au niveau {html.escape(level)}.",
                       "Couverture moyenne visee, pas la probabilite que ce service soit la cause."))
    if len(sus) == 1:
        src = rem.get("source", "inconnu")
        fb = rem.get("fallback_reason")
        kind, kc = ("LLM (Ollama)", "llm") if src == "api" else ("gabarit fixe", "")
        out = f"Action : {html.escape(str(rem.get('action', 'n/a')))}. Source : {html.escape(str(src))}."
        if fb:
            out += f" Repli : {html.escape(str(fb))}"
        steps.append(_step("3", "Codeur", kind, kc, out, f"{len(rem.get('steps', []))} etape(s) proposee(s)."))
    else:
        steps.append(_step("3", "Escalade humaine", "decision humaine", "hum",
                           f"{len(sus)} services plausibles : pas de correctif automatique.",
                           "Verification manuelle des services de l'ensemble."))
    if rev:
        items = " ; ".join(f"{html.escape(str(k))} = {html.escape(str(v))[:60]}" for k, v in rev.items()
                           if not isinstance(v, (dict, list)))
        steps.append(_step("4", "Juge", "revue", "", items or "Revue disponible (voir onglet Correctif).",
                           "Contenu tel que renvoye par la chaine."))
    else:
        steps.append(_step("4", "Juge", "revue", "", "Aucune revue renvoyee pour cet incident."))
    steps.append(_step("5", "Validation humaine", "decision humaine", "hum",
                       "Obligatoire avant toute action. Rien n'est applique par cette interface.", ""))
    steps += [_off("Surveillance continue", "Les incidents sont des scenarios enregistres, pas un flux en direct."),
              _off("Recherche (RAG)", "Pas de recherche documentaire dans cette chaine."),
              _off("Critique independante", "Le Juge est la seule etape de relecture.")]
    body = link.join(steps)
    return CSS + f'<div class="ag-wrap">{body}</div>'
