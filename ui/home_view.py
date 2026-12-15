import gradio as gr

CARDS = [
    ("live", "01", "Monitoring en direct", "Rejeu du flux de mesures, détection, ensemble de suspects, correctif proposé, décision humaine.", "#6366f1", "#8b5cf6"),
    ("hist", "02", "Historique et décisions", "Alertes passées et décisions humaines, journalisées pour l'audit.", "#8b5cf6", "#ec4899"),
    ("perf", "03", "Performance mesurée", "Moniteur v1 contre v2 sur les répétitions de test, avec l'ensemble conforme.", "#06b6d4", "#6366f1"),
    ("manual", "04", "Diagnostic manuel", "Incident RCAEval au choix : Studio d'agents, schéma du problème, Copilot, rapport PDF.", "#10b981", "#06b6d4"),
]

HERO = """
<div class="hv-hero">
  <span class="hv-badge"><i></i>Projet de recherche · Master</span>
  <h1 class="hv-title">Trouver la cause racine,<br><span>sans jamais agir seul.</span></h1>
  <p class="hv-sub">KubeOps-AI localise la panne dans une application microservices, donne un <b>ensemble de suspects</b>
  à couverture contrôlée (prédiction conforme), propose un correctif borné, et laisse la décision à l'humain.</p>
</div>
<div class="hv-kpis">
  <div class="hv-kpi"><b style="--c:#6366f1">268</b><span>scénarios éligibles sur 270</span></div>
  <div class="hv-kpi"><b style="--c:#8b5cf6">3</b><span>systèmes : Online Boutique, Sock Shop, Train Ticket</span></div>
  <div class="hv-kpi"><b style="--c:#06b6d4">90 · 95 · 99 %</b><span>niveaux de la prédiction conforme</span></div>
  <div class="hv-kpi"><b style="--c:#10b981">0</b><span>cluster modifié, validation humaine obligatoire</span></div>
</div>
<div class="hv-h">Explorer</div>
"""

PIPE = """
<div class="hv-h">Chaîne de décision</div>
<div class="hv-pipe">
  <div class="hv-step"><i>1</i><b>Mesures</b><span>métriques à 1 Hz</span></div>
  <div class="hv-step"><i>2</i><b>Score E0</b><span>médiane + MAD robuste</span></div>
  <div class="hv-step"><i>3</i><b>Prédiction conforme</b><span>ensemble de suspects</span></div>
  <div class="hv-step"><i>4</i><b>Codeur + Juge</b><span>correctif borné</span></div>
  <div class="hv-step hv-last"><i>5</i><b>Décision humaine</b><span>patch · diagnostic · escalade</span></div>
</div>
<div class="hv-note"><b>Lecture prudente.</b> Prototype de recherche : la couverture conforme est une moyenne
(plus basse pour les pannes delay et loss), la qualité des correctifs du LLM n'est pas évaluée,
et rien n'a été appliqué à un vrai cluster Kubernetes.</div>
"""

HOME_CSS = """
.hv-hero {padding: 34px 6px 8px;}
.hv-badge {display: inline-flex; align-items: center; gap: 8px; padding: 6px 14px; border-radius: 999px; font-size: .78rem; font-weight: 600;
  color: var(--kv-a1); background: var(--kv-soft); border: 1px solid var(--kv-border);}
.hv-badge i {width: 8px; height: 8px; border-radius: 50%; background: linear-gradient(135deg,#6366f1,#06b6d4);}
h1.hv-title {font-size: 3rem !important; line-height: 1.08 !important; margin: 16px 0 12px !important; color: var(--kv-text) !important;
  background: none !important; -webkit-text-fill-color: initial;}
.hv-title span {background: linear-gradient(90deg,#6366f1,#8b5cf6 50%,#06b6d4); -webkit-background-clip: text; background-clip: text; color: transparent;}
.hv-sub {max-width: 760px; font-size: 1.08rem; line-height: 1.6; color: var(--kv-muted);}
.hv-sub b {color: var(--kv-text);}
.hv-kpis {display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 22px 0 6px;}
.hv-kpi {background: var(--kv-card); border: 1px solid var(--kv-border); border-radius: 14px; padding: 18px 20px; box-shadow: var(--kv-shadow); position: relative; overflow: hidden;}
.hv-kpi::before {content: ""; position: absolute; left: 0; top: 0; right: 0; height: 3px; background: var(--c, #6366f1);}
.hv-kpi b {display: block; font-size: 1.75rem; font-weight: 800; letter-spacing: -0.03em; color: var(--c); }
.hv-kpi span {display: block; margin-top: 4px; font-size: .82rem; color: var(--kv-muted); line-height: 1.4;}
.hv-h {font-size: .78rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; color: var(--kv-muted); margin: 22px 0 10px;}
.nav-card {position: relative; background: var(--kv-card) !important; border: 1px solid var(--kv-border) !important; border-radius: 16px !important;
  padding: 20px !important; box-shadow: var(--kv-shadow); transition: transform .15s, box-shadow .15s, border-color .15s; min-width: 220px !important;}
.nav-card:hover {transform: translateY(-3px); border-color: var(--kv-a1) !important; box-shadow: 0 18px 40px -12px rgba(99,102,241,.35);}
.nav-card .block {padding: 0 !important;}
.nc-ico {width: 42px; height: 42px; border-radius: 12px; display: grid; place-items: center; color: #fff; font-weight: 700; font-size: .9rem;
  font-family: 'JetBrains Mono', monospace; margin-bottom: 14px; box-shadow: 0 6px 16px -4px rgba(99,102,241,.5);}
.nc-t {font-size: 1.12rem; font-weight: 700; letter-spacing: -0.02em; color: var(--kv-text);}
.nc-d {font-size: .88rem; color: var(--kv-muted); line-height: 1.5; margin: 6px 0 14px; min-height: 64px;}
.nc-go {font-size: .85rem; font-weight: 600; color: var(--kv-a1);}
.nav-card button.nc-hit {position: absolute !important; inset: 0 !important; width: 100% !important; height: 100% !important;
  opacity: 0 !important; z-index: 5; cursor: pointer; margin: 0 !important;}
.hv-pipe {display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px;}
.hv-step {background: var(--kv-card); border: 1px solid var(--kv-border); border-radius: 14px; padding: 16px; position: relative; box-shadow: var(--kv-shadow);}
.hv-step i {font-style: normal; display: inline-grid; place-items: center; width: 26px; height: 26px; border-radius: 8px; font-size: .78rem; font-weight: 700;
  color: #fff; background: linear-gradient(135deg,#6366f1,#8b5cf6); margin-bottom: 10px;}
.hv-step b {display: block; font-size: .95rem; color: var(--kv-text);}
.hv-step span {display: block; font-size: .78rem; color: var(--kv-muted); margin-top: 3px;}
.hv-last {border-color: #10b981;} .hv-last i {background: linear-gradient(135deg,#10b981,#06b6d4);}
.hv-note {margin-top: 16px; padding: 12px 16px; border-radius: 12px; font-size: .86rem; line-height: 1.55; color: var(--kv-muted);
  background: var(--kv-soft); border: 1px solid var(--kv-border);}
.hv-note b {color: var(--kv-text);}
@media (max-width: 900px) {.hv-kpis {grid-template-columns: repeat(2,1fr);} .hv-pipe {grid-template-columns: 1fr 1fr;} h1.hv-title {font-size: 2.2rem !important;}}
"""


def build_home():
    navs = []
    gr.HTML(HERO)
    with gr.Row(equal_height=True):
        for key, num, title, desc, c1, c2 in CARDS:
            with gr.Column(elem_classes="nav-card", min_width=220):
                gr.HTML(
                    f'<div class="nc-ico" style="background:linear-gradient(135deg,{c1},{c2})">{num}</div>'
                    f'<div class="nc-t">{title}</div><div class="nc-d">{desc}</div><div class="nc-go">Ouvrir →</div>'
                )
                b = gr.Button("Ouvrir", elem_classes="nc-hit")
                navs.append((key, b))
    gr.HTML(PIPE)
    return navs
