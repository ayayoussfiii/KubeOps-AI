"""Composants visuels du tableau de bord KubeOps-AI : thèmes sombre et clair."""
import html
import math

from common.graph import EDGES, NODES
from gnn.predict import needs_human

esc = html.escape

CSS = """
/* Palette claire (par défaut du CSS) */
html body, html body .gradio-container {
  --bg: #f3f6fb; --panel: #ffffff; --panel2: #eef2f8; --inset: #f8fafc; --line: rgba(15,23,42,.13);
  --tx: #0f172a; --tx2: #475569; --tx3: #94a3b8; --acc: #0891b2; --acc-t: #0e7490;
  --hot: #ea580c; --hot-t: #c2410c; --ok: #059669; --ok-t: #065f46; --warn: #d97706; --warn-t: #92400e;
  --track: #e2e8f0; --edge: #cbd5e1; --code: #f1f5f9; --btn-a: #0891b2; --btn-b: #4f46e5; --btn-fg: #ffffff;
  --card-a: #ffffff; --card-b: #f8fafc; --shadow: 0 10px 28px rgba(15,23,42,.08);
  --glow1: rgba(8,145,178,.10); --glow2: rgba(99,102,241,.10); --heat0: #f1f5f9; --heat1: #0891b2;
}
/* Palette sombre */
html body.dark, html body.dark .gradio-container {
  --bg: #070b14; --panel: #0d1424; --panel2: #111a2e; --inset: #0a1020; --line: rgba(148,163,184,.16);
  --tx: #e6edf7; --tx2: #8b9ab3; --tx3: #64748b; --acc: #22d3ee; --acc-t: #67e8f9;
  --hot: #fb923c; --hot-t: #fdba74; --ok: #34d399; --ok-t: #a7f3d0; --warn: #fbbf24; --warn-t: #fde68a;
  --track: #1b2740; --edge: #334155; --code: #060a14; --btn-a: #22d3ee; --btn-b: #6366f1; --btn-fg: #04101f;
  --card-a: rgba(17,26,46,.92); --card-b: rgba(10,16,32,.92); --shadow: 0 14px 36px rgba(0,0,0,.35);
  --glow1: rgba(34,211,238,.10); --glow2: rgba(139,92,246,.13); --heat0: #0f172a; --heat1: #0891b2;
}
html body {background: var(--bg) !important;}
html body .gradio-container {
  max-width: 1440px !important; margin: 0 auto !important; padding-top: 10px !important;
  --body-background-fill: var(--bg); --background-fill-primary: var(--panel); --background-fill-secondary: var(--inset);
  --block-background-fill: transparent; --block-border-width: 0px; --block-shadow: none;
  --block-label-background-fill: transparent; --block-label-text-color: var(--tx2); --block-title-text-color: var(--tx);
  --border-color-primary: var(--line); --border-color-accent: var(--acc);
  --body-text-color: var(--tx); --body-text-color-subdued: var(--tx2);
  --input-background-fill: var(--inset); --input-background-fill-focus: var(--panel);
  --input-border-color: var(--line); --input-border-color-focus: var(--acc); --input-shadow: none;
  --input-shadow-focus: 0 0 0 3px color-mix(in srgb, var(--acc) 20%, transparent);
  --button-secondary-background-fill: var(--panel2); --button-secondary-background-fill-hover: var(--line);
  --button-secondary-text-color: var(--tx); --button-secondary-border-color: var(--line);
  --color-accent: var(--acc); --color-accent-soft: color-mix(in srgb, var(--acc) 14%, transparent);
  --code-background-fill: var(--code); --panel-background-fill: var(--panel);
  --table-even-background-fill: var(--panel); --table-odd-background-fill: var(--inset);
  background:
    radial-gradient(1100px 520px at 8% -8%, var(--glow1), transparent 60%),
    radial-gradient(900px 480px at 100% 0%, var(--glow2), transparent 55%), var(--bg) !important;
  color: var(--tx);
}
footer {display: none !important;}
@keyframes rise {from {opacity: 0; transform: translateY(8px);} to {opacity: 1; transform: none;}}
@keyframes flow {to {stroke-dashoffset: -22;}}
@keyframes pulse {0% {opacity: .8; transform: scale(1);} 100% {opacity: 0; transform: scale(1.25);}}
@keyframes spin {to {transform: rotate(360deg);}}
@keyframes blink {0%, 100% {opacity: 1;} 50% {opacity: .35;}}
@keyframes grow {from {transform: scaleX(0);}}
@keyframes ringin {from {stroke-dasharray: 0 200;}}

/* En-tête */
.top {display: flex; justify-content: space-between; align-items: center; gap: 14px; flex-wrap: wrap;
      padding: 10px 6px 18px; border-bottom: 1px solid var(--line); margin-bottom: 14px;}
.brand {display: flex; align-items: center; gap: 14px;}
.logo {width: 46px; height: 46px; border-radius: 14px; display: grid; place-items: center;
       background: linear-gradient(135deg, var(--btn-a), var(--btn-b)); box-shadow: 0 8px 28px color-mix(in srgb, var(--btn-b) 40%, transparent);}
.top h1 {margin: 0; font-size: 26px; font-weight: 700; letter-spacing: -.02em;
         background: linear-gradient(90deg, var(--tx), var(--acc-t)); -webkit-background-clip: text;
         background-clip: text; color: transparent;}
.top p {margin: 2px 0 0; color: var(--tx2); font-size: 13.5px;}
.top .right {display: flex; align-items: center; flex-wrap: wrap; gap: 8px;}
.pill {display: inline-flex; align-items: center; gap: 8px; padding: 6px 14px; border-radius: 999px; font-size: 12.5px;
       font-weight: 500; background: var(--panel); border: 1px solid var(--line); color: var(--tx2);}
.pill.warn {border-color: color-mix(in srgb, var(--warn) 50%, transparent); color: var(--warn-t);
            background: color-mix(in srgb, var(--warn) 10%, transparent);}
.pill .live {width: 8px; height: 8px; border-radius: 50%; background: var(--ok); box-shadow: 0 0 10px var(--ok);
             animation: blink 1.6s infinite;}
.tgl {cursor: pointer; display: inline-flex; align-items: center; gap: 8px; padding: 6px 16px; border-radius: 999px;
      font: 600 12.5px Inter, sans-serif; color: var(--tx); background: var(--panel2); border: 1px solid var(--line);
      transition: transform .15s, border-color .15s;}
.tgl:hover {transform: translateY(-1px); border-color: var(--acc);}
body.dark .ic-sun, body:not(.dark) .ic-moon {display: inline;}
body.dark .ic-moon, body:not(.dark) .ic-sun {display: none;}

/* Barre latérale */
.side {position: sticky; top: 12px; align-self: flex-start; gap: 10px !important;}
.side-title {font-size: 11.5px; letter-spacing: .12em; text-transform: uppercase; color: var(--tx2);
             font-weight: 600; margin: 14px 2px 6px;}
.go {height: 50px !important; font-size: 15px !important;}
button.primary {background: linear-gradient(135deg, var(--btn-a), var(--btn-b)) !important; color: var(--btn-fg) !important;
                font-weight: 700 !important; border: none !important;
                box-shadow: 0 8px 24px color-mix(in srgb, var(--btn-a) 28%, transparent);
                transition: transform .15s, box-shadow .15s;}
button.primary:hover {transform: translateY(-1px); box-shadow: 0 12px 30px color-mix(in srgb, var(--btn-a) 40%, transparent);}
button.chip {border-radius: 999px !important; font-size: 12.5px !important; padding: 4px 14px !important;
             border: 1px solid color-mix(in srgb, var(--acc) 40%, transparent) !important; color: var(--acc-t) !important;
             background: color-mix(in srgb, var(--acc) 8%, transparent) !important;}
button.chip:hover {background: color-mix(in srgb, var(--acc) 18%, transparent) !important;}
button[role="tab"] {color: var(--tx2) !important; font-weight: 500 !important; border: none !important;
                    background: transparent !important;}
button[role="tab"][aria-selected="true"] {color: var(--tx) !important; box-shadow: inset 0 -2px 0 var(--acc) !important;}

/* Cycle des agents */
.pipe {display: flex; flex-direction: column; gap: 2px;}
.st {position: relative; display: flex; gap: 12px; padding: 9px 4px; align-items: flex-start;}
.st:not(:last-child)::after {content: ""; position: absolute; left: 17px; top: 38px; bottom: -8px; width: 2px;
                             background: var(--track);}
.st.done:not(:last-child)::after {background: linear-gradient(var(--ok), var(--track));}
.bub {flex: none; width: 28px; height: 28px; border-radius: 50%; display: grid; place-items: center;
      font-size: 12.5px; font-weight: 700; background: var(--panel2); color: var(--tx3); border: 2px solid var(--track);}
.st .tx {display: flex; flex-direction: column; gap: 1px;}
.st .tx b {font-size: 13.5px; color: var(--tx); font-weight: 600;}
.st .tx span {font-size: 12px; color: var(--tx2); line-height: 1.35;}
.st.done .bub {background: color-mix(in srgb, var(--ok) 14%, transparent); color: var(--ok); border-color: var(--ok);}
.st.warn .bub {background: color-mix(in srgb, var(--warn) 14%, transparent); color: var(--warn); border-color: var(--warn);}
.st.run .bub {color: var(--acc); border-color: var(--acc) var(--track) var(--track) var(--track);
              animation: spin 1s linear infinite; animation-delay: var(--d);}
.st.run .tx span {animation: blink 1.2s infinite; animation-delay: var(--d);}

/* Cartes */
.card {background: linear-gradient(180deg, var(--card-a), var(--card-b)); border: 1px solid var(--line);
       border-radius: 18px; padding: 18px 20px; height: 100%; box-shadow: var(--shadow); animation: rise .5s ease both;}
.card h4 {margin: 0 0 4px; font-size: 15px; font-weight: 600; color: var(--tx);}
.card .sub {margin: 0 0 12px; font-size: 13px; color: var(--tx2);}
.skel {height: 120px; border-radius: 12px; background: linear-gradient(90deg, var(--inset), var(--panel2), var(--inset));
       background-size: 200% 100%; animation: blink 1.8s infinite;}
.kpis {display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 12px;}
@media (max-width: 900px) {.kpis {grid-template-columns: repeat(2, 1fr);}}
.kpi {position: relative; overflow: hidden; display: flex; justify-content: space-between; align-items: center; gap: 10px;
      background: linear-gradient(180deg, var(--card-a), var(--card-b)); border: 1px solid var(--line);
      border-radius: 16px; padding: 16px 18px; box-shadow: var(--shadow); animation: rise .5s ease both;}
.kpi::before {content: ""; position: absolute; left: 0; top: 0; right: 0; height: 3px; background: var(--edge);}
.kpi.ok::before {background: linear-gradient(90deg, var(--ok), var(--acc));}
.kpi.human::before {background: linear-gradient(90deg, var(--warn), var(--hot));}
.kpi.acc::before {background: linear-gradient(90deg, var(--btn-a), var(--btn-b));}
.kpi .l {font-size: 12.5px; color: var(--tx2); text-transform: uppercase; letter-spacing: .06em;}
.kpi .v {font-size: 24px; font-weight: 700; color: var(--tx); margin-top: 4px; letter-spacing: -.01em;}
.kpi .d {font-size: 12.5px; color: var(--tx2); margin-top: 2px;}
.kpi.idle .v {color: var(--tx3);}
.ring {width: 58px; height: 58px; flex: none;}
.rg-bg {fill: none; stroke: var(--track); stroke-width: 6;}
.rg-fg {fill: none; stroke-width: 6; stroke-linecap: round; animation: ringin 1s ease both;}
.rg-t {font: 700 13px Inter, sans-serif; fill: var(--tx);}
.dots {display: flex; gap: 6px; margin-top: 8px;}
.dot {width: 12px; height: 12px; border-radius: 50%; background: var(--track);}
.dot.on {background: var(--hot); box-shadow: 0 0 10px var(--hot);}
.banner {border-radius: 14px; padding: 13px 18px; font-size: 14.5px; border: 1px solid; margin: 4px 0 8px;}
.banner.ok {background: color-mix(in srgb, var(--ok) 10%, transparent); border-color: color-mix(in srgb, var(--ok) 45%, transparent); color: var(--ok-t);}
.banner.human {background: color-mix(in srgb, var(--warn) 10%, transparent); border-color: color-mix(in srgb, var(--warn) 45%, transparent); color: var(--warn-t);}
.banner code {background: color-mix(in srgb, var(--tx2) 18%, transparent); padding: 1px 6px; border-radius: 6px;}

/* Graphique des services */
.topo .edge {stroke: var(--edge); stroke-width: 1.7; stroke-dasharray: 5 6; animation: flow 1.2s linear infinite;}
.topo .edge.hot {stroke: var(--hot); stroke-width: 2.2;}
.topo .nd {cursor: pointer;}
.topo .nm {font: 600 12.5px Inter, sans-serif; fill: var(--tx);}
.topo .pc {font: 500 11.5px Inter, sans-serif; fill: var(--tx2);}
.topo .trk {fill: var(--track);}
.topo .pulse {fill: none; stroke: var(--hot); stroke-width: 2; transform-box: fill-box; transform-origin: center;
              animation: pulse 1.8s ease-out infinite;}
.topo .tip {opacity: 0; pointer-events: none; transition: opacity .15s;}
.topo .tip rect {fill: var(--panel); stroke: var(--acc); stroke-opacity: .6;}
.topo .th {font: 700 12px Inter, sans-serif; fill: var(--acc-t);}
.topo .tk {font: 400 11.5px Inter, sans-serif; fill: var(--tx2);}
.topo .tv {font: 600 11.5px JetBrains Mono, monospace; fill: var(--tx);}
.prob .lb {font: 500 13px Inter, sans-serif; fill: var(--tx);}
.prob .vl {font: 500 12.5px JetBrains Mono, monospace; fill: var(--tx2);}
.prob .bg {fill: var(--track);}
.prob .pbar {transform-box: fill-box; transform-origin: left; animation: grow .9s ease both;}
.prob .bd {fill: color-mix(in srgb, var(--hot) 16%, transparent);}
.prob .bt {font: 600 11.5px Inter, sans-serif; fill: var(--hot-t);}

/* Heatmap */
table.h {width: 100%; border-collapse: separate; border-spacing: 4px; font-size: 13.5px;}
table.h th {text-align: center; font-weight: 600; color: var(--tx2); padding: 6px; background: transparent !important;
            font-size: 12px; text-transform: uppercase; letter-spacing: .05em;}
table.h td {text-align: center; padding: 12px 6px; border-radius: 10px; border: none !important;
            font-variant-numeric: tabular-nums; font-family: 'JetBrains Mono', monospace;}
table.h td.s {text-align: left; font-family: Inter, sans-serif; background: var(--panel2) !important; color: var(--tx);}
table.h td.s.sus {background: color-mix(in srgb, var(--hot) 14%, transparent) !important; font-weight: 600;
                  box-shadow: inset 3px 0 0 var(--hot);}
table.h td.mx {box-shadow: 0 0 0 1px var(--hot) inset;}
.leg {font-size: 12.5px; color: var(--tx2); margin-top: 8px;}

/* Rapport et coûts */
.rep {color: var(--tx); line-height: 1.6;}
.rep h2 {font-size: 22px; margin: 0 0 4px; color: var(--tx);}
.rep h3 {font-size: 16px; margin: 26px 0 8px; color: var(--acc-t);}
.rep pre {background: var(--code); border: 1px solid var(--line); padding: 12px; border-radius: 10px;
          overflow-x: auto; font-size: 12.5px; white-space: pre-wrap; color: var(--tx);}
.rep table.t {border-collapse: collapse; width: 100%; font-size: 14px;}
.rep table.t th, .rep table.t td {border-bottom: 1px solid var(--line); padding: 8px 10px; text-align: left;}
.rep table.t th {color: var(--tx2); font-weight: 600;}
.rep .meta {color: var(--tx2); font-size: 13px;}
.rep .warn {background: color-mix(in srgb, var(--warn) 10%, transparent); border: 1px solid color-mix(in srgb, var(--warn) 45%, transparent);
            border-radius: 10px; padding: 10px 14px; font-size: 13.5px; color: var(--warn-t);}
.tag {display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 12.5px; font-weight: 600;}
.tag.up {background: color-mix(in srgb, var(--hot) 18%, transparent); color: var(--hot-t);}
.tag.down {background: color-mix(in srgb, #3b82f6 18%, transparent); color: var(--acc-t);}
.tag.keep {background: color-mix(in srgb, var(--ok) 16%, transparent); color: var(--ok-t);}
.bar {display: flex; align-items: center; gap: 10px;}
.bar i {display: block; height: 8px; border-radius: 4px; background: linear-gradient(90deg, var(--btn-a), var(--btn-b));}
"""
# Infobulles du graphe : une règle par service (le survol d'un noeud affiche son infobulle)
CSS += "".join(f'.topo:has(.nd[data-n="{n}"]:hover) .tip[data-n="{n}"] {{opacity: 1;}}\n' for n in NODES)

# Thème : sombre par défaut, ou le dernier choix mémorisé dans le navigateur
JS = ("() => { let t = null; try { t = localStorage.getItem('kubeops-theme'); } catch (e) {} "
      "document.body.classList.toggle('dark', t !== 'light'); }")
TOGGLE_JS = ("document.body.classList.toggle('dark'); try { localStorage.setItem('kubeops-theme', "
             "document.body.classList.contains('dark') ? 'dark' : 'light'); } catch (e) {}")


def mix(t, a, b):
    t = max(0.0, min(1.0, t))
    return "#%02x%02x%02x" % tuple(round(a[i] + (b[i] - a[i]) * t) for i in range(3))


POS = {"Frontend": (80, 150), "APIGateway": (250, 150), "Auth": (425, 70),
       "Payment": (425, 230), "Database": (570, 150)}


def topo_svg(p, ens, graph=None):
    top = max(p.values()) or 1
    s = ('<svg class="topo" viewBox="0 0 650 300" width="100%" role="img" aria-label="Graphe des services">'
         '<defs>'
         '<marker id="arw" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
         '<path d="M0 0L10 5L0 10z" style="fill:var(--edge)"/></marker>'
         '<marker id="arh" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
         '<path d="M0 0L10 5L0 10z" style="fill:var(--hot)"/></marker>'
         '<filter id="glow" x="-40%" y="-40%" width="180%" height="180%"><feGaussianBlur stdDeviation="6" result="b"/>'
         '<feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter></defs>')
    for a, b in EDGES:
        (ax, ay), (bx, by) = POS[a], POS[b]
        hot = a in ens
        s += (f'<line class="edge{" hot" if hot else ""}" x1="{ax + 62}" y1="{ay}" x2="{bx - 66}" y2="{by}" '
              f'marker-end="url(#{"arh" if hot else "arw"})"/>')
    for n, (x, y) in POS.items():
        inside = n in ens
        v = p[n]
        t = v / top
        if inside:
            fill = f"color-mix(in srgb, var(--hot) {int(10 + 18 * t)}%, var(--panel))"
            stroke = f"color-mix(in srgb, var(--hot) {int(45 + 55 * t)}%, var(--edge))"
        else:
            fill, stroke = "var(--panel)", "var(--edge)"
        bar = "var(--hot)" if inside else "var(--tx3)"
        glow = ' filter="url(#glow)"' if inside else ""
        s += f'<g class="nd{" sus" if inside else ""}" data-n="{n}">'
        if inside:
            s += f'<rect class="pulse" x="{x - 62}" y="{y - 28}" width="124" height="56" rx="14"/>'
        s += (f'<rect x="{x - 62}" y="{y - 28}" width="124" height="56" rx="14" '
              f'style="fill:{fill};stroke:{stroke};stroke-width:{2.2 if inside else 1.3}"{glow}/>')
        s += (f'<text class="nm" x="{x}" y="{y - 6}" text-anchor="middle">{esc(n)}</text>'
              f'<text class="pc" x="{x}" y="{y + 9}" text-anchor="middle">{v * 100:.1f} %</text>'
              f'<rect class="trk" x="{x - 44}" y="{y + 16}" width="88" height="4" rx="2"/>'
              f'<rect x="{x - 44}" y="{y + 16}" width="{max(2, 88 * t):.0f}" height="4" rx="2" style="fill:{bar}"/></g>')
    if graph is not None:
        for n, (x, y) in POS.items():
            m = graph.nodes[n]
            tx = min(max(x - 80, 6), 650 - 166)
            ty = y + 34 if y < 120 else y - 34 - 94
            rows = [("CPU", f"{float(m['cpu']):.1f} %"), ("Latence", f"{float(m['latency']):.1f} ms"),
                    ("Erreurs", f"{float(m['error']):.1f} /10"), ("RAM", f"{float(m['memory']):.1f} %")]
            s += (f'<g class="tip" data-n="{n}" transform="translate({tx} {ty})">'
                  f'<rect width="160" height="94" rx="10"/><text class="th" x="12" y="18">{esc(n)}</text>')
            for i, (k, val) in enumerate(rows):
                yy = 38 + i * 16
                s += (f'<text class="tk" x="12" y="{yy}">{k}</text>'
                      f'<text class="tv" x="148" y="{yy}" text-anchor="end">{val}</text>')
            s += "</g>"
    return s + "</svg>"


def prob_svg(p, ens):
    rows = sorted(p.items(), key=lambda kv: -kv[1])
    s = (f'<svg class="prob" viewBox="0 0 560 {len(rows) * 44 + 8}" width="100%" role="img" '
         'aria-label="Probabilités par service"><defs>'
         '<linearGradient id="gor" x1="0" x2="1"><stop offset="0" stop-color="#f59e0b"/><stop offset="1" stop-color="#ef4444"/></linearGradient>'
         '<linearGradient id="gsl" x1="0" x2="1"><stop offset="0" stop-color="#64748b"/><stop offset="1" stop-color="#94a3b8"/></linearGradient>'
         '</defs>')
    for i, (n, v) in enumerate(rows):
        y = i * 44 + 6
        inside = n in ens
        s += (f'<text class="lb" x="0" y="{y + 20}">{esc(n)}</text>'
              f'<rect class="bg" x="104" y="{y + 6}" width="300" height="18" rx="9"/>'
              f'<rect class="pbar" x="104" y="{y + 6}" width="{max(4, 300 * v):.0f}" height="18" rx="9" '
              f'fill="url(#{"gor" if inside else "gsl"})"/>'
              f'<text class="vl" x="414" y="{y + 20}">{v * 100:.1f} %</text>')
        if inside:
            s += (f'<rect class="bd" x="474" y="{y + 4}" width="84" height="22" rx="11"/>'
                  f'<text class="bt" x="516" y="{y + 19}" text-anchor="middle">à vérifier</text>')
    return s + "</svg>"


def heat_html(graph, ens):
    cols = [("cpu", "CPU %"), ("latency", "Latence ms"), ("error", "Erreurs /10"), ("memory", "RAM %")]
    peak = {c: max(float(graph.nodes[n][c]) for n in NODES) or 1.0 for c, _ in cols}
    out = "<table class='h'><tr><th></th>" + "".join(f"<th>{l}</th>" for _, l in cols) + "</tr>"
    for n in NODES:
        out += f"<tr><td class='s{' sus' if n in ens else ''}'>{esc(n)}</td>"
        for c, _ in cols:
            v = float(graph.nodes[n][c])
            t = max(0.0, min(1.0, v / peak[c]))
            out += (f"<td class='{'mx' if t >= 0.999 else ''}' "
                    f"style='background:color-mix(in srgb, var(--heat1) {t * 100:.0f}%, var(--heat0));"
                    f"color:{'#ffffff' if t > .5 else 'var(--tx2)'}'>{v:.1f}</td>")
        out += "</tr>"
    return (out + "</table><div class='leg'>Plus la case est intense, plus la valeur est élevée par rapport aux autres "
            "services. Le cadre orange marque le maximum de la colonne. La RAM est affichée mais n'est pas utilisée par le GNN.</div>")


def ring(frac, color, label):
    r = 26
    c = 2 * math.pi * r
    return (f'<svg class="ring" viewBox="0 0 64 64"><circle class="rg-bg" cx="32" cy="32" r="{r}"/>'
            f'<circle class="rg-fg" cx="32" cy="32" r="{r}" style="stroke:{color}" stroke-dasharray="{c * frac:.1f} {c:.1f}" '
            f'transform="rotate(-90 32 32)"/><text class="rg-t" x="32" y="37" text-anchor="middle">{label}</text></svg>')


def kpi_html(iid, best, p, ens, alpha=0.01):
    human = needs_human(ens)
    cls = "human" if human else "ok"
    decision = "Avis humain" if human else "Automatique"
    detail = ("Ensemble de %d services" % len(ens)) if human else "Un seul service retenu"
    cause = "Indéterminée" if human else ens[0]
    dots = "".join(f"<i class='dot{' on' if n in ens else ''}' title='{esc(n)}'></i>" for n in NODES)
    pct = f"{p[best] * 100:.0f}%"
    return (f"<div class='kpis'>"
            f"<div class='kpi {cls}'><div><div class='l'>Décision</div><div class='v'>{decision}</div>"
            f"<div class='d'>{detail}</div></div></div>"
            f"<div class='kpi acc'><div><div class='l'>Cause probable</div><div class='v'>{esc(cause)}</div>"
            f"<div class='d'>Plus suspect : {esc(best)}</div></div>"
            f"{ring(p[best], 'var(--hot)' if human else 'var(--ok)', pct)}</div>"
            f"<div class='kpi acc'><div><div class='l'>Services à vérifier</div><div class='v'>{len(ens)} / {len(NODES)}</div>"
            f"<div class='d'>Niveau de sécurité {int((1 - alpha) * 100)} %</div><div class='dots'>{dots}</div></div></div>"
            f"<div class='kpi acc'><div><div class='l'>Incident</div><div class='v'>{esc(iid)}</div>"
            f"<div class='d'>Données simulées</div></div></div></div>")


IDLE_KPI = ("<div class='kpis'>" + "".join(
    f"<div class='kpi idle'><div><div class='l'>{l}</div><div class='v'>—</div></div></div>"
    for l in ["Décision", "Cause probable", "Services à vérifier", "Incident"]) + "</div>")
IDLE_CARD = ("<div class='card'><h4>En attente</h4><p class='sub'>Choisissez un incident puis lancez le "
             "diagnostic.</p><div class='skel'></div></div>")

STEPS = [("Surveillance", "Lit CPU, latence et erreurs"), ("Détective", "GNN et prédiction conforme"),
         ("Chercheur", "Incidents passés similaires"), ("Codeur", "Rédige le correctif YAML"),
         ("Juge", "Contrôles de sécurité")]


def pipeline_html(state="idle", st=None, model=""):
    sub = [s for _, s in STEPS]
    cls = ["idle"] * 5
    if state == "run":
        cls = ["run"] * 5
    elif state == "done" and st:
        ens, rem = st["ens"], st["rem"] or {}
        past, review = st["past"] or [], st["review"] or {}
        human = needs_human(ens)
        has_patch = bool(rem.get("patch_yaml"))
        src = str(rem.get("source", "?"))
        risky = bool(review.get("risky_command_detected"))
        valid = bool(review.get("patch_valid"))
        cls = ["done", "warn" if human else "done", "done", "done" if has_patch else "warn",
               "warn" if (risky or (has_patch and not valid) or not has_patch) else "done"]
        sub = [f"{len(NODES)} services lus",
               ("Ensemble : " + ", ".join(ens)) if human and ens else
               ("Aucun suspect retenu" if human else "Cause : " + ens[0]),
               f"{len(past)} cas similaire(s)",
               ("Source : " + src + (" · " + model if model and src != "template" else "")) if has_patch
               else "Aucun correctif (volontaire)",
               "Action à risque détectée" if risky else
               (("Correctif valide" if valid else "Correctif invalide") if has_patch else "Rien à contrôler")]
    out = "<div class='pipe'>"
    for i, (name, _) in enumerate(STEPS):
        mark = "✓" if cls[i] == "done" else ("!" if cls[i] == "warn" else str(i + 1))
        out += (f"<div class='st {cls[i]}' style='--d:{i * 0.3:.1f}s'><div class='bub'>{mark}</div>"
                f"<div class='tx'><b>{name}</b><span>{esc(sub[i])}</span></div></div>")
    return out + "</div>"


def header_html(alpha=0.01):
    logo = ('<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#ffffff" stroke-width="2" '
            'stroke-linecap="round" stroke-linejoin="round"><circle cx="5" cy="12" r="2.2"/><circle cx="19" cy="5" r="2.2"/>'
            '<circle cx="19" cy="19" r="2.2"/><path d="M7 11l10-5M7 13l10 5"/></svg>')
    toggle = (f'<button type="button" class="tgl" onclick="{TOGGLE_JS}" title="Changer de thème">'
              '<span class="ic-sun">☀ Mode clair</span><span class="ic-moon">☾ Mode sombre</span></button>')
    return (f"<div class='top'><div class='brand'><div class='logo'>{logo}</div><div><h1>KubeOps-AI</h1>"
            "<p>Diagnostic d'incidents : réseau de neurones sur graphe, prédiction conforme et agents Llama</p></div></div>"
            "<div class='right'><span class='pill'><span class='live'></span>Système actif</span>"
            "<span class='pill warn'>Données simulées</span>"
            f"<span class='pill'>Niveau de sécurité {int((1 - alpha) * 100)} %</span>"
            "<span class='pill'>Validation humaine obligatoire</span>"
            f"{toggle}</div></div>")


CSS += """
/* Ajustements : police et dimensions de l'écran */
html body .gradio-container {
  max-width: min(1760px, 97vw) !important;
  --text-sm: clamp(13px, 0.25vw + 12px, 15.5px); --text-md: clamp(15px, 0.3vw + 13.5px, 18px);
  --text-lg: clamp(17px, 0.35vw + 15px, 21px); --input-text-size: clamp(14.5px, 1vw, 17.5px);
  --button-large-text-size: clamp(15px, 1.1vw, 18px);
}
.top h1 {font-size: clamp(26px, 2.3vw, 36px) !important; background: none !important;
         -webkit-text-fill-color: var(--tx) !important; color: var(--tx) !important;}
.top p {font-size: clamp(13px, 0.95vw, 16.5px) !important;}
.pill, .tgl {font-size: clamp(12px, 0.85vw, 14.5px) !important;}
.logo {width: clamp(44px, 3.2vw, 58px); height: clamp(44px, 3.2vw, 58px);}
.side-title {font-size: clamp(11.5px, 0.8vw, 13.5px);}
.go {height: clamp(46px, 3.4vw, 60px) !important; font-size: clamp(15px, 1.1vw, 18px) !important;}
.bub {width: clamp(28px, 2vw, 36px); height: clamp(28px, 2vw, 36px); font-size: clamp(12.5px, 0.9vw, 15px);}
.st {gap: clamp(12px, 1vw, 16px);}
.st:not(:last-child)::after {left: calc(clamp(28px, 2vw, 36px) / 2 + 3px); top: calc(clamp(28px, 2vw, 36px) + 10px);}
.st .tx b {font-size: clamp(13.5px, 1vw, 16.5px);}
.st .tx span {font-size: clamp(12px, 0.88vw, 15px);}
.kpis {grid-template-columns: repeat(auto-fit, minmax(clamp(190px, 16vw, 270px), 1fr)) !important;}
.kpi {padding: clamp(14px, 1.1vw, 22px);}
.kpi > div:first-child {min-width: 0; flex: 1;}
.kpi .l {font-size: clamp(11.5px, 0.8vw, 13.5px);}
.kpi .v {font-size: clamp(19px, 1.7vw, 29px); line-height: 1.15; overflow-wrap: anywhere;}
.kpi .d {font-size: clamp(12px, 0.85vw, 14.5px); overflow-wrap: anywhere;}
.ring {width: clamp(48px, 4vw, 68px); height: clamp(48px, 4vw, 68px);}
.card {padding: clamp(16px, 1.3vw, 26px);}
.card h4 {font-size: clamp(15px, 1.1vw, 18.5px);}
.card .sub, .leg {font-size: clamp(12.5px, 0.9vw, 15px);}
.banner {font-size: clamp(14px, 1vw, 16.5px);}
table.h {font-size: clamp(13px, 0.95vw, 16px);}
table.h th {font-size: clamp(11.5px, 0.8vw, 13.5px);}
.rep {font-size: clamp(14px, 1vw, 16.5px);}
button[role="tab"] {font-size: clamp(14px, 1vw, 17px) !important;}
button.chip {font-size: clamp(12.5px, 0.9vw, 15px) !important;}
@media (max-width: 1100px) {.side {position: static;} .top {justify-content: flex-start;}}
@media (max-width: 760px) {
  .kpis {grid-template-columns: repeat(2, 1fr) !important;}
  .top .right {gap: 6px;} .pill {padding: 5px 10px;}
}
@media (min-width: 2200px) {html body .gradio-container {max-width: min(2100px, 94vw) !important;}}
"""
