"""Rapport PDF d'incident pour les équipes métiers (reportlab, aucune dépendance système)."""
import textwrap
from datetime import datetime

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (KeepTogether, Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

NAVY, ORANGE, INK, MUTED, LINE = "#12315a", "#ea580c", "#0f172a", "#64748b", "#e2e8f0"
ROLE = {"Frontend": "interface utilisée par les clients", "APIGateway": "point d'entrée de toutes les requêtes",
        "Auth": "connexion et identification des utilisateurs", "Payment": "paiements",
        "Database": "base de données partagée"}
EDGES = [("Frontend", "APIGateway"), ("APIGateway", "Auth"), ("APIGateway", "Payment"),
         ("Auth", "Database"), ("Payment", "Database")]
POS = {"Frontend": (45, 70), "APIGateway": (150, 70), "Auth": (262, 118), "Payment": (262, 24),
       "Database": (372, 70)}
SYMPTOM = {"cpu": "charge processeur", "errors": "erreurs", "latency": "lenteur"}


def S(name, **kw):
    base = dict(fontName="Helvetica", fontSize=10, leading=14, textColor=colors.HexColor(INK), alignment=TA_LEFT)
    return ParagraphStyle(name, **{**base, **kw})


BODY, SMALL = S("b"), S("s", fontSize=8.5, leading=12, textColor=colors.HexColor(MUTED))
H2 = S("h2", fontName="Helvetica-Bold", fontSize=13, leading=17, textColor=colors.HexColor(NAVY),
       spaceBefore=16, spaceAfter=6)
CELL = S("c", fontSize=9, leading=12)
HEAD = S("hd", fontName="Helvetica-Bold", fontSize=9, leading=12, textColor=colors.white)


def mix(t, a, b):
    t = max(0.0, min(1.0, t))
    return colors.Color(*[(a[i] + (b[i] - a[i]) * t) / 255 for i in range(3)])


def callers_of(service):
    found, todo = set(), [service]
    while todo:
        cur = todo.pop()
        for a, b in EDGES:
            if b == cur and a not in found:
                found.add(a)
                todo.append(a)
    return [n for n in POS if n in found]


def prob_chart(p, ens):
    rows = sorted(p.items(), key=lambda kv: -kv[1])
    d = Drawing(480, len(rows) * 24 + 4)
    for i, (n, v) in enumerate(rows):
        y = (len(rows) - 1 - i) * 24 + 4
        d.add(String(0, y + 4, n, fontName="Helvetica", fontSize=9.5, fillColor=colors.HexColor(INK)))
        d.add(Rect(90, y, 260, 14, fillColor=colors.HexColor("#f1f5f9"), strokeColor=None))
        d.add(Rect(90, y, max(2, 260 * v), 14, strokeColor=None,
                   fillColor=colors.HexColor(ORANGE if n in ens else "#94a3b8")))
        d.add(String(358, y + 4, f"{v * 100:.1f} %", fontName="Helvetica", fontSize=9, fillColor=colors.HexColor(INK)))
        if n in ens:
            d.add(String(405, y + 4, "à vérifier", fontName="Helvetica-Bold", fontSize=9,
                         fillColor=colors.HexColor("#9a3412")))
    return d


def topo_chart(p, ens):
    d, top = Drawing(480, 150), max(p.values()) or 1
    for a, b in EDGES:
        (ax, ay), (bx, by) = POS[a], POS[b]
        x1, x2 = ax + 38, bx - 40
        d.add(Line(x1, ay, x2, by, strokeColor=colors.HexColor("#94a3b8"), strokeWidth=1.2))
        d.add(Polygon([x2, by, x2 - 6, by + 3, x2 - 6, by - 3], fillColor=colors.HexColor("#94a3b8"),
                      strokeColor=None))
    for n, (x, y) in POS.items():
        inside = n in ens
        d.add(Rect(x - 38, y - 16, 76, 32, rx=6, ry=6, fillColor=mix(p[n] / top, (241, 245, 249), (251, 146, 60)),
                   strokeColor=colors.HexColor("#c2410c" if inside else "#cbd5e1"),
                   strokeWidth=2.2 if inside else 0.8))
        d.add(String(x, y + 1, n, textAnchor="middle", fontName="Helvetica-Bold", fontSize=8.5,
                     fillColor=colors.HexColor(INK)))
        d.add(String(x, y - 10, f"{p[n] * 100:.0f} %", textAnchor="middle", fontName="Helvetica", fontSize=8,
                     fillColor=colors.HexColor("#334155")))
    return d


def box(flowables, bg, bar):
    t = Table([[flowables]], colWidths=[174 * mm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(bg)),
                           ("LINEBEFORE", (0, 0), (0, -1), 4, colors.HexColor(bar)),
                           ("LEFTPADDING", (0, 0), (-1, -1), 12), ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                           ("TOPPADDING", (0, 0), (-1, -1), 10), ("BOTTOMPADDING", (0, 0), (-1, -1), 10)]))
    return t


def page(canvas, doc):
    w, h = A4
    canvas.saveState()
    canvas.setFillColor(colors.HexColor(NAVY))
    canvas.rect(0, h - 16 * mm, w, 16 * mm, stroke=0, fill=1)
    canvas.setFillColor(colors.white)
    canvas.setFont("Helvetica-Bold", 13)
    canvas.drawString(18 * mm, h - 10.5 * mm, "KubeOps-AI")
    canvas.setFont("Helvetica", 10)
    canvas.drawRightString(w - 18 * mm, h - 10.5 * mm, "Rapport d'incident")
    canvas.setFillColor(colors.HexColor(MUTED))
    canvas.setFont("Helvetica", 8)
    canvas.drawString(18 * mm, 10 * mm, "Données simulées. Document d'aide à la décision : toute action reste validée par une personne.")
    canvas.drawRightString(w - 18 * mm, 10 * mm, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf(path, iid, probs, ens, metrics, remediation, past, review, alpha, extra=None):
    human = len(ens) != 1
    ranked = sorted(probs, key=lambda n: -probs[n])
    watch = ens or ranked[:2]
    level = int(round((1 - alpha) * 100))
    P = lambda t, st=BODY: Paragraph(t, st)
    out = [P(f"Incident {iid}", S("t", fontName="Helvetica-Bold", fontSize=22, leading=26,
                                 textColor=colors.HexColor(NAVY))),
           P(f"Généré le {datetime.now():%d/%m/%Y à %H:%M}", SMALL), Spacer(1, 10)]

    # 1. Résumé
    if human:
        title = "Une personne doit trancher"
        text = ("Le système ne peut pas désigner un seul responsable avec le niveau de sécurité choisi "
                f"({level} %). Services à vérifier en priorité : <b>{', '.join(watch)}</b>."
                if ens else "Aucun service ne ressort assez clairement. Il faut une analyse humaine.")
        out.append(box([P(f"<b>{title}</b>", S("x", fontSize=14, leading=18, textColor=colors.HexColor("#78350f"))),
                        Spacer(1, 3), P(text)], "#fffbeb", "#f59e0b"))
    else:
        s = ens[0]
        out.append(box([P(f"<b>Origine probable : {s}</b>", S("x", fontSize=14, leading=18,
                                                              textColor=colors.HexColor("#064e3b"))), Spacer(1, 3),
                        P(f"Ce service assure : {ROLE[s]}. Un correctif a été préparé. Il doit être relu et "
                          "approuvé par une personne avant toute application.")], "#ecfdf5", "#10b981"))
    kp = Table([[P("<b>Décision</b>", SMALL), P("<b>Service le plus suspect</b>", SMALL),
                 P("<b>Niveau de sécurité</b>", SMALL)],
                [P("Avis humain" if human else "Correctif à valider", S("k", fontSize=12, leading=15)),
                 P(f"{ranked[0]} ({probs[ranked[0]] * 100:.0f} %)", S("k2", fontSize=12, leading=15)),
                 P(f"{level} %", S("k3", fontSize=12, leading=15))]], colWidths=[58 * mm] * 3)
    kp.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor(LINE)),
                            ("INNERGRID", (0, 0), (-1, -1), 0.6, colors.HexColor(LINE)),
                            ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    out += [Spacer(1, 8), kp]

    # 2. Que faire
    out.append(P("Que faire maintenant", H2))
    if human:
        steps = [f"Contacter les équipes d'astreinte de : <b>{', '.join(watch)}</b>, dans cet ordre.",
                 "Comparer pour chacun la charge, le temps de réponse et les erreurs (tableau plus bas).",
                 "S'appuyer sur les incidents passés similaires (en fin de document).",
                 "Ne rien modifier en production tant que la cause n'est pas confirmée."]
    else:
        steps = [f"Prévenir l'équipe responsable de <b>{ens[0]}</b>.",
                 "Relire le correctif proposé et le résultat de la revue de sécurité (page suivante).",
                 "Approuver ou refuser le correctif. Rien ne s'applique sans accord humain.",
                 "Après application, surveiller temps de réponse et erreurs pendant au moins 15 minutes."]
    if review.get("risky_command_detected"):
        steps.insert(1, "<b>Attention :</b> une action à risque (redémarrage, test de charge) a été détectée. "
                        "Demander l'avis d'un responsable technique.")
    rows = [[P(f"<b>{i}</b>", S("n", fontSize=11, textColor=colors.white, alignment=1)), P(t)]
            for i, t in enumerate(steps, 1)]
    t = Table(rows, colWidths=[9 * mm, 165 * mm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (0, -1), colors.HexColor(NAVY)),
                           ("LINEBELOW", (0, 0), (-1, -1), 3, colors.white),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("BACKGROUND", (1, 0), (1, -1), colors.HexColor("#f8fafc")),
                           ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    out.append(t)

    # 3. Services touchés
    out.append(KeepTogether([P("Qui est concerné", H2), topo_chart(probs, ens),
                             P("Chaque flèche va d'un service vers celui qu'il appelle. La couleur indique le niveau de "
                               "suspicion, le contour orange les services à vérifier.", SMALL)]))
    if not human:
        aff = callers_of(ens[0])
        out.append(P("Services pouvant être affectés en retour : <b>" + (", ".join(aff) or "aucun")
                     + "</b> (ils dépendent de " + ens[0] + ").", BODY))
    out.append(KeepTogether([P("Niveau de suspicion par service", H2), prob_chart(probs, ens)]))

    # 4. Mesures
    cols = [("cpu", "Charge processeur (%)"), ("latency", "Temps de réponse (ms)"), ("error", "Indice d'erreurs (0-10)"),
            ("memory", "Mémoire (%) *")]
    peak = {c: max(metrics[n][c] for n in probs) or 1.0 for c, _ in cols}
    rows = [[P("Service", HEAD)] + [P(l, HEAD) for _, l in cols]]
    style = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY)), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
             ("LINEBELOW", (0, 0), (-1, -1), 1.5, colors.white)]
    for i, n in enumerate(probs, 1):
        row = [P(f"<b>{n}</b>" if n in ens else n, CELL)]
        for j, (c, _) in enumerate(cols, 1):
            v, tt = metrics[n][c], metrics[n][c] / peak[c]
            row.append(P(f"{v:.1f}", S("v", fontSize=9, leading=12, alignment=1,
                                         textColor=colors.white if tt > .55 else colors.HexColor(INK))))
            style.append(("BACKGROUND", (j, i), (j, i), mix(tt, (248, 250, 252), (18, 49, 90))))
        rows.append(row)
    m = Table(rows, colWidths=[34 * mm] + [35 * mm] * 4)
    m.setStyle(TableStyle(style))
    out.append(KeepTogether([P("Ce qui a été mesuré", H2), m,
                             P("Plus la case est foncée, plus la valeur est élevée par rapport aux autres services. "
                               "* La mémoire est affichée mais n'est pas utilisée par le modèle.", SMALL)]))

    # 5. Correctif
    out.append(P("Correctif proposé", H2))
    yaml = str(remediation.get("patch_yaml") or "")
    if yaml:
        ok = review.get("patch_valid")
        out.append(P(f"Contrôle automatique : <b>{'correctif valide' if ok else 'correctif refusé'}</b>"
                     + ("" if ok else f" ({review.get('patch_problem')})")
                     + ". Application automatique : <b>non</b>, validation humaine obligatoire.", BODY))
        lines = [ln for raw in yaml.splitlines() for ln in (textwrap.wrap(raw, 88) or [""])][:30]
        out += [Spacer(1, 4), Table([[Preformatted("\n".join(lines), S("code", fontName="Courier", fontSize=8, leading=10))]],
                                    colWidths=[174 * mm], style=[("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f1f5f9")),
                                                                 ("LEFTPADDING", (0, 0), (-1, -1), 10),
                                                                 ("TOPPADDING", (0, 0), (-1, -1), 8),
                                                                 ("BOTTOMPADDING", (0, 0), (-1, -1), 8)])]
    else:
        out.append(P("Aucun correctif n'est proposé automatiquement. C'est volontaire : le modèle n'est pas assez sûr "
                     "pour agir sans analyse humaine.", BODY))

    # 6. Incidents passés
    if past:
        rows = [[P(h, HEAD) for h in ["Référence", "Service", "Symptôme", "Résolution connue", "Durée"]]]
        for r in past:
            rows.append([P(str(r.get("id", "")), CELL), P(str(r.get("service", "")), CELL),
                         P(SYMPTOM.get(r.get("symptom"), str(r.get("symptom", ""))), CELL),
                         P(str(r.get("resolution", "")), CELL), P(f"{r.get('minutes_to_fix', '?')} min", CELL)])
        pt = Table(rows, colWidths=[20 * mm, 26 * mm, 30 * mm, 74 * mm, 24 * mm], repeatRows=1)
        pt.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY)),
                                ("LINEBELOW", (0, 1), (-1, -1), 0.5, colors.HexColor(LINE)),
                                ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 5),
                                ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
        out.append(KeepTogether([P("Incidents passés similaires (simulés)", H2), pt]))

    if extra:
        from reports.report_detail import detail_story
        out += detail_story(dict(iid=iid, probs=probs, ens=ens, metrics=metrics, remediation=remediation,
                                 past=past, review=review, alpha=alpha, **extra))
    # 7. Lire ce rapport
    out.append(KeepTogether([P("Bien lire ce rapport", H2), box([
        P(f"<b>Niveau de sécurité {level} %.</b> Sur de nombreux incidents, la liste de services proposée contient "
          f"la vraie cause environ {level} fois sur 100. Ce n'est <b>pas</b> la probabilité que le correctif soit bon.", BODY),
        Spacer(1, 4),
        P("<b>Données simulées.</b> Les journaux, les incidents passés et la configuration des services sont simulés "
          "dans cette version de démonstration.", BODY)], "#f8fafc", "#94a3b8")]))
    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=26 * mm,
                      bottomMargin=18 * mm, title=f"Rapport d'incident {iid}", author="KubeOps-AI"
                      ).build(out, onFirstPage=page, onLaterPages=page)
    return str(path)
