"""Analyse technique détaillée du rapport PDF : suit le cycle de l'architecture KubeOps-AI."""
import json
import math
import re
import statistics
from datetime import datetime
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.platypus import KeepTogether, PageBreak, Paragraph, Preformatted, Spacer, Table, TableStyle

from reports.report_pdf import BODY, CELL, H2, HEAD, INK, LINE, MUTED, NAVY, ORANGE, S, SMALL, SYMPTOM, box

H3 = S("h3d", fontName="Helvetica-Bold", fontSize=10.5, leading=14, textColor=colors.HexColor(NAVY),
       spaceBefore=8, spaceAfter=3, keepWithNext=1)
H2K = S("h2k", fontName="Helvetica-Bold", fontSize=13, leading=17, textColor=colors.HexColor(NAVY),
        spaceBefore=16, spaceAfter=6, keepWithNext=1)
SMALL_K = S("sk", fontSize=8.5, leading=12, textColor=colors.HexColor(MUTED), spaceAfter=5, keepWithNext=1)
UNITS = {"cpu": ("Charge processeur", "%"), "latency": ("Temps de réponse", "ms"), "error": ("Indice d'erreurs", "/10")}


def P(t, st=BODY):
    return Paragraph(t, st)


def table(head, rows, widths):
    data = [[P(h, HEAD) for h in head]] + [[c if hasattr(c, "wrap") else P(str(c), CELL) for c in r] for r in rows]
    t = Table(data, colWidths=[w * mm for w in widths], repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY)),
                           ("LINEBELOW", (0, 1), (-1, -1), 0.5, colors.HexColor(LINE)),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 5),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    return t


def step(n, title, intro):
    return [P(f"Étape {n} : {title}", H2K), P(intro, SMALL_K)]


def anomalies(metrics):
    out = []
    for k, (label, unit) in UNITS.items():
        for n, m in metrics.items():
            med = statistics.median([metrics[o][k] for o in metrics if o != n])
            if m[k] > 0 and (med == 0 or m[k] / med >= 2):
                out.append((math.inf if med == 0 else m[k] / med, n, label, m[k], unit, med))
    return sorted(out, key=lambda r: -r[0])[:8]


def yaml_params(text):
    skip = {"apiVersion", "kind", "name", "namespace", "labels", "app", "image", "metadata", "spec", "template"}
    rows = []
    for line in text.splitlines():
        m = re.match(r"\s*-?\s*([A-Za-z_][\w.-]*):\s*(\S.*)$", line)
        if m and m.group(1) not in skip:
            rows.append((m.group(1), m.group(2).strip()))
    return rows[:12]


def detail_story(c):
    probs, ens, metrics, rem = c["probs"], c["ens"], c["metrics"], c.get("remediation") or {}
    review, past, alpha = c.get("review") or {}, c.get("past") or [], c["alpha"]
    level = int(round((1 - alpha) * 100))
    try:
        cfg = json.loads((Path(c["results"]) / "conformal.json").read_text())
    except Exception:
        cfg = {}
    q = cfg.get(str(alpha))
    out = [PageBreak(), P("Analyse technique détaillée", S("big", fontName="Helvetica-Bold", fontSize=18, leading=22,
                                                           textColor=colors.HexColor(NAVY))),
           P("Cette partie montre, étape par étape, comment le système est arrivé à sa conclusion, pour que chacun "
             "puisse la vérifier. Elle suit le cycle de travail des agents : surveillance, détective, chercheur, "
             "codeur, juge.", BODY)]

    # 1. Surveillance
    out += step(1, "Surveillance des mesures", "Agent de surveillance : lit CPU, latence et erreurs de chaque service.")
    an = anomalies(metrics)
    if an:
        rows = [[n, label, f"{v:.1f} {u}", f"{med:.1f} {u}", "médiane nulle" if r == math.inf else f"x {r:.1f}"]
                for r, n, label, v, u, med in an]
        out += [table(["Service", "Mesure", "Valeur", "Médiane des autres", "Écart"], rows, [32, 44, 30, 40, 28]),
                P("Seules les valeurs au moins deux fois supérieures à la médiane des autres services sont listées. "
                  "Un écart n'est pas une preuve de cause : un service en aval peut être touché sans être responsable.", SMALL)]
    else:
        out.append(P("Aucune mesure ne sort nettement de l'ordinaire (aucune valeur au moins deux fois supérieure à la "
                     "médiane des autres services).", BODY))

    # 2. Détective
    out += step(2, "Détective : réseau de neurones sur graphe (GNN) et prédiction conforme",
                "Le GNN lit le graphe des dépendances et donne à chaque service une probabilité d'être l'origine.")
    if q is not None:
        minp = math.exp(-q) * 100
        out.append(P(f"<b>Règle de la liste.</b> Au niveau de sécurité {level} %, un service est gardé dans la liste "
                     f"s'il a au moins <b>{minp:.2f} %</b> de probabilité (seuil calibré sur des incidents de test). "
                     f"Ainsi la vraie cause figure dans la liste environ {level} fois sur 100.", BODY))
        rows = []
        for n, p in sorted(probs.items(), key=lambda kv: -kv[1]):
            inside = n in ens
            rows.append([f"<b>{n}</b>" if inside else n, f"{p * 100:.2f} %", f">= {minp:.2f} %",
                         "<font color='#c2410c'><b>dans la liste</b></font>" if inside else "hors liste"])
        rows = [[P(x, CELL) for x in r] for r in rows]
        out += [Spacer(1, 4), table(["Service", "Probabilité", "Seuil", "Décision"], rows, [40, 36, 36, 62])]
        lv = []
        for a in ("0.1", "0.05", "0.01"):
            if a in cfg:
                lv.append(f"niveau {int(round((1 - float(a)) * 100))} % : au moins {math.exp(-cfg[a]) * 100:.2f} %")
        out.append(P("Seuils calibrés : " + " ; ".join(lv) + ". Plus le niveau est élevé, plus la liste s'allonge et "
                     "plus il y a d'avis humains : c'est le prix de la sécurité.", SMALL))
    verdict = ("Un seul service est retenu : la décision automatique est possible, sous validation humaine."
               if len(ens) == 1 else
               f"{len(ens)} services sont retenus : le système ne tranche pas et demande un avis humain."
               if ens else "Aucun service n'est retenu : le système ne tranche pas et demande un avis humain.")
    out.append(P("<b>Conclusion de l'étape :</b> " + verdict, BODY))

    # 3. Chercheur
    out += step(3, "Chercheur : incidents passés similaires",
                "Recherche dans la base de connaissances (incidents simulés) par service et type de symptôme.")
    if past:
        rows = [[r.get("id", ""), r.get("service", ""), SYMPTOM.get(r.get("symptom"), r.get("symptom", "")),
                 r.get("resolution", ""), f"{r.get('minutes_to_fix', '?')} min"] for r in past]
        out.append(table(["Référence", "Service", "Symptôme", "Résolution connue", "Durée"], rows, [22, 28, 30, 70, 24]))
        mins = [r["minutes_to_fix"] for r in past if isinstance(r.get("minutes_to_fix"), (int, float))]
        if mins:
            out.append(P(f"Durée moyenne de résolution des cas similaires : <b>{sum(mins) / len(mins):.0f} min</b>.", SMALL))
    else:
        out.append(P("Aucun incident passé similaire dans la base.", BODY))

    # 4. Codeur
    src = rem.get("source", "inconnue")
    out += step(4, "Codeur : proposition rédigée par le modèle de langage",
                f"Source : {src}" + (f" (modèle {c['model']})" if c.get("model") and src not in ("template",) else "")
                + (f". Repli automatique : {rem['fallback_reason']}" if rem.get("fallback_reason") else ""))
    if rem.get("action"):
        out.append(P(f"<b>Action proposée</b> (texte original de l'agent) : {rem['action']}", BODY))
    for st in rem.get("steps") or []:
        out.append(P(f"- {st}", CELL))
    if rem.get("rationale"):
        out.append(P(f"<b>Justification</b> : {rem['rationale']}", CELL))
    params = yaml_params(str(rem.get("patch_yaml") or ""))
    if params:
        out += [Spacer(1, 4), P("Paramètres touchés par le correctif :", H3),
                table(["Paramètre", "Valeur"], params, [60, 110])]
    elif not rem.get("patch_yaml"):
        out.append(P("Aucun correctif n'est rédigé quand le système n'est pas assez sûr : c'est volontaire.", BODY))

    # 5. Juge
    out += step(5, "Juge : contrôles de sécurité", "Le correctif n'est jamais appliqué sans ce contrôle ni sans validation humaine.")
    def ok(b, good=True):
        color = "#047857" if bool(b) == good else "#b45309"
        return f"<font color='{color}'><b>{'oui' if b else 'non'}</b></font>"

    rows = [["Le correctif est syntaxiquement valide", ok(review.get("patch_valid")),
             "Le fichier YAML a été relu automatiquement." + ("" if review.get("patch_valid") else f" Motif : {review.get('patch_problem')}.")],
            ["Une action à risque est détectée", ok(review.get("risky_command_detected"), False),
             "Redémarrage, suppression ou test de charge : à faire valider par un responsable technique."],
            ["Validation humaine obligatoire", ok(review.get("human_approval_required", True)),
             "Aucune application sans accord d'une personne."],
            ["Appliqué automatiquement", ok(review.get("applied"), False), "Ce prototype n'applique rien seul."]]
    out.append(table(["Contrôle", "Résultat", "Signification"], [[P(x, CELL) for x in r] for r in rows], [58, 22, 90]))

    # Coûts
    if c.get("costs"):
        lab = {"scale up": "Ajouter", "scale down": "Réduire", "keep": "Garder"}
        rows = [[r["service"], f"{r['cpu_p95']} %", f"{r['current_replicas']} -> {r['suggested_replicas']}",
                 lab.get(r["advice"], r["advice"])] for r in c["costs"]]
        out += [P("Optimisation des coûts (conseil)", H2),
                table(["Service", "CPU p95", "Réplicas", "Conseil"], rows, [48, 36, 42, 44]),
                P("p95 : la charge dépassée seulement 5 % du temps. Conseil de dimensionnement, sans mise à l'échelle "
                  "automatique.", SMALL)]

    # Maturité
    mat = [["Cause racine par GNN", "Fait, sur un graphe fixe de 5 services (pas dynamique)."],
           ["Surveillance CPU, RAM, latence", "Lecture de fichiers ; la RAM n'alimente pas le GNN."],
           ["Base d'incidents (RAG) et graphe", "Recherche en mémoire sur incidents simulés ; Neo4j testé avec un faux pilote."],
           ["Correctif YAML par modèle de langage", "Fait avec un modèle local (Ollama) ; non évalué à grande échelle."],
           ["Sûreté et validation humaine", "Fait : prédiction conforme, juge et approbation tapée."],
           ["Application sur un cluster", "Code écrit, jamais testé sur un vrai cluster."],
           ["Optimisation des coûts", "Conseils de dimensionnement, pas d'auto-scaling."]]
    out += [KeepTogether([P("Où en est le prototype", H2), table(["Objectif", "État"], mat, [62, 108])])]

    # Glossaire et traçabilité
    gl = [["GNN", "Réseau de neurones qui lit le graphe des services et leurs dépendances."],
          ["Prédiction conforme", "Méthode statistique qui fournit une liste de suspects avec une garantie moyenne de couverture."],
          ["Niveau de sécurité", f"{level} % : part des cas où la vraie cause est dans la liste. Ce n'est pas la fiabilité du correctif."],
          ["RAG", "Le modèle de langage reçoit d'abord des incidents passés similaires avant de répondre."],
          ["YAML", "Fichier de configuration Kubernetes que le correctif modifie."]]
    trace = (f"Incident {c['iid']} | généré le {datetime.now():%d/%m/%Y %H:%M} | niveau {level} % "
             + (f"| seuil -log(p) &lt;= {q:.2f} " if q is not None else "") + f"| source du correctif : {src} "
             + (f"| modèle {c['model']} " if c.get("model") else "") + "| données simulées")
    out += [KeepTogether([P("Glossaire", H2), table(["Terme", "Sens"], gl, [40, 130]), Spacer(1, 8),
                          P("<b>Traçabilité.</b> " + trace, SMALL)])]
    return out
