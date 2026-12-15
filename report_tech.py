"""Rapport technique et fonctionnel (PDF). Resultats lus dans les fichiers, jamais inventes."""
import json
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table

OUT = Path("experiments/rcaeval/outputs")
SIM = Path(r"C:\Users\lenovo\Downloads\kubeops-complet\KubeOps-AI\audit\extended_metrics.json")
DEST = Path("results/rcaeval")
NAMES = {"E0_stat_baseline": "E0 statistique (non apprise)", "logreg": "Regression logistique", "mlp": "MLP",
         "listwise_raw": "Scoreur appris (listwise)", "listwise_zscore": "Scoreur appris (z-score)",
         "listwise_rank": "Scoreur appris (rang)", "random": "Aleatoire"}


def _load(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return None


def _table(rows, widths=None):
    t = Table(rows, colWidths=widths, repeatRows=1)
    t.setStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey), ("BACKGROUND", (0, 0), (-1, 0), colors.whitesmoke),
                ("FONTSIZE", (0, 0), (-1, -1), 8), ("VALIGN", (0, 0), (-1, -1), "TOP")])
    return t


def build(history=None, meta=None):
    DEST.mkdir(parents=True, exist_ok=True)
    path = DEST / "rapport_technique_fonctionnel.pdf"
    st = getSampleStyleSheet()
    P = lambda s, style="BodyText": Paragraph(escape(str(s)), st[style])
    S = [P("KubeOps-AI : rapport technique et fonctionnel", "Title"),
         P(f"Genere le {datetime.now():%d/%m/%Y a %H:%M}. Prototype de recherche : rejeu de pannes enregistrees "
           "(benchmark RCAEval). Aucun cluster reel n'est modifie."),
         P("1. Objectif", "Heading2"),
         P("Identifier le service a l'origine d'une panne a partir de metriques, produire un ensemble de suspects, "
           "proposer un correctif et exiger une validation humaine avant toute action."),
         P("2. Architecture et flux", "Heading2"),
         P("Interface Gradio -> chaine d'etapes (rcaeval_chain) -> assistant LLM local via Ollama (HTTP) -> rapport PDF."),
         _table([["Etape", "Type", "Role"],
                 ["Detective", "statistique", "Classe les services par score d'anomalie"],
                 ["Conforme", "statistique", "Ensemble de suspects (couverture moyenne visee)"],
                 ["Codeur / Escalade", "LLM ou humain", "Un suspect : correctif ; sinon avis humain"],
                 ["Juge", "revue", "Releve le correctif propose"],
                 ["Validation humaine", "humain", "Obligatoire avant toute action"]], [100, 100, 260]),
         Spacer(1, 6),
         P("Non implemente : surveillance continue, RAG dans cette chaine, critique independante."),
         P("3. Donnees", "Heading2"),
         P("RCAEval : 270 scenarios (3 systemes, 5 cibles, 6 fautes, 3 repetitions). Metriques 270/270, logs 269/270, "
           "traces 180/270. 268 eligibles apres exclusion de 2 series tronquees, sans imputation."),
         P("4. Methode", "Heading2"),
         P("Ecart de mediane post/pre (-300..-1 s / +1..+300 s) normalise par MAD (repli IQR), plafond 100, moyenne "
           "des 3 meilleurs scores par service. Le niveau conforme est une couverture moyenne, pas la probabilite "
           "que le service soit la cause."),
         P("5. Resultats", "Heading2")]
    e2, e2b = _load(OUT / "e2_results.json"), _load(OUT / "e2b_results.json")
    if e2b:
        agg = {}
        for src in (e2, e2b):
            if src:
                agg.update(src["aggregate"])
        rows = [["Methode", "Top-1 %", "Top-3 %", "MRR", "n"]]
        for k, v in agg.items():
            rows.append([NAMES.get(k, k), f"{100*v['top1']:.2f}", f"{100*v['top3']:.2f}", f"{v['mrr']:.4f}", v["n"]])
        S += [P("RCAEval, leave-one-system-out, 268 scenarios."), _table(rows, [180, 60, 60, 60, 40])]
    else:
        S.append(P("RCAEval : Non disponible (lancer run_e2.py et run_e2b.py)."))
    sim = _load(SIM)
    if sim:
        m, s = sim["mean"], sim["std"]
        lab = [("gnn_acc", "GNN accuracy"), ("logreg_acc", "Reg. logistique"), ("coverage", "Couverture (cible 0,90)"),
               ("mean_set_size", "Taille moyenne d'ensemble"), ("ece", "ECE")]
        S += [Spacer(1, 6), P(f"Volet simule (1500 incidents), moyenne +- ecart-type sur {sim['seeds']} seeds."),
              _table([["Mesure", "Moyenne", "Ecart-type"]] + [[n, f"{m[k]:.4f}", f"{s.get(k, 0):.4f}"] for k, n in lab if k in m],
                     [220, 80, 80])]
    else:
        S.append(P("Volet simule : Non disponible."))
    if history:
        n = len(history)
        hit = sum(1 for h in history if h["dans_ensemble"])
        S += [P("6. Session", "Heading2"), P(f"{n} diagnostic(s) ; cause dans l'ensemble : {hit}/{n}. Echantillon trop petit.")]
    S += [P("7. Limites", "Heading2"),
          P("- E0 est une reimplementation (89,55 % Top-1), le chiffre rapporte avant (88,43 %) n'est pas reproduit."),
          P("- Un seul seed pour E2/E2b ; aucune couverture conforme mesuree sur RCAEval."),
          P("- Le GNN n'est pas evalue sur RCAEval ; sur le simulateur il egale une regression logistique."),
          P("- Donnees simulees : rien de prouve sur incidents reels ; pas de validation sur cluster Kubernetes."),
          P("- Le correctif n'est pas valide en execution ; validation humaine obligatoire.")]
    SimpleDocTemplate(str(path), title="KubeOps-AI rapport technique").build(S)
    return str(path)
