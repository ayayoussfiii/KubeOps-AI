"""Console d'investigation KubeOps-AI avec Ollama : python run.py, puis python cli.py"""
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from common.graph import EDGES, FEATURES, NODES, edge_index
from gnn.dataset import normalize
from gnn.predict import _load, needs_human, predict_root_cause
from kubeops import agents, costs, patch
from kubeops.agents import RISKY
from kubeops.graph import behavior_graph, flat_metrics
from kubeops.ingest import load_events
from kubeops.pipeline import analyze
from kubeops.rag import knowledge_base

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
ALPHA = 0.01
URL = os.environ.get("KUBEOPS_OLLAMA_URL", "http://localhost:11434").rstrip("/")
MODEL = os.environ.get("KUBEOPS_MODEL", "llama3.1:8b")
USE_LLM_FIX = True
MAX_STEPS = 6


def c(code, text):
    return f"\033[{code}m{text}\033[0m"


bold, dim, red, green, amber, blue = (lambda t, k=k: c(k, t) for k in (1, 2, 31, 32, 33, 36))


# ---------- Ollama ----------
def ollama(messages):
    body = json.dumps({"model": MODEL, "messages": messages, "stream": True,
                       "options": {"temperature": 0.2}}).encode()
    req = urllib.request.Request(URL + "/api/chat", body, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            for line in r:
                if line.strip():
                    d = json.loads(line)
                    if "error" in d:
                        raise RuntimeError(d["error"])
                    yield d.get("message", {}).get("content", "")
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Ollama : {exc.read().decode(errors='replace')[:200]} "
                           f"(essayez `ollama pull {MODEL}`)") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Ollama injoignable sur {URL} ({exc.reason}). Lancez Ollama puis réessayez.") from exc


def list_models():
    with urllib.request.urlopen(URL + "/api/tags", timeout=5) as r:
        return [m["name"] for m in json.load(r)["models"]]


# ---------- Données ----------
EVENTS = load_events(ROOT / "data/raw")
TEST_IDS = list(pd.read_csv(RESULTS / "incidents.csv")["scenario_id"])[:200]
_cache, _app = {}, []


def load(iid):
    if iid not in _cache:
        g = behavior_graph(EVENTS[EVENTS["incident_id"] == iid])
        best, _, ens = predict_root_cause(flat_metrics(g), alpha=ALPHA, model_dir=RESULTS)
        m = flat_metrics(g)
        x = np.array([[m[f"{n}_{f}"] for f in FEATURES] for n in NODES], dtype=np.float32)[None]
        with torch.no_grad():
            p = torch.softmax(_load(RESULTS)[0](Data(x=torch.tensor(normalize(x)[0]),
                                                      edge_index=edge_index())).double(), dim=1)[0].numpy()
        _cache[iid] = {"iid": iid, "graph": g, "best": best, "ens": ens,
                       "probs": {n: float(p[i]) for i, n in enumerate(NODES)}}
    return _cache[iid]


def kind(iid):
    return "avis humain" if needs_human(load(iid)["ens"]) else "correctif possible"


def svc(text):
    return next((n for n in NODES if n.lower() == text.strip().lower()), None)


def symptom(s, n):
    f = s["graph"].nodes[n]
    sc = {"cpu": max(f["cpu"] - 40, 0) / 40, "errors": f["error"] / 2.5, "latency": f["latency"] / 1500}
    return max(sc, key=sc.get)


# ---------- Outils en lecture seule (utilisables par le LLM) ----------
def t_probs(s, a):
    return "\n".join(f"{n}: {p * 100:.1f} %" + (" (dans l'ensemble conforme)" if n in s["ens"] else "")
                     for n, p in sorted(s["probs"].items(), key=lambda kv: -kv[1]))


def t_metrics(s, a):
    names = [svc(a)] if svc(a) else NODES
    return "\n".join(f"{n}: cpu {s['graph'].nodes[n]['cpu']:.1f} %, latence {s['graph'].nodes[n]['latency']:.0f} ms, "
                     f"erreurs {s['graph'].nodes[n]['error']:.1f}/10, ram {s['graph'].nodes[n]['memory']:.1f} %"
                     for n in names)


def t_neighbors(s, a):
    n = svc(a)
    if not n:
        return "Service inconnu. Services : " + ", ".join(NODES)
    return (f"{n} appelle : {', '.join(b for x, b in EDGES if x == n) or 'personne'}. "
            f"{n} est appelé par : {', '.join(x for x, b in EDGES if b == n) or 'personne'}.")


def t_compare(s, a):
    n = svc(a)
    if not n:
        return "Service inconnu. Services : " + ", ".join(NODES)
    out = []
    for k, lab in (("cpu", "cpu"), ("latency", "latence"), ("error", "erreurs")):
        others = [s["graph"].nodes[o][k] for o in NODES if o != n]
        med = float(np.median(others))
        out.append(f"{lab}: {s['graph'].nodes[n][k]:.1f} contre une médiane de {med:.1f} chez les autres")
    return f"{n} : " + " ; ".join(out)


def t_similar(s, a):
    n = svc(a)
    if not n:
        return "Service inconnu. Services : " + ", ".join(NODES)
    hits = knowledge_base().search(n, symptom(s, n))
    return "\n".join(f"{h['id']} ({h['service']}, {h['symptom']}): {h['resolution']} [{h['minutes_to_fix']} min]"
                     for h in hits) or "Aucun incident similaire."


TOOLS = {"probs": (t_probs, "probabilités du GNN et ensemble conforme"),
         "metrics": (t_metrics, "mesures d'un service (argument: nom) ou de tous"),
         "neighbors": (t_neighbors, "qui appelle qui autour d'un service (argument: nom)"),
         "compare": (t_compare, "un service comparé à la médiane des autres (argument: nom)"),
         "similar": (t_similar, "incidents passés similaires (argument: nom)")}

SYSTEM = ("Tu es KubeOps, assistant d'investigation d'incidents pour une application en microservices. "
          "Réponds en français, de façon courte et concrète. Utilise uniquement les faits du contexte et des "
          "observations : n'invente aucun chiffre. Si le modèle hésite, dis-le. Tu ne peux rien exécuter : "
          "toute action (redémarrage, changement de configuration) doit être validée par un humain.")


def context(s):
    ens = s["ens"]
    verdict = ("AVIS HUMAIN, le modèle hésite entre : " + (", ".join(ens) or "aucun service")) \
        if needs_human(ens) else f"cause probable : {ens[0]}"
    return (f"CONTEXTE (données simulées)\nIncident : {s['iid']}\nDécision du système à {int((1 - ALPHA) * 100)} % : {verdict}\n"
            f"Probabilités GNN :\n{t_probs(s, '')}\nMesures :\n{t_metrics(s, '')}\n"
            "Dépendances : " + ", ".join(f"{a} -> {b}" for a, b in EDGES))


# ---------- Commandes ----------
def need(s):
    if not s:
        print(amber("Choisissez d'abord un incident : list, puis use INC00000"))
    return s


def cmd_list(s, a):
    ids = [i for i in TEST_IDS if kind(i) == "correctif possible"] if a.strip() == "auto" else TEST_IDS
    for i in ids[:20]:
        print(f"  {i}  " + (green("correctif possible") if kind(i) == "correctif possible" else amber("avis humain")))
    print(dim("  (20 premiers ; 'list auto' = seulement ceux qui donnent un correctif)"))


def cmd_diag(s, a):
    if not need(s):
        return
    ens = s["ens"]
    print(bold(f"\n{s['iid']}") + "  " + (amber("AVIS HUMAIN : " + (", ".join(ens) or "aucun service sûr"))
                                          if needs_human(ens) else green("Cause probable : " + ens[0])))
    for n, p in sorted(s["probs"].items(), key=lambda kv: -kv[1]):
        mark = amber("  <- ensemble") if n in ens else ""
        print(f"  {n:<11} {(red if n in ens else dim)('█' * round(p * 30)):<30} {p * 100:5.1f} %{mark}")
    print(dim("\n  service      cpu %   latence ms   erreurs/10   ram %"))
    for n in NODES:
        f = s["graph"].nodes[n]
        print(f"  {n:<11} {f['cpu']:6.1f} {f['latency']:12.0f} {f['error']:12.1f} {f['memory']:7.1f}")
    print()


def run_fix(s):
    if USE_LLM_FIX:
        os.environ["KUBEOPS_LLM"], os.environ["KUBEOPS_MODEL"] = "api", MODEL
    if not _app:
        _app.append(agents.build())
    s["fix"] = analyze(_app[0], s["iid"], s["graph"], s["best"], s["ens"])
    return s["fix"]


def cmd_fix(s, a):
    if not need(s):
        return
    print(dim("Les agents travaillent..."))
    r = run_fix(s)
    rem, rev = r["remediation"], r["review"]
    print(bold("\nAction : ") + str(rem["action"]))
    for st in rem["steps"]:
        print("  - " + str(st))
    print(dim(f"Source : {rem.get('source')}" + (f" (repli : {rem['fallback_reason']})" if rem.get("fallback_reason") else "")))
    if rem.get("patch_yaml"):
        print(bold("\nCorrectif YAML :\n") + blue(str(rem["patch_yaml"])))
    print(bold("Revue de sécurité : ") + (red("action à risque détectée, ") if rev["risky_command_detected"] else "")
          + ("correctif valide" if rev["patch_valid"] else f"pas de correctif ({rev['patch_problem']})")
          + ", approbation humaine requise.\n")


def cmd_apply(s, a):
    if not need(s):
        return
    r = s.get("fix") or run_fix(s)
    yaml = str(r["remediation"].get("patch_yaml") or "")
    if needs_human(s["ens"]) or not yaml:
        print(amber("Rien à appliquer : pas de correctif pour cet incident."))
        return
    if input(f"Tapez {s['iid']} pour approuver l'application : ").strip() != s["iid"]:
        print("Annulé.")
        return
    try:
        print(json.dumps(patch.apply(yaml, s["ens"][0], approved=True), indent=2))
    except ValueError as exc:
        print(red(f"Refusé : {exc}"))


def cmd_report(s, a):
    if not need(s):
        return
    from reports.report_pdf import build_pdf
    r = s.get("fix") or run_fix(s)
    path = build_pdf(RESULTS / f"rapport_{s['iid']}.pdf", s["iid"], s["probs"], s["ens"],
                     {n: {k: float(v) for k, v in s["graph"].nodes[n].items()} for n in NODES},
                     r["remediation"], r["past_incidents"], r["review"], ALPHA,
                     extra={"results": RESULTS, "costs": costs.recommend(EVENTS),
                            "model": os.environ.get("KUBEOPS_MODEL", MODEL)})
    print(green("Rapport PDF : ") + path)


def stream_answer(messages):
    text = ""
    for piece in ollama(messages):
        text += piece
        print(piece, end="", flush=True)
    print()
    if RISKY.search(text):
        print(red("Garde-fou : cette réponse cite une action à risque. Un humain doit la valider."))
    return text


def cmd_ask(s, q):
    if not need(s):
        return
    s.setdefault("history", [])
    msgs = [{"role": "system", "content": SYSTEM + "\n\n" + context(s)}, *s["history"][-8:],
            {"role": "user", "content": q}]
    print(blue("\n" + MODEL + " > "), end="")
    answer = stream_answer(msgs)
    s["history"] += [{"role": "user", "content": q}, {"role": "assistant", "content": answer}]


def cmd_investigate(s, q):
    if not need(s):
        return
    tools = "\n".join(f"- {k} : {v[1]}" for k, v in TOOLS.items())
    rules = (f"\n\nTu enquêtes avec des outils en lecture seule :\n{tools}\n"
             "À chaque tour, réponds par UNE seule ligne : `ACTION: outil argument` pour observer, "
             "ou `FINAL: ta conclusion` (cause, preuves chiffrées, prochaine étape humaine) quand tu sais. "
             "Maximum %d actions." % MAX_STEPS)
    msgs = [{"role": "system", "content": SYSTEM + rules + "\n\n" + context(s)},
            {"role": "user", "content": q or "Quelle est la cause racine la plus probable ? Vérifie avec les outils."}]
    seen, final = set(), None
    for step in range(1, MAX_STEPS + 2):
        print(dim(f"  [{step}] réflexion..."), end="\r", flush=True)
        text = "".join(ollama(msgs)).strip()
        act, fin = re.search(r"ACTION:\s*(\w+)[ \t]*(.*)", text, re.I), re.search(r"FINAL:\s*(.*)", text, re.I | re.S)
        if fin and not (act and act.start() < fin.start()):
            final = fin.group(1).strip()
            break
        if not act:
            final = text
            break
        name, arg = act.group(1).lower(), act.group(2).strip()
        if name not in TOOLS or (name, arg) in seen or step > MAX_STEPS:
            msgs += [{"role": "assistant", "content": text},
                     {"role": "user", "content": "Outil inconnu, répété ou limite atteinte. Conclus maintenant avec FINAL:."}]
            continue
        seen.add((name, arg))
        obs = TOOLS[name][0](s, arg)
        print(" " * 30, end="\r")
        print(blue(f"  [{step}] {name} {arg}".rstrip()))
        print(dim("      " + obs.replace("\n", "\n      ")))
        msgs += [{"role": "assistant", "content": f"ACTION: {name} {arg}"},
                 {"role": "user", "content": "OBSERVATION:\n" + obs}]
    print(bold("\nConclusion\n") + (final or "Pas de conclusion : reformulez ou changez de modèle (model NOM)."))
    if final and RISKY.search(final):
        print(red("Garde-fou : action à risque citée. Un humain doit la valider."))


def cmd_use(s, a):
    iid = a.strip().upper()
    if iid not in TEST_IDS:
        print(amber("Incident inconnu. Tapez list."))
        return s
    s = load(iid)
    cmd_diag(s, "")
    return s


def cmd_model(s, a):
    global MODEL
    if a.strip():
        MODEL = a.strip()
    try:
        print("Modèle actif : " + bold(MODEL) + dim("   installés : " + ", ".join(list_models())))
    except Exception:
        print("Modèle actif : " + bold(MODEL) + red("   (Ollama injoignable)"))


def cmd_llm(s, a):
    global USE_LLM_FIX
    USE_LLM_FIX = a.strip() != "off"
    print("Agent Codeur avec Ollama : " + ("oui" if USE_LLM_FIX else "non (gabarit fixe)"))


HELP = f"""
{bold('Choisir')}   list [auto]        liste des incidents (auto = avec correctif)
          use INC00000       sélectionne un incident et lance le diagnostic
{bold('Voir')}      diag               verdict, probabilités, mesures
{bold('Enquêter')}  investigate [q]    le LLM mène l'enquête avec des outils en lecture seule
          ask <question>     question libre (ou tapez directement votre phrase)
{bold('Agir')}      fix                les agents proposent un correctif (Ollama si llm on)
          report             rapport PDF pour les équipes métiers
          apply              application du correctif, avec confirmation tapée
{bold('Réglages')}  model [nom]        voir ou changer de modèle Ollama
          llm on|off         Codeur avec Ollama ou gabarit fixe
          help, quit
"""
COMMANDS = {"list": cmd_list, "diag": cmd_diag, "fix": cmd_fix, "apply": cmd_apply, "report": cmd_report,
            "investigate": cmd_investigate, "ask": cmd_ask, "model": cmd_model, "llm": cmd_llm}


def main():
    os.system("")
    for stream in (sys.stdout, sys.stdin):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    print(bold("\nKubeOps-AI") + dim(" - console d'investigation (données simulées)"))
    try:
        names = list_models()
        print(green("Ollama connecté") + dim(f" - modèle {MODEL}" + ("" if MODEL in names else " NON installé : ollama pull " + MODEL)))
    except Exception:
        print(red("Ollama injoignable") + dim(f" sur {URL} : diag, fix et report marchent, pas ask/investigate."))
    print(HELP)
    s = None
    while True:
        try:
            line = input(bold(f"kubeops[{s['iid'] if s else '-'}]> ")).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        word, _, arg = line.partition(" ")
        word = word.lower()
        try:
            if word in ("quit", "exit", "q"):
                break
            elif word == "help":
                print(HELP)
            elif word == "use":
                s = cmd_use(s, arg)
            elif word in COMMANDS:
                COMMANDS[word](s, arg) if word in ("list", "model", "llm") or s or word == "diag" else need(s)
            else:
                cmd_ask(s, line)
        except KeyboardInterrupt:
            print(amber("\nInterrompu."))
        except Exception as exc:
            print(red(f"Erreur : {exc}"))


if __name__ == "__main__":
    main()
