"""Assistant Llama (Ollama) : suggestions et questions sur un incident, réponse en direct."""
import json
import os
import re
import urllib.error
import urllib.request

URL = os.environ.get("KUBEOPS_OLLAMA_URL", "http://localhost:11434").rstrip("/")
RISKY = re.compile(r"rm -rf|drop (table|database)|delete (namespace|pvc|pod|deployment)|--force|restart|"
                   r"redémarr|test de charge|load test", re.I)
SYSTEM = ("Tu es KubeOps, assistant d'investigation d'incidents pour une application en microservices. "
          "Réponds en français, en Markdown court. Utilise uniquement les faits du contexte : n'invente aucun "
          "chiffre. Si le système hésite entre plusieurs services, dis-le et aide à départager. Tu ne peux rien "
          "exécuter : propose seulement des vérifications en lecture seule, et rappelle qu'un humain valide "
          "toute modification.")
DEFAULT_Q = ("Donne : 1) les hypothèses classées avec leurs preuves chiffrées, 2) les vérifications à faire "
             "dans l'ordre, 3) les questions à poser aux équipes, 4) si un correctif est envisageable et "
             "pourquoi il doit rester validé par un humain.")


def model():
    return os.environ.get("KUBEOPS_MODEL", "llama3.1:8b")


def build_context(iid, probs, ens, metrics, edges, alpha):
    verdict = ("AVIS HUMAIN : le système hésite entre " + (", ".join(ens) or "aucun service sûr")) \
        if len(ens) != 1 else "cause probable : " + ens[0]
    lines = [f"CONTEXTE (données simulées)", f"Incident : {iid}",
             f"Décision à {int((1 - alpha) * 100)} % : {verdict}", "Probabilités du modèle :"]
    lines += [f"- {n} : {p * 100:.1f} %" for n, p in sorted(probs.items(), key=lambda kv: -kv[1])]
    lines.append("Mesures :")
    lines += [f"- {n} : cpu {m['cpu']:.1f} %, latence {m['latency']:.0f} ms, erreurs {m['error']:.1f}/10, "
              f"ram {m['memory']:.1f} %" for n, m in metrics.items()]
    lines.append("Dépendances (appelant -> appelé) : " + ", ".join(f"{a} -> {b}" for a, b in edges))
    return "\n".join(lines)


def ask_stream(context, question):
    """Génère le texte cumulé, pour l'afficher au fil de l'eau."""
    body = json.dumps({"model": model(), "stream": True, "options": {"temperature": 0.2},
                       "messages": [{"role": "system", "content": SYSTEM + "\n\n" + context},
                                    {"role": "user", "content": question.strip() or DEFAULT_Q}]}).encode()
    req = urllib.request.Request(URL + "/api/chat", body, {"Content-Type": "application/json"})
    text = ""
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            for line in r:
                if line.strip():
                    d = json.loads(line)
                    if "error" in d:
                        yield f"**Erreur Ollama :** {d['error']}"
                        return
                    text += d.get("message", {}).get("content", "")
                    yield text
    except urllib.error.HTTPError as exc:
        yield (f"**Modèle introuvable ou erreur Ollama :** {exc.read().decode(errors='replace')[:200]}\n\n"
               f"Dans un terminal : `ollama pull {model()}`")
        return
    except urllib.error.URLError as exc:
        yield (f"**Ollama est injoignable** sur {URL} ({exc.reason}).\n\nLancez l'application Ollama, puis "
               f"vérifiez avec `ollama list` que `{model()}` est installé.")
        return
    if RISKY.search(text):
        yield text + ("\n\n> **Garde-fou :** cette réponse cite une action à risque (redémarrage, suppression, "
                      "test de charge). Elle doit être validée par un humain avant toute action.")
