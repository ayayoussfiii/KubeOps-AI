"""Détection du modèle Ollama installé et carte d'état pour le tableau de bord."""
import html
import json
import os
import urllib.request

URL = os.environ.get("KUBEOPS_OLLAMA_URL", "http://localhost:11434").rstrip("/")


def installed():
    with urllib.request.urlopen(URL + "/api/tags", timeout=4) as r:
        return [m["name"] for m in json.load(r)["models"]]


def pick_model(preferred="llama3.1:8b"):
    """Retourne (modèle à utiliser, liste des modèles installés ou None si Ollama est injoignable)."""
    try:
        names = installed()
    except Exception:
        return preferred, None
    if preferred in names:
        return preferred, names
    for n in names:
        if "llama" in n.lower():
            return n, names
    return (names[0] if names else preferred), names


def status_html(model, names):
    e = html.escape
    if names is None:
        return ("<div class='banner human'><b>Agent Llama inactif : Ollama est injoignable</b> sur " + e(URL) +
                ".<br>Lancez l'application Ollama (ou <code>ollama serve</code> dans un terminal), puis cliquez "
                "sur Diagnostiquer.</div>")
    if not names:
        return ("<div class='banner human'><b>Ollama tourne, mais aucun modèle n'est installé.</b><br>"
                "Dans un terminal : <code>ollama pull llama3.1:8b</code></div>")
    return (f"<div class='banner ok'><b>Agent Llama actif</b> : modèle <code>{e(model)}</code> "
            f"(installés : {e(', '.join(names))}). Il génère le correctif YAML et les suggestions ci-dessous.</div>")
