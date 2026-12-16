"""Jeu d'entrainement diversifie pour le QLoRA (E9).

Difference avec make_dataset.py : les noms de services sont beaucoup plus varies
(CamelCase, minuscules, avec tirets), et un tiers des invites reprend le format
reel de la chaine RCAEval (scores d'anomalie par categorie). Aucun nom de service
RCAEval n'est utilise ici : ils servent uniquement au test (voir eval_llm.py).

Les reponses attendues viennent TOUJOURS du playbook fixe (kubeops.llm.template) :
le modele apprend donc ce playbook et son enveloppe de securite, pas de nouveaux
conseils. Remplacer par des correctifs reels revus pour aller plus loin.

Usage (depuis la racine du depot) :
  python finetune/make_dataset_v2.py
"""
import json
import random
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.graph import NODES
from kubeops.llm import build_prompt, template

SYMS = ["cpu", "latency", "errors"]
CAT = {"cpu": "cpu", "latency": "latency", "errors": "error"}
EXTRA = ["orders-api", "InventoryService", "user-profile", "notification-worker", "billing",
         "search-gateway", "cache-layer", "ReportingService", "mailer", "auth-proxy",
         "image-resizer", "session-store", "checkout-v2", "PricingEngine", "shipping-adapter",
         "wishlist", "feedback-api", "ledger", "scheduler-svc", "AuditTrail", "geo-lookup",
         "FraudScoring", "invoice-gen", "stream-ingest", "ConfigService"]
TRAIN_NAMES = list(NODES) + EXTRA


def make_summary(n, service, symptom, rng, scores=True):
    summary = {"incident": f"SYN{n}", "suspect": service, "dominant_symptom": symptom,
               "candidates": [{"service": service, "probability": round(rng.uniform(.8, 1), 3)}]}
    if scores:
        sc = {c: round(rng.uniform(0.5, 8), 1) for c in CAT.values()}
        sc[CAT[symptom]] = round(rng.uniform(20, 100), 1)
        summary["anomaly_scores"] = sc
    return summary


def main():
    rng = random.Random(0)
    out = Path(__file__).parent / "train.jsonl"
    with open(out, "w") as f:
        for n in range(900):
            s, symptom = rng.choice(TRAIN_NAMES), rng.choice(SYMS)
            summary = make_summary(n, s, symptom, rng, scores=rng.random() < 0.7)
            f.write(json.dumps({"prompt": build_prompt(summary) + "\nAnswer: ",
                                "completion": json.dumps(template(summary))}) + "\n")
    print("written", out, "| noms d'entrainement :", len(TRAIN_NAMES))


if __name__ == "__main__":
    main()
