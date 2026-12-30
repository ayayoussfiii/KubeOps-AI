"""Incidents RCAEval dans la chaine : E0 -> prediction conforme -> correctif -> juge.

python rcaeval_chain.py                                        # bilan sur tous les scenarios
python rcaeval_chain.py --incident re2ob_checkoutservice_cpu_1 # un incident detaille

Rien n'est applique a un cluster. La base d'incidents passes n'est pas utilisee
(elle est simulee pour d'autres services).
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from langgraph.graph import END, START, StateGraph

from kubeops import agents, llm, patch

OUT = Path("experiments/rcaeval/outputs")
SYMPTOM = {"cpu": "cpu", "latency-50": "latency", "latency-90": "latency", "error": "errors",
           "mem": "memory", "diskio": "disk", "socket": "socket", "workload": "workload"}


def load():
    df = pd.read_csv(OUT / "column_scores.csv")
    meta = df.groupby("name")[["fam", "target", "fault"]].first()
    univ = {f: sorted(set(g.service)) for f, g in df.groupby("fam")}
    rel = df[df.reliable].copy()
    capped = rel.assign(capped=np.minimum(rel.score, 100))
    e0 = capped.groupby(["name", "service"])["capped"].apply(
        lambda v: np.sort(v.values)[::-1][:3].mean())
    have = set(e0.index.get_level_values(0))
    nc, truth = {}, {}
    for name, m in meta.iterrows():
        d = e0.xs(name, level=0).to_dict() if name in have else {}
        s = np.clip([d.get(u, 0.0) for u in univ[m.fam]], 0, None)
        nc[name] = 1 - s / s.max() if s.max() > 0 else np.ones(len(s))
        truth[name] = nc[name][univ[m.fam].index(m.target)]
    return meta, univ, rel, nc, pd.Series(truth)


def threshold(name, alpha, meta, truth, robust=False):
    """Calibration sans le groupe (systeme, service, faute) de l'incident teste."""
    same = (meta == meta.loc[name]).all(axis=1)
    cal = np.sort(truth[~same.reindex(truth.index)].to_numpy())
    def quantile(v):
        k = int(np.ceil((len(v) + 1) * (1 - alpha)))
        return v[k - 1] if k <= len(v) else np.inf

    if not robust:
        return quantile(cal)
    others = meta[~same]
    return max(quantile(np.sort(truth[others.index[others.fault == f]].to_numpy()))
               for f in others.fault.unique())


def detective(state):
    if len(state["prediction_set"]) != 1:
        return {"summary": {"incident": state["incident_id"], "suspect": None,
                            "candidates": state["prediction_set"]}}
    best = state["prediction_set"][0]
    scores = state["features"].get(best, {})
    top = max(scores, key=scores.get) if scores else None
    return {"summary": {"incident": state["incident_id"], "suspect": best,
                        "dominant_symptom": SYMPTOM.get(top, "unknown"),
                        "anomaly_scores": {k: round(float(v), 1) for k, v in scores.items()}}}


def coder(state):
    s = state["summary"]
    name = os.environ.get("KUBEOPS_LLM", "template")
    failure = None
    if name != "template":
        try:
            return {"remediation": {**llm.BACKENDS[name](s), "source": name}}
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
    if s["dominant_symptom"] in llm.PLAYBOOK:
        reply = {**llm.template(s), "source": "template"}
    else:  # pas de regle pour ce symptome : aucun patch invente
        reply = {"action": f"Investigate {s['suspect']} manually",
                 "steps": [f"Inspect the {s['dominant_symptom']} metrics of {s['suspect']}"],
                 "rationale": f"No playbook for symptom: {s['dominant_symptom']}.",
                 "patch_yaml": "", "source": "rule"}
    if failure:
        reply["fallback_reason"] = failure
    return {"remediation": reply}


def build():
    g = StateGraph(agents.State)
    for name, fn in [("detective", detective), ("coder", coder),
                     ("escalate", agents.escalate), ("judge", agents.judge)]:
        g.add_node(name, fn)
    g.add_edge(START, "detective")
    g.add_conditional_edges("detective",
                            lambda s: "coder" if len(s["prediction_set"]) == 1 else "escalate",
                            ["coder", "escalate"])
    g.add_edge("coder", "judge")
    g.add_edge("escalate", "judge")
    g.add_edge("judge", END)
    return g.compile()


def run(app, name, alpha, data, robust=False):
    meta, univ, rel, nc, truth = data
    services = univ[meta.loc[name, "fam"]]
    patch.NODES = agents.NODES = services  # services de ce systeme, pas les 5 simules
    q = threshold(name, alpha, meta, truth, robust)
    order = np.argsort(nc[name], kind="stable")
    suspects = [services[i] for i in order if nc[name][i] <= q]
    features = {svc: dict(zip(g.category, g.score))
                for svc, g in rel[rel.name == name].groupby("service")}
    return app.invoke({"incident_id": name, "best": services[order[0]],
                       "prediction_set": suspects, "features": features})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--incident")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--robuste", action="store_true")
    a = ap.parse_args()
    os.environ.pop("KUBEOPS_AUTO_APPLY", None)
    os.environ.pop("KUBEOPS_KUBECTL", None)
    data, app = load(), build()
    meta = data[0]

    if a.incident:
        state = run(app, a.incident, a.alpha, data, a.robuste)
        print(json.dumps({"vraie_cause": meta.loc[a.incident, "target"],
                          "suspects": state["prediction_set"], "resume": state["summary"],
                          "correctif": state["remediation"], "revue": state["review"]},
                         indent=2))
        return

    os.environ["KUBEOPS_LLM"] = "template"  # bilan rapide et reproductible
    rows = []
    for name, m in meta.iterrows():
        state = run(app, name, a.alpha, data, a.robuste)
        suspects = state["prediction_set"]
        if len(suspects) != 1:
            decision = "escalade"
        elif state["review"]["patch_valid"]:
            decision = "patch propose"
        else:
            decision = "diagnostic sans patch"
        rows.append({"name": name, "fault": m.fault, "decision": decision,
                     "n_suspects": len(suspects), "cause_dans_ensemble": m.target in suspects})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "chain_results.csv", index=False)
    print(f"alpha={a.alpha}  n={len(r)}")
    print(r.groupby("decision").agg(n=("name", "size"),
                                    cause_dans_ensemble=("cause_dans_ensemble", "mean")).round(3))
    print(pd.crosstab(r.fault, r.decision))


if __name__ == "__main__":
    main()
