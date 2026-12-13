"""LangGraph workflow: analyzer -> remediation (or investigation) -> guard."""
import os
import re
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from common.graph import NODES
from gnn.predict import needs_human
from kubeops import llm

RISKY = re.compile(r"rm -rf|drop (table|database)|delete (namespace|pvc)|--force|truncate", re.I)


class State(TypedDict, total=False):
    incident_id: str
    features: dict
    best: str
    probability: float
    prediction_set: list
    summary: dict
    remediation: dict
    review: dict


def analyzer(state):
    # an empty set means the model's top service is not reliable: name no suspect
    if needs_human(state["prediction_set"]):
        return {"summary": {"incident": state["incident_id"], "suspect": None,
                            "candidates": state["prediction_set"]}}
    best = state["prediction_set"][0]
    f = state["features"][best]
    scores = {"cpu": max(f["cpu"] - 40, 0) / 40, "errors": f["error"] / 2.5,
              "latency": f["latency"] / 1500}
    return {"summary": {"incident": state["incident_id"], "suspect": best,
                        "candidates": [{"service": best, "probability": state["probability"]}],
                        "dominant_symptom": max(scores, key=scores.get),
                        "metrics": {k: round(v, 3) for k, v in f.items()}}}


def remediation(state):
    name = os.environ.get("KUBEOPS_LLM", "template")
    try:
        return {"remediation": {**llm.BACKENDS[name](state["summary"]), "source": name}}
    except Exception as exc:  # the model is unreliable input: fall back, but say so
        return {"remediation": {**llm.template(state["summary"]), "source": "template",
                                "fallback_reason": f"{type(exc).__name__}: {exc}"}}


def investigate(state):
    names = state["prediction_set"] or NODES
    reason = ("The conformal set holds several candidates." if state["prediction_set"]
              else "The conformal set is empty: the model is not confident about any service.")
    return {"remediation": {
        "action": "Escalate to a human before changing anything",
        "steps": [f"Compare logs and metrics of {n}" for n in names],
        "rationale": reason, "source": "rule"}}


def guard(state):
    text = " ".join([state["remediation"]["action"], *map(str, state["remediation"]["steps"])])
    return {"review": {"human_approval_required": True,
                       "risky_command_detected": bool(RISKY.search(text))}}


def build():
    g = StateGraph(State)
    for name, fn in [("analyzer", analyzer), ("remediate", remediation),
                     ("investigate", investigate), ("guard", guard)]:
        g.add_node(name, fn)
    g.add_edge(START, "analyzer")
    g.add_conditional_edges("analyzer",
                            lambda s: "investigate" if needs_human(s["prediction_set"]) else "remediate",
                            ["remediate", "investigate"])
    g.add_edge("remediate", "guard")
    g.add_edge("investigate", "guard")
    g.add_edge("guard", END)
    return g.compile()
