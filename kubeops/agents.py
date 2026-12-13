"""LangGraph workflow: analyzer -> remediation (or investigation) -> guard."""
import os
import re
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from kubeops import llm

RISKY = re.compile(r"rm -rf|drop (table|database)|delete (namespace|pvc)|--force|truncate", re.I)


class State(TypedDict, total=False):
    incident_id: str
    features: dict
    candidates: list
    summary: dict
    remediation: dict
    review: dict


def analyzer(state):
    best = state["candidates"][0]["service"]
    f = state["features"][best]
    scores = {"cpu": max(f["cpu"] - 40, 0) / 40, "errors": f["error_rate"] * 4,
              "latency": f["latency_p90"] / 1500}
    return {"summary": {"incident": state["incident_id"], "suspect": best,
                        "candidates": state["candidates"],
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
    names = [c["service"] for c in state["candidates"]]
    return {"remediation": {
        "action": "Investigate before changing anything",
        "steps": [f"Compare logs and metrics of {n}" for n in names],
        "rationale": "The conformal set holds several candidates.", "source": "rule"}}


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
                            lambda s: "remediate" if len(s["candidates"]) == 1 else "investigate",
                            ["remediate", "investigate"])
    g.add_edge("remediate", "guard")
    g.add_edge("investigate", "guard")
    g.add_edge("guard", END)
    return g.compile()
