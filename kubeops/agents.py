"""LangGraph workflow: detective -> researcher -> coder -> judge.

If the conformal set is not exactly one service: detective -> escalate -> judge.
"""
import os
import re
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from common.graph import NODES
from gnn.predict import needs_human
from kubeops import llm, patch
from kubeops.rag import knowledge_base

RISKY = re.compile(r"rm -rf|drop (table|database)|delete (namespace|pvc|pod|deployment)|--force|"
                   r"truncate|restart|reboot|stress[- ]?test|load[- ]?test|kill|drain|"
                   r"scale .* to (0|zero)", re.I)


class State(TypedDict, total=False):
    incident_id: str
    features: dict
    best: str
    prediction_set: list
    summary: dict
    past_incidents: list
    remediation: dict
    review: dict


def detective(state):
    # an empty set means the model's top service is not reliable: name no suspect
    if needs_human(state["prediction_set"]):
        return {"summary": {"incident": state["incident_id"], "suspect": None,
                            "candidates": state["prediction_set"]}}
    best = state["prediction_set"][0]
    f = state["features"][best]
    scores = {"cpu": max(f["cpu"] - 40, 0) / 40, "errors": f["error"] / 2.5,
              "latency": f["latency"] / 1500}
    return {"summary": {"incident": state["incident_id"], "suspect": best,
                        "dominant_symptom": max(scores, key=scores.get),
                        "metrics": {k: round(v, 1) for k, v in f.items()}}}


def researcher(state):
    s = state["summary"]
    found = knowledge_base().search(s["suspect"], s["dominant_symptom"])
    return {"past_incidents": found, "summary": {**s, "similar_past_incidents": found}}


def coder(state):
    name = os.environ.get("KUBEOPS_LLM", "template")
    try:
        return {"remediation": {**llm.BACKENDS[name](state["summary"]), "source": name}}
    except Exception as exc:  # the model is unreliable input: fall back, but say so
        return {"remediation": {**llm.template(state["summary"]), "source": "template",
                                "fallback_reason": f"{type(exc).__name__}: {exc}"}}


def escalate(state):
    names = state["prediction_set"] or NODES
    reason = ("The conformal set holds several candidates." if state["prediction_set"]
              else "The conformal set is empty: the model is not confident about any service.")
    return {"remediation": {
        "action": "Escalate to a human before changing anything",
        "steps": [f"Compare logs and metrics of {n}" for n in names],
        "rationale": reason, "patch_yaml": "", "source": "rule"}}


def judge(state):
    r = state["remediation"]
    text = " ".join([r["action"], *map(str, r["steps"])])
    risky = bool(RISKY.search(text))
    valid, problem = False, "no patch proposed"
    patch_yaml = r.get("patch_yaml") or ""
    if patch_yaml and not needs_human(state["prediction_set"]):
        try:
            patch.validate(str(patch_yaml), state["summary"]["suspect"])
            valid, problem = True, None
        except ValueError as exc:
            problem = str(exc)
    # automatic application is opt-in and needs every safety condition
    auto = valid and not risky and os.environ.get("KUBEOPS_AUTO_APPLY") == "1"
    result = (patch.apply(str(patch_yaml), state["summary"]["suspect"], approved=auto)
              if valid else {"applied": False, "detail": problem})
    return {"review": {"human_approval_required": not auto, "risky_command_detected": risky,
                       "patch_valid": valid, "patch_problem": problem, **result}}


def build():
    g = StateGraph(State)
    for name, fn in [("detective", detective), ("researcher", researcher), ("coder", coder),
                     ("escalate", escalate), ("judge", judge)]:
        g.add_node(name, fn)
    g.add_edge(START, "detective")
    g.add_conditional_edges("detective",
                            lambda s: "escalate" if needs_human(s["prediction_set"]) else "researcher",
                            ["researcher", "escalate"])
    g.add_edge("researcher", "coder")
    g.add_edge("coder", "judge")
    g.add_edge("escalate", "judge")
    g.add_edge("judge", END)
    return g.compile()
