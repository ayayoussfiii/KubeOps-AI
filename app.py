"""Gradio dashboard: python run.py, then python app.py"""
import json
from pathlib import Path

import gradio as gr
import pandas as pd

from common.graph import NODES
from gnn.predict import needs_human, predict_root_cause
from kubeops import agents, costs, patch
from kubeops.graph import behavior_graph, flat_metrics
from kubeops.ingest import load_events
from kubeops.pipeline import analyze

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
if not (RESULTS / "model.pt").exists():
    raise SystemExit("Run `python run.py` first.")
EVENTS = load_events(ROOT / "data/raw")
APP = agents.build()
TEST_IDS = list(pd.read_csv(RESULTS / "incidents.csv")["scenario_id"])[:200]


def diagnose(iid):
    graph = behavior_graph(EVENTS[EVENTS["incident_id"] == iid])
    best, _, ensemble = predict_root_cause(flat_metrics(graph), alpha=0.01, model_dir=RESULTS)
    report = analyze(APP, iid, graph, best, ensemble)
    table = pd.DataFrame([{"service": n, **{k: round(v, 1) for k, v in graph.nodes[n].items()}}
                          for n in NODES])
    verdict = ("Human required. Prediction set: " + (", ".join(ensemble) or "empty")
               if needs_human(ensemble) else "Suspected root cause: " + ensemble[0])
    suspect = None if needs_human(ensemble) else ensemble[0]
    text = str(report["remediation"].get("patch_yaml") or "")
    return (table, verdict, json.dumps(report["remediation"], indent=2),
            json.dumps(report["past_incidents"], indent=2), text,
            json.dumps(report["review"], indent=2), {"service": suspect, "patch": text})


def approve(current):
    if not current or not current["service"] or not current["patch"]:
        return "Nothing to apply."
    try:
        return json.dumps(patch.apply(current["patch"], current["service"], approved=True), indent=2)
    except ValueError as exc:
        return f"Refused: {exc}"


with gr.Blocks(title="KubeOps-AI") as demo:
    gr.Markdown("# KubeOps-AI\nSimulated data. Conformal level 99%.")
    incident = gr.Dropdown(TEST_IDS, value=TEST_IDS[0], label="Incident")
    button = gr.Button("Diagnose", variant="primary")
    verdict = gr.Textbox(label="Diagnosis")
    table = gr.Dataframe(label="Service metrics")
    with gr.Row():
        fix = gr.Code(label="Proposal", language="json")
        past = gr.Code(label="Similar past incidents (simulated)", language="json")
    with gr.Row():
        yaml_box = gr.Code(label="YAML patch", language="yaml")
        review = gr.Code(label="Safety review", language="json")
    current = gr.State()
    ok = gr.Button("Approve and apply")
    outcome = gr.Textbox(label="Result")
    gr.Markdown("## Right-sizing advice (all incidents)")
    gr.Dataframe(pd.DataFrame(costs.recommend(EVENTS)))
    # forget the previous patch as soon as another incident is selected
    incident.change(lambda _: (None, ""), incident, [current, outcome])
    button.click(diagnose, incident, [table, verdict, fix, past, yaml_box, review, current])
    ok.click(approve, current, outcome)

if __name__ == "__main__":
    demo.launch()
