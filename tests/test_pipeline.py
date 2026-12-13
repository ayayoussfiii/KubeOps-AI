import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kubeops import agents, llm, pipeline
from kubeops.ingest import load_events

FEATURES = {"cpu": 95.0, "latency": 800.0, "error": 2.0}


def state(*services):
    return {"incident_id": "I1", "features": {s: FEATURES for s in ["Auth", "Database"]},
            "best": "Auth", "probability": 0.9, "prediction_set": list(services)}


def test_end_to_end(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "data/make_logs.py"), "--incidents", "300",
                    "--out", str(tmp_path / "raw")], check=True)
    metrics, reports = pipeline.run(tmp_path / "raw", tmp_path / "out")
    assert metrics["gnn_accuracy"] > 0.6
    assert metrics["empirical_coverage"] > 0.75
    assert all(r["review"]["human_approval_required"] for r in reports)


def test_missing_column(tmp_path):
    (tmp_path / "a.csv").write_text("timestamp,service\n2026-01-01,Auth\n")
    with pytest.raises(ValueError):
        load_events(tmp_path)


def test_ambiguous_case_is_not_remediated():
    result = agents.build().invoke(state("Auth", "Database"))
    assert result["remediation"]["source"] == "rule"


def test_empty_set_goes_to_a_human():
    result = agents.build().invoke(state())
    assert result["remediation"]["source"] == "rule"
    assert "empty" in result["remediation"]["rationale"]


def test_bad_model_falls_back(monkeypatch):
    monkeypatch.setenv("KUBEOPS_LLM", "api")
    monkeypatch.setitem(llm.BACKENDS, "api", lambda s: llm.parse_reply("no json"))
    result = agents.build().invoke(state("Auth"))
    assert result["remediation"]["source"] == "template"
    assert "fallback_reason" in result["remediation"]


def test_risky_command_is_flagged():
    out = agents.judge({"prediction_set": [], "remediation": {"action": "clean", "steps": ["rm -rf /data"]}})
    assert out["review"]["risky_command_detected"]
