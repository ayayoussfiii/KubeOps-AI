import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kubeops import agents, llm, patch, rag
from kubeops.monitor import alerting, process

GOOD = patch.template_patch("Auth", "cpu")
FEATURES = {"Auth": {"cpu": 95.0, "latency": 800.0, "error": 1.0, "memory": 50.0}}


def run(ensemble):
    return agents.build().invoke({"incident_id": "I", "features": FEATURES, "best": "Auth",
                                  "prediction_set": ensemble})


def test_valid_patch():
    patch.validate(GOOD, "Auth")


@pytest.mark.parametrize("old,new", [
    ("replicas: 3", "replicas: 0"), ("replicas: 3", "replicas: 500"),
    ("kind: Deployment", "kind: Secret"), ("name: auth", "name: database"),
    ("cpu: 1000m", "cpu: 64000m"), ("replicas: 3", "replicas: 3\n  paused: true"),
    ("resources:", "image: evil\n        resources:")])
def test_unsafe_patch_is_refused(old, new):
    with pytest.raises(ValueError):
        patch.validate(GOOD.replace(old, new, 1), "Auth")


def test_nothing_applied_by_default(monkeypatch):
    monkeypatch.delenv("KUBEOPS_KUBECTL", raising=False)
    review = run(["Auth"])["review"]
    assert review["patch_valid"] and not review["applied"] and review["human_approval_required"]


def test_dry_run_without_approval(monkeypatch):
    calls = []

    class Done:
        returncode, stdout, stderr = 0, "ok", ""

    monkeypatch.setenv("KUBEOPS_KUBECTL", "1")
    runner = lambda command, **kw: calls.append(command) or Done()
    assert not patch.apply(GOOD, "Auth", runner=runner)["applied"]
    assert "--dry-run=server" in calls[0]
    assert patch.apply(GOOD, "Auth", approved=True, runner=runner)["applied"]
    assert "--dry-run=server" not in calls[1]


def test_uncertain_case_is_never_applied(monkeypatch):
    monkeypatch.setenv("KUBEOPS_AUTO_APPLY", "1")
    review = run(["Auth", "Database"])["review"]
    assert review["human_approval_required"] and not review["applied"]


@pytest.mark.parametrize("step", ["Restart Frontend service", "Run a stress test on Auth"])
def test_observed_risky_steps_are_flagged(step, monkeypatch):
    monkeypatch.setenv("KUBEOPS_AUTO_APPLY", "1")
    monkeypatch.setitem(llm.BACKENDS, "api", lambda s: {
        "action": "x", "steps": [step], "rationale": "r", "patch_yaml": GOOD})
    monkeypatch.setenv("KUBEOPS_LLM", "api")
    review = run(["Auth"])["review"]
    assert review["risky_command_detected"] and review["human_approval_required"]


def test_retrieval_stays_near_the_suspect():
    found = rag.knowledge_base().search("Auth", "cpu")
    assert found[0]["service"] == "Auth" and found[0]["symptom"] == "cpu"
    assert all(f["service"] in {"Auth", "APIGateway", "Database"} for f in found)


def test_prompt_has_no_raw_probability():
    prompt = llm.build_prompt({"suspect": "Auth", "candidates": [{"probability": 0.999}]})
    assert "0.999" not in prompt


def test_monitor_ignores_healthy_traffic():
    import pandas as pd
    assert not alerting(pd.DataFrame({"level": ["INFO"] * 20, "latency_ms": [30.0] * 20}))


def test_neo4j_export_with_fake_driver():
    queries = []

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def run(self, query, **params):
            queries.append(query)

    class Driver:
        def session(self):
            return Session()

    rag.export_to_neo4j(rag.simulated_incidents(), driver=Driver())
    assert len(queries) == 5 + 15


def test_request_above_limit_is_refused():
    bad = GOOD.replace("limits:", "requests:\n            cpu: 2000m\n          limits:", 1)
    with pytest.raises(ValueError, match="exceeds"):
        patch.validate(bad, "Auth")


def test_judge_never_applies_by_itself(monkeypatch):
    monkeypatch.setenv("KUBEOPS_AUTO_APPLY", "1")
    monkeypatch.delenv("KUBEOPS_KUBECTL", raising=False)
    review = run(["Auth"])["review"]
    assert review["human_approval_required"] and not review["applied"]
