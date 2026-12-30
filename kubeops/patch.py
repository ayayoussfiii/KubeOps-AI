"""Kubernetes YAML patches: generation, strict validation, application."""
import os
import re
import subprocess
import tempfile

import yaml

from common.graph import NODES

# Assumed current settings: no cluster is read here
CURRENT = {"replicas": 2, "cpu_limit_m": 500, "memory_limit_mi": 512}
BOUNDS = {"replicas": (2, 10), "cpu_m": (100, 4000), "memory_mi": (128, 8192)}


def name_of(service):
    return service.lower()


def template_patch(service, symptom):
    """Deterministic patch. Errors get none: a rollback is not a resource change."""
    if symptom == "errors":
        return ""
    spec = {"replicas": CURRENT["replicas"] + 1}
    if symptom == "cpu":
        spec["template"] = {"spec": {"containers": [{
            "name": name_of(service),
            "resources": {"limits": {"cpu": f"{CURRENT['cpu_limit_m'] * 2}m"}}}]}}
    return yaml.safe_dump({"apiVersion": "apps/v1", "kind": "Deployment",
                           "metadata": {"name": name_of(service)}, "spec": spec}, sort_keys=False)


def _quantity(value, kind):
    pattern = r"(\d+)(m?)" if kind == "cpu_m" else r"(\d+)(Mi|Gi)"
    m = re.fullmatch(pattern, str(value))
    if not m:
        raise ValueError(f"bad quantity: {value}")
    n, unit = int(m[1]), m[2]
    if kind == "cpu_m":
        return n if unit == "m" else n * 1000
    return n if unit == "Mi" else n * 1024


def _only(mapping, allowed, where):
    if not isinstance(mapping, dict):
        raise ValueError(f"{where} must be a mapping")
    extra = set(mapping) - set(allowed)
    if extra:
        raise ValueError(f"{where}: field not allowed: {sorted(map(str, extra))}")


def _within(value, kind):
    low, high = BOUNDS[kind]
    if not low <= value <= high:
        raise ValueError(f"{kind}={value} outside {low}..{high}")


def validate(text, service):
    """Allow-list: only replicas and CPU/memory of the suspected Deployment."""
    try:
        docs = [d for d in yaml.safe_load_all(text) if d is not None]
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML: {exc}") from exc
    if len(docs) != 1:
        raise ValueError("exactly one YAML document is required")
    d = docs[0]
    _only(d, ["apiVersion", "kind", "metadata", "spec"], "patch")
    if d.get("apiVersion") != "apps/v1" or d.get("kind") != "Deployment":
        raise ValueError("only apps/v1 Deployment is allowed")
    _only(d.get("metadata"), ["name"], "metadata")
    if service not in NODES or d["metadata"].get("name") != name_of(service):
        raise ValueError("patch does not target the suspected service")
    spec = d.get("spec")
    _only(spec, ["replicas", "template"], "spec")
    if not spec:
        raise ValueError("empty spec")
    if "replicas" in spec:
        if type(spec["replicas"]) is not int:
            raise ValueError("replicas must be an integer")
        _within(spec["replicas"], "replicas")
    if "template" in spec:
        _only(spec["template"], ["spec"], "template")
        _only(spec["template"].get("spec"), ["containers"], "template.spec")
        containers = spec["template"]["spec"].get("containers")
        if not isinstance(containers, list) or len(containers) != 1:
            raise ValueError("exactly one container is allowed")
        c = containers[0]
        _only(c, ["name", "resources"], "container")
        if c.get("name") != name_of(service):
            raise ValueError("wrong container name")
        _only(c.get("resources"), ["limits", "requests"], "resources")
        for values in c["resources"].values():
            _only(values, ["cpu", "memory"], "resources")
            for key, value in values.items():
                kind = "cpu_m" if key == "cpu" else "memory_mi"
                _within(_quantity(value, kind), kind)
        limits = c["resources"].get("limits", {})
        for key, value in c["resources"].get("requests", {}).items():
            kind = "cpu_m" if key == "cpu" else "memory_mi"
            limit = limits.get(key)
            ceiling = CURRENT[f"{key}_limit_{kind.split('_')[1]}"] if limit is None else _quantity(limit, kind)
            if _quantity(value, kind) > ceiling:
                raise ValueError(f"{key} request exceeds its limit")
    return d


def apply(text, service, approved=False, runner=subprocess.run):
    """Without approval: nothing changes (server-side dry run if kubectl is enabled)."""
    validate(text, service)
    if os.environ.get("KUBEOPS_KUBECTL") != "1":
        return {"applied": False, "detail": "kubectl disabled (set KUBEOPS_KUBECTL=1)"}
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as f:
        f.write(text)
    command = ["kubectl", "patch", "deployment", name_of(service), "--patch-file", f.name]
    if not approved:
        command.append("--dry-run=server")
    try:
        done = runner(command, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"applied": False, "detail": f"kubectl failed: {exc}"}
    finally:
        os.unlink(f.name)
    return {"applied": approved and done.returncode == 0,
            "detail": (done.stdout or done.stderr).strip()}
