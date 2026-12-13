"""Remediation text generators. Choose with KUBEOPS_LLM = template | api | local."""
import json
import os
import urllib.request

from kubeops.patch import CURRENT, template_patch

PLAYBOOK = {
    "cpu": ("Relieve CPU saturation on {s}", ["Check CPU limits and throttling for {s}",
            "Scale out {s} or raise its CPU limit", "Verify that latency returns to baseline"]),
    "latency": ("Reduce response time of {s}", ["Inspect slow operations and dependencies of {s}",
                "Check connection pools and timeouts", "Verify p90 latency after the change"]),
    "errors": ("Stop failing requests in {s}", ["Read the exception traces of {s}",
               "Roll back the latest deployment of {s} if errors started with it",
               "Verify that the error rate drops"]),
}


def build_prompt(summary):
    public = {k: v for k, v in summary.items() if k != "candidates"}
    return ("You are an SRE assistant. Reply with JSON only, with keys \"action\" (string), "
            "\"steps\" (list of strings), \"rationale\" (string) and \"patch_yaml\" (string).\n"
            "patch_yaml is a Kubernetes apps/v1 Deployment strategic merge patch for the suspect, "
            "named in lowercase, that may only set spec.replicas and the cpu/memory resources of "
            "the container of the same name. Use an empty string if no resource change helps.\n"
            "Never invent certainty figures. Prefer reversible steps.\n"
            f"Current settings: {json.dumps(CURRENT)}\n"
            f"Incident: {json.dumps(public)}")


def parse_reply(text):
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in model reply")
    reply = json.loads(text[start:end + 1])
    if not isinstance(reply.get("action"), str) or not isinstance(reply.get("steps"), list):
        raise ValueError("reply lacks 'action' or 'steps'")
    return reply


def template(summary):
    """Offline fallback. This is a fixed playbook, NOT a language model."""
    action, steps = PLAYBOOK[summary["dominant_symptom"]]
    s = summary["suspect"]
    return {"action": action.format(s=s), "steps": [x.format(s=s) for x in steps],
            "rationale": f"Dominant symptom on {s}: {summary['dominant_symptom']}.",
            "patch_yaml": template_patch(s, summary["dominant_symptom"])}


def api(summary):
    """Any OpenAI-compatible endpoint (OpenAI, Groq, Ollama, vLLM...)."""
    url = os.environ.get("KUBEOPS_API_URL", "http://localhost:11434/v1").rstrip("/")
    body = {"model": os.environ["KUBEOPS_MODEL"], "temperature": 0,
            "messages": [{"role": "user", "content": build_prompt(summary)}]}
    headers = {"Content-Type": "application/json"}
    if os.environ.get("KUBEOPS_API_KEY"):
        headers["Authorization"] = f"Bearer {os.environ['KUBEOPS_API_KEY']}"
    req = urllib.request.Request(url + "/chat/completions", json.dumps(body).encode(), headers)
    with urllib.request.urlopen(req, timeout=120) as r:
        return parse_reply(json.load(r)["choices"][0]["message"]["content"])


_local = None


def local(summary):
    """Base model + QLoRA adapter produced by finetune/train_qlora.py."""
    global _local
    if _local is None:
        from peft import AutoPeftModelForCausalLM
        from transformers import AutoTokenizer
        path = os.environ.get("KUBEOPS_ADAPTER", "finetune/adapter")
        _local = (AutoPeftModelForCausalLM.from_pretrained(path, device_map="auto"),
                  AutoTokenizer.from_pretrained(path))
    model, tok = _local
    ids = tok(build_prompt(summary) + "\nAnswer: ", return_tensors="pt").to(model.device)
    out = model.generate(**ids, max_new_tokens=500, do_sample=False,
                         pad_token_id=tok.eos_token_id)
    return parse_reply(tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True))


BACKENDS = {"template": template, "api": api, "local": local}
