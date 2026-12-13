"""Build (prompt, completion) pairs for fine-tuning.

The completions come from the fixed playbook, so a model trained on them only
learns that playbook. Replace them with real, reviewed incident fixes.
"""
import json
import random
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from kubeops.llm import build_prompt, template
from common.graph import NODES as SERVICES

rng = random.Random(0)
out = Path(__file__).parent / "train.jsonl"
with open(out, "w") as f:
    for n in range(600):
        s, symptom = rng.choice(SERVICES), rng.choice(["cpu", "latency", "errors"])
        summary = {"incident": f"SYN{n}", "suspect": s, "dominant_symptom": symptom,
                   "candidates": [{"service": s, "probability": round(rng.uniform(.8, 1), 3)}]}
        f.write(json.dumps({"prompt": build_prompt(summary) + "\nAnswer: ",
                            "completion": json.dumps(template(summary))}) + "\n")
print("written", out)
