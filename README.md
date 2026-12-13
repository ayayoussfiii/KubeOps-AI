# KubeOps-AI

From noisy event logs to root-cause candidates and a proposed fix. Research proof of concept.

    logs -> cleaning -> behavioral graph -> GNN (gnn/) -> conformal prediction set
         -> LangGraph: analyzer -> remediate | investigate -> guard (human approval)

## Quick start (Python 3.10+, CPU)

    python -m venv venv
    source venv/bin/activate        # Windows: venv\Scripts\activate
    pip install -r requirements.txt
    python run.py                   # about 1-2 minutes
    python -m pytest

Outputs: `results/metrics.json`, `results/reports.json`, `results/gnn.pt`.

## Using a real LLM

By default the fix comes from a fixed playbook (`source: template`), not from a model.
For any OpenAI-compatible endpoint:

    export KUBEOPS_LLM=api
    export KUBEOPS_API_URL=http://localhost:11434/v1   # e.g. Ollama
    export KUBEOPS_MODEL=<model name>
    export KUBEOPS_API_KEY=<key, if required>
    python -m kubeops.pipeline

(PowerShell: `$env:KUBEOPS_LLM="api"`.) If the model fails or returns bad output, the
report falls back to the template and records `fallback_reason`.

## QLoRA (CUDA GPU, e.g. Google Colab)

    pip install -r requirements-llm.txt
    python finetune/make_dataset.py
    python finetune/train_qlora.py
    KUBEOPS_LLM=local python -m kubeops.pipeline

The generated dataset only teaches the playbook. Use real reviewed fixes for real results.

## Input format

CSV / JSON files in one folder with: `timestamp, incident_id, trace_id, service, parent,
level, latency_ms, cpu`, plus `labels.csv` (`incident_id, root_cause`).
Service names are set in `common/graph.py` (five services).

## Conformal escalation

A prediction set that does not contain exactly one service (including an empty one)
goes to a human. Choose the level with `--alpha 0.1|0.05|0.01`.

## GNN experiments (data/make_mini_csv.py)

See `gnn/README.md`. `gnn/mapie_check.py` compares the manual conformal method with MAPIE,
and `gnn/topologies.py` compares the GNN with and without graph on unseen topologies.

## Results from logs (simulated, 300 test incidents, one seed, alpha 0.1)

| Metric | Value |
|---|---|
| GNN accuracy | 0.880 |
| Rule-based baseline accuracy | 0.523 |
| Empirical coverage (target 0.90) | 0.937 |
| Mean prediction set size | 1.25 |
| Escalated to a human | 21 % |

## What has and has not been verified

- Run: simulated data, GNN, conformal prediction, LangGraph workflow, tests.
- API backend: tested against a local mock server only, not a real model.
- QLoRA script: smoke-tested on a tiny random model on CPU without 4-bit. No trained adapter.
- GAIA: not used; see `docs/gaia_dataset_analysis.md`.
- This project is not connected to a Kubernetes cluster and applies no fix.
