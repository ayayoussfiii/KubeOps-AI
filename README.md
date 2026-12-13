# KubeOps-AI

From noisy event logs to root-cause candidates and a proposed fix. Research proof of concept.

    logs -> cleaning -> behavioral graph -> GNN -> MAPIE prediction set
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
Service names are set in `kubeops/topology.py` (five services).

## Results (simulated data, 300 test incidents, one seed)

| Metric | 90% confidence |
|---|---|
| GNN accuracy | 0.887 |
| Rule-based baseline accuracy | 0.540 |
| Empirical coverage | 0.890 |
| Mean prediction set size | 1.003 |

Use `--confidence 0.95` for wider sets, which send more cases to investigation.

## What has and has not been verified

- Run: simulated data, GNN, MAPIE, LangGraph workflow, tests.
- API backend: tested against a local mock server only, not a real model.
- QLoRA script: smoke-tested on a tiny random model on CPU without 4-bit. Real 4-bit
  GPU training has not been run, and there is no trained adapter in this project.
- GAIA: not used; see `docs/gaia_dataset_analysis.md`. A converter is still to be written.
- This project is not connected to a Kubernetes cluster and applies no fix.
