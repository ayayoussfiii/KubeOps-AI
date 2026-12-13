# KubeOps-AI

From noisy event logs to root-cause candidates and a proposed fix. Research proof of concept.

    logs -> behavioral graph -> GNN -> conformal set (99%)
         -> detective -> researcher (Qdrant) -> coder (LLM, YAML) -> judge
         -> or: escalate to a human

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

## Dashboard, monitoring, cluster

    python app.py                              # Gradio dashboard, after run.py
    python -m kubeops.monitor --watch data/live
    python -m kubeops.rag                      # optional export to Neo4j (NEO4J_URI, NEO4J_PASSWORD)

Nothing touches a cluster unless `KUBEOPS_KUBECTL=1` (server-side dry run). A real change also
needs the dashboard button, or `KUBEOPS_AUTO_APPLY=1` with a single-service set, a valid patch
and no risky step. Right-sizing advice is written to `results/costs.json`.
Colab fine-tuning with Unsloth: `notebooks/colab_finetune.ipynb`.

## Results from logs (simulated, 300 test incidents, one seed)

GNN accuracy 0.880, rule-based baseline 0.523.

| alpha | target coverage | observed | mean set size | escalated to a human |
|---|---|---|---|---|
| 0.10 | 0.90 | 0.937 | 1.25 | 21 % |
| 0.05 | 0.95 | 0.980 | 1.90 | 46 % |
| 0.01 (default) | 0.99 | 1.000 | 2.82 | 67 % |

A conformal level is an average coverage of prediction sets, not the probability that a fix is right.

## GNN experiments

See `gnn/README.md`.

## Specification coverage and limits

- Simulated: logs, past incidents, current resource settings. No real cluster was used.
- Fixed five-service graph; memory is used for cost advice, not by the GNN.
- Retrieval matches words (hashing vectorizer), not meaning.
- Errors produce no YAML patch: rollback is left to a human.
- Right-sizing is advice, not auto-scaling.
- Not tested: kubectl against a cluster, Neo4j server, Qdrant server, Colab notebook, GAIA.
