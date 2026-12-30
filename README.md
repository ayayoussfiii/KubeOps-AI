# KubeOps-AI

**Uncertainty-aware root cause analysis for microservices, with human-guided remediation.**

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://www.python.org/)
[![Benchmark](https://img.shields.io/badge/Benchmark-RCAEval-orange)](https://github.com/phamquiluan/RCAEval)
[![Status](https://img.shields.io/badge/Status-Research%20Prototype-lightgrey)](#limitations)

When a microservice fails, symptoms can spread across the application. KubeOps-AI ranks the services most likely responsible, returns a **set of suspects** instead of forcing a single answer, and proposes a bounded fix that a human accepts or rejects. Nothing is deployed automatically.

## Results

Evaluated on [RCAEval](https://github.com/phamquiluan/RCAEval): 268 eligible scenarios out of 270.

| Top-1 Accuracy | Top-3 Accuracy | Mean Reciprocal Rank |
|:---:|:---:|:---:|
| **89.55%** | **97.01%** | **0.9343** |

| Target coverage | Measured coverage | Single-suspect sets | Correct when single |
|:---:|:---:|:---:|:---:|
| 90% | 91.0% | 95.6% | 91.2% |
| 95% | 95.2% | 65.8% | 95.7% |
| 99% | 99.3% | 19.3% | 99.6% |

### Fault-robust calibration

Global coverage hides failures on network faults. Taking the most conservative per-fault threshold fixes this at the price of larger sets (90% target):

| | Standard | Fault-robust |
|---|:---:|:---:|
| Coverage on `delay` | 74.4% | 95.6% |
| Coverage on `loss` | 71.9% | 93.7% |
| Average set size | 1.06 | 3.93 |
| Single-suspect sets | 95.6% | 32.1% |

This is an offline experiment (`experiments/rcaeval/e9_robust_conformal.py`), not yet used by the application. It offers no guarantee for unseen fault types.

The two excluded scenarios (`re2ob_checkoutservice_cpu_2`, `re2ob_checkoutservice_mem_2`) contain truncated data. No values were imputed.

## How It Works

<p align="center">
<img width="100%" alt="KubeOps-AI workflow" src="https://github.com/user-attachments/assets/9c46a6de-322d-4b05-a003-47c40d0706fa"/>
</p>

1. **Anomaly score (E0).** For each metric, the shift in median before and after fault injection, scaled by a robust dispersion (MAD, with an IQR fallback) and capped at 100. A service's score is the mean of its three largest values. This is a statistical heuristic, not a learned model.
2. **Conformal prediction.** Builds the set of suspects for a target coverage level.
3. **Patch generator.** A local LLM through [Ollama](https://ollama.com/), or fixed rules when Ollama is unavailable. Some symptoms have no rule and get no patch.
4. **Judge.** Only allows changes to the replicas, CPU and memory of the suspected Deployment.
5. **Human decision.** The engineer accepts or rejects. Decisions are logged.

KubeOps-AI ranks services by how strongly their metrics deviate. It does not yet model dependencies between services, so separating a root cause from its downstream effects remains an open challenge.

## Application

<p align="center">
<img width="100%" alt="Live monitoring interface" src="https://github.com/user-attachments/assets/b2179aeb-7ff3-4f6c-b254-5657768e2bf0"/>
</p>

<p align="center">
<img width="100%" alt="Diagnostic workspace" src="https://github.com/user-attachments/assets/b55ea7c2-1394-4ae0-a22b-ded30e4192e9"/>
</p>

## Getting Started

```bash
git clone https://github.com/ayayoussfiii/KubeOps-AI.git
cd KubeOps-AI
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Download the RE2 datasets from the [RCAEval repository](https://github.com/phamquiluan/RCAEval) and place the `re2ob_*`, `re2ss_*` and `re2tt_*` folders under `data/external/RCAEval/`.

```bash
python app_monitor.py      # then open http://127.0.0.1:7860
python -m pytest -q
```

## Repository Structure

```text
app_monitor.py       Main application
kubeops/             Core: agents, LLM, patch validation, monitoring
rca/                 RCAEval loading and diagnostic chain
monitoring/          Streaming monitoring and evaluation
experiments/rcaeval/ Benchmark experiments and outputs
ui/                  Gradio interface
reports/             PDF reports
tests/               Test suite
gnn/, finetune/      Earlier simulator-based experiments (not used for the results above)
```

## Limitations

- Standard calibration undercovers `delay` and `loss` faults.
- A naive max-deviation baseline reaches 27.6% Top-1; no comparison with the official BARO implementation yet.
- Repeated runs of a scenario are not fully independent.
- The monitor is calibrated and tested on the same service/fault pairs, so its coverage is likely optimistic.
- False alarms before fault injection are not yet evaluated.
- LLM patches are only checked for conformity with the fixed rules (finetune/eval); their real effect on incidents is not measured.
- Nothing has been validated on a real Kubernetes cluster.

## Reference

[RCAEval: A Benchmark for Root Cause Analysis of Microservice Systems with Telemetry Data](https://arxiv.org/abs/2412.17015)

---

Developed by [Aya Youssfi](https://github.com/ayayoussfiii).