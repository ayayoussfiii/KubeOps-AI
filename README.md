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

Coverage is an average. Network faults fall below target:

| Fault type | Coverage at 90% target | Coverage at 95% target |
|---|:---:|:---:|
| `delay` | 74.4% | 87.1% |
| `loss` | 71.9% | 84.2% |

The two excluded scenarios (`re2ob_checkoutservice_cpu_2`, `re2ob_checkoutservice_mem_2`) contain truncated data. No values were imputed.

## How It Works

<p align="center">
<img width="100%" alt="KubeOps-AI workflow" src="https://github.com/user-attachments/assets/9c46a6de-322d-4b05-a003-47c40d0706fa"/>
</p>

```text
Telemetry -> Anomaly score -> Conformal prediction set
                                      |
                 +--------------------+--------------------+
                 |                                         |
            One suspect                       Zero or several suspects
                 |                                         |
        Patch generator + Judge                     Escalation
                 |                                         |
       Patch or diagnosis only                             |
                 +--------------------+--------------------+
                                      |
                               Human decision
```

1. **Anomaly score (E0).** For each metric, the shift in median before and after fault injection, scaled by a robust dispersion (MAD, with an IQR fallback) and capped at 100. A service's score is the mean of its three largest values. This is a statistical heuristic, not a learned model.
2. **Conformal prediction.** Builds the set of suspects for a target coverage level (90%, 95% or 99%). Higher targets give larger sets.
3. **Patch generator.** A local LLM through [Ollama](https://ollama.com/), or fixed rules when Ollama is unavailable. Some symptoms have no rule and get no patch.
4. **Judge.** Only allows changes to the replicas, CPU and memory of the suspected Deployment.
5. **Human decision.** The engineer accepts or rejects. Decisions are logged in the monitoring history.

KubeOps-AI ranks services by how strongly their metrics deviate. It does not yet model dependencies between services, so separating a root cause from its downstream effects remains an open challenge.

## Application

**Live monitoring:** replay telemetry, observe detection and review the proposed remediation.

<p align="center">
<img width="100%" alt="Live monitoring interface" src="https://github.com/user-attachments/assets/b2179aeb-7ff3-4f6c-b254-5657768e2bf0"/>
</p>

**Diagnostic workspace:** explore individual RCAEval incidents, chat with the Copilot and export a PDF report.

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

Optional, for LLM-written patches:

```bash
ollama pull llama3.1:8b
```

Launch the application, then open http://127.0.0.1:7860:

```bash
python app_monitor.py
```

Run the tests:

```bash
python -m pytest tests -q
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

- Coverage for `delay` and `loss` is below target at the 90% and 95% levels.
- No comparison with published RCAEval baselines such as BARO is reported yet.
- Repeated runs of a scenario are not fully independent.
- The monitor is calibrated and tested on the same service/fault pairs, so its coverage is likely optimistic.
- False alarms before fault injection are not yet evaluated.
- The quality of LLM-written patches is not measured.
- Nothing has been validated on a real Kubernetes cluster.

## Future Work

- Calibration that stays reliable per fault type and under distribution shift.
- Use of dependency and causal information.
- Joint use of metrics, logs and traces.
- Quantitative evaluation of proposed patches.

## Reference

[RCAEval: A Benchmark for Root Cause Analysis of Microservice Systems with Telemetry Data](https://arxiv.org/abs/2412.17015)

---

Developed by [Aya Youssfi](https://github.com/ayayoussfiii).
