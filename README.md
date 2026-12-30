# KubeOps-AI
### Making Microservice Failures Understandable, Explainable, and Safer to Resolve.

<p align="center">

**An Uncertainty-Aware AI Framework for Root Cause Analysis and Human-Guided Incident Remediation in Microservices**

<br/>

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://www.python.org/)
[![Research](https://img.shields.io/badge/Focus-Research%20%7C%20AIOps-purple)](#research-focus)
[![AI](https://img.shields.io/badge/AI-Trustworthy%20AI-0A9396)](#research-focus)
[![Benchmark](https://img.shields.io/badge/Benchmark-RCAEval-orange)](https://github.com/phamquiluan/RCAEval)
[![License](https://img.shields.io/badge/Status-Research%20Prototype-lightgrey)](#limitations-and-research-challenges)

**What if an AI system could not only detect that something is wrong, but also explain what caused it, estimate how reliable its diagnosis is, and recommend a safe way to fix it?**

KubeOps-AI explores this question.

</p>

---

## The Big Picture

Modern applications are no longer built as a single program. They are composed of dozens or hundreds of interconnected services communicating with each other.

This architecture offers flexibility and scalability, but it creates a serious challenge: **when one component fails, the consequences can spread across the entire application.**

Imagine an online shopping platform:

- The payment service starts responding slowly.
- The checkout service begins accumulating requests.
- Customers experience delayed orders.
- Several monitoring metrics become abnormal.

The monitoring system can tell engineers that something is wrong. But identifying the original cause, rather than the services merely affected by it, can take considerable time.

This is the problem KubeOps-AI addresses.

<details>
<summary><b>Example: Understanding an incident in an online store</b></summary>

Imagine three interconnected services:

```text
          Online Store
               |
          Checkout
               |
        Payment Service
               |
          Database
```

The database suddenly becomes overloaded.

The consequences may look like this:

```text
Database overload
       |
       v
Payment requests become slower
       |
       v
Checkout requests accumulate
       |
       v
Customers experience delays
```

A naive monitoring system may flag Checkout because it exhibits the strongest symptoms.

KubeOps-AI aims to distinguish the original source of the incident from its downstream effects, then communicate how reliable that diagnosis is.

</details>

## What Does KubeOps-AI Actually Do?

KubeOps-AI is a research-oriented framework that investigates how artificial intelligence and statistical uncertainty estimation can make incident diagnosis more reliable.

Its workflow is organized around five main capabilities:

| Capability | What it does |
|---|---|
| Anomaly Scoring | Identifies unusual behavior in service metrics. |
| Root Cause Analysis | Ranks the services most likely responsible for an incident. |
| Uncertainty Quantification | Estimates how reliable the diagnosis is and produces sets of possible suspects. |
| AI-Assisted Remediation | Generates a constrained configuration correction. |
| Human-Guided Decisions | Ensures that a human remains responsible for accepting or rejecting proposed changes. |

The central idea is simple:

**An AI system should not pretend to know the answer when the available evidence is insufficient.**

Instead of always producing one potentially misleading answer, KubeOps-AI can identify multiple possible causes or escalate the incident to a human.

---

## How It Works

<p align="center">
<img width="100%" alt="KubeOps-AI research workflow" src="https://github.com/user-attachments/assets/9c46a6de-322d-4b05-a003-47c40d0706fa"/>
</p>

The current implementation follows this pipeline:

```text
                 SERVICE TELEMETRY
                         |
                         v
                 ANOMALY SCORING
                         |
                         v
               ROOT CAUSE RANKING
                         |
                         v
              CONFORMAL PREDICTION
                         |
                         v
                POSSIBLE SUSPECTS
                         |
                         v
                 AI PATCH GENERATOR
                         |
                         v
                  PATCH VALIDATOR
                         |
                         v
                 HUMAN DECISION
                         |
             +-----------+-----------+
             |           |           |
             v           v           v
           PROPOSE     DIAGNOSE    ESCALATE
            PATCH       ONLY       TO HUMAN
```

### 1. Anomaly Scoring — Detecting Unusual Behavior

The first step is to examine the behavior of individual services.

KubeOps-AI compares measurements collected before and after a fault injection.

It uses a robust statistical approach based on:

- Median differences.
- Median Absolute Deviation (MAD).
- Interquartile Range (IQR) as a fallback.
- Normalized and bounded anomaly scores.

The current E0 scoring mechanism is a non-learned statistical heuristic. It aggregates the three strongest metric deviations for each service.

**Why does this matter?**

A service exhibiting abnormal behavior becomes a candidate for further investigation. However, an anomaly does not automatically mean that the service is the root cause.

### 2. Root Cause Analysis — Finding the Actual Source

Once abnormal services have been identified, KubeOps-AI ranks them according to their anomaly evidence.

The objective is to distinguish:

- The service responsible for the incident.
- Services indirectly affected by the incident.
- Services that are behaving normally.

The system evaluates its ranking against the ground-truth root causes provided by RCAEval.

### 3. Conformal Prediction — Knowing When the AI Is Uncertain

<details>
<summary><b>What is conformal prediction? (Simple explanation)</b></summary>

Imagine asking an AI which of three services caused an incident.

Instead of answering:

"The payment service is definitely responsible."

The system can answer:

"Based on the selected statistical coverage level, the payment and database services belong to the set of possible suspects."

Conformal prediction provides a statistical framework for constructing prediction sets with a target marginal coverage under appropriate assumptions.

KubeOps-AI currently evaluates prediction sets at three target levels:

- 90%
- 95%
- 99%

A higher target coverage generally produces larger sets of possible suspects.

This creates a trade-off between diagnostic precision and reliability.

**Important:** These coverage levels are statistical targets, not guarantees that every individual diagnosis is correct with that probability. Conditional coverage and distribution-shift robustness remain open research challenges.

</details>

### 4. AI-Assisted Remediation — From Diagnosis to a Proposed Fix

After identifying a possible root cause, KubeOps-AI can generate a configuration patch.

The patch generator supports:

- A local LLM through [Ollama](https://ollama.com/).
- A deterministic rule-based fallback when Ollama is unavailable.

The generated YAML patch is passed to an independent validation component called the **Judge**.

The Judge restricts modifications to:

- Number of service replicas.
- CPU resources.
- Memory resources.

It also checks that the proposed modification targets the identified suspect service.

This separation between generation and validation is designed to reduce the risk of unsafe AI-generated changes.

**No patch is automatically deployed.** The system only proposes changes for human review.

### 5. Human-in-the-Loop — Keeping Humans in Control

The final decision depends on the diagnostic outcome.

| Situation | System behavior |
|---|---|
| One suspect + valid patch | Proposes the patch for human approval. |
| One suspect + rejected patch | Provides the diagnosis without proposing an accepted patch. |
| Multiple possible suspects | Escalates the incident for human investigation. |

Every human decision is recorded in the monitoring history.

The goal is not to replace engineers, but to provide them with better evidence and safer recommendations.

---

## Research Focus

KubeOps-AI is not intended to be just another monitoring dashboard.

Its research direction focuses on the intersection of:

- **AIOps:** Artificial Intelligence for IT Operations.
- **Uncertainty Quantification:** Measuring the reliability of AI predictions.
- **Trustworthy AI:** Making AI-assisted decisions more transparent and controlled.
- **Root Cause Analysis:** Identifying the underlying sources of system failures.
- **Human-AI Collaboration:** Designing systems where automation remains accountable.

### Core Research Question

**How can uncertainty-aware AI improve the reliability of root cause analysis in distributed microservice systems, particularly when operational conditions change?**

The current implementation establishes an experimental baseline and an uncertainty-aware diagnostic pipeline.

Future research will investigate:

1. Better calibration under different fault categories.
2. Conditional coverage rather than relying only on global average coverage.
3. Robustness under workload and distribution shifts.
4. More reliable integration of telemetry and causal information.
5. Quantitative evaluation of AI-generated remediation.

### Why Uncertainty Matters

A model can achieve high average accuracy while consistently failing on a particular category of incidents.

For example, a model may perform well on CPU overload but struggle with network delays or packet loss.

A reliable diagnostic framework should therefore answer two questions:

1. Is the predicted root cause correct?
2. Under which conditions can the system trust its prediction?

This distinction is central to the research direction of KubeOps-AI.

---

## Experimental Evaluation

### Benchmark: RCAEval

KubeOps-AI is evaluated using [RCAEval](https://github.com/phamquiluan/RCAEval), a public benchmark designed for root cause analysis in microservice systems.

RCAEval provides fault scenarios and ground-truth information, allowing diagnostic methods to be compared using reproducible experiments.

**Current evaluation scope:**

| Dataset status | Scenarios |
|---|---:|
| Total scenarios considered | 270 |
| Eligible scenarios | 268 |
| Excluded incomplete scenarios | 2 |

The two excluded scenarios are:

- `re2ob_checkoutservice_cpu_2`
- `re2ob_checkoutservice_mem_2`

They contain truncated data and are excluded without imputation or modification of the original files.

### Root Cause Ranking Results

The stabilized E0 baseline currently achieves:

| Metric | Result |
|---|---:|
| Top-1 Accuracy | **89.55%** |
| Top-3 Accuracy | **97.01%** |
| Mean Reciprocal Rank (MRR) | **0.9343** |

**How should these numbers be interpreted?**

- **Top-1:** How often the correct root cause is ranked first.
- **Top-3:** How often the correct root cause appears among the three highest-ranked candidates.
- **MRR:** How highly the correct root cause is ranked, averaged across evaluated cases. Higher is better.

### Conformal Prediction Results

The system also evaluates the statistical coverage of its prediction sets.

| Target Coverage | Measured Coverage | Single-Suspect Sets | Correct When Single |
|---|---:|---:|---:|
| 90% | 91.0% | 95.6% | 91.2% |
| 95% | 95.2% | 65.8% | 95.7% |
| 99% | 99.3% | 19.3% | 99.6% |

**What do these results tell us?**

At the 90% target, the system achieves 91.0% empirical coverage while returning a single suspect in most evaluated cases.

At the 99% target, coverage increases to 99.3%, but the proportion of single-suspect sets decreases substantially.

This illustrates the fundamental trade-off:

**More conservative uncertainty estimates can improve coverage while making the diagnosis less specific.**

These are empirical results on the current evaluation set, not universal performance guarantees.

---

## Application Interface

KubeOps-AI includes an interactive Gradio application designed to make the diagnostic pipeline accessible and inspectable.

### Live Monitoring

<p align="center">
<img width="100%" alt="KubeOps-AI live monitoring interface" src="https://github.com/user-attachments/assets/b2179aeb-7ff3-4f6c-b254-5657768e2bf0"/>
</p>

Replay telemetry measurements, observe anomaly detection, inspect possible root causes and review proposed remediation.

### Diagnostic Workspace

<p align="center">
<img width="100%" alt="KubeOps-AI diagnostic workspace" src="https://github.com/user-attachments/assets/b55ea7c2-1394-4ae0-a22b-ded30e4192e9"/>
</p>

Explore individual RCAEval incidents using the diagnostic workspace, agent studio, problem visualization, Copilot and PDF report generation.

### Available Modules

| Module | Description |
|---|---|
| Home | Project overview and navigation. |
| Live Monitoring | Telemetry replay, anomaly detection and diagnosis. |
| History & Decisions | Previous alerts and human decisions. |
| Measured Performance | Comparison of monitoring versions V1 and V2. |
| Manual Diagnosis | Interactive investigation of RCAEval scenarios. |

---

## Installation & Usage

### Requirements

- Python 3.11 recommended.
- Windows, Linux or macOS.
- RCAEval dataset.
- Ollama (optional, for local LLM-assisted patch generation).

### 1. Clone the Repository

```bash
git clone https://github.com/ayayoussfiii/KubeOps-AI.git
cd KubeOps-AI
```

### 2. Create a Virtual Environment

**Windows (PowerShell):**

```powershell
python -m venv venv
venv\Scripts\activate
```

**Linux / macOS:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare RCAEval Data

The benchmark datasets are not included in this repository.

Download the data from the official [RCAEval repository](https://github.com/phamquiluan/RCAEval).

Place the extracted dataset under:

```text
data/external/RCAEval/
```

The expected dataset directories include:

```text
re2ob_*
re2ss_*
re2tt_*
```

### 5. Optional: Configure Local LLM

Install [Ollama](https://ollama.com/), then download the supported model:

```bash
ollama pull llama3.1:8b
```

The application can also run without Ollama using its deterministic rule-based patch generation fallback.

### 6. Launch KubeOps-AI

```bash
python app_monitor.py
```

Open your browser at:

**http://127.0.0.1:7860**

---

## Testing

Run the test suite:

```bash
python -m pytest -q
```

The repository also includes scripts for experimental evaluation, auditing and validation.

---

## Repository Structure

```text
KubeOps-AI/
│
├── app_monitor.py
├── app.py
├── cli.py
├── run.py
│
├── kubeops/              # Core diagnostic and AI components
│   ├── agents/
│   ├── graph/
│   ├── llm/
│   ├── patch/
│   ├── pipeline/
│   └── monitor/
│
├── monitoring/           # Streaming monitoring and evaluation
├── rca/                  # RCAEval data loading and RCA pipeline
├── ui/                   # Gradio user interface
├── reports/              # PDF report generation
│
├── experiments/
│   └── rcaeval/           # Benchmark experiments
│
├── scripts/              # Audits and validation scripts
├── gnn/
├── common/
├── finetune/
├── notebooks/
├── analysis/
├── audit/
├── docs/
├── data/
├── results/
└── tests/
```

---

## Limitations and Research Challenges

Scientific transparency is essential. The current implementation has several limitations that define opportunities for future work.

| Limitation | Why it matters |
|---|---|
| Average conformal coverage | Global coverage can hide undercoverage for specific fault categories. |
| `delay` and `loss` scenarios | Coverage falls below the target for some 90% and 95% fault groups. |
| Scenario dependence | Repeated runs of the same scenario are not fully independent. |
| E5 monitoring calibration | Calibration and evaluation use the same service/fault pairs, potentially leading to optimistic coverage estimates. |
| False alarm evaluation | Persistence rules and false alerts before fault injection require further investigation. |
| Remediation evaluation | The quality and effectiveness of LLM-generated patches have not yet been quantitatively evaluated. |
| Real-world deployment | No validation has been performed on a real Kubernetes cluster. |

**Research integrity:** KubeOps-AI does not claim production readiness or autonomous infrastructure management. It is an experimental framework for studying uncertainty-aware diagnosis and human-guided remediation.

---

## Future Research Directions

The next stage of KubeOps-AI will focus on strengthening its scientific contribution rather than simply adding more software features.

- **Adaptive Conformal Prediction:** Investigate calibration methods that adapt to changing operational conditions.
- **Conditional Reliability:** Study whether prediction sets remain reliable across different fault types and services.
- **Causal Reasoning:** Explore causal information to distinguish incident sources from downstream symptoms.
- **Multimodal Telemetry:** Investigate the joint use of metrics, logs and distributed traces.
- **Reliable AI Agents:** Study how specialized agents can collaborate without introducing unsupported diagnoses.
- **Safe Remediation:** Develop stronger validation and evaluation protocols for proposed configuration changes.

---

## Scientific Reference

The primary benchmark used in this project is:

**RCAEval: A Benchmark for Root Cause Analysis of Microservice Systems with Telemetry Data.**

[Read the research paper on arXiv](https://arxiv.org/abs/2412.17015)

[Official RCAEval repository](https://github.com/phamquiluan/RCAEval)

---

## Project Philosophy

<p align="center">

### Detecting an anomaly is not the same as understanding it.

### Predicting a cause is not the same as knowing it.

### Recommending a fix is not the same as applying it safely.

</p>

KubeOps-AI explores a more responsible approach to intelligent infrastructure management: one where AI provides evidence, quantifies uncertainty, explains its recommendations and keeps humans in control.

**The goal is not simply to build an AI that makes decisions faster. It is to investigate how AI can make better-supported decisions.**

---

<p align="center">

**KubeOps-AI — Towards More Reliable and Trustworthy AI-Driven Operations.**



</p>
