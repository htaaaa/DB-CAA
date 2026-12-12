# DB-CAA

**Shared-Private Dual-Branch Learning for Few-Label Heterogeneous Cross-Project Defect Prediction**

[Quick start](#quick-start) · [Data and splits](data/paper19/) · [Results](results/) · [Figures](figures/)

## Overview

When a new project has few verified defects, historical projects can help prioritize modules for inspection. The projects may collect different software metrics. Matching only the metrics that transfer can hide differences that matter locally.

DB-CAA learns two scores for each target module. A shared predictor uses metrics aligned across projects by sparse optimal transport. A private predictor uses the full set of target metrics and learns from verified local examples. As more labels become available, the private score receives more weight. If either class is missing, prediction uses the shared score alone.

![DB-CAA workflow from project metrics to a risk-ranked inspection list](figures/fig01_framework_flow.png)

[Vector PDF](figures/fig01_framework_flow.pdf) · [Editable SVG](figures/fig01_framework_flow.svg)

## Key results

Mean AUC across 19 target projects. Each project contributes its mean over five seeds. The two few-label settings use class-covering samples.

| Target labels | Transductive | Strict inductive |
|---|---:|---:|
| None | 0.7006 | 0.7061 |
| 15 modules | 0.7237 | 0.7236 |
| 5% of modules | 0.7348 | 0.7355 |

With 15 labels, assigning equal weight to source and target losses reduced mean AUC by 0.0312. Removing the private branch reduced it by 0.0056 and removing domain regularization by 0.0015. The [paired comparisons](results/paired_tests.csv) show which differences from competing methods survived Holm correction.

## Project structure

```text
DB-CAA/
├── README.md
├── requirements.txt
├── src/
│   ├── prepare_data.py       Download, clean and verify the 19 projects
│   ├── alignment.py          Preprocessing, sampling and metric alignment
│   ├── model.py              Shared and private predictors
│   ├── train.py              Supervision and domain regularization
│   ├── run_experiments.py    DB-CAA, ablations and protocol controls
│   └── statistical_tests.py  Reproduce the 16 paired comparisons
├── data/paper19/
│   ├── manifest.csv          Pinned sources and SHA-256 checksums
│   └── splits.jsonl          Pool, test and labeled indices for every run
├── results/                  Study results and table index
└── figures/                  Figures 1–15 in PDF and PNG
```

## Datasets

| Benchmark | Target projects | Metrics | Clean modules |
|---|---|---:|---:|
| PROMISE | ant-1.7, camel-1.6, jedit-4.2, log4j-1.2, lucene-2.4, poi-3.0, synapse-1.2, velocity-1.6, xalan-2.6, xerces-1.4.4 | 20 | 4,578 |
| AEEEM | EQ, JDT, LC, ML, PDE | 61 | 5,217 |
| JIRA | activemq-5.0.0, derby-10.2.1.6, groovy-1_5_7, hbase-0.94.0 | 65 | 5,526 |

Each target uses the other benchmark specified by its transfer direction. `P2A` denotes PROMISE → AEEEM, `A2P` AEEEM → PROMISE and `P2J` PROMISE → JIRA. The [data guide](data/paper19/) links to the upstream files and describes the exact split protocol.

## Quick start

Use Python 3.11 in a clean environment. Run these commands from the repository root.

```bash
python -m pip install -r requirements.txt

# Synthetic smoke test. No benchmark download needed.
python src/run_experiments.py --demo --budget n0 n15 5

# Recompute the paired tests from the included project means.
python src/statistical_tests.py

# Download the benchmark files and verify all cleaned inputs.
python src/prepare_data.py

# One target, seed 0 and 15 verified labels.
python src/run_experiments.py --data data/paper19 --direction P2A --target EQ
```

### Reproduce the DB-CAA runs

```bash
python src/run_experiments.py --data data/paper19 --budget n0 n15 5 --seeds 0 1 2 3 4 > transductive.jsonl
python src/run_experiments.py --data data/paper19 --protocol inductive --budget n0 n15 5 --seeds 0 1 2 3 4 > inductive.jsonl
python src/run_experiments.py --data data/paper19 --sampling single --budget n15 5 --seeds 0 1 2 3 4 > single_draw.jsonl
```

Each output line records one project, seed and budget with AUC, F1, MCC and G-Mean. Average over seeds within projects before averaging over projects. The runner covers DB-CAA and its controls. Results for competing methods accompany the study in [results/](results/).

### Controlled experiments

For example, to measure the effect of removing the private branch:

```bash
python src/run_experiments.py --data data/paper19 --variant no-private --budget n15 5 --seeds 0 1 2 3 4
```

| Question | Options for `--variant` |
|---|---|
| Which components affect ranking? | `full`, `dense`, `no-quality`, `no-private`, `equal-loss`, `no-balance`, `no-domain`, `equal-fusion` |
| Does the alignment objective matter? | `no-domain`, `full`, `coral`, `mmd` |
| What does the private input preserve? | `projected-private`, `lifted-private` under the transductive protocol |

## Training pipeline

1. **Prepare the views.** Standardize metrics to compare their distributions. Apply a rank-based Gaussian transformation to the network inputs.
2. **Align the metrics.** Combine distribution distance with source defect relevance and retain strong transport matches. Keep the complete target input for the private branch.
3. **Train the predictors.** Balance the target classes and give the target loss a lower weight. After supervised warm-up, constrain the domain gradient on the shared encoder.
4. **Rank modules.** Combine the branch scores according to the number of verified labels and sort by predicted defect probability.

## Requirements

The tested environment used Python 3.11, PyTorch, NumPy, SciPy, pandas and scikit-learn. [requirements.txt](requirements.txt) pins the package versions. Training runs on CPU. Benchmark files are retrieved from their respective sources and remain subject to the upstream terms.
