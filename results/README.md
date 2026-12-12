# Results by manuscript table

Each target project receives equal weight. For the two few-label settings, `n15` denotes 15 labeled modules and `5` denotes 5% of the target project. The original comparisons, inductive tests and exploratory comparisons use distinct Holm corrections.

| Table | Files |
|---|---|
| 1 · Project characteristics | [Manifest](../data/paper19/manifest.csv) |
| 2–3 · Project AUC | [15 labels](project_auc_n15.csv) · [5% labels](project_auc_5.csv) |
| 4 · Overall metrics and direction means | [Metrics](overall_metrics.csv) |
| 5 · One-factor ablations | [Summary](ablation_summary.csv) · [Projects](ablation_by_project.csv) |
| 6–7 · Sampling and cold start | [Sampling](cold_start.csv) · [Zero labels](zero_labels.csv) |
| 8 · Runtime | [Seconds per target](runtime_seconds.csv) |
| 9 · Wilcoxon tests | [16 paired comparisons](paired_tests.csv) · [Recompute](../src/statistical_tests.py) |
| 10 · Fixed settings | [Training](../src/train.py) · [Network](../src/model.py) · [Alignment](../src/alignment.py) |
| 11 · Alignment alternatives | [Summary](alignment_controls.csv) · [Projects](alignment_by_project.csv) |
| S1 · Exploratory transport comparison | [EGW results](egw_exploratory.csv) |
| S2 · Strict inductive evaluation | [Matched protocols](protocol_comparison.csv) · [Runs](inductive_runs.csv) · [Tests](inductive_tests.csv) · [Zero labels](zero_label_protocols.csv) |
| S3 · Matched-parameter input controls | [Runs](private_inputs_runs.csv) · [Tests](private_inputs_tests.csv) |

The project AUC files preserve unrounded means for statistical testing. Table 9 compares DB-CAA with eight transfer or semi-supervised methods at two budgets. Target-LR is a separate local reference. Each p-value comes from a two-sided paired Wilcoxon test across projects. Cliff's delta compares the two distributions of project scores.

Ablation differences are variant minus full model. The alignment table uses the model without domain regularization as reference. Input-control tests report full model minus control. Summary values exported from the typeset tables retain their displayed precision. In the sampling table, N/A marks an inapplicable setting and a blank marks an unavailable result.

Only the six completed EGW contrasts enter the exploratory six-test family. The 15-test sensitivity analysis assigns a p-value of one to the nine unfinished comparisons.
