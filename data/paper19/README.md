# Data for the 19 target projects

Run `python src/prepare_data.py` from the repository root. This fetches the public inputs at fixed revisions and writes `data/paper19/<family>/<project>.npz`. The archive contains a numeric module-by-metric matrix `X` and a binary vector `y` where 1 denotes a defective module.

[manifest.csv](manifest.csv) records the exact download URLs, file hashes, project counts and post-cleaning hashes. The downloaded inputs are stored locally as cleaned arrays. Raw third-party files are obtained directly from the sources below.

| Collection | Source of files | Preparation |
|---|---|---|
| PROMISE | [PROMISE-backup](https://github.com/feiwww/PROMISE-backup/tree/1e8fd48cbd5275dd57409f3917de4c8ae9e15add/bug-data) | Remove identifiers and map positive bug counts to 1. |
| AEEEM | [AEEEM ARFF mirror](https://github.com/rianhidyt/cpdp-aeeem/tree/78b97d997d4a76f6476ee6a31bc50b794a2b36c1/Datasets%20AEEEM) | Preserve all 61 metrics. The numeric labels 1 and 0 correspond to buggy and clean. |
| JIRA | [Large Defect Prediction Benchmark](https://github.com/awsm-research/Large-Defect-Prediction-Benchmark/tree/0d40a69f047d4f508f92e196b514a47bfa653da1/JIRA-defect-dataset) | Predict RealBug. Exclude File, HeuBug, HeuBugCount and RealBugCount. |

The loader keeps the first occurrence of each distinct metric row. The matrix hash covers row-major little-endian float64 features followed by unsigned byte labels. It checks sample order as well as values. All 19 inputs together contain 15,321 modules and 3,941 defective modules.

For offline use, place the original files in `data/raw/PROMISE/`, `data/raw/AEEEM/` and `data/raw/JIRA/` using the filenames from the manifest. Run `python src/prepare_data.py --raw data/raw`. The same matrix checks apply.

## Split records

[splits.jsonl](splits.jsonl) contains one record for each of 19 projects and five seeds (0–4). All indices refer to zero-based rows in the cleaned target matrix. The runner regenerates the same indices from the seed and project position.

- `pool` and `test` hold the 60% candidate pool and 40% held-out test indices.
- `covering_n15` and `covering_5` identify selections covering both classes.
- `single_n15` and `single_5` identify unrestricted single draws, including draws with only one class.
- `n15` means 15 modules. `5` means 5% of the entire target project, sampled from the pool. `n0` uses no target labels.

The transductive protocol includes unlabeled test features when fitting the feature transformations. The strict inductive protocol fits them on the candidate pool and applies them to held-out modules. Both protocols reserve test labels for evaluation after the stratified split.
