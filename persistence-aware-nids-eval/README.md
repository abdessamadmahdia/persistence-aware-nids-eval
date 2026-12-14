# Persistence-aware evaluation of chronological NIDS

Code for the paper

> A. Mahdia and E. B. Tazi, "Persistence-Aware Evaluation of Chronological Flow-Based Network Intrusion
> Detection," submitted to the *Journal of Communications Software and Systems* (JCOMSS).

Chronological (walk-forward) evaluation of flow-based intrusion detectors is usually reported with
accuracy or F1 alone. When labels persist (attacks arrive in long single-class runs), simply repeating
the previous label already scores highly, so a high score says little about the detector. The protocol
reports the label persistence of the evaluation window, compares every method with a previous-label
reference and with deployable baselines, separates errors at class transitions from errors within
single-class blocks, and summarises the comparison with Kappa-Temporal and a run-resampling interval.

The repository has two parts:

* `paeval/`: a small, dependency-light implementation of the protocol that can be applied to any
  chronological predictions;
* `experiments/`: the scripts that produced every table and figure of the paper, and `results/` with the
  pooled results they produced.

## Installation

```bash
git clone https://github.com/abdessamadmahdia/persistence-aware-nids-eval.git
cd persistence-aware-nids-eval
pip install -e .                 # paeval only (numpy, scikit-learn)
pip install -r requirements.txt  # everything needed by the experiments and tests
pytest -q                        # unit tests, including agreement with the experiment code
```

Python 3.9 or later. The online-learner results use River 0.26.1; other versions change them.

## Using the protocol

```python
import numpy as np
import paeval as pa

# y: binary labels of the evaluation window in time order; fit_predict(tr_end, te_end) trains on rows
# [0, tr_end) and returns predictions for rows [tr_end, te_end) without using their labels.
folds = [(tr, te, fit_predict(tr, te)) for _, tr, te in pa.walk_forward(len(y))]
r = pa.evaluate_folds(y, folds)          # each test row scored once, by the most recent model

r["window"]                              # label persistence: same-class rate, U, runs
r["method"], r["persistence"]            # accuracy, balanced accuracy, macro-F1, MCC
r["kappa_t"], r["kappa_t_ci"]            # Kappa-Temporal = 1 - error / persistence error, 95% interval
r["kappa_t_balanced"]                    # Kappa-Temporal from balanced accuracy
r["boundary_acc"], r["within_acc"]       # accuracy at class transitions and within single-class blocks
```

`examples/quickstart.py` runs the protocol end to end on synthetic data.

| Function | What it does |
|---|---|
| `label_persistence(y)` | same-class rate, uncertainty coefficient U = I(y_t; y_t-1)/H(y_t), runs and longest runs |
| `persistence(y, idx)` | window = 1 persistence: the previous label (the last training label for the first test row); a reference, not a deployable detector |
| `delayed_persistence(y, idx, d)` | the label d rows earlier: deployable when labels arrive d flows late |
| `majority_class(y_train, n)`, `smooth_predictions(pred, k)` | training-majority class; causal majority vote over the last k predictions |
| `walk_forward(n)`, `non_overlapping(n)` | 10-fold expanding walk-forward (training ends at 50%...90%, 10% test blocks) and five non-overlapping blocks |
| `unique_row_predictions(n, folds)` | combines overlapping folds so that every test row is scored once, by the most recent model |
| `classification_metrics`, `kappa_temporal`, `boundary_within_accuracy`, `run_bootstrap_ci` | metric conventions below |
| `evaluate(y, idx, pred)`, `evaluate_folds(y, folds)` | all of the above in one call |

Conventions: metrics are computed once over all scored rows, never averaged over test blocks (a block may
hold a single class). Macro-F1 uses `zero_division=0`; MCC is 0 when undefined. Kappa-Temporal is
unbounded below; it is positive exactly when the method errs less often than persistence. The interval
resamples whole class runs (2,000 resamples, seed 42), because errors cluster in time.

## Reproducing the paper

### Data

The datasets are not redistributed. Download them from their providers:

| Dataset | Source | Key |
|---|---|---|
| TON-IoT, Train_Test_Network subset | UNSW Canberra, <https://research.unsw.edu.au/projects/toniot-datasets> | `ton` |
| NF-UNSW-NB15-v3, NF-CSE-CIC-IDS2018-v3, NF-ToN-IoT-v3, NF-BoT-IoT-v3 | University of Queensland, <https://staff.itee.uq.edu.au/marius/NIDS_datasets/> | `unsw`, `cic`, `tonv3`, `botiot` |
| CIC-IDS2017, corrected release (Engelen et al., 2021; Liu et al., IEEE CNS 2022) | the authors' release; we used the public Kaggle copy "Improved CICIDS2017 and CSECICIDS2018" (folder `CICIDS2017_improved`, five day files) | `cic17` |

We read all files from public Kaggle copies of these releases and compared their row counts with those published by the providers.
Place the CSV files anywhere under `INPUT_DIR` (default `/kaggle/input`); the scripts find them by file
or folder name. `data/checksums.csv` gives the SHA-256 digest and row count of every file used, and
`experiments/inventory.py` recomputes them.

### Scripts

Run from `experiments/`. Each script writes CSV summaries, per-fold results and a log to `OUT_DIR`
(default `./outputs`, or `/kaggle/working` on Kaggle).

| Paper | Script | Settings |
|---|---|---|
| Table I, Table VIII (Appendix A), Table VI (NetFlow v3, CIC-IDS2017), feature lists, duplicate and TTL checks | `dataset_audit.py` | `DATASET=unsw\|cic\|tonv3\|botiot\|cic17`; NF-ToN-IoT-v3 with `TARGET_UNIQUE=500000` |
| Table III, Table VI (TON-IoT), deployable baselines, delay curve | `ton_baselines.py` | |
| Table III (prototype conditions), Section IV-B (TON-IoT order) | `ton_prototypes.py` | `PART=A`, then `PART=B` |
| Tables IV and V (online learners, label delay) | `ton_online.py` | River 0.26.1 |
| Section IV-D (higher-capacity time regressors, prototype error on test rows) | `ton_time_regressors.py` | |
| Table VII, Fig. 1 (TON-IoT learners) | `ton_learners.py` | |
| Table VII, Fig. 1 (other datasets) | `learners.py` | `DATASET` as for `dataset_audit.py` |
| MLP epoch sensitivity (supplement) | `ton_mlp_epochs.py` | |
| Section IV-C (attack types seen and unseen in training, errors on normal flows) | `attack_types.py` | |
| Supplementary file digests | `inventory.py` | |
| Figs. 1 and 2 | `figures.py` | reads `results/` |

Further settings: `KEEP_TAIL` (most recent flows kept for the NetFlow datasets, default 500,000),
`LABEL_MODE` for CIC-IDS2017 (`attempted_as_benign`, default, or `attempted_as_attack`), `PROTOCOLS`
(`walkforward10,nonoverlap5`), `RF_N_TREES` (300). Seeds are fixed (42). The NetFlow-v3 runs need about
16 GB of memory; the TON-IoT runs need much less.

### Released results

`results/baselines_all_datasets.csv` (RandomForest, static prototype, deployable baselines and the
persistence reference per dataset and protocol), `results/learners_all_datasets.csv` (six label-free
learners) and `results/fold_class_counts.csv` (Table VIII) hold the pooled values reported in the paper.
Accuracy and F1 are in %, MCC and Kappa-Temporal as fractions; `pers_*` columns refer to window = 1
persistence on the same rows.

## Citation

See `CITATION.cff`. Please cite the paper if you use the protocol or the code.

## Licence

MIT, see `LICENSE`.
