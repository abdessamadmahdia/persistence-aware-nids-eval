"""One-call evaluation of chronological predictions with the persistence-aware protocol."""
import numpy as np
from .persistence import label_persistence
from .baselines import persistence as _persistence
from .metrics import classification_metrics, kappa_temporal, boundary_within_accuracy, run_bootstrap_ci
from .splits import unique_row_predictions


def evaluate(y, idx, y_pred, n_boot=2000, seed=42):
    """Evaluate predictions `y_pred` for the rows `idx` of a label sequence `y` ordered in time.

    Returns a dict with the label persistence of the scored rows, conventional metrics for the method and
    for window = 1 persistence, boundary and within-block accuracy, Kappa-Temporal from accuracy and from
    balanced accuracy, and a run-resampling interval for Kappa-Temporal."""
    y = np.asarray(y); idx = np.asarray(idx); y_pred = np.asarray(y_pred)
    yt = y[idx]; pers = _persistence(y, idx); bnd = yt != pers
    m = classification_metrics(yt, y_pred); mp = classification_metrics(yt, pers)
    lo, hi = run_bootstrap_ci(yt, y_pred, pers, n_boot=n_boot, seed=seed)
    out = dict(rows=int(len(idx)), window=label_persistence(yt),
               method=m, persistence=mp, **boundary_within_accuracy(yt, y_pred, bnd),
               kappa_t=kappa_temporal(m["acc"] / 100, mp["acc"] / 100),
               kappa_t_balanced=kappa_temporal(m["bal_acc"] / 100, mp["bal_acc"] / 100),
               kappa_t_ci=(lo, hi), error_rate=100 - m["acc"], persistence_error_rate=100 - mp["acc"])
    return out


def evaluate_folds(y, fold_predictions, n_boot=2000, seed=42):
    """Evaluate fold predictions [(tr_end, te_end, pred), ...] with every test row scored once (by the most
    recently trained model). All rows from the first test row to the end are scored."""
    y = np.asarray(y)
    u = unique_row_predictions(len(y), fold_predictions)
    first = min(t[0] for t in fold_predictions)
    idx = np.arange(first, len(y))
    if np.any(u[idx] < 0):
        raise ValueError("fold predictions leave gaps in the test region")
    return evaluate(y, idx, u[idx], n_boot=n_boot, seed=seed)
