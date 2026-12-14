"""paeval: persistence-aware evaluation of chronological intrusion-detection results.

The protocol reports, for an evaluation window ordered in time,

1. the label persistence of the window (consecutive-same-class rate and uncertainty coefficient U);
2. a previous-label reference (window = 1 persistence) and deployable variants
   (delayed labels, training-majority class, causal smoothing of predictions);
3. accuracy at class transitions and within single-class blocks;
4. Kappa-Temporal, from accuracy and from balanced accuracy, with intervals that resample whole
   class runs;
5. the label information each method uses (documented by the user).

Test rows are scored once: with overlapping walk-forward folds, each row is scored by the model whose
training block ends most recently before it.
"""
from .persistence import label_persistence, same_class_rate, uncertainty_coefficient, class_runs
from .baselines import persistence, delayed_persistence, majority_class, smooth_predictions
from .splits import walk_forward, non_overlapping, unique_row_predictions
from .metrics import (classification_metrics, kappa_temporal, boundary_mask, boundary_within_accuracy,
                      run_bootstrap_ci)
from .report import evaluate, evaluate_folds

__all__ = ["label_persistence", "same_class_rate", "uncertainty_coefficient", "class_runs",
           "persistence", "delayed_persistence", "majority_class", "smooth_predictions",
           "walk_forward", "non_overlapping", "unique_row_predictions",
           "classification_metrics", "kappa_temporal", "boundary_mask", "boundary_within_accuracy",
           "run_bootstrap_ci", "evaluate", "evaluate_folds"]
__version__ = "1.0.0"
