# TON-IoT: time regressors behind the time-conditioned prototype (Section IV-D).
# Replaces the quadratic time basis of the class-conditional prototypes with higher-capacity regressors,
# keeping the rest of the pipeline unchanged:
#   - quadratic basis [u, u^2] + ridge (alpha = 1), as in Table III
#   - cubic B-spline basis (25 knots, constant extrapolation) + ridge
#   - RandomForest on time (60 trees, depth 10, min leaf 20)
# For each, reports pooled unique-row metrics of the RandomForest on the prototype representation, and
# the test-period mean absolute error and R^2 of the predicted class prototypes against the test rows of
# that class (mean over features, then over folds), compared with the constant training-class mean
# (static prototype). 10-fold walk-forward protocol.
# Outputs: ton_time_regressors_summary.csv, ton_time_regressors_fit.csv, ton_time_regressors_log.txt
import os, sys, time
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else ".")
from common import *

TAG = "ton_time_regressors"
sys.stdout = Tee(os.path.join(OUT_DIR, f"{TAG}_log.txt"))
SPLINE_KNOTS, SPLINE_DEGREE = 25, 3
RFT_TREES, RFT_DEPTH, RFT_LEAF = 60, 10, 20


def rel(X, a, b):
    da, db = X - a, X - b
    return np.hstack([da, db, np.abs(da), np.abs(db),
                      np.linalg.norm(da, axis=1)[:, None], np.linalg.norm(db, axis=1)[:, None]]).astype(np.float32)


def fit_quadratic(u_tr, X_tr):
    m = Ridge(alpha=1.0).fit(np.column_stack([u_tr, u_tr ** 2]), X_tr)
    return lambda u: m.predict(np.column_stack([u, u ** 2]))


def fit_spline(u_tr, X_tr):
    st = SplineTransformer(n_knots=SPLINE_KNOTS, degree=SPLINE_DEGREE, extrapolation="constant").fit(u_tr[:, None])
    m = Ridge(alpha=1.0).fit(st.transform(u_tr[:, None]), X_tr)
    return lambda u: m.predict(st.transform(np.asarray(u)[:, None]))


def fit_rf_time(u_tr, X_tr):
    m = RandomForestRegressor(n_estimators=RFT_TREES, max_depth=RFT_DEPTH, min_samples_leaf=RFT_LEAF,
                              random_state=SEED, n_jobs=-1).fit(u_tr[:, None], X_tr)
    return lambda u: m.predict(np.asarray(u)[:, None])


REGRESSORS = {"quadratic": fit_quadratic, "spline (25 knots)": fit_spline, "RandomForest on time": fit_rf_time}


def main():
    T = time.time()
    X, y, ts, feats = load_dataset("ton")[:4]
    n = len(y); print(f"TON-IoT: {n:,} rows, {X.shape[1]} features")
    col = Collector(y, "TON-IoT", "walkforward10"); fit_rows = []
    for k, tr_end, te_end in fold_plan(n, "walkforward10"):
        t0 = time.time(); tri = np.arange(tr_end); tei = np.arange(tr_end, te_end)
        tr = np.zeros(n, bool); tr[tri] = True; yte = y[tei]
        if len(np.unique(y[tri])) < 2:
            print(f"  fold {k}: single-class training block, skipped"); continue
        Xs = StandardScaler().fit(X[tri]).transform(X).astype(np.float32)
        tmin, tmax = ts[tri].min(), ts[tri].max(); u = (ts - tmin) / max(tmax - tmin, 1e-9)
        aM = Xs[tr & (y == 1)].mean(0); nM = Xs[tr & (y == 0)].mean(0)
        teA, teN = tei[yte == 1], tei[yte == 0]
        protos = {"static": (np.tile(aM, (n, 1)), np.tile(nM, (n, 1)))}
        for name, fit in REGRESSORS.items():
            cA = fit(u[tr & (y == 1)], Xs[tr & (y == 1)]); cN = fit(u[tr & (y == 0)], Xs[tr & (y == 0)])
            protos[name] = (cA(u).astype(np.float32), cN(u).astype(np.float32))
        for name, (a, b) in protos.items():
            row = dict(fold=k, regressor=name)
            for cls, idx, P in (("attack", teA, a), ("normal", teN, b)):
                if len(idx) > 1:
                    row[f"{cls}_mae"] = mean_absolute_error(Xs[idx], P[idx]); row[f"{cls}_r2"] = r2_score(Xs[idx], P[idx])
            fit_rows.append(row)
            m = make_rf(); Z = rel(Xs, a, b); m.fit(Z[tri], y[tri]); col.add(name, k, tei, m.predict(Z[tei]))
        print(f"  fold {k} done ({time.time() - t0:.0f}s)")
    s, f = col.summary()
    s.to_csv(os.path.join(OUT_DIR, f"{TAG}_summary.csv"), index=False)
    fr = pd.DataFrame(fit_rows); fr.to_csv(os.path.join(OUT_DIR, f"{TAG}_fit.csv"), index=False)
    print("\nPROTOTYPE FIT ON TEST ROWS (mean over folds; static = constant training-class mean)")
    print(fr.groupby("regressor")[[c for c in fr.columns if c.endswith(("_mae", "_r2"))]].mean().round(4).to_string())
    print("\nPOOLED, UNIQUE TEST ROWS")
    print(s[["condition", "pooled_acc", "pooled_f1", "boundary_acc", "within_acc", "kappaT_unique",
             "kappaT_ci_low", "kappaT_ci_high", "foldmean_f1"]].round(3).to_string(index=False))
    print(f"\nDone in {(time.time() - T) / 60:.1f} min.")


if __name__ == "__main__":
    main()
