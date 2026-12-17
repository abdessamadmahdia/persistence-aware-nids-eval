# Stronger and recency-weighted learners on the NetFlow v3 datasets and the corrected CIC-IDS2017:
# fixed RandomForest, LightGBM tuned on a chronological validation split, MLP (early stopping and a
# fixed 20 epochs), sliding-window RandomForest (last 10% / 25%). Same windows as dataset_audit.py.
# Environment: DATASET, TARGET_UNIQUE, KEEP_TAIL, LABEL_MODE as in dataset_audit.py.
# Outputs: learners_<dataset>_summary.csv, _per_fold.csv, _tuning.csv, _log.txt
import os, sys, time, copy, itertools, subprocess
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else ".")
from common import *
try:
    import lightgbm as lgb
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "lightgbm"]); import lightgbm as lgb
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import log_loss

PROTOCOLS = os.environ.get("PROTOCOLS", "walkforward10,nonoverlap5").split(",")
VAL_FRAC = 0.20
GRID = [dict(num_leaves=nl, learning_rate=lr, min_child_samples=mc)
        for nl, lr, mc in itertools.product([31, 127], [0.05, 0.1], [20, 200])]
MLP_MAX_EPOCHS = int(os.environ.get("MLP_MAX_EPOCHS", 20)); MLP_PATIENCE = 3
SLIDING = [0.10, 0.25]
DATASET = os.environ.get("DATASET", "unsw")
NAME = DATASETS[DATASET]["name"]; TAG = "learners_" + NAME.replace("-", "_")
sys.stdout = Tee(os.path.join(OUT_DIR, f"{TAG}_log.txt"))
def out(n): return os.path.join(OUT_DIR, f"{TAG}_{n}")

def lgb_model(p, n_est=1000):
    return lgb.LGBMClassifier(n_estimators=n_est, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                              class_weight="balanced", random_state=SEED, n_jobs=-1, verbose=-1, **p)

def tune_lgb(X, y, tri):
    cut = tri[int(len(tri) * (1 - VAL_FRAC))]; fit_i, val_i = tri[tri < cut], tri[tri >= cut]
    best = None
    if len(np.unique(y[fit_i])) < 2:
        return dict(GRID[0]), 200, np.nan
    for p in GRID:
        m = lgb_model(p)
        if len(np.unique(y[val_i])) == 2:
            m.fit(X[fit_i], y[fit_i], eval_set=[(X[val_i], y[val_i])], eval_metric="binary_logloss",
                  callbacks=[lgb.early_stopping(50, verbose=False)])
            it = max(int(m.best_iteration_ or 1), 1)
            ll = log_loss(y[val_i], m.predict_proba(X[val_i], num_iteration=it)[:, 1], labels=[0, 1])
        else:                                   # single-class validation block: error rate instead of log-loss
            m.set_params(n_estimators=300); m.fit(X[fit_i], y[fit_i]); it = 300
            ll = 1 - accuracy_score(y[val_i], m.predict(X[val_i]))
        if best is None or ll < best[2]: best = (p, it, ll)
    return best

def mlp_epochs(Xs, y, tri):
    cut = tri[int(len(tri) * (1 - VAL_FRAC))]; fit_i, val_i = tri[tri < cut], tri[tri >= cut]
    m = MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-4, batch_size=1024, learning_rate_init=1e-3,
                      random_state=SEED)
    best, best_ep, wait = np.inf, 1, 0
    for ep in range(1, MLP_MAX_EPOCHS + 1):
        m.partial_fit(Xs[fit_i], y[fit_i], classes=np.array([0, 1]))
        v = log_loss(y[val_i], m.predict_proba(Xs[val_i])[:, 1], labels=[0, 1])
        if v < best - 1e-5: best, best_ep, wait = v, ep, 0
        else:
            wait += 1
            if wait >= MLP_PATIENCE: break
    return best_ep, best

def fit_mlp(Xs, y, tri, epochs):
    m = MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-4, batch_size=1024, learning_rate_init=1e-3,
                      random_state=SEED)
    for _ in range(epochs): m.partial_fit(Xs[tri], y[tri], classes=np.array([0, 1]))
    return m

def main():
    T = time.time(); D = load_window(DATASET)
    X, y = D["X"], D["y"]; n = len(y); summaries, folds, tuning = [], [], []
    print(f"window: {D['info']['window_rule']}; label: {D['info']['label_mode']}")
    for proto in PROTOCOLS:
        col = Collector(y, NAME, proto)
        for k, tr_end, te_end in fold_plan(n, proto):
            t0 = time.time(); tri = np.arange(tr_end); tei = np.arange(tr_end, te_end)
            Xs = StandardScaler().fit(X[tri]).transform(X).astype(np.float32)
            if len(np.unique(y[tri])) < 2:
                print(f"  fold {k}: single-class training block, skipped"); continue
            m = make_rf(); m.fit(Xs[tri], y[tri]); col.add("RandomForest (fixed)", k, tei, m.predict(Xs[tei]))
            for frac in SLIDING:
                W = int(round(n * frac)); sl = tri[-W:]
                if len(np.unique(y[sl])) < 2:
                    col.add(f"sliding RF W={int(frac*100)}%", k, tei, np.full(len(tei), y[sl][0])); continue
                m = make_rf(); m.fit(Xs[sl], y[sl]); col.add(f"sliding RF W={int(frac*100)}%", k, tei, m.predict(Xs[tei]))
            p, it, ll = tune_lgb(X, y, tri)
            m = lgb_model(p, n_est=it); m.fit(X[tri], y[tri]); col.add("LightGBM (tuned)", k, tei, m.predict(X[tei]))
            ep, vl = mlp_epochs(Xs, y, tri)
            m = fit_mlp(Xs, y, tri, ep); col.add("MLP 128-64", k, tei, m.predict(Xs[tei]))
            m = fit_mlp(Xs, y, tri, 20); col.add("MLP 128-64, 20 epochs", k, tei, m.predict(Xs[tei]))
            tuning.append(dict(protocol=proto, fold=k, **p, lgb_rounds=it, lgb_val_loss=ll, mlp_epochs=ep, mlp_val_loss=vl))
            last = pd.DataFrame(col.fold_rows); last = last[last.fold == k]
            print(f"  [{proto}] fold {k}: " + "  ".join(f"{r.condition}={r.f1:.1f}/{r.acc:.2f}" for r in last.itertuples())
                  + f"  | lgb {p} rounds={it}  mlp epochs={ep}  ({time.time()-t0:.0f}s)")
        s, f = col.summary(); summaries.append(s); folds.append(f)
        pd.concat(summaries).to_csv(out("summary.csv"), index=False)
        pd.concat(folds).to_csv(out("per_fold.csv"), index=False)
        pd.DataFrame(tuning).to_csv(out("tuning.csv"), index=False)
        print("\n" + "=" * 78 + f"\nSUMMARY  {NAME}  protocol={proto}\n" + "=" * 78)
        cols = ["condition", "foldmean_f1", "pooled_f1", "pooled_acc", "pooled_mcc", "boundary_acc", "within_acc",
                "kappaT_unique", "kappaT_ci_low", "kappaT_ci_high", "kappaT_bal"]
        print(s[cols].round(3).to_string(index=False))
    print(f"\nDone in {(time.time()-T)/60:.1f} min. Files: {TAG}_summary.csv, _per_fold.csv, _tuning.csv, _log.txt")

if __name__ == "__main__":
    main()
