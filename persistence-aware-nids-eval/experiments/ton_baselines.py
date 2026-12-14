# TON-IoT: RandomForest on raw features, static prototype, deployable baselines (majority class,
# prediction smoothing, delayed-label persistence) and the window = 1 persistence baseline,
# under the 10-fold walk-forward protocol and five non-overlapping test blocks.
# Pooled metrics on unique test rows, Kappa-Temporal with run-resampling intervals.
# Outputs: ton_baselines_summary.csv, ton_baselines_per_fold.csv, ton_baselines_delay_curve.csv,
#          ton_baselines_log.txt
import os, sys, time, warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------- config
SEED          = 42
N_FOLDS       = 10
TEST_BLOCK    = 0.10
RF_N_TREES    = int(os.environ.get("RF_N_TREES", 300))
RF_MAX_DEPTH  = 12
RF_MIN_LEAF   = 5
SMOOTH_K      = [5, 25, 101]                    # causal majority vote windows (odd)
DELAYS        = [1, 10, 100, 1000, 10000, 50000]  # delayed-label persistence y[t-d]
N_BOOT        = 2000

def find_data():
    """Use DATA_PATH if set, otherwise find TON_IoT_Train_Test_Network.csv anywhere under /kaggle/input."""
    import glob
    p = os.environ.get("DATA_PATH")
    if p and os.path.exists(p): return p
    hits = glob.glob("/kaggle/input/**/TON_IoT_Train_Test_Network.csv", recursive=True)
    if hits: return hits[0]
    raise FileNotFoundError("TON_IoT_Train_Test_Network.csv not found. In the notebook, click 'Add Input' and add "
                            "the dataset fadiabuzwayed/ton-iot-train-test-network, then run again.")
DATA_PATH = find_data()
OUT_DIR = os.environ.get("OUT_DIR", "/kaggle/working" if os.path.isdir("/kaggle/working") else "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

class Tee:
    def __init__(self, path): self.f = open(path, "w"); self.o = sys.stdout
    def write(self, s): self.o.write(s); self.f.write(s); self.f.flush()
    def flush(self): self.o.flush(); self.f.flush()
sys.stdout = Tee(os.path.join(OUT_DIR, "ton_baselines_log.txt"))

# ---------------------------------------------------------------- preprocessing (identical to the paper)
ID_COLS   = ["src_ip", "src_port", "dst_ip", "dst_port"]
TS_COL, LABEL_BIN, LABEL_MULTI = "ts", "label", "type"
MISS = {"-", "n/a", "", " ", "(empty)", "nan", "none"}
ONEHOT = ["proto","service","conn_state","http_method","http_version","dns_AA",
          "dns_RD","dns_RA","dns_rejected","ssl_resumed","ssl_established"]
PRESENCE = ["dns_query","ssl_version","ssl_cipher","ssl_subject","ssl_issuer",
            "http_uri","http_referrer","http_user_agent","http_orig_mime_types",
            "http_resp_mime_types","weird_name","weird_addl","weird_notice",
            "http_trans_depth"]
CONTINUOUS = ["duration","src_bytes","dst_bytes","missed_bytes","src_pkts",
              "src_ip_bytes","dst_pkts","dst_ip_bytes","dns_qclass","dns_qtype",
              "dns_rcode","http_request_body_len","http_response_body_len","http_status_code"]

def load_and_preprocess(path):
    print(f"Loading: {path}")
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    obj = df.select_dtypes(include="object").columns
    if len(obj) > 0:
        df[obj] = df[obj].apply(lambda s: s.astype(str).str.strip()).replace({"-": "n/a"})
    df = df.drop_duplicates().reset_index(drop=True)
    y  = df[LABEL_BIN].astype(int).to_numpy()
    ts = pd.to_numeric(df[TS_COL], errors="coerce").ffill().fillna(0).to_numpy(np.float64)
    remove = [c for c in [TS_COL, LABEL_BIN, LABEL_MULTI, *ID_COLS] if c in df.columns]
    feats = df.drop(columns=remove); present = set(feats.columns); blocks = []
    ncols = [c for c in CONTINUOUS if c in present]
    if ncols: blocks.append(feats[ncols].apply(pd.to_numeric, errors="coerce").fillna(0.0))
    pcols = [c for c in PRESENCE if c in present]
    if pcols:
        pres = feats[pcols].apply(lambda s: (~s.astype(str).str.strip().str.lower().isin(MISS)).astype(int))
        pres.columns = [f"has_{c}" for c in pcols]; blocks.append(pres)
    ocols = [c for c in ONEHOT if c in present]
    if ocols:
        blocks.append(pd.get_dummies(feats[ocols].astype(str), columns=ocols, prefix=ocols, dtype=np.int8))
    handled = set(ncols) | set(pcols) | set(ocols)
    rem = [c for c in feats.columns if c not in handled]
    if rem: blocks.append(feats[rem].apply(pd.to_numeric, errors="coerce").fillna(0.0))
    X_df = pd.concat(blocks, axis=1); X_df = X_df.loc[:, ~X_df.columns.duplicated()].astype(float)
    order = np.argsort(ts, kind="mergesort")
    X_df = X_df.iloc[order].reset_index(drop=True); y, ts = y[order], ts[order]
    return X_df.to_numpy(np.float32), y, ts

def make_relationship(X, a, b):
    da, db = X - a, X - b
    return np.hstack([da, db, np.abs(da), np.abs(db),
                      np.linalg.norm(da, axis=1)[:, None],
                      np.linalg.norm(db, axis=1)[:, None]]).astype(np.float32)

def make_rf():
    return RandomForestClassifier(n_estimators=RF_N_TREES, max_depth=RF_MAX_DEPTH,
        min_samples_leaf=RF_MIN_LEAF, random_state=SEED, n_jobs=-1,
        class_weight="balanced_subsample", max_features="sqrt")

# ---------------------------------------------------------------- metrics
def metrics(yt, yp):
    return dict(acc=accuracy_score(yt, yp) * 100,
                bal_acc=balanced_accuracy_score(yt, yp) * 100,
                f1_default=f1_score(yt, yp, average="macro", zero_division=0) * 100,
                f1_fixed=f1_score(yt, yp, labels=[0, 1], average="macro", zero_division=0) * 100,
                mcc=matthews_corrcoef(yt, yp))

def smooth(pred, k):
    """Causal majority vote over the last k predictions (including the current one), within a block."""
    c = np.cumsum(np.concatenate([[0], pred.astype(np.int64)]))
    i = np.arange(1, len(pred) + 1); lo = np.maximum(0, i - k)
    votes = c[i] - c[lo]; width = i - lo
    return (votes * 2 > width).astype(int)

def kappa_t(acc_model, acc_pers):
    return (acc_model - acc_pers) / (1 - acc_pers) if acc_pers < 1 else float("nan")

def run_bootstrap(y_true, preds, pers, n_boot=N_BOOT, seed=SEED):
    """95% interval for Kappa-Temporal resampling whole class runs of y_true."""
    change = np.flatnonzero(np.diff(y_true)) + 1
    starts = np.concatenate([[0], change]); ends = np.concatenate([change, [len(y_true)]])
    L = ends - starts
    cm = np.add.reduceat((preds == y_true).astype(np.int64), starts)
    cp = np.add.reduceat((pers == y_true).astype(np.int64), starts)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(L), size=(n_boot, len(L)))
    n = L[idx].sum(1); am = cm[idx].sum(1) / n; ap = cp[idx].sum(1) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(ap < 1, (am - ap) / (1 - ap), np.nan)
    return np.nanpercentile(k, 2.5), np.nanpercentile(k, 97.5), len(L)

# ---------------------------------------------------------------- main
def fold_plan(n, protocol):
    if protocol == "walkforward10":      # the paper's protocol
        for k, frac in enumerate(np.linspace(0.50, 1.0 - TEST_BLOCK, N_FOLDS), 1):
            tr_end = int(round(n * frac)); te_end = min(n, int(round(tr_end + n * TEST_BLOCK)))
            yield k, tr_end, te_end
    elif protocol == "nonoverlap5":      # each test row scored exactly once
        for k, frac in enumerate([0.5, 0.6, 0.7, 0.8, 0.9], 1):
            tr_end = int(round(n * frac)); te_end = min(n, int(round(n * (frac + 0.1))))
            yield k, tr_end, te_end

def run():
    t0 = time.time()
    X, y, ts = load_and_preprocess(DATA_PATH)
    n, d = X.shape
    print(f"\nrows={n:,} features={d} attack={y.mean()*100:.2f}% same-class={np.mean(y[1:]==y[:-1])*100:.2f}%")

    # ---- R2-3(a) side information: timestamp ties (cheap, reported here once)
    uniq_ts = np.unique(ts).size
    print(f"distinct timestamps={uniq_ts:,} of {n:,} rows; rows sharing a timestamp with the previous row="
          f"{int(np.sum(ts[1:]==ts[:-1])):,}")

    per_fold, summary = [], []
    for protocol in ["walkforward10", "nonoverlap5"]:
        print("\n" + "=" * 78 + f"\nPROTOCOL {protocol}\n" + "=" * 78)
        first_te = None
        uniq = {}                                   # condition -> array of unique-row predictions
        foldacc = {}                                # condition -> list of fold accuracies (paper's pooled kappa)
        for k, tr_end, te_end in fold_plan(n, protocol):
            te_idx = np.arange(tr_end, te_end)
            if first_te is None: first_te = tr_end
            y_te = y[te_idx]
            n_att = int(y_te.sum()); n_nor = len(y_te) - n_att
            n_trans = int(np.sum(y_te != y[te_idx - 1]))
            print(f"\nfold {k}: train={tr_end:,} test={len(te_idx):,} normal={n_nor:,} attack={n_att:,} "
                  f"transitions={n_trans} single_class={'YES' if min(n_nor, n_att)==0 else 'no'}")

            sc = StandardScaler().fit(X[:tr_end]); Xs = sc.transform(X).astype(np.float32)
            aM = Xs[:tr_end][y[:tr_end] == 1].mean(0); nM = Xs[:tr_end][y[:tr_end] == 0].mean(0)
            Z = {"raw X": Xs,
                 "static": make_relationship(Xs, np.tile(aM, (n, 1)), np.tile(nM, (n, 1)))}
            preds = {}
            for c, Zc in Z.items():
                rf = make_rf(); rf.fit(Zc[:tr_end], y[:tr_end]); preds[c] = rf.predict(Zc[te_idx]).astype(int)
            del Z, Xs
            for kk in SMOOTH_K:
                preds[f"raw X smoothed k={kk}"] = smooth(preds["raw X"], kk)
            maj = int(np.mean(y[:tr_end]) >= 0.5)
            preds["majority class (training)"] = np.full(len(te_idx), maj)
            for dd in DELAYS:
                if dd > tr_end: continue
                name = "persistence W=1" if dd == 1 else f"delayed persistence d={dd}"
                preds[name] = y[te_idx - dd]

            for c, p in preds.items():
                m = metrics(y_te, p)
                per_fold.append(dict(protocol=protocol, fold=k, train_rows=tr_end, test_rows=len(te_idx),
                                     n_normal=n_nor, n_attack=n_att, n_transitions=n_trans,
                                     single_class=min(n_nor, n_att) == 0, condition=c, **m))
                foldacc.setdefault(c, []).append(m["acc"] / 100)
                arr = uniq.setdefault(c, np.full(n, -1, dtype=np.int8))
                arr[te_idx] = p                    # later folds overwrite: most recently trained model
            print("   " + "  ".join(f"{c}: F1={metrics(y_te,p)['f1_default']:.1f}" for c, p in preds.items()
                                    if c in ("raw X", "static", "persistence W=1")))

        # ---- summaries
        ri = np.arange(first_te, n); y_u = y[ri]; pers_u = y[ri - 1]
        acc_p_u = accuracy_score(y_u, pers_u)
        pa_fold = np.mean(foldacc["persistence W=1"])
        df_pf = pd.DataFrame([r for r in per_fold if r["protocol"] == protocol])
        for c in uniq:
            p_u = uniq[c][ri].astype(int)
            mu = metrics(y_u, p_u); sub = df_pf[df_pf.condition == c]
            lo, hi, nruns = run_bootstrap(y_u, p_u, pers_u)
            summary.append(dict(
                protocol=protocol, condition=c,
                foldmean_f1_default=sub.f1_default.mean(), foldsd_f1_default=sub.f1_default.std(ddof=0),
                foldmean_f1_fixed=sub.f1_fixed.mean(), foldmean_mcc=sub.mcc.mean(),
                kappaT_paper_pooled=kappa_t(np.mean(foldacc[c]), pa_fold),
                unique_rows=len(ri), pooled_acc=mu["acc"], pooled_bal_acc=mu["bal_acc"],
                pooled_f1=mu["f1_default"], pooled_mcc=mu["mcc"],
                kappaT_unique=kappa_t(mu["acc"] / 100, acc_p_u), kappaT_ci_low=lo, kappaT_ci_high=hi,
                n_class_runs=nruns))

    pf = pd.DataFrame(per_fold); sm = pd.DataFrame(summary)
    pf.to_csv(os.path.join(OUT_DIR, "ton_baselines_per_fold.csv"), index=False)
    sm.to_csv(os.path.join(OUT_DIR, "ton_baselines_summary.csv"), index=False)
    dc = sm[sm.condition.str.contains("persistence")][["protocol", "condition", "pooled_acc", "pooled_f1", "pooled_mcc"]]
    dc.to_csv(os.path.join(OUT_DIR, "ton_baselines_delay_curve.csv"), index=False)

    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    print("\n" + "=" * 78 + "\nSANITY CHECK - must match the paper (walkforward10)\n" + "=" * 78)
    w = sm[sm.protocol == "walkforward10"].set_index("condition")
    for c, f1, kt in [("raw X", 77.01, -27.18), ("static", 79.66, -22.00), ("persistence W=1", 99.47, 0.0)]:
        print(f"{c:18s} fold-mean F1 {w.loc[c,'foldmean_f1_default']:6.2f} (paper {f1:6.2f})   "
              f"kappaT {w.loc[c,'kappaT_paper_pooled']:7.2f} (paper {kt:6.2f})")
    print("\n" + "=" * 78 + "\nSUMMARY\n" + "=" * 78)
    print(sm.round(3).to_string(index=False))
    print("\nSingle-class test blocks:")
    print(pf[pf.condition == "raw X"][["protocol", "fold", "n_normal", "n_attack", "n_transitions", "single_class"]]
          .to_string(index=False))
    print(f"\nRuntime: {time.time()-t0:.0f}s   Outputs in {OUT_DIR}")

if __name__ == "__main__":
    run()
