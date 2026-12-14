# Shared code for the experiments: dataset loaders and preprocessing, walk-forward and
# non-overlapping splits, the RandomForest used throughout, metric conventions, unique-row
# pooled scoring (Collector) and the run-resampling bootstrap.
# Datasets: TON-IoT Train_Test network subset, the NetFlow v3 datasets and the corrected
# CIC-IDS2017. Paths: INPUT_DIR (default /kaggle/input), OUT_DIR (default ./outputs or
# /kaggle/working on Kaggle).
import os, sys, glob, time, warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef
warnings.filterwarnings("ignore")

SEED = 42
N_FOLDS = 10
TEST_BLOCK = 0.10
RF_N_TREES = int(os.environ.get("RF_N_TREES", 300))
RF_MAX_DEPTH = 12
RF_MIN_LEAF = 5
N_BOOT = 2000
INPUT = os.environ.get("INPUT_DIR", "/kaggle/input")
OUT_DIR = os.environ.get("OUT_DIR", "/kaggle/working" if os.path.isdir("/kaggle/working") else "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

class Tee:
    def __init__(self, path): self.f = open(path, "w"); self.o = sys.__stdout__
    def write(self, s): self.o.write(s); self.f.write(s); self.f.flush()
    def flush(self): self.o.flush(); self.f.flush()

def find_file(patterns):
    """Largest CSV under INPUT whose path contains one of the patterns (lower case, '_' -> '-')."""
    allcsv = glob.glob(os.path.join(INPUT, "**", "*.csv"), recursive=True)
    hits = [p for p in allcsv if any(pt in p.lower().replace("_", "-") for pt in patterns)]
    return max(hits, key=os.path.getsize) if hits else None

DATASETS = {
    "ton":    dict(name="TON-IoT",               patterns=["ton-iot-train-test-network"], kind="ton"),
    "unsw":   dict(name="NF-UNSW-NB15-v3",       patterns=["nf-unsw-nb15-v3"],            kind="nf"),
    "cic":    dict(name="NF-CSE-CIC-IDS2018-v3", patterns=["nf-cse-cic-ids2018-v3"],      kind="nf"),
    "tonv3":  dict(name="NF-ToN-IoT-v3",         patterns=["nf-ton-iot-v3"],              kind="nf"),
    "botiot": dict(name="NF-BoT-IoT-v3",         patterns=["nf-bot-iot-v3"],              kind="nf"),
    "cic17":  dict(name="CIC-IDS2017-corrected",  patterns=["2017"],                       kind="cic17"),
}

# ---------------------------------------------------------------- TON-IoT loader (identical to the paper)
ID_COLS = ["src_ip", "src_port", "dst_ip", "dst_port"]
MISS = {"-", "n/a", "", " ", "(empty)", "nan", "none"}
ONEHOT = ["proto","service","conn_state","http_method","http_version","dns_AA",
          "dns_RD","dns_RA","dns_rejected","ssl_resumed","ssl_established"]
PRESENCE = ["dns_query","ssl_version","ssl_cipher","ssl_subject","ssl_issuer",
            "http_uri","http_referrer","http_user_agent","http_orig_mime_types",
            "http_resp_mime_types","weird_name","weird_addl","weird_notice","http_trans_depth"]
CONTINUOUS = ["duration","src_bytes","dst_bytes","missed_bytes","src_pkts","src_ip_bytes","dst_pkts",
              "dst_ip_bytes","dns_qclass","dns_qtype","dns_rcode","http_request_body_len",
              "http_response_body_len","http_status_code"]

def load_ton(path, return_types=False):
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    obj = df.select_dtypes(include="object").columns
    if len(obj) > 0:
        df[obj] = df[obj].apply(lambda s: s.astype(str).str.strip()).replace({"-": "n/a"})
    df = df.drop_duplicates().reset_index(drop=True)
    y = df["label"].astype(int).to_numpy()
    types = df["type"].astype(str).to_numpy()
    ts = pd.to_numeric(df["ts"], errors="coerce").ffill().fillna(0).to_numpy(np.float64)
    remove = [c for c in ["ts", "label", "type", *ID_COLS] if c in df.columns]
    feats = df.drop(columns=remove); present = set(feats.columns); blocks = []
    nc = [c for c in CONTINUOUS if c in present]
    if nc: blocks.append(feats[nc].apply(pd.to_numeric, errors="coerce").fillna(0.0))
    pc = [c for c in PRESENCE if c in present]
    if pc:
        pres = feats[pc].apply(lambda s: (~s.astype(str).str.strip().str.lower().isin(MISS)).astype(int))
        pres.columns = [f"has_{c}" for c in pc]; blocks.append(pres)
    oc = [c for c in ONEHOT if c in present]
    if oc: blocks.append(pd.get_dummies(feats[oc].astype(str), columns=oc, prefix=oc, dtype=np.int8))
    handled = set(nc) | set(pc) | set(oc)
    rem = [c for c in feats.columns if c not in handled]
    if rem: blocks.append(feats[rem].apply(pd.to_numeric, errors="coerce").fillna(0.0))
    X_df = pd.concat(blocks, axis=1); X_df = X_df.loc[:, ~X_df.columns.duplicated()].astype(float)
    order = np.argsort(ts, kind="mergesort")
    X = X_df.iloc[order].to_numpy(np.float32); y, ts, types = y[order], ts[order], types[order]
    if return_types: return X, y, ts, list(X_df.columns), types
    return X, y, ts, list(X_df.columns)

# ---------------------------------------------------------------- NetFlow v3 loader (identical to the paper)
NF_DROP = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT", "L4_DST_PORT",
           "FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS"]

def load_nf(path, keep_tail=500_000, chunksize=1_000_000):
    head = [c.strip() for c in pd.read_csv(path, nrows=0).columns]
    tsc, lb = "FLOW_START_MILLISECONDS", "Label"
    lm = "Attack" if "Attack" in head else None
    ts_all = []
    for ch in pd.read_csv(path, usecols=[tsc], low_memory=False, chunksize=chunksize):
        ts_all.append(pd.to_numeric(ch[tsc], errors="coerce").to_numpy(np.float64))
    ts_all = np.nan_to_num(np.concatenate(ts_all), nan=0.0); n_total = len(ts_all)
    thr = np.partition(ts_all, n_total - keep_tail)[n_total - keep_tail] if keep_tail < n_total else -np.inf
    del ts_all
    skip = {"IPV4_SRC_ADDR", "IPV4_DST_ADDR"}; keep = []
    for ch in pd.read_csv(path, usecols=[c for c in head if c not in skip], low_memory=False, chunksize=chunksize):
        ch.columns = [c.strip() for c in ch.columns]
        t = pd.to_numeric(ch[tsc], errors="coerce").fillna(0.0)
        keep.append(ch[t.to_numpy() >= thr])
    df = pd.concat(keep, ignore_index=True).drop_duplicates().reset_index(drop=True)
    y = df[lb].astype(int).to_numpy()
    types = df[lm].astype(str).to_numpy() if lm else np.array(["?"] * len(df))
    ts = pd.to_numeric(df[tsc], errors="coerce").ffill().fillna(0).to_numpy(np.float64)
    X_df = df.drop(columns=[c for c in NF_DROP + [lb] + ([lm] if lm else []) if c in df.columns])
    X_df = X_df.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X_df = X_df.loc[:, ~X_df.columns.duplicated()]
    ok = X_df.std(axis=0, numeric_only=True) > 0
    X_df = X_df.loc[:, ok.index[ok.values]].clip(lower=-1e9, upper=1e9).astype(np.float32)
    order = np.argsort(ts, kind="mergesort")
    return X_df.to_numpy(np.float32)[order], y[order], ts[order], list(X_df.columns), types[order]

def load_dataset(key):
    cfg = DATASETS[key]; path = find_file(cfg["patterns"])
    if path is None: return None
    print(f"Loading {cfg['name']}: {path}")
    if cfg["kind"] == "ton":
        X, y, ts, feats, types = load_ton(path, return_types=True)
    else:
        X, y, ts, feats, types = load_nf(path, keep_tail=int(os.environ.get("KEEP_TAIL", 500_000)))
    print(f"  rows={len(y):,} features={len(feats)} attack={y.mean()*100:.2f}% same-class={np.mean(y[1:]==y[:-1])*100:.2f}%")
    return X, y, ts, feats, types

# ---------------------------------------------------------------- protocol and metrics
def fold_plan(n, protocol="walkforward10"):
    if protocol == "walkforward10":
        for k, frac in enumerate(np.linspace(0.50, 1.0 - TEST_BLOCK, N_FOLDS), 1):
            tr_end = int(round(n * frac)); yield k, tr_end, min(n, int(round(tr_end + n * TEST_BLOCK)))
    else:
        for k, frac in enumerate([0.5, 0.6, 0.7, 0.8, 0.9], 1):
            yield k, int(round(n * frac)), min(n, int(round(n * (frac + 0.1))))

def make_rf(seed=SEED):
    return RandomForestClassifier(n_estimators=RF_N_TREES, max_depth=RF_MAX_DEPTH, min_samples_leaf=RF_MIN_LEAF,
                                  random_state=seed, n_jobs=-1, class_weight="balanced_subsample", max_features="sqrt")

def metrics(yt, yp):
    return dict(acc=accuracy_score(yt, yp) * 100, bal_acc=balanced_accuracy_score(yt, yp) * 100,
                f1=f1_score(yt, yp, average="macro", zero_division=0) * 100, mcc=matthews_corrcoef(yt, yp))

def kappa_t(a, p): return (a - p) / (1 - p) if p < 1 else float("nan")

def run_bootstrap(y_true, preds, pers, n_boot=N_BOOT, seed=SEED):
    """95% interval for Kappa-Temporal, resampling whole class runs of y_true."""
    change = np.flatnonzero(np.diff(y_true)) + 1
    starts = np.concatenate([[0], change]); L = np.diff(np.concatenate([starts, [len(y_true)]]))
    cm = np.add.reduceat((preds == y_true).astype(np.int64), starts)
    cp = np.add.reduceat((pers == y_true).astype(np.int64), starts)
    idx = np.random.default_rng(seed).integers(0, len(L), size=(n_boot, len(L)))
    n = L[idx].sum(1); am = cm[idx].sum(1) / n; ap = cp[idx].sum(1) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(ap < 1, (am - ap) / (1 - ap), np.nan)
    if np.all(np.isnan(k)): return np.nan, np.nan
    return float(np.nanpercentile(k, 2.5)), float(np.nanpercentile(k, 97.5))

def block_bootstrap(y_true, preds, pers, block, n_boot=N_BOOT, seed=SEED):
    """95% interval for Kappa-Temporal from a moving-block bootstrap with fixed block length."""
    n = len(y_true); nb = int(np.ceil(n / block)); rng = np.random.default_rng(seed)
    cm = np.concatenate([[0], np.cumsum(preds == y_true)]); cp = np.concatenate([[0], np.cumsum(pers == y_true)])
    st = rng.integers(0, n - block + 1, size=(n_boot, nb))
    am = (cm[st + block] - cm[st]).sum(1) / (nb * block); ap = (cp[st + block] - cp[st]).sum(1) / (nb * block)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(ap < 1, (am - ap) / (1 - ap), np.nan)
    return float(np.nanpercentile(k, 2.5)), float(np.nanpercentile(k, 97.5))

class Collector:
    """Collect fold predictions; pooled metrics with every test row scored once (most recent model)."""
    def __init__(self, y, dataset, protocol):
        self.y, self.ds, self.proto = y, dataset, protocol
        self.n = len(y); self.first = None; self.uniq = {}; self.fold_rows = []; self.foldacc = {}; self.pacc = {}
    def add(self, cond, fold, te_idx, pred):
        if self.first is None or te_idx[0] < self.first: self.first = te_idx[0]
        yt = self.y[te_idx]; prev = self.y[te_idx - 1]; bm = yt != prev
        m = metrics(yt, pred); self.pacc[fold] = accuracy_score(yt, prev)
        self.fold_rows.append(dict(dataset=self.ds, protocol=self.proto, fold=fold, condition=cond,
                                   n_normal=int((yt == 0).sum()), n_attack=int((yt == 1).sum()),
                                   n_transitions=int(bm.sum()), **m,
                                   boundary_acc=accuracy_score(yt[bm], pred[bm]) * 100 if bm.any() else np.nan,
                                   within_acc=accuracy_score(yt[~bm], pred[~bm]) * 100 if (~bm).any() else np.nan))
        self.foldacc.setdefault(cond, []).append(m["acc"] / 100)
        self.uniq.setdefault(cond, np.full(self.n, -1, dtype=np.int8))[te_idx] = pred
    def summary(self):
        ri = np.arange(self.first, self.n); y_u, pers = self.y[ri], self.y[ri - 1]; bm = y_u != pers
        fr = pd.DataFrame(self.fold_rows); rows = []
        mp = metrics(y_u, pers)
        rows.append(dict(dataset=self.ds, protocol=self.proto, condition="persistence W=1", unique_rows=len(ri),
                         pooled_acc=mp["acc"], pooled_bal_acc=mp["bal_acc"], pooled_f1=mp["f1"], pooled_mcc=mp["mcc"],
                         boundary_acc=0.0, within_acc=100.0, kappaT_unique=0.0, kappaT_bal=0.0,
                         kappaT_ci_low=0.0, kappaT_ci_high=0.0))
        for c, arr in self.uniq.items():
            p = arr[ri].astype(int); v = p >= 0
            m = metrics(y_u[v], p[v]); sub = fr[fr.condition == c]
            lo, hi = run_bootstrap(y_u[v], p[v], pers[v])
            mpv = metrics(y_u[v], pers[v])
            rows.append(dict(dataset=self.ds, protocol=self.proto, condition=c, unique_rows=int(v.sum()),
                             foldmean_f1=sub.f1.mean(), foldsd_f1=sub.f1.std(ddof=0), foldmean_mcc=sub.mcc.mean(),
                             pooled_acc=m["acc"], pooled_bal_acc=m["bal_acc"], pooled_f1=m["f1"], pooled_mcc=m["mcc"],
                             boundary_acc=accuracy_score(y_u[v & bm], p[v & bm]) * 100 if (v & bm).any() else np.nan,
                             within_acc=accuracy_score(y_u[v & ~bm], p[v & ~bm]) * 100 if (v & ~bm).any() else np.nan,
                             kappaT_paper_pooled=kappa_t(np.mean(self.foldacc[c]), np.mean(list(self.pacc.values()))),
                             kappaT_unique=kappa_t(m["acc"] / 100, mpv["acc"] / 100),
                             kappaT_bal=kappa_t(m["bal_acc"] / 100, mpv["bal_acc"] / 100),
                             kappaT_ci_low=lo, kappaT_ci_high=hi))
        return pd.DataFrame(rows), fr

def label_stats(y):
    """Consecutive-same-class rate, U = I(y_t; y_t-1)/H(y_t), number of runs, longest runs."""
    def H(p):
        p = p[p > 0]; return float(-(p * np.log2(p)).sum())
    a, b = y[1:], y[:-1]
    joint = np.array([[np.mean((a == i) & (b == j)) for j in (0, 1)] for i in (0, 1)])
    Hy = H(joint.sum(1)); MI = Hy + H(joint.sum(0)) - H(joint.ravel())
    change = np.flatnonzero(np.diff(y)) + 1
    starts = np.concatenate([[0], change]); L = np.diff(np.concatenate([starts, [len(y)]])); cls = y[starts]
    return dict(same_class_pct=float(np.mean(a == b) * 100), U=MI / Hy if Hy > 0 else np.nan, n_runs=int(len(L)),
                longest_normal_run=int(L[cls == 0].max()) if (cls == 0).any() else 0,
                longest_attack_run=int(L[cls == 1].max()) if (cls == 1).any() else 0)


# ============================================================================
# WINDOW SIZED BY UNIQUE FLOWS; CORRECTED CIC-IDS2017
# ============================================================================
def label_stats_full(y):
    d = label_stats(y); d = dict(rows=int(len(y)), attack_pct=float(y.mean() * 100), **d); return d

def _thr(ts_all, k):
    n = len(ts_all)
    return np.partition(ts_all, n - k)[n - k] if k < n else -np.inf

def load_nf_window(path, keep_tail=500_000, target_unique=0, step=250_000, max_tail=12_000_000, chunksize=1_000_000):
    """NetFlow v3 loader identical to the paper's, except that the window may be sized by unique flows:
    with target_unique > 0 the window is the most recent K flows, K = the smallest multiple of `step`
    whose window holds at least `target_unique` distinct records (same de-duplication key as the paper)."""
    head = [c.strip() for c in pd.read_csv(path, nrows=0).columns]
    tsc, lb = "FLOW_START_MILLISECONDS", "Label"; lm = "Attack" if "Attack" in head else None
    ts_all, y_all = [], []
    for ch in pd.read_csv(path, usecols=[tsc, lb], low_memory=False, chunksize=chunksize):
        ts_all.append(pd.to_numeric(ch[tsc], errors="coerce").to_numpy(np.float64)); y_all.append(ch[lb].to_numpy())
    ts_all = np.nan_to_num(np.concatenate(ts_all), nan=0.0); y_all = np.concatenate(y_all).astype(int)
    full = label_stats_full(y_all[np.argsort(ts_all, kind="mergesort")]); full["distinct_timestamps"] = int(np.unique(ts_all).size)
    print("  FULL FILE: " + "  ".join(f"{k}={v:,.4f}" if isinstance(v, float) else f"{k}={v:,}" for k, v in full.items()))
    n_total = len(ts_all); del y_all
    usec = [c for c in head if c not in ("IPV4_SRC_ADDR", "IPV4_DST_ADDR")]
    def read_tail(thr):
        keep = []
        for ch in pd.read_csv(path, usecols=usec, low_memory=False, chunksize=chunksize):
            ch.columns = [c.strip() for c in ch.columns]
            t = pd.to_numeric(ch[tsc], errors="coerce").fillna(0.0).to_numpy()
            keep.append(ch[t >= thr])
        return pd.concat(keep, ignore_index=True)
    if target_unique and target_unique > 0:
        cap = min(max_tail, n_total); df = read_tail(_thr(ts_all, cap))
        t = pd.to_numeric(df[tsc], errors="coerce").fillna(0.0).to_numpy()
        h = pd.util.hash_pandas_object(df, index=False).to_numpy()
        grid = list(range(step, cap + 1, step)) + ([cap] if cap % step else []); K, trace = None, []
        print(f"  window search: smallest K (multiple of {step:,}) with >= {target_unique:,} unique flows")
        for k in grid:
            m = t >= _thr(ts_all, k); u = int(pd.unique(h[m]).size); trace.append(dict(K=k, window_rows=int(m.sum()), unique_rows=u))
            print(f"    K={k:>12,}  window rows={int(m.sum()):>12,}  unique={u:>10,}")
            if u >= target_unique: K = k; break
        if K is None:
            K = cap; print(f"  WARNING: {target_unique:,} unique flows not reached within {cap:,} rows; using K={cap:,}")
        df = df[t >= _thr(ts_all, K)].reset_index(drop=True); del h, t
        rule = f"most recent K = {K:,} flows (smallest multiple of {step:,} leaving >= {target_unique:,} unique flows)"
    else:
        K = keep_tail; df = read_tail(_thr(ts_all, K)); trace = []
        rule = f"most recent {K:,} flows"
    del ts_all
    raw_rows = len(df); df = df.drop_duplicates().reset_index(drop=True)
    y = df[lb].astype(int).to_numpy()
    types = df[lm].astype(str).to_numpy() if lm else np.array(["?"] * len(df))
    ts = pd.to_numeric(df[tsc], errors="coerce").ffill().fillna(0).to_numpy(np.float64)
    dropped = [c for c in NF_DROP + [lb] + ([lm] if lm else []) if c in df.columns]
    X_df = df.drop(columns=dropped).apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X_df = X_df.loc[:, ~X_df.columns.duplicated()]
    ok = X_df.std(axis=0, numeric_only=True) > 0; zero_var = list(ok.index[~ok.values])
    X_df = X_df.loc[:, ok.index[ok.values]].clip(lower=-1e9, upper=1e9).astype(np.float32)
    order = np.argsort(ts, kind="mergesort")
    info = dict(window_rule=rule, K=int(K), window_trace=trace, raw_window_rows=int(raw_rows),
                exact_duplicates_removed=int(raw_rows - len(y)),
                dropped_columns=dropped + ["IPV4_SRC_ADDR", "IPV4_DST_ADDR"], zero_variance_dropped=zero_var,
                label_mode="Label column")
    return dict(X=X_df.to_numpy(np.float32)[order], y=y[order], y_alt=None, ts=ts[order], feats=list(X_df.columns),
                types=types[order], full=full, full_alt=None, info=info)

# ---------------------------------------------------------------- corrected CIC-IDS2017 (Distrinet)
CIC17_ID = {"id", "flow id", "src ip", "dst ip", "source ip", "destination ip"}
CIC17_NOFEAT = CIC17_ID | {"src port", "dst port", "source port", "destination port", "timestamp", "label",
                           "attempted category", "__file"}
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday"]

def find_cic17_files():
    hint = os.environ.get("CIC17_HINT", "2017").lower()
    allf = [p for p in glob.glob(os.path.join(INPUT, "**", "*"), recursive=True)
            if os.path.isfile(p) and p.lower().endswith((".csv", ".parquet"))]
    tail2 = lambda p: "/".join(p.lower().replace("\\", "/").split("/")[-2:])      # parent folder + file name
    hits = [p for p in allf if hint in tail2(p) and "2018" not in tail2(p)]
    csv = sorted(p for p in hits if p.lower().endswith(".csv"))
    return csv if csv else sorted(p for p in hits if p.lower().endswith(".parquet"))

def _binary(lab):
    lab = lab.astype(str).str.strip(); benign = lab.str.upper().eq("BENIGN")
    att = lab.str.contains("attempted", case=False)
    return (~benign & ~att).astype(int).to_numpy(), (~benign).astype(int).to_numpy()

def load_cic17(keep_tail=500_000, label_mode="attempted_as_benign"):
    """Corrected CIC-IDS2017 (Engelen et al. 2021; Liu et al. 2022). Primary binary label: BENIGN = 0, any
    attack label = 1; flows labelled '... - Attempted' are benign under 'attempted_as_benign' (default) and
    attacks under 'attempted_as_attack'; the other mode is returned as y_alt. Same window rule (most recent
    keep_tail flows), de-duplication (all columns except id, flow id and IP addresses) and feature handling as
    the NetFlow v3 datasets (identifiers, IPs, ports, timestamp and labels removed)."""
    files = find_cic17_files()
    if not files: return None
    parts = []
    for f in files:
        d = pd.read_parquet(f) if f.lower().endswith(".parquet") else pd.read_csv(f, low_memory=False, encoding_errors="replace")
        d.columns = [str(c).strip() for c in d.columns]; d["__file"] = os.path.basename(f); parts.append(d)
        print(f"  {f}: {len(d):,} rows x {d.shape[1]-1} columns")
    cols0 = [c for c in parts[0].columns]
    for d in parts[1:]:
        if set(d.columns) != set(cols0): print(f"  NOTE: column sets differ in {d['__file'].iloc[0]}")
    df = pd.concat(parts, ignore_index=True); del parts
    low = {c.lower(): c for c in df.columns}; lb, tsc = low.get("label"), low.get("timestamp")
    if lb is None: raise SystemExit(f"No label column. Columns: {list(df.columns)}")
    print(f"  total rows {len(df):,} (Distrinet CNS-2022 release: 2,099,976)")
    print("  label values:\n" + df[lb].astype(str).str.strip().value_counts().to_string())
    # ---- timestamps
    ok_ts = False
    if tsc is not None:
        raw = df[tsc].astype(str).str.strip(); print(f"  timestamp examples: {raw.iloc[[0, len(raw)//2, -1]].tolist()}")
        try: t = pd.to_datetime(raw, errors="coerce", format="mixed", utc=True)
        except (TypeError, ValueError): t = pd.to_datetime(raw, errors="coerce", utc=True)
        nat = float(t.isna().mean()); print(f"  unparsed timestamps: {nat*100:.3f}%")
        if nat <= 0.01:
            ts = ((t.ffill().bfill() - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(seconds=1)).to_numpy(np.float64); ok_ts = True
    if not ok_ts:
        rank = df["__file"].str.lower().map(lambda s: next((i for i, d in enumerate(DAYS) if d in s), 9)).to_numpy()
        ts = rank * 1e7 + df.groupby("__file").cumcount().to_numpy().astype(np.float64)
        print("  WARNING: timestamps unusable; order = day of the file, then row order within the file")
    f_ts = pd.DataFrame({"f": df["__file"], "t": ts})
    for f, g in f_ts.groupby("f", sort=False):
        print(f"  {f}: first={pd.to_datetime(g.t.min(), unit='s')}  last={pd.to_datetime(g.t.max(), unit='s')}  "
              f"rows out of time order within file={np.mean(np.diff(g.t.to_numpy()) < 0)*100:.2f}%")
    y_ab, y_aa = _binary(df[lb])
    o = np.argsort(ts, kind="mergesort")
    full_ab = label_stats_full(y_ab[o]); full_aa = label_stats_full(y_aa[o])
    full_ab["distinct_timestamps"] = full_aa["distinct_timestamps"] = int(np.unique(ts).size)
    print(f"  FULL (attempted=benign): {full_ab}\n  FULL (attempted=attack): {full_aa}")
    # ---- window, de-duplication, features
    w = ts >= _thr(ts, keep_tail); dfw = df[w].reset_index(drop=True); tsw = ts[w]
    key = [c for c in dfw.columns if c.lower() not in CIC17_ID and c != "__file"]
    raw_rows = len(dfw); keep = ~dfw.duplicated(subset=key).to_numpy()
    dfw, tsw = dfw[keep].reset_index(drop=True), tsw[keep]
    yw_ab, yw_aa = _binary(dfw[lb]); types = dfw[lb].astype(str).str.strip().to_numpy()
    dropped = [c for c in dfw.columns if c.lower() in CIC17_NOFEAT]
    X_df = dfw.drop(columns=dropped)
    nonnum = [c for c in X_df.columns if not pd.api.types.is_numeric_dtype(X_df[c])]
    if nonnum: print(f"  non-numeric feature columns coerced to numbers: {nonnum}")
    X_df = X_df.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X_df = X_df.loc[:, ~X_df.columns.duplicated()]
    okc = X_df.std(axis=0, numeric_only=True) > 0; zero_var = list(okc.index[~okc.values])
    X_df = X_df.loc[:, okc.index[okc.values]].clip(lower=-1e9, upper=1e9).astype(np.float32)
    order = np.argsort(tsw, kind="mergesort")
    prim, alt = (yw_ab, yw_aa) if label_mode == "attempted_as_benign" else (yw_aa, yw_ab)
    fprim, falt = (full_ab, full_aa) if label_mode == "attempted_as_benign" else (full_aa, full_ab)
    info = dict(window_rule=f"most recent {keep_tail:,} flows", K=int(keep_tail), window_trace=[],
                raw_window_rows=int(raw_rows), exact_duplicates_removed=int(raw_rows - keep.sum()),
                dropped_columns=dropped, zero_variance_dropped=zero_var, label_mode=label_mode,
                timestamps_parsed=ok_ts, files=[os.path.basename(f) for f in files])
    return dict(X=X_df.to_numpy(np.float32)[order], y=prim[order], y_alt=alt[order], ts=tsw[order],
                feats=list(X_df.columns), types=types[order], full=fprim, full_alt=falt, info=info)

def load_window(key):
    """Entry point for the NetFlow v3 datasets and the corrected CIC-IDS2017. Environment: KEEP_TAIL (default 500,000), TARGET_UNIQUE (NetFlow v3 only; 0 = off),
    LABEL_MODE (cic17 only)."""
    cfg = DATASETS[key]; keep_tail = int(os.environ.get("KEEP_TAIL", 500_000))
    if cfg["kind"] == "cic17":
        print(f"Loading {cfg['name']} ...")
        D = load_cic17(keep_tail, os.environ.get("LABEL_MODE", "attempted_as_benign"))
        if D is None: raise SystemExit("Corrected CIC-IDS2017 files not found under /kaggle/input. Add the dataset "
                                       "'ernie55ernie/improved-cicids2017-and-csecicids2018' (or 'dhoogla/distrinetcicids2017').")
    elif cfg["kind"] == "nf":
        path = find_file(cfg["patterns"])
        if path is None: raise SystemExit(f"{cfg['name']} CSV not found under /kaggle/input. Add the dataset first.")
        print(f"Loading {cfg['name']}: {path}")
        D = load_nf_window(path, keep_tail, int(os.environ.get("TARGET_UNIQUE", 0)),
                           step=int(os.environ.get("WINDOW_STEP", 250_000)), max_tail=int(os.environ.get("MAX_TAIL", 12_000_000)))
    else:
        raise SystemExit("load_window handles the NetFlow v3 datasets and the corrected CIC-IDS2017; use load_dataset for TON-IoT")
    y = D["y"]; print(f"  MODELLING SET: {D['info']['window_rule']}; rows={len(y):,} features={len(D['feats'])} "
                      f"attack={y.mean()*100:.2f}% same-class={np.mean(y[1:]==y[:-1])*100:.2f}% U={label_stats(y)['U']:.3f}")
    return D
