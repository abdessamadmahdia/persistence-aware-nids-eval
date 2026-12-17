# Dataset inventory and integrity check: row and class counts, columns, timestamps, duplicates
# and the SHA-256 digest of every file.
import os, sys, glob, json, time, hashlib, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.environ.get("OUT_DIR", "outputs")
os.makedirs(OUT, exist_ok=True)
INPUT = os.environ.get("INPUT_DIR", "/kaggle/input")
CHUNK = 1_000_000

class Tee:
    def __init__(self, path): self.f = open(path, "w"); self.o = sys.stdout
    def write(self, s): self.o.write(s); self.f.write(s); self.f.flush()
    def flush(self): self.o.flush(); self.f.flush()
sys.stdout = Tee(os.path.join(OUT, "inventory_report.txt"))

# ---------------------------------------------------------------- reference values
# NetFlow v3: official totals from the University of Queensland release page
# (https://staff.itee.uq.edu.au/marius/NIDS_datasets/, checked 4 Dec 2026).
# NOTE: for NF-BoT-IoT-v3 the page states a total of 16,993,808, but its own benign + attack counts
# (51,989 + 16,881,819) sum to 16,933,808; the script reports both.
# NOTE: for NF-UNSW-NB15-v3 the page's benign + attack (2,237,731 + 127,639) sum to 2,365,370, 54 fewer than
# the stated total of 2,365,424; the script reports both.
# TON_IoT Train_Test_Network: 461,043 rows is the size of the released file (before de-duplication).
REF = {
    "TON_IoT Train_Test_Network": dict(total=461_043, benign=None, attack=None, source="released file"),
    "NF-BoT-IoT-v3":         dict(total=16_993_808, benign=51_989,     attack=16_881_819, source="UQ NetFlow v3 page"),
    "NF-UNSW-NB15-v3":       dict(total=2_365_424,  benign=2_237_731,  attack=127_639,    source="UQ NetFlow v3 page"),
    "NF-ToN-IoT-v3":         dict(total=27_520_260, benign=16_792_214, attack=10_728_046, source="UQ NetFlow v3 page"),
    "NF-CSE-CIC-IDS2018-v3": dict(total=20_115_529, benign=17_514_626, attack=2_600_903,  source="UQ NetFlow v3 page"),
}
# NetFlow v3 schema: 53 features + Label + Attack
NF_V3_COLUMNS = [
    "FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS", "IPV4_SRC_ADDR", "L4_SRC_PORT", "IPV4_DST_ADDR", "L4_DST_PORT",
    "PROTOCOL", "L7_PROTO", "IN_BYTES", "IN_PKTS", "OUT_BYTES", "OUT_PKTS", "TCP_FLAGS", "CLIENT_TCP_FLAGS",
    "SERVER_TCP_FLAGS", "FLOW_DURATION_MILLISECONDS", "DURATION_IN", "DURATION_OUT", "MIN_TTL", "MAX_TTL",
    "LONGEST_FLOW_PKT", "SHORTEST_FLOW_PKT", "MIN_IP_PKT_LEN", "MAX_IP_PKT_LEN", "SRC_TO_DST_SECOND_BYTES",
    "DST_TO_SRC_SECOND_BYTES", "RETRANSMITTED_IN_BYTES", "RETRANSMITTED_IN_PKTS", "RETRANSMITTED_OUT_BYTES",
    "RETRANSMITTED_OUT_PKTS", "SRC_TO_DST_AVG_THROUGHPUT", "DST_TO_SRC_AVG_THROUGHPUT", "NUM_PKTS_UP_TO_128_BYTES",
    "NUM_PKTS_128_TO_256_BYTES", "NUM_PKTS_256_TO_512_BYTES", "NUM_PKTS_512_TO_1024_BYTES",
    "NUM_PKTS_1024_TO_1514_BYTES", "TCP_WIN_MAX_IN", "TCP_WIN_MAX_OUT", "ICMP_TYPE", "ICMP_IPV4_TYPE",
    "DNS_QUERY_ID", "DNS_QUERY_TYPE", "DNS_TTL_ANSWER", "FTP_COMMAND_RET_CODE", "SRC_TO_DST_IAT_MIN",
    "SRC_TO_DST_IAT_MAX", "SRC_TO_DST_IAT_AVG", "SRC_TO_DST_IAT_STDDEV", "DST_TO_SRC_IAT_MIN",
    "DST_TO_SRC_IAT_MAX", "DST_TO_SRC_IAT_AVG", "DST_TO_SRC_IAT_STDDEV", "Label", "Attack"]

DATASETS = [  # name, filename patterns (lower case, '_' -> '-'), kind
    ("TON_IoT Train_Test_Network", ["ton-iot-train-test-network"], "ton"),
    ("NF-BoT-IoT-v3",              ["nf-bot-iot-v3"],               "nf"),
    ("NF-UNSW-NB15-v3",            ["nf-unsw-nb15-v3"],             "nf"),
    ("NF-ToN-IoT-v3",              ["nf-ton-iot-v3"],               "nf"),
    ("NF-CSE-CIC-IDS2018-v3",      ["nf-cse-cic-ids2018-v3"],       "nf"),
]

def norm(p): return p.lower().replace("_", "-")

def locate(patterns):
    allcsv = glob.glob(os.path.join(INPUT, "**", "*.csv"), recursive=True)
    hits = [p for p in allcsv if any(pt in norm(p) for pt in patterns)]
    if not hits: return None, [], allcsv
    main = max(hits, key=os.path.getsize)                    # the data file is the largest CSV
    folder_csvs = sorted(glob.glob(os.path.join(os.path.dirname(main), "**", "*.csv"), recursive=True))
    return main, folder_csvs, allcsv

def file_scan(path):
    """SHA-256, raw line count and whether the file ends with a newline (truncation check)."""
    h = hashlib.sha256(); lines = 0; last = b""
    with open(path, "rb") as f:
        while True:
            b = f.read(16 * 1024 * 1024)
            if not b: break
            h.update(b); lines += b.count(b"\n"); last = b[-1:]
    return h.hexdigest(), lines, last == b"\n"

def first(cands, cols):
    for c in cands:
        if c in cols: return c
    return None

def inspect(name, path, kind):
    t0 = time.time()
    header = [c.strip() for c in pd.read_csv(path, nrows=0).columns]
    cols = set(header)
    lab = first(["label", "Label", "LABEL"], cols)
    att = first(["type", "Attack", "attack", "Attack_Type"], cols)
    tsc = first(["ts", "FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS"], cols)
    ipcols = [c for c in ("src_ip", "dst_ip", "IPV4_SRC_ADDR", "IPV4_DST_ADDR") if c in cols]

    rows = 0; n_attack = 0; missing = 0; infs = 0
    att_counts = {}; lab_values = set()
    ts_min, ts_max = np.inf, -np.inf
    h_all, h_noip, ts_all = [], [], []
    for ch in pd.read_csv(path, chunksize=CHUNK, low_memory=False):
        ch.columns = [c.strip() for c in ch.columns]
        rows += len(ch)
        y = pd.to_numeric(ch[lab], errors="coerce")
        lab_values.update(pd.unique(y.dropna()).tolist()[:10])
        n_attack += int((y == 1).sum())
        if att:
            for k, v in ch[att].astype(str).str.strip().value_counts().items(): att_counts[k] = att_counts.get(k, 0) + int(v)
        missing += int(ch.isna().sum().sum())
        num = ch.select_dtypes(include=[np.number])
        if num.shape[1]: infs += int(np.isinf(num.to_numpy(dtype=np.float64, na_value=np.nan)).sum())
        t = pd.to_numeric(ch[tsc], errors="coerce").to_numpy(np.float64)
        if np.isfinite(t).any():
            ts_min = min(ts_min, np.nanmin(t)); ts_max = max(ts_max, np.nanmax(t))
        ts_all.append(t)
        h_all.append(pd.util.hash_pandas_object(ch, index=False).to_numpy())
        h_noip.append(pd.util.hash_pandas_object(ch.drop(columns=ipcols), index=False).to_numpy() if ipcols else h_all[-1])
    h_all = np.concatenate(h_all); h_noip = np.concatenate(h_noip); ts_all = np.concatenate(ts_all)
    dup_all = rows - np.unique(h_all).size; dup_noip = rows - np.unique(h_noip).size
    distinct_ts = int(np.unique(ts_all[np.isfinite(ts_all)]).size)
    unit = "s" if kind == "ton" else "ms"
    to_dt = lambda v: str(pd.to_datetime(v, unit=unit, utc=True)) if np.isfinite(v) else "n/a"
    res = dict(dataset=name, file=path, size_mb=round(os.path.getsize(path) / 2**20, 1),
               rows=rows, columns=len(header), label_column=lab, attack_type_column=att, timestamp_column=tsc,
               label_values=sorted(lab_values), benign=rows - n_attack, attack=n_attack,
               attack_pct=round(100 * n_attack / rows, 4) if rows else np.nan,
               attack_types=len(att_counts), missing_values=missing, infinite_values=infs,
               first_timestamp=to_dt(ts_min), last_timestamp=to_dt(ts_max), distinct_timestamps=distinct_ts,
               exact_duplicate_rows=int(dup_all), duplicates_ignoring_ip=int(dup_noip),
               read_seconds=round(time.time() - t0, 1))
    return res, header, att_counts

def verdict(res, header, kind, raw_lines, ends_newline, folder_csvs):
    ref = REF[res["dataset"]]; notes = []; ok = True
    if len(folder_csvs) > 1:
        notes.append(f"{len(folder_csvs)} CSV files in the dataset folder: check that the data are not split into parts")
    if not ends_newline:
        notes.append("file does not end with a newline: possible truncation"); ok = False
    if raw_lines - 1 != res["rows"]:
        notes.append(f"raw lines - header ({raw_lines - 1:,}) differ from parsed rows ({res['rows']:,}): quoted newlines or malformed lines")
    if ref["total"] is not None and res["rows"] != ref["total"]:
        if ref["benign"] is not None and res["rows"] == ref["benign"] + ref["attack"]:
            notes.append(f"rows equal the official benign + attack sum ({ref['benign'] + ref['attack']:,}); the stated total {ref['total']:,} is inconsistent with it")
        else:
            notes.append(f"rows {res['rows']:,} differ from the reference total {ref['total']:,}"); ok = False
    if ref["benign"] is not None:
        if res["benign"] != ref["benign"]: notes.append(f"benign {res['benign']:,} vs official {ref['benign']:,} (diff {res['benign'] - ref['benign']:+,})")
        if res["attack"] != ref["attack"]: notes.append(f"attack {res['attack']:,} vs official {ref['attack']:,} (diff {res['attack'] - ref['attack']:+,})")
        if res["benign"] != ref["benign"] or res["attack"] != ref["attack"]:
            if abs(res["benign"] - ref["benign"]) + abs(res["attack"] - ref["attack"]) > 0.001 * res["rows"]: ok = False
    if kind == "nf":
        missing_cols = [c for c in NF_V3_COLUMNS if c not in header]
        extra_cols = [c for c in header if c not in NF_V3_COLUMNS]
        if missing_cols: notes.append(f"missing v3 columns: {missing_cols}"); ok = False
        if extra_cols: notes.append(f"extra columns: {extra_cols}")
        if res["columns"] != 55: notes.append(f"{res['columns']} columns instead of 55 (53 features + Label + Attack)")
    status = ("COMPLETE (matches reference)" if ok and not notes else
              "COMPLETE, SEE NOTES" if ok else "PROBLEM: NOT THE COMPLETE OFFICIAL FILE OR A DIFFERENT VERSION")
    return status, notes

def run():
    rows_out, attack_rows, columns_json = [], [], {}
    print("=" * 90 + "\nDATASET INVENTORY AND INTEGRITY CHECK\n" + "=" * 90)
    for name, patterns, kind in DATASETS:
        print(f"\n### {name}")
        path, folder_csvs, allcsv = locate(patterns)
        if path is None:
            print(f"  NOT FOUND. Attach it with 'Add Input'. CSV files present: {[os.path.basename(p) for p in allcsv]}")
            rows_out.append(dict(dataset=name, status="NOT FOUND")); continue
        print(f"  file: {path}  ({os.path.getsize(path)/2**20:,.1f} MB)")
        print(f"  CSV files in its folder: {[os.path.basename(p) for p in folder_csvs]}")
        sha, raw_lines, ends_nl = file_scan(path)
        print(f"  SHA-256: {sha}\n  raw lines: {raw_lines:,}   ends with newline: {ends_nl}")
        res, header, att_counts = inspect(name, path, kind)
        status, notes = verdict(res, header, kind, raw_lines, ends_nl, folder_csvs)
        res.update(sha256=sha, raw_lines=raw_lines, ends_with_newline=ends_nl, csv_files_in_folder=len(folder_csvs),
                   reference_total=REF[name]["total"], reference_source=REF[name]["source"], status=status,
                   notes=" | ".join(notes))
        for k in ["rows", "columns", "benign", "attack", "attack_pct", "attack_types", "missing_values", "infinite_values",
                  "first_timestamp", "last_timestamp", "distinct_timestamps", "exact_duplicate_rows", "duplicates_ignoring_ip"]:
            v = res[k]; print(f"  {k:24s} {v:,}" if isinstance(v, (int, np.integer)) else f"  {k:24s} {v}")
        print(f"  STATUS: {status}")
        for n in notes: print(f"    - {n}")
        rows_out.append(res); columns_json[name] = header
        for k, v in sorted(att_counts.items(), key=lambda kv: -kv[1]):
            attack_rows.append(dict(dataset=name, attack_type=k, rows=v, pct=round(100 * v / res["rows"], 4)))
    summ = pd.DataFrame(rows_out)
    summ.to_csv(os.path.join(OUT, "inventory_summary.csv"), index=False)
    pd.DataFrame(attack_rows).to_csv(os.path.join(OUT, "inventory_attack_types.csv"), index=False)
    json.dump(columns_json, open(os.path.join(OUT, "inventory_columns.json"), "w"), indent=1)
    print("\n" + "=" * 90 + "\nSUMMARY\n" + "=" * 90)
    keep = [c for c in ["dataset", "rows", "columns", "benign", "attack", "attack_pct", "exact_duplicate_rows",
                        "duplicates_ignoring_ip", "status"] if c in summ.columns]
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
    print(summ[keep].to_string(index=False))
    print(f"\nOutputs: {OUT}/inventory_summary.csv, inventory_attack_types.csv, inventory_columns.json, inventory_report.txt")

if __name__ == "__main__":
    run()
