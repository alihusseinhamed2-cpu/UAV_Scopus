# UAV-HybridNet: explainable hybrid deep learning for UAV network intrusion detection
# Run the notebook uav_hybridnet.ipynb; it imports everything from this file.

# pip install numpy pandas scikit-learn scipy matplotlib xgboost lightgbm torch
import os, re, sys, json, time, glob, copy, random, warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from dataclasses import dataclass, field, asdict
from types import SimpleNamespace
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
try:
    from lightgbm.basic import LGBMDeprecationWarning
    warnings.filterwarnings("ignore", category=LGBMDeprecationWarning)
except ImportError:
    pass
print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available())


# Folder that contains the dataset sub-folders (searched recursively).
DEFAULT_ROOT = os.environ.get("UAV_DATA_ROOT", "data")   # folder that holds the four dataset folders (see README)

# Fixed seed for data sampling / splitting, so every model and every training
# seed is evaluated on exactly the same train / val / test rows.
DATA_SEED = 2024


@dataclass
class ExpConfig:
    # ---- data ----
    max_per_class: int = 100_000      # cap per class (before split); None = no cap
    val_size: float = 0.10
    test_size: float = 0.20
    min_class_samples: int = 20       # multi-class: drop classes smaller than this (after de-dup)
    keep_ip: bool = False             # IP addresses identify hosts -> leakage; dropped by default
    onehot_max: int = 32              # categorical with <= this many values -> one-hot, else frequency enc.
    # ---- deep learning ----
    epochs: int = 40
    batch_size: int = 512
    lr: float = 2e-3
    weight_decay: float = 1e-4
    patience: int = 7
    device: str = "auto"
    # ---- classical ML ----
    knn_max_train: int = 50_000
    n_jobs: int = -1
    # ---- experiment ----
    seeds: list = field(default_factory=lambda: [42, 43, 44])
    ablation_seeds: int = 1           # how many of the seeds also run the ablation study

    def to_dict(self):
        return asdict(self)


import os
import re
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


IP_RE = re.compile(r"^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$")
HEX_RE = re.compile(r"^0x[0-9a-fA-F]+$")
NULL_STR = {"", "nan", "none", "null", "na", "n/a", "?"}

# Columns that are time stamps / counters / identifiers in Wireshark-style packet
# captures. They identify *when* a packet was captured, not *what* it is.
PACKET_DROP_PATTERNS = [
    r"^frame\.number$", r"^frame\.time", r"mactime", r"tsf", r"timestamp",
    r"^wlan\.seq$", r"^tcp\.ack$", r"^ip\.(src|dst)$", r"^wlan\.bssid$",
]

SPECS = {
    # ---------------- UAV-NIDDS (three scenarios, different feature sets) -------
    "NIDDS-Case1-UAV": dict(files=["UAV-Case1-Label.csv"], label="Label", packet=True, drop=[]),
    "NIDDS-Case2-AP": dict(files=["Access Point Case2 Label.csv"], label="label", packet=True, drop=[]),
    # Sample.csv is a sub-sample of the GSC file (same columns, same class ratios)
    # -> it is NOT used as an independent dataset.
    "NIDDS-Case3-GSC": dict(files=["GSC Case3 Label .csv", "GSC Case3 Label.csv"], label="label",
                            packet=False, drop=[]),
    # ---------------- UAVIDS-2025 ----------------------------------------------
    "UAVIDS-2025": dict(files=[], signature=["FlowID", "AverageHopCount", "PacketDropRate"],
                        label="label", packet=False,
                        drop=["FlowID", "SrcAddr", "DstAddr", "Protocol"]),
    # ---------------- UNSW-NB15 (official train / test files) ------------------
    "UNSW-NB15": dict(files=["UNSW_NB15_training-set.csv", "UNSW_NB15_testing-set.csv"],
                      label="attack_cat", packet=False, drop=["id", "label"], official_split=True),
    # ---------------- ISOT / UAV-XAI-Forensics drone master --------------------
    # ts, *_duration (absolute epoch values) and flow_idle/active_time identify the
    # capture moment: each value alone predicts the class with purity 1.0.
    "ISOT-Drone": dict(files=["isot_drone_master_dataset.csv"], label="Class", packet=False,
                       drop=["ts", "max_duration", "min_duration", "average_duration",
                             "sum_duration", "flow_idle_time", "flow_active_time"]),
}

LABEL_SYNONYMS = {
    "normal": "Normal", "benign": "Normal", "normal traffic": "Normal", "0": "Normal",
    "brute-force": "BruteForce", "bruteforce": "BruteForce", "brute force": "BruteForce",
    "de-authentication": "Deauthentication", "deauthentication": "Deauthentication",
    "deauth": "Deauthentication",
    "ewil twin": "EvilTwin", "evil twin": "EvilTwin", "evil": "EvilTwin", "eviltwin": "EvilTwin",
    "replay": "Replay", "reply": "Replay",
    "reco": "Reconnaissance", "recon": "Reconnaissance", "reconnaissance": "Reconnaissance",
    "reconnassiance": "Reconnaissance",
    "fake landing": "FakeLanding", "fakelanding": "FakeLanding",
    "ddos": "DDoS", "dos": "DoS", "mitm": "MITM", "scanning": "Scanning",
    "udp flooding": "UDPFlooding", "icmp flooding": "ICMPFlooding", "jamming": "Jamming",
    "ip-spoofing": "IPSpoofing", "password-cracking": "PasswordCracking",
}


# --------------------------------------------------------------------------- utils
def _norm_name(s):
    return re.sub(r"\s+", "", s).lower()


def canon_label(v):
    t = re.sub(r"[^\x20-\x7E]", "", str(v)).strip()   # drop stray non-ASCII bytes
    k = re.sub(r"\s+", " ", t.lower())
    if k in NULL_STR:
        return None
    k2 = re.sub(r"\s*attack$", "", k).strip()
    if k2 in LABEL_SYNONYMS:
        return LABEL_SYNONYMS[k2]
    if k in LABEL_SYNONYMS:
        return LABEL_SYNONYMS[k]
    parts = [p for p in re.split(r"[\s_\-]+", k2) if p]
    return "".join(p[:1].upper() + p[1:] for p in parts) or None


# The four dataset folders inside ROOT, and how each dataset's file is recognised
# inside its own folder (case-insensitive, spaces ignored).
DATA_FOLDERS = {
    "NIDDS-Case1-UAV": ("UAV-NIDDS", ["case1"]),
    "NIDDS-Case2-AP": ("UAV-NIDDS", ["case2", "accesspoint"]),
    "NIDDS-Case3-GSC": ("UAV-NIDDS", ["case3", "gsc"]),
    "UAVIDS-2025": ("UAVIDS-2025", None),                       # any CSV in the folder
    "UNSW-NB15": ("UNSW-NB15", ["training-set", "testing-set"]),
    "ISOT-Drone": ("UAV-XAI-Forensics Drone Master Dataset", None),
}


def _to_local_path(p):
    """D:\\x\\y -> /mnt/d/x/y when the kernel runs inside WSL/Linux."""
    if os.path.isdir(p) or os.name == "nt":
        return p
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", p)
    if m:
        q = f"/mnt/{m.group(1).lower()}/" + m.group(2).replace("\\", "/")
        if os.path.isdir(q):
            return q
    return p


def resolve_root(root, log=print):
    """Find the folder that contains the four dataset folders."""
    names = {_norm_name(f) for f, _ in DATA_FOLDERS.values()}
    cands = []
    for c in (_to_local_path(root), os.getcwd(), os.path.dirname(os.getcwd())):
        if c and c not in cands:
            cands.append(c)
    for c in cands:
        if not os.path.isdir(c):
            log(f"[root] {c}  -> does not exist (python sees cwd = {os.getcwd()})")
            continue
        subs = [d for d in os.listdir(c) if os.path.isdir(os.path.join(c, d))]
        hit = [d for d in subs if _norm_name(d) in names]
        log(f"[root] {c}  -> dataset folders found: {hit}")
        if hit:
            return c
    log("!! the four dataset folders were not found. Set DEFAULT_ROOT to the folder that contains "
        "UNSW-NB15, UAV-NIDDS, UAVIDS-2025 and 'UAV-XAI-Forensics Drone Master Dataset'.")
    return root


def _csvs(folder):
    out = []
    for d, _, fs in os.walk(folder):
        out += [os.path.join(d, f) for f in fs if f.lower().endswith(".csv")]
    return out


def find_files(root, overrides=None, log=print):
    """Locate each dataset's CSV inside its own folder (see DATA_FOLDERS)."""
    overrides = overrides or {}
    subs = {_norm_name(d): os.path.join(root, d) for d in os.listdir(root)
            if os.path.isdir(os.path.join(root, d))} if os.path.isdir(root) else {}
    found = {}
    for ds, (folder, keys) in DATA_FOLDERS.items():
        if ds in overrides:
            v = overrides[ds]
            found[ds] = v if isinstance(v, list) else [v]
            continue
        fdir = subs.get(_norm_name(folder))
        if fdir is None:
            log(f"   {ds}: folder '{folder}' not found in {root}")
            continue
        files = _csvs(fdir)
        base = lambda p: _norm_name(os.path.basename(p))
        if ds == "UNSW-NB15":
            tr = [p for p in files if "training-set" in base(p)]
            te = [p for p in files if "testing-set" in base(p)]
            if tr and te:
                found[ds] = [tr[0], te[0]]
            else:
                log(f"   {ds}: training-set / testing-set csv not found in {fdir}: {[os.path.basename(p) for p in files]}")
            continue
        if keys:
            hits = [p for p in files if any(k in base(p) for k in keys) and "sample" not in base(p)]
        else:
            sig = SPECS[ds].get("signature")
            hits = []
            for p in sorted(files, key=os.path.getsize, reverse=True):   # largest csv first
                if sig:
                    try:
                        cols = set(pd.read_csv(p, nrows=0, encoding="latin-1").columns.str.strip())
                    except Exception:
                        continue
                    if not set(sig).issubset(cols):
                        continue
                hits.append(p)
        if hits:
            found[ds] = [hits[0]]
        else:
            log(f"   {ds}: no matching csv in {fdir}: {[os.path.basename(p) for p in files]}")
    return found


# --------------------------------------------------------------------- cleaning
def _convert_object(s, keep_ip):
    """Return (converted_series or None, reason)."""
    st = s.astype(str).str.strip()
    low = st.str.lower()
    informative = st[~low.isin(NULL_STR | {"0", "0.0"})]
    if len(informative):
        sample = informative.sample(min(len(informative), 20000), random_state=0)
        ip_frac = sample.str.match(IP_RE).mean()
        if ip_frac > 0.30 and not keep_ip:
            return None, f"ip_address_identifier ({ip_frac:.0%} IP strings)"
    # hex -> int
    is_hex = st.str.match(HEX_RE)
    num = pd.to_numeric(st.where(~is_hex), errors="coerce")
    if is_hex.any():
        num[is_hex] = st[is_hex].map(lambda x: int(x, 16)).astype(float)
    valid = ~low.isin(NULL_STR)
    ok = num[valid].notna().mean() if valid.any() else 0.0
    if ok >= 0.95:
        return num.astype("float64"), f"numeric_text->float ({ok:.1%} parsable)"
    nun = st.nunique()
    if nun <= 64:
        return st.where(valid, "NA"), f"categorical ({nun} values)"
    return None, f"high_cardinality_text ({nun} values)"


def _is_epoch(col):
    v = col.to_numpy(dtype="float64", na_value=np.nan)
    v = v[np.isfinite(v) & (v != 0)]
    if len(v) < 0.2 * len(col) or len(v) == 0:
        return False
    v = np.abs(v)
    return np.mean((v > 9e8) & (v < 2.1e9)) > 0.5  # unix seconds 1998..2036


def clean_frame(df, spec, keep_ip=False):
    rep = {"rows_raw": int(len(df)), "cols_raw": int(df.shape[1]), "dropped_columns": {}}
    df.columns = [str(c).strip() for c in df.columns]
    unnamed = [c for c in df.columns if c.lower().startswith("unnamed")]
    for c in unnamed:
        rep["dropped_columns"][c] = "saved_index"
    df = df.drop(columns=unnamed)

    lab = spec["label"]
    y = df[lab].map(canon_label)
    keep = y.notna()
    rep["rows_missing_label"] = int((~keep).sum())
    df, y = df.loc[keep].reset_index(drop=True), y[keep].reset_index(drop=True)

    drop = set([lab] + [c for c in spec.get("drop", []) if c in df.columns])
    for c in drop:
        if c != lab:
            rep["dropped_columns"][c] = "identifier/time/leakage (dataset spec)"
    if spec.get("packet"):
        for c in df.columns:
            if c not in drop and any(re.search(p, c) for p in PACKET_DROP_PATTERNS):
                drop.add(c)
                rep["dropped_columns"][c] = "packet time/counter/address field"
    X = df.drop(columns=list(drop))

    out = {}
    for c in X.columns:
        s = X[c]
        if not pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            conv, why = _convert_object(s, keep_ip)
            if conv is None:
                rep["dropped_columns"][c] = why
                continue
            s = conv
        if pd.api.types.is_numeric_dtype(s):
            s = s.astype("float64").replace([np.inf, -np.inf], np.nan)
            if _is_epoch(s):
                rep["dropped_columns"][c] = "unix-epoch timestamp values"
                continue
            if s.nunique(dropna=True) <= 1:
                rep["dropped_columns"][c] = "constant"
                continue
            s = s.fillna(0.0)
        else:
            if s.nunique() <= 1:
                rep["dropped_columns"][c] = "constant"
                continue
        out[c] = s
    X = pd.DataFrame(out)
    num = X.select_dtypes("number").columns
    X[num] = X[num].astype("float32")
    rep["features_after_cleaning"] = list(X.columns)
    rep["n_features_after_cleaning"] = int(X.shape[1])
    return X, y, rep


def raw_frame(df, spec):
    """'As distributed' view used by the leakage study: every column is kept
    (time stamps, IDs, IP addresses); text columns are label-encoded on the
    whole file, which is what many published pipelines do."""
    rep = {"rows_raw": int(len(df)), "cols_raw": int(df.shape[1]), "dropped_columns": {}, "mode": "raw"}
    df.columns = [str(c).strip() for c in df.columns]
    df = df.drop(columns=[c for c in df.columns if c.lower().startswith("unnamed")])
    lab = spec["label"]
    y = df[lab].map(canon_label)
    keep = y.notna()
    rep["rows_missing_label"] = int((~keep).sum())
    df, y = df.loc[keep].reset_index(drop=True), y[keep].reset_index(drop=True)
    targets = {lab} | ({"label", "attack_cat"} & set(df.columns) if spec.get("official_split") else set())
    X = df.drop(columns=[c for c in targets if c in df.columns])
    out = {}
    for c in X.columns:
        s = X[c]
        if not pd.api.types.is_numeric_dtype(s):
            st = s.astype(str).str.strip()
            is_hex = st.str.match(HEX_RE)
            num = pd.to_numeric(st.where(~is_hex), errors="coerce")
            if is_hex.any():
                num[is_hex] = st[is_hex].map(lambda x: int(x, 16)).astype(float)
            valid = ~st.str.lower().isin(NULL_STR)
            if valid.any() and num[valid].notna().mean() >= 0.95:
                s = num
            else:
                s = pd.Series(pd.factorize(st)[0], index=st.index).astype(float)
        s = s.astype("float64").replace([np.inf, -np.inf], np.nan).fillna(0.0)
        if s.nunique() <= 1:
            continue
        out[c] = s
    X = pd.DataFrame(out).astype("float32")
    rep["n_features_after_cleaning"] = int(X.shape[1])
    rep["features_after_cleaning"] = list(X.columns)
    return X, y, rep


RADIO_PREFIXES = ("radiotap.", "wlan_radio.")


# ------------------------------------------------------------ dedup / conflicts
def dedup_and_resolve(X, y, rep, prefix=""):
    """Remove exact duplicates and resolve rows whose features are identical but
    whose labels differ (label noise / feature collisions).

    * if two classes collide on > 50 % of the smaller class, they are not
      separable with these features -> they are merged ("A+B") and reported.
    * remaining collisions -> majority label is kept, ties are dropped.
    """
    h = pd.util.hash_pandas_object(X, index=False).to_numpy()
    df = pd.DataFrame({"h": h, "y": y.to_numpy()})
    rep[prefix + "rows_before_dedup"] = int(len(df))

    for _ in range(3):  # merging can create new collisions -> iterate
        uniq = df.drop_duplicates(["h", "y"])
        nlab = uniq.groupby("h")["y"].nunique()
        conf_h = nlab[nlab > 1].index
        if len(conf_h) == 0:
            break
        cu = uniq[uniq["h"].isin(conf_h)]
        per_class_unique = uniq["y"].value_counts()
        pairs = {}
        for _, grp in cu.groupby("h")["y"]:
            labs = sorted(grp.tolist())
            for i in range(len(labs)):
                for j in range(i + 1, len(labs)):
                    pairs[(labs[i], labs[j])] = pairs.get((labs[i], labs[j]), 0) + 1
        merges = {}
        for (a, b), n in sorted(pairs.items(), key=lambda t: -t[1]):
            if a in merges or b in merges or a == "Normal" or b == "Normal":
                continue
            if n / min(per_class_unique[a], per_class_unique[b]) > 0.5:
                merges[a] = merges[b] = f"{a}+{b}"
        rep.setdefault(prefix + "conflict_pairs", {}).update(
            {f"{a}|{b}": int(n) for (a, b), n in pairs.items()})
        if not merges:
            break
        rep.setdefault(prefix + "merged_classes", {}).update(merges)
        df["y"] = df["y"].replace(merges)

    n_dup = int(df.duplicated(["h", "y"]).sum())
    cnt = df.groupby(["h", "y"]).size().rename("n").reset_index()
    mx = cnt.groupby("h")["n"].transform("max")
    is_max = cnt["n"] == mx
    n_max = is_max.groupby(cnt["h"]).transform("sum")
    winners = cnt[is_max & (n_max == 1)][["h", "y"]]
    first = df.reset_index().drop_duplicates(["h", "y"])
    kept = np.sort(first.merge(winners, on=["h", "y"], how="inner")["index"].to_numpy())
    rep[prefix + "exact_duplicates_removed"] = n_dup
    rep[prefix + "conflicting_rows_removed"] = int(len(first) - len(kept))
    rep[prefix + "rows_after_dedup"] = int(len(kept))
    y_new = pd.Series(df["y"].to_numpy()[kept])
    return X.iloc[kept].reset_index(drop=True), y_new


def cap_per_class(X, y, cap, rep):
    if not cap:
        return X, y
    idx = []
    rng = np.random.RandomState(DATA_SEED)
    for c, ix in y.groupby(y).groups.items():
        ix = np.asarray(ix)
        if len(ix) > cap:
            ix = rng.choice(ix, cap, replace=False)
        idx.append(ix)
    idx = np.sort(np.concatenate(idx))
    rep["max_per_class"] = cap
    rep["rows_after_cap"] = int(len(idx))
    return X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True)


def _stratify_key(y, min_n=10):
    vc = y.value_counts()
    rare = vc[vc < min_n].index
    return y.where(~y.isin(rare), "__rare__")


def _read(path):
    """Robust CSV reader: tries utf-8 / utf-8-sig / cp1256 / latin-1; never fails on a bad byte."""
    for enc in ("utf-8", "utf-8-sig", "cp1256", "latin-1"):
        try:
            return pd.read_csv(path, low_memory=False, encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, low_memory=False, encoding="utf-8", encoding_errors="replace")


# ----------------------------------------------------------------- main loader
def load_dataset(name, paths, cfg, mode="clean"):
    """Returns dict with X_train/X_val/X_test (DataFrames), y_* (canonical string
    labels) and a report dict.

    mode: 'clean'   - leakage audit + de-duplication (main protocol)
          'raw'     - all columns kept, no de-duplication (as distributed)
          'dedup'   - all columns kept, de-duplicated before splitting
          'noradio' - clean, then radiotap.* / wlan_radio.* fields removed"""
    spec = SPECS[name]
    rep = {"dataset": name, "files": paths, "mode": mode}
    raw_mode = mode in ("raw", "dedup")

    if spec.get("official_split"):
        a, b = _read(paths[0]), _read(paths[1])
        # The official UNSW-NB15 training partition has 175,341 rows and the
        # testing partition 82,332. Some downloads swap the file names, so the
        # larger file is used for training.
        tr, te = (a, b) if len(a) >= len(b) else (b, a)
        rep["note"] = "UNSW-NB15: larger file (175,341) used as training set, smaller (82,332) as test set"
        if raw_mode:   # encode train and test together so that codes agree
            n_tr = len(tr)
            both = pd.concat([tr, te], ignore_index=True)
            part = np.r_[np.zeros(n_tr, bool), np.ones(len(te), bool)]
            yraw = both[spec["label"]].map(canon_label)
            part = part[yraw.notna().to_numpy()]
            Xall, yall, r1 = raw_frame(both, spec)
            rep.update(r1)
            Xtr, ytr = Xall[~part].reset_index(drop=True), yall[~part].reset_index(drop=True)
            Xte, yte = Xall[part].reset_index(drop=True), yall[part].reset_index(drop=True)
            if mode == "dedup":
                Xtr, ytr = dedup_and_resolve(Xtr, ytr, rep, prefix="train_")
                if rep.get("train_merged_classes"):
                    yte = yte.replace(rep["train_merged_classes"])
            Xtr, ytr = cap_per_class(Xtr, ytr, cfg.max_per_class, rep)
            strat = _stratify_key(ytr)
            i_tr, i_va = train_test_split(np.arange(len(ytr)), test_size=cfg.val_size,
                                          stratify=strat, random_state=DATA_SEED)
            out = dict(X_train=Xtr.iloc[i_tr].reset_index(drop=True), y_train=ytr.iloc[i_tr].reset_index(drop=True),
                       X_val=Xtr.iloc[i_va].reset_index(drop=True), y_val=ytr.iloc[i_va].reset_index(drop=True),
                       X_test=Xte, y_test=yte)
            return _finish(out, rep, mode)
        Xtr, ytr, r1 = clean_frame(tr, spec, cfg.keep_ip)
        cols = list(Xtr.columns)
        Xte, yte, _ = clean_frame(te, spec, cfg.keep_ip)
        Xte = Xte.reindex(columns=cols, fill_value=0)
        for c in cols:  # align dtypes (categorical stays str)
            if not pd.api.types.is_numeric_dtype(Xtr[c]):
                Xte[c] = Xte[c].astype(str)
        rep.update({k: v for k, v in r1.items()})
        Xtr, ytr = dedup_and_resolve(Xtr, ytr, rep, prefix="train_")
        # classes merged on the training data must be merged on the test data as well
        if rep.get("train_merged_classes"):
            yte = yte.replace(rep["train_merged_classes"])
        Xtr, ytr = cap_per_class(Xtr, ytr, cfg.max_per_class, rep)
        strat = _stratify_key(ytr)
        i_tr, i_va = train_test_split(np.arange(len(ytr)), test_size=cfg.val_size,
                                      stratify=strat, random_state=DATA_SEED)
        out = dict(X_train=Xtr.iloc[i_tr].reset_index(drop=True), y_train=ytr.iloc[i_tr].reset_index(drop=True),
                   X_val=Xtr.iloc[i_va].reset_index(drop=True), y_val=ytr.iloc[i_va].reset_index(drop=True),
                   X_test=Xte, y_test=yte)
    else:
        df = _read(paths[0])
        X, y, r = raw_frame(df, spec) if raw_mode else clean_frame(df, spec, cfg.keep_ip)
        del df
        rep.update(r)
        if mode != "raw":
            X, y = dedup_and_resolve(X, y, rep)
        X, y = cap_per_class(X, y, cfg.max_per_class, rep)
        strat = _stratify_key(y)
        idx = np.arange(len(y))
        i_tmp, i_te = train_test_split(idx, test_size=cfg.test_size, stratify=strat, random_state=DATA_SEED)
        rel_val = cfg.val_size / (1 - cfg.test_size)
        i_tr, i_va = train_test_split(i_tmp, test_size=rel_val, stratify=strat.iloc[i_tmp],
                                      random_state=DATA_SEED)
        take = lambda ii: (X.iloc[ii].reset_index(drop=True), y.iloc[ii].reset_index(drop=True))
        (Xtr, ytr), (Xva, yva), (Xte, yte) = take(i_tr), take(i_va), take(i_te)
        out = dict(X_train=Xtr, y_train=ytr, X_val=Xva, y_val=yva, X_test=Xte, y_test=yte)

    return _finish(out, rep, mode)


def _finish(out, rep, mode):
    if mode == "noradio":
        radio = [c for c in out["X_train"].columns if c.startswith(RADIO_PREFIXES)]
        rep["radio_columns_removed"] = radio
        for p in ("train", "val", "test"):
            out[f"X_{p}"] = out[f"X_{p}"].drop(columns=radio)
        rep["n_features_after_cleaning"] = int(out["X_train"].shape[1])
    for part in ("train", "val", "test"):
        rep[f"class_distribution_{part}"] = out[f"y_{part}"].value_counts().to_dict()
        rep[f"n_{part}"] = int(len(out[f"y_{part}"]))
    out["report"] = rep
    return out


def task_labels(data, task, min_class_samples=20):
    """Build integer targets for 'binary' or 'multi'. Returns
    (masks per split, y per split, class_names, normal_idx)."""
    ytr, yva, yte = data["y_train"], data["y_val"], data["y_test"]
    if task == "binary":
        f = lambda s: (s != "Normal").astype(int).to_numpy()
        m = [np.ones(len(s), bool) for s in (ytr, yva, yte)]
        return m, [f(ytr), f(yva), f(yte)], ["Normal", "Attack"], 0
    counts = ytr.value_counts()
    full = pd.concat([ytr, yva, yte]).value_counts()
    classes = [c for c in full.index if full[c] >= min_class_samples and counts.get(c, 0) >= 2]
    classes = sorted(classes, key=lambda c: (c != "Normal", c))
    cmap = {c: i for i, c in enumerate(classes)}
    m = [s.isin(classes).to_numpy() for s in (ytr, yva, yte)]
    ys = [s[mm].map(cmap).to_numpy() for s, mm in zip((ytr, yva, yte), m)]
    normal_idx = cmap.get("Normal", -1)
    return m, ys, classes, normal_idx


def save_report(rep, path):
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        return str(o)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False, default=conv)


import numpy as np
import pandas as pd


class TabularPreprocessor:
    """signed-log1p + standardisation for numeric columns; one-hot for low-cardinality
    categoricals and frequency encoding for high-cardinality ones. Unknown
    categories at test time map to all-zeros / frequency 0."""

    def __init__(self, onehot_max=32, clip=8.0):
        self.onehot_max = onehot_max
        self.clip = clip

    @staticmethod
    def _slog(v):
        return np.sign(v) * np.log1p(np.abs(v))

    def fit(self, df):
        self.num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        self.cat_cols = [c for c in df.columns if c not in self.num_cols]
        v = self._slog(df[self.num_cols].to_numpy(np.float64))
        std = v.std(0)
        keep = std > 1e-9
        self.num_cols = [c for c, k in zip(self.num_cols, keep) if k]
        self.mean, self.std = v.mean(0)[keep], std[keep]
        self.onehot, self.freq = {}, {}
        for c in self.cat_cols:
            vc = df[c].astype(str).value_counts()
            if len(vc) <= self.onehot_max:
                self.onehot[c] = list(vc.index)
            else:
                self.freq[c] = (vc / len(df)).to_dict()
        names = list(self.num_cols)
        for c, cats in self.onehot.items():
            names += [f"{c}={k}" for k in cats]
        names += [f"{c}_freq" for c in self.freq]
        self.feature_names = names
        return self

    def transform(self, df):
        parts = []
        if self.num_cols:
            v = self._slog(df[self.num_cols].to_numpy(np.float64))
            v = np.clip((v - self.mean) / self.std, -self.clip, self.clip)
            parts.append(v)
        for c, cats in self.onehot.items():
            s = df[c].astype(str).to_numpy()
            parts.append(np.stack([(s == k) for k in cats], 1).astype(np.float64))
        for c, fm in self.freq.items():
            f = df[c].astype(str).map(fm).fillna(0.0).to_numpy()[:, None]
            parts.append(f * 10.0)
        X = np.concatenate(parts, 1) if parts else np.zeros((len(df), 0))
        return np.nan_to_num(X).astype(np.float32)


import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================== building blocks
class FeatureTokenizer(nn.Module):
    """Maps every scalar feature x_j to its own d-dim token: t_j = x_j * W_j + b_j.
    Turns a tabular row into a sequence of F tokens, so that convolution,
    recurrence and attention operate on *feature tokens*, and the attention
    weights are directly interpretable as feature importances."""

    def __init__(self, n_features, d):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_features, d) * d ** -0.5)
        self.bias = nn.Parameter(torch.randn(n_features, d) * d ** -0.5)

    def forward(self, x):                       # [B,F] -> [B,F,d]
        return x.unsqueeze(-1) * self.weight + self.bias


class PLEncoder(nn.Module):
    """Piecewise-linear encoding of numeric features (Gorishniy et al., NeurIPS 2022).
    Bin edges = training-set quantiles. Lets a neural network represent the sharp
    thresholds that make tree models strong on network-traffic features."""

    def __init__(self, n_features, n_bins=48):
        super().__init__()
        self.n_bins = n_bins
        self.register_buffer("lo", torch.zeros(n_features, n_bins))
        self.register_buffer("width", torch.ones(n_features, n_bins))

    def fit(self, X, max_rows=200_000, seed=0):
        import numpy as np
        if len(X) > max_rows:
            X = X[np.random.RandomState(seed).choice(len(X), max_rows, replace=False)]
        lo = np.full((X.shape[1], self.n_bins), 1e9, dtype=np.float32)
        wd = np.ones((X.shape[1], self.n_bins), dtype=np.float32)
        qs = np.linspace(0, 1, self.n_bins + 1)
        for j in range(X.shape[1]):
            e = np.unique(np.quantile(X[:, j], qs).astype(np.float32))
            if len(e) < 2:
                e = np.array([e[0], e[0] + 1.0], dtype=np.float32)
            k = len(e) - 1
            lo[j, :k], wd[j, :k] = e[:-1], np.maximum(np.diff(e), 1e-6)
        self.lo.copy_(torch.from_numpy(lo))
        self.width.copy_(torch.from_numpy(wd))

    def forward(self, x):                       # [B,F] -> [B,F,T]
        return ((x.unsqueeze(-1) - self.lo) / self.width).clamp(0.0, 1.0)


class PLETokenizer(nn.Module):
    def __init__(self, n_features, d, n_bins=48):
        super().__init__()
        self.enc = PLEncoder(n_features, n_bins)
        self.weight = nn.Parameter(torch.randn(n_features, n_bins, d) * n_bins ** -0.5)
        self.bias = nn.Parameter(torch.zeros(n_features, d))

    def forward(self, x):                       # [B,F] -> [B,F,d]
        return torch.einsum("bft,ftd->bfd", self.enc(x), self.weight) + self.bias


class SqueezeExcite(nn.Module):
    def __init__(self, c, r=4):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(c, max(c // r, 4)), nn.GELU(),
                                nn.Linear(max(c // r, 4), c), nn.Sigmoid())

    def forward(self, x):                       # [B,C,L]
        return x * self.fc(x.mean(-1)).unsqueeze(-1)


class MultiScaleConvBlock(nn.Module):
    """Parallel 1-D convolutions (k = 3, 5, 7) -> 1x1 fusion -> SE -> residual."""

    def __init__(self, c_in, c_out, kernels=(3, 5, 7), dropout=0.1):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(nn.Conv1d(c_in, c_out, k, padding=k // 2), nn.BatchNorm1d(c_out), nn.GELU())
            for k in kernels])
        self.fuse = nn.Sequential(nn.Conv1d(c_out * len(kernels), c_out, 1), nn.BatchNorm1d(c_out))
        self.se = SqueezeExcite(c_out)
        self.res = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()
        self.act, self.drop = nn.GELU(), nn.Dropout(dropout)

    def forward(self, x):
        y = self.fuse(torch.cat([b(x) for b in self.branches], 1))
        return self.drop(self.act(self.se(y) + self.res(x)))


class AttentionPooling(nn.Module):
    """Additive (Bahdanau) attention over the sequence -> context vector + weights."""

    def __init__(self, d, h=None):
        super().__init__()
        h = h or d
        self.proj, self.v = nn.Linear(d, h), nn.Linear(h, 1, bias=False)

    def forward(self, s):                       # [B,L,d]
        a = torch.softmax(self.v(torch.tanh(self.proj(s))).squeeze(-1), dim=1)
        return (a.unsqueeze(-1) * s).sum(1), a


# ============================================================ proposed: v1
class HybridNetV1(nn.Module):
    """UAV-HybridNet v1 = the classic CNN + BiGRU + Attention design.
    Raw features are read as a 1-channel sequence."""

    def __init__(self, n_features, n_classes, dropout=0.3):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(1, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.MaxPool1d(2, ceil_mode=True), nn.Dropout(dropout))
        self.gru = nn.GRU(128, 64, batch_first=True, bidirectional=True)
        self.attn = AttentionPooling(128)
        self.head = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(128, n_classes))

    def forward(self, x, return_attn=False):
        h = self.cnn(x.unsqueeze(1)).transpose(1, 2)    # [B,L,128]
        h, _ = self.gru(h)
        ctx, a = self.attn(h)
        out = self.head(ctx)
        return (out, a) if return_attn else out


# ============================================================ proposed: v2
class UAVHybridNet(nn.Module):
    """UAV-HybridNet v2 (proposed).

    feature tokenizer -> multi-scale residual CNN with SE (local feature
    interactions) -> BiGRU (long-range dependencies across the token sequence)
    -> multi-head self-attention + additive attention pooling -> fused with a
    'wide' MLP branch on the raw features through a learned gate -> classifier.

    Each component can be switched off for the ablation study.
    """

    def __init__(self, n_features, n_classes, d_token=32, conv_channels=64, n_conv_blocks=2,
                 gru_hidden=64, gru_layers=1, n_heads=4, dropout=0.2,
                 use_tokenizer=True, use_cnn=True, use_gru=True, use_mhsa=True,
                 use_attn_pool=True, use_wide=True, numeric_encoding="linear", n_bins=48):
        super().__init__()
        self.ple = numeric_encoding == "ple"
        self.cfg = dict(use_tokenizer=use_tokenizer, use_cnn=use_cnn, use_gru=use_gru,
                        use_mhsa=use_mhsa, use_attn_pool=use_attn_pool, use_wide=use_wide)
        c = d_token if use_tokenizer else 1
        if use_tokenizer:
            self.tok = PLETokenizer(n_features, d_token, n_bins) if self.ple else FeatureTokenizer(n_features, d_token)
        else:
            self.tok = None

        self.cnn = None
        if use_cnn:
            blocks = [MultiScaleConvBlock(c, conv_channels, dropout=dropout * 0.5)]
            blocks += [MultiScaleConvBlock(conv_channels, conv_channels, dropout=dropout * 0.5)
                       for _ in range(n_conv_blocks - 1)]
            self.cnn = nn.Sequential(*blocks)
            c = conv_channels

        d = 2 * gru_hidden
        if use_gru:
            self.gru = nn.GRU(c, gru_hidden, num_layers=gru_layers, batch_first=True,
                              bidirectional=True, dropout=dropout if gru_layers > 1 else 0.0)
            self.proj = None
        else:
            self.gru, self.proj = None, nn.Linear(c, d)

        if use_mhsa:
            self.mhsa = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
            self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
        else:
            self.mhsa = None

        self.pool = AttentionPooling(d) if use_attn_pool else None
        deep_dim = 2 * d                                   # context (or mean) + max pooling

        if use_wide:
            if self.ple:   # wide branch = MLP on the piecewise-linear encoding (MLP-PLE)
                self.wide_enc = self.tok.enc if use_tokenizer else PLEncoder(n_features, n_bins)
                w_in = n_features * n_bins
            else:
                self.wide_enc, w_in = None, n_features
            self.wide = nn.Sequential(nn.Linear(w_in, 256), nn.GELU(), nn.Dropout(dropout),
                                      nn.Linear(256, 64), nn.GELU())
            fused = deep_dim + 64
            self.gate = nn.Sequential(nn.Linear(fused, fused), nn.Sigmoid())
        else:
            self.wide, self.gate, fused = None, None, deep_dim

        self.head = nn.Sequential(nn.LayerNorm(fused), nn.Linear(fused, 128), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(128, n_classes))

    def fit_bins(self, X):
        if self.ple:
            (self.tok.enc if self.tok is not None else self.wide_enc).fit(X)

    def forward(self, x, return_attn=False):
        h = self.tok(x) if self.tok is not None else x.unsqueeze(-1)       # [B,F,c]
        if self.cnn is not None:
            h = self.cnn(h.transpose(1, 2)).transpose(1, 2)
        h = self.gru(h)[0] if self.gru is not None else self.proj(h)       # [B,F,d]
        if self.mhsa is not None:
            a_out, _ = self.mhsa(h, h, h, need_weights=False)
            h = self.ln1(h + a_out)
            h = self.ln2(h + self.ffn(h))
        if self.pool is not None:
            ctx, att = self.pool(h)
        else:
            ctx, att = h.mean(1), None
        z = torch.cat([ctx, h.max(1).values], 1)
        if self.wide is not None:
            w_in = self.wide_enc(x).flatten(1) if self.wide_enc is not None else x
            z = torch.cat([z, self.wide(w_in)], 1)
            z = z * self.gate(z)
        out = self.head(z)
        return (out, att) if return_attn else out


# ================================================================ DL baselines
class DNN(nn.Module):
    def __init__(self, n_features, n_classes, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, n_classes))

    def forward(self, x):
        return self.net(x)


class CNN1D(nn.Module):
    def __init__(self, n_features, n_classes, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.MaxPool1d(2, ceil_mode=True),
            nn.Conv1d(128, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, n_classes))

    def forward(self, x):
        return self.net(x.unsqueeze(1))


class LSTMNet(nn.Module):
    def __init__(self, n_features, n_classes, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(1, 64, num_layers=2, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, n_classes))

    def forward(self, x):
        _, (h, _) = self.lstm(x.unsqueeze(-1))
        return self.head(h[-1])


class CNNLSTM(nn.Module):
    def __init__(self, n_features, n_classes, dropout=0.3):
        super().__init__()
        self.cnn = nn.Sequential(nn.Conv1d(1, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
                                 nn.MaxPool1d(2, ceil_mode=True))
        self.lstm = nn.LSTM(64, 64, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, n_classes))

    def forward(self, x):
        h = self.cnn(x.unsqueeze(1)).transpose(1, 2)
        _, (h, _) = self.lstm(h)
        return self.head(h[-1])


class TabTransformer(nn.Module):
    """FT-Transformer-style baseline: feature tokenizer + [CLS] + Transformer encoder."""

    def __init__(self, n_features, n_classes, d=32, layers=2, heads=4, dropout=0.2):
        super().__init__()
        self.tok = FeatureTokenizer(n_features, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, n_classes))

    def forward(self, x):
        t = self.tok(x)
        t = torch.cat([self.cls.expand(len(t), -1, -1), t], 1)
        return self.head(self.enc(t)[:, 0])


# ================================================================== registry
def _v2(**kw):
    return lambda nf, nc: UAVHybridNet(nf, nc, **kw)


DL_BASELINES = {
    "DNN": DNN,
    "CNN-1D": CNN1D,
    "LSTM": LSTMNet,
    "CNN-LSTM": CNNLSTM,
    "Transformer": TabTransformer,
}

PROPOSED = {
    "UAV-HybridNet-v1": (HybridNetV1, "ce"),
    "UAV-HybridNet-v2": (_v2(), "focal"),
    "UAV-HybridNet-v3": (_v2(numeric_encoding="ple"), "focal"),
}

_P = dict(numeric_encoding="ple")
ABLATIONS = {   # all relative to UAV-HybridNet-v3 (v2 itself = "w/o PLE")
    "Abl: w/o CNN": (_v2(use_cnn=False, **_P), "focal"),
    "Abl: w/o BiGRU": (_v2(use_gru=False, **_P), "focal"),
    "Abl: w/o MHSA": (_v2(use_mhsa=False, **_P), "focal"),
    "Abl: w/o attn-pooling": (_v2(use_attn_pool=False, **_P), "focal"),
    "Abl: w/o wide branch": (_v2(use_wide=False, **_P), "focal"),
    "Abl: CE loss (no focal)": (_v2(**_P), "ce"),
}


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


import time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.neighbors import KNeighborsClassifier

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None
try:
    from lightgbm import LGBMClassifier, early_stopping, log_evaluation
except ImportError:
    LGBMClassifier = None

ML_NAMES = ["LR", "DT", "RF", "ExtraTrees", "KNN", "XGBoost", "LightGBM"]


def _full_proba(model, X, n_classes):
    p = model.predict_proba(X)
    if p.shape[1] == n_classes:
        return p
    out = np.zeros((len(X), n_classes))
    out[:, model.classes_.astype(int)] = p
    return out


def fit_ml(name, Xtr, ytr, Xva, yva, n_classes, seed, cfg):
    """Returns (fitted model, train_time)."""
    nj = cfg.n_jobs
    t0 = time.time()
    if name == "LR":
        m = LogisticRegression(max_iter=300)
        m.fit(Xtr, ytr)
    elif name == "DT":
        m = DecisionTreeClassifier(random_state=seed)
        m.fit(Xtr, ytr)
    elif name == "RF":
        m = RandomForestClassifier(n_estimators=200, n_jobs=nj, random_state=seed)
        m.fit(Xtr, ytr)
    elif name == "ExtraTrees":
        m = ExtraTreesClassifier(n_estimators=200, n_jobs=nj, random_state=seed)
        m.fit(Xtr, ytr)
    elif name == "KNN":
        m = KNeighborsClassifier(n_neighbors=5, n_jobs=nj)
        if len(Xtr) > cfg.knn_max_train:
            idx = np.random.RandomState(seed).choice(len(Xtr), cfg.knn_max_train, replace=False)
            m.fit(Xtr[idx], ytr[idx])
        else:
            m.fit(Xtr, ytr)
    elif name == "XGBoost":
        if XGBClassifier is None:
            raise ImportError("xgboost not installed")
        m = XGBClassifier(n_estimators=600, max_depth=8, learning_rate=0.1, subsample=0.9,
                          colsample_bytree=0.9, tree_method="hist", n_jobs=nj, random_state=seed,
                          early_stopping_rounds=30,
                          eval_metric="logloss" if n_classes == 2 else "mlogloss")
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    elif name == "LightGBM":
        if LGBMClassifier is None:
            raise ImportError("lightgbm not installed")
        m = LGBMClassifier(n_estimators=1000, learning_rate=0.05, num_leaves=63, subsample=0.9,
                           subsample_freq=1, colsample_bytree=0.9, n_jobs=nj, random_state=seed,
                           verbose=-1)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)],
              callbacks=[early_stopping(30, verbose=False), log_evaluation(0)])
    else:
        raise ValueError(name)
    return m, time.time() - t0


def predict_ml(model, X, n_classes):
    return _full_proba(model, X, n_classes)


import time
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score


def get_device(pref="auto"):
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def class_weights(y, n_classes):
    """Inverse square-root frequency, normalised to mean 1 (milder than 1/freq)."""
    cnt = np.bincount(y, minlength=n_classes).astype(float)
    w = 1.0 / np.sqrt(np.maximum(cnt, 1))
    return torch.tensor(w / w.mean(), dtype=torch.float32)


class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("w", weight if weight is not None else None)

    def forward(self, logits, y):
        logp = F.log_softmax(logits.float(), 1)
        logp_t = logp.gather(1, y[:, None]).squeeze(1)
        p_t = logp_t.exp()
        loss = -((1 - p_t) ** self.gamma) * logp_t
        if self.w is not None:
            loss = loss * self.w[y]
        return loss.mean()


@torch.no_grad()
def predict_proba(model, X, device, batch=4096):
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(X[i:i + batch]).to(device)
        out.append(torch.softmax(model(xb).float(), 1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 1))


@torch.no_grad()
def attention_weights(model, X, device, batch=4096):
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(X[i:i + batch]).to(device)
        _, a = model(xb, return_attn=True)
        if a is None:
            return None
        out.append(a.float().cpu().numpy())
    return np.concatenate(out)


def train_model(model, Xtr, ytr, Xva, yva, n_classes, cfg, seed, loss="ce", log=print):
    device = get_device(cfg.device)
    set_seed(seed)
    if hasattr(model, "fit_bins"):
        model.fit_bins(Xtr)
    model = model.to(device)
    w = class_weights(ytr, n_classes).to(device)
    crit = FocalLoss(w, gamma=2.0) if loss == "focal" else nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)
    crit = crit.to(device)

    g = torch.Generator().manual_seed(seed)
    dl = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.int64))),
                    batch_size=cfg.batch_size, shuffle=True, drop_last=len(Xtr) > cfg.batch_size,
                    generator=g, num_workers=0)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = max(1, len(dl)) * cfg.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=steps, pct_start=0.15)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best, best_f1, bad, hist = None, -1.0, 0, []
    t0 = time.time()
    for ep in range(cfg.epochs):
        model.train()
        tot, n = 0.0, 0
        for xb, yb in dl:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                out = model(xb)
            l = crit(out.float(), yb)
            scaler.scale(l).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += l.item() * len(xb)
            n += len(xb)
        pv = predict_proba(model, Xva, device)
        f1 = f1_score(yva, pv.argmax(1), average="macro", zero_division=0)
        vloss = float(-np.mean(np.log(pv[np.arange(len(yva)), yva] + 1e-9)))
        hist.append(dict(epoch=ep + 1, train_loss=tot / max(n, 1), val_loss=vloss, val_f1_macro=f1,
                         val_acc=float((pv.argmax(1) == yva).mean())))
        if f1 > best_f1 + 1e-5:
            best_f1, best, bad = f1, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
        if bad >= cfg.patience:
            break
    train_time = time.time() - t0
    if best is not None:
        model.load_state_dict(best)
    log(f"      epochs={len(hist)} best_val_f1={best_f1:.4f} time={train_time:.1f}s")
    return model, hist, train_time


import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, matthews_corrcoef,
                             cohen_kappa_score, roc_auc_score, confusion_matrix, roc_curve,
                             classification_report)


def compute_metrics(y, proba, n_classes, normal_idx=0):
    pred = proba.argmax(1)
    m = {"accuracy": accuracy_score(y, pred)}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y, pred, average=avg, zero_division=0)
        m[f"precision_{avg}"], m[f"recall_{avg}"], m[f"f1_{avg}"] = p, r, f
    m["mcc"] = matthews_corrcoef(y, pred)
    m["kappa"] = cohen_kappa_score(y, pred)
    try:
        if n_classes == 2:
            m["roc_auc"] = roc_auc_score(y, proba[:, 1])
        else:
            pr = proba / np.clip(proba.sum(1, keepdims=True), 1e-12, None)
            m["roc_auc"] = roc_auc_score(y, pr, multi_class="ovr", average="macro",
                                         labels=list(range(n_classes)))
    except ValueError:
        m["roc_auc"] = np.nan
    if normal_idx is not None and normal_idx >= 0:
        att_t, att_p = y != normal_idx, pred != normal_idx
        m["detection_rate"] = (att_t & att_p).sum() / max(att_t.sum(), 1)       # attack recall
        m["false_alarm_rate"] = (~att_t & att_p).sum() / max((~att_t).sum(), 1)  # normal -> attack
    return {k: float(v) for k, v in m.items()}


def per_class_report(y, proba, class_names):
    rep = classification_report(y, proba.argmax(1), labels=list(range(len(class_names))),
                                target_names=class_names, output_dict=True, zero_division=0)
    return pd.DataFrame(rep).T


def plot_confusion(y, proba, class_names, path, title):
    cm = confusion_matrix(y, proba.argmax(1), labels=list(range(len(class_names))))
    cmn = cm / np.clip(cm.sum(1, keepdims=True), 1, None)
    n = len(class_names)
    fig, ax = plt.subplots(figsize=(max(4, 0.7 * n + 2), max(3.5, 0.6 * n + 1.5)))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n)), ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{cmn[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=6,
                    color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted"), ax.set_ylabel("True"), ax.set_title(title, fontsize=9)
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_roc(curves, path, title):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    for name, (y, s) in curves.items():
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y, s):.4f})", lw=1.2)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate"), ax.set_ylabel("True positive rate")
    ax.set_title(title, fontsize=9), ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_history(hist, path, title):
    h = pd.DataFrame(hist)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
    ax[0].plot(h.epoch, h.train_loss, label="train"), ax[0].plot(h.epoch, h.val_loss, label="val")
    ax[0].set_title("Loss"), ax[0].legend()
    ax[1].plot(h.epoch, h.val_f1_macro, label="val macro-F1"), ax[1].plot(h.epoch, h.val_acc, label="val acc")
    ax[1].set_title("Validation"), ax[1].legend()
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_attention(att_df, path, title, top=20):
    s = att_df.mean(axis=1).sort_values(ascending=True).tail(top)
    fig, ax = plt.subplots(figsize=(6, 0.28 * len(s) + 1.2))
    ax.barh(s.index, s.values, color="#3b6ea5")
    ax.set_xlabel("mean attention weight"), ax.set_title(title, fontsize=9)
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


import os
import glob
import argparse
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
import matplotlib.pyplot as plt

MAIN_METRICS = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted", "mcc",
                "roc_auc", "detection_rate", "false_alarm_rate"]
SELECTED = "UAV-HybridNet (selected)"


def _safe(s):
    import re
    return re.sub(r"[^A-Za-z0-9_.+-]+", "_", s).strip("_")


def load_all(out):
    files = glob.glob(os.path.join(out, "**", "results*.csv"), recursive=True)
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def md_table(df):
    """Markdown table without the optional 'tabulate' dependency."""
    cols = list(df.columns)
    fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def mean_std_table(df, metrics):
    g = df.groupby(["dataset", "task", "group", "model"], sort=False)
    mean, std, n = g[metrics].mean(), g[metrics].std().fillna(0), g.size().rename("n_seeds")
    out = mean.copy().astype(object)
    for c in metrics:
        out[c] = [f"{m * 100:.2f} ± {s * 100:.2f}" if np.isfinite(m) else "-" for m, s in zip(mean[c], std[c])]
    extra = g[["train_time_s", "infer_ms_per_1k", "n_params"]].mean()
    return pd.concat([out, extra.round(2), n], axis=1).reset_index(), mean.reset_index()


def mcnemar(y, p1, p2):
    a, b = p1 == y, p2 == y
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    if n01 + n10 == 0:
        return 1.0, n01, n10
    if n01 + n10 < 25:
        p = stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue
    else:
        chi = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
        p = stats.chi2.sf(chi, 1)
    return float(p), n01, n10


def significance(out, df):
    rows = []
    for (ds, task), sub in df[df.model == SELECTED].groupby(["dataset", "task"]):
        seed = sorted(sub.seed.unique())[0]
        sel_variant = sub[sub.seed == seed].selected_variant.iloc[0]
        sd = os.path.join(out, _safe(ds), task, f"seed{seed}")
        fp = os.path.join(sd, f"pred_{_safe(sel_variant)}.npz")
        if not os.path.exists(fp):
            continue
        ref = np.load(fp)
        for m in df[(df.dataset == ds) & (df.task == task) &
                    df.group.isin(["ML baseline", "DL baseline"])].model.unique():
            f2 = os.path.join(sd, f"pred_{_safe(m)}.npz")
            if not os.path.exists(f2):
                continue
            o = np.load(f2)
            p, n01, n10 = mcnemar(ref["y_true"], ref["y_pred"], o["y_pred"])
            rows.append(dict(dataset=ds, task=task, seed=seed, proposed=sel_variant, baseline=m,
                             proposed_right_baseline_wrong=n01, baseline_right_proposed_wrong=n10,
                             p_value=p, significant_0_05=p < 0.05,
                             winner=("proposed" if n01 > n10 else "baseline") if p < 0.05 else "tie"))
    return pd.DataFrame(rows)


def friedman_ranks(mean_df, metric="f1_macro"):
    keep = mean_df[mean_df.group.isin(["ML baseline", "DL baseline"]) | (mean_df.model == SELECTED)]
    piv = keep.pivot_table(index=["dataset", "task"], columns="model", values=metric).dropna(axis=1)
    if piv.shape[0] < 2 or piv.shape[1] < 3:
        return None, None
    ranks = piv.rank(axis=1, ascending=False).mean().sort_values()
    stat, p = stats.friedmanchisquare(*[piv[c].values for c in piv.columns])
    return ranks, (stat, p, piv.shape[0])


def to_latex(tbl, cols, caption, label):
    lines = [r"\begin{table*}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
             "Model & " + " & ".join(c.replace("_", " ") for c in cols) + r" \\", r"\midrule"]
    for _, r in tbl.iterrows():
        name = r["model"].replace("&", r"\&")
        if r["model"] == SELECTED:
            name = r"\textbf{" + name + "}"
        lines.append(name + " & " + " & ".join(str(r[c]).replace("±", r"$\pm$") for c in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    return "\n".join(lines)


def build_report(out, log=print):
    df = load_all(out)
    if df.empty:
        log("no results yet")
        return
    rd = os.path.join(out, "paper_tables")
    os.makedirs(rd, exist_ok=True)
    df.to_csv(os.path.join(rd, "all_runs_raw.csv"), index=False)
    metrics = [m for m in MAIN_METRICS if m in df.columns]
    tbl, mean_df = mean_std_table(df, metrics)
    tbl.to_csv(os.path.join(rd, "main_results_mean_std.csv"), index=False)

    tex, md = [], []
    for (ds, task), t in tbl.groupby(["dataset", "task"], sort=False):
        main = t[t.group != "Ablation"]
        abl = t[(t.group == "Ablation") | t.model.isin(["UAV-HybridNet-v3", "UAV-HybridNet-v2"])]
        cols = metrics + ["train_time_s", "infer_ms_per_1k"]
        tex.append(to_latex(main, cols, f"{ds} -- {task} classification (mean $\\pm$ std over seeds, %)",
                            f"tab:{_safe(ds)}_{task}"))
        md.append(f"\n## {ds} — {task}\n\n" + md_table(main[["model", "group"] + cols + ["n_seeds"]]))
        if len(abl) > 1:
            tex.append(to_latex(abl, ["accuracy", "f1_macro", "mcc"], f"Ablation of UAV-HybridNet-v3 on {ds} ({task})",
                                f"tab:abl_{_safe(ds)}_{task}"))
            md.append(f"\n### Ablation — {ds} — {task}\n\n" +
                      md_table(abl[["model", "accuracy", "f1_macro", "mcc", "n_params"]]))
    with open(os.path.join(rd, "tables.tex"), "w", encoding="utf-8") as f:
        f.write("\n\n".join(tex))

    # selection transparency
    sel = df[df.model == SELECTED][["dataset", "task", "seed", "selected_variant", "val_f1_macro", "f1_macro"]]
    sel.to_csv(os.path.join(rd, "selected_variant_per_run.csv"), index=False)

    # proposed vs best baseline (best chosen by mean VALIDATION F1)
    cmp_rows = []
    for (ds, task), g in mean_df.groupby(["dataset", "task"]):
        base = g[g.group.isin(["ML baseline", "DL baseline"])]
        vmeans = df[(df.dataset == ds) & (df.task == task)].groupby("model").val_f1_macro.mean()
        if base.empty or SELECTED not in set(g.model):
            continue
        bb = max(base.model, key=lambda m: vmeans.get(m, -1))
        p = g[g.model == SELECTED].iloc[0]
        b = g[g.model == bb].iloc[0]
        best_test = base.loc[base.f1_macro.idxmax()]
        cmp_rows.append(dict(dataset=ds, task=task, proposed_f1_macro=p.f1_macro, best_baseline_by_val=bb,
                             baseline_f1_macro=b.f1_macro, delta_pp=100 * (p.f1_macro - b.f1_macro),
                             strongest_baseline_on_test=best_test.model,
                             strongest_baseline_test_f1=best_test.f1_macro,
                             proposed_is_best=p.f1_macro >= base.f1_macro.max() - 1e-12))
    cmp = pd.DataFrame(cmp_rows)
    cmp.to_csv(os.path.join(rd, "proposed_vs_best_baseline.csv"), index=False)

    sig = significance(out, df)
    if not sig.empty:
        sig.to_csv(os.path.join(rd, "mcnemar_tests.csv"), index=False)

    ranks, fr = friedman_ranks(mean_df)
    if ranks is not None:
        ranks.rename("average_rank").to_csv(os.path.join(rd, "friedman_average_ranks.csv"))
        md.append(f"\n## Friedman test over {fr[2]} dataset-task pairs (macro-F1)\n\n"
                  f"chi2 = {fr[0]:.3f}, p = {fr[1]:.4g}\n\n" + md_table(ranks.rename("average_rank").reset_index()))
        _plot_ranks(ranks, os.path.join(rd, "average_ranks.png"))

    if not cmp.empty:
        md.insert(0, "# Proposed vs best baseline (macro-F1, test)\n\n" + md_table(cmp))
    with open(os.path.join(rd, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    _plot_f1_bars(mean_df, rd)
    log(f"\n[report] tables and figures written to {rd}")
    if not cmp.empty:
        log(cmp[["dataset", "task", "proposed_f1_macro", "best_baseline_by_val", "baseline_f1_macro",
                 "delta_pp", "proposed_is_best"]].to_string(index=False))


def _plot_ranks(ranks, path):
    fig, ax = plt.subplots(figsize=(6, 0.3 * len(ranks) + 1))
    colors = ["#c0392b" if m == SELECTED else "#7f8c8d" for m in ranks.index]
    ax.barh(ranks.index[::-1], ranks.values[::-1], color=colors[::-1])
    ax.set_xlabel("average rank (lower is better)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _plot_f1_bars(mean_df, rd):
    for task, g in mean_df[mean_df.group != "Ablation"].groupby("task"):
        piv = g.pivot_table(index="model", columns="dataset", values="f1_macro")
        if piv.empty:
            continue
        ax = (piv * 100).plot.bar(figsize=(max(7, 0.5 * len(piv) * max(1, piv.shape[1]) / 2), 4), width=0.8)
        ax.set_ylabel("macro-F1 (%)"), ax.set_title(f"{task} classification")
        lo = np.nanmin(piv.values) * 100
        ax.set_ylim(max(0, lo - 5), 100.5)
        ax.legend(fontsize=7)
        plt.xticks(rotation=60, ha="right", fontsize=7)
        plt.tight_layout()
        plt.savefig(os.path.join(rd, f"f1_macro_{task}.png"), dpi=200)
        plt.close()


V1, V2, V3, FUSION, SELECTED = ("UAV-HybridNet-v1", "UAV-HybridNet-v2", "UAV-HybridNet-v3",
                                "UAV-HybridNet+GBM", "UAV-HybridNet (selected)")


class Tee:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n")
        self.f.flush()


def show_saved_run(sd, log, files=("results.csv",), header="", names=None):
    """Print the stored results of a finished run (same format as live training).
    Nothing is re-trained: metrics, training time and the epoch history are read from disk."""
    dfs = [pd.read_csv(os.path.join(sd, f)) for f in files if os.path.exists(os.path.join(sd, f))]
    if not dfs:
        return
    df = pd.concat(dfs, ignore_index=True)
    if names is not None:
        df = df[df.model.isin(names)]
    stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(os.path.join(sd, files[0])))) \
        if os.path.exists(os.path.join(sd, files[0])) else ""
    log(f"  {header}(results of the completed run, {stamp})")
    for _, r in df.iterrows():
        h = os.path.join(sd, f"history_{safe(r.model)}.csv")
        if os.path.exists(h):
            hist = pd.read_csv(h)
            log(f"      epochs={len(hist)} best_val_f1={hist.val_f1_macro.max():.4f} time={r.train_time_s:.1f}s")
        val = f" | val F1m={r.val_f1_macro:.4f}" if "val_f1_macro" in r and pd.notna(r.val_f1_macro) else ""
        mcc = f" MCC={r.mcc:.4f}" if "mcc" in r and pd.notna(r.mcc) else ""
        log(f"    {r.model:28s} test acc={r.accuracy:.4f} F1m={r.f1_macro:.4f}{mcc}{val} | {r.train_time_s:.1f}s")


def safe(s):
    return re.sub(r"[^A-Za-z0-9_.+-]+", "_", s).strip("_")


def model_lists(sel):
    ml, dl, prop = list(ML_NAMES), list(DL_BASELINES), list(PROPOSED)
    if "all" in sel:
        return ml, dl, prop
    out_ml, out_dl, out_p = [], [], []
    for s in sel:
        if s == "ml":
            out_ml += ml
        elif s == "dl":
            out_dl += dl
        elif s == "proposed":
            out_p += prop
        elif s in ml:
            out_ml.append(s)
        elif s in dl:
            out_dl.append(s)
        elif s in prop:
            out_p.append(s)
        else:
            raise SystemExit(f"unknown model {s}")
    return out_ml, out_dl, out_p


def run_task(ds, task, data, cfg, a, ds_dir, ml_names, dl_names, prop_names, log):
    masks, (ytr, yva, yte), classes, normal_idx = task_labels(data, task, cfg.min_class_samples)
    nc = len(classes)
    if nc < 2:
        log(f"!! {ds}/{task}: fewer than 2 classes, skipped")
        return
    Xtr_df, Xva_df, Xte_df = (data[f"X_{p}"][m] for p, m in zip(("train", "val", "test"), masks))
    pre = TabularPreprocessor(cfg.onehot_max).fit(Xtr_df)
    Xtr, Xva, Xte = pre.transform(Xtr_df), pre.transform(Xva_df), pre.transform(Xte_df)
    fnames = pre.feature_names
    nf = Xtr.shape[1]
    task_dir = os.path.join(ds_dir, task)
    os.makedirs(task_dir, exist_ok=True)
    pd.Series(fnames).to_csv(os.path.join(task_dir, "model_input_features.csv"), index=False, header=["feature"])
    log(f"\n=== {ds} | {task} | classes={nc} {classes} | features={nf} | "
        f"train={len(ytr)} val={len(yva)} test={len(yte)}")

    for si, seed in enumerate(cfg.seeds):
        sd = os.path.join(task_dir, f"seed{seed}")
        if os.path.exists(os.path.join(sd, "results.csv")) and not a.overwrite:
            show_saved_run(sd, log, header=f"--- seed {seed} --- ")
            continue
        os.makedirs(sd, exist_ok=True)
        log(f"  --- seed {seed} ---")
        rows, P_val, P_test, models_v2 = [], {}, {}, {}

        def record(name, group, pva, pte, train_time, infer_time, n_params=None, hist=None):
            mv = compute_metrics(yva, pva, nc, normal_idx)
            mt = compute_metrics(yte, pte, nc, normal_idx)
            row = dict(dataset=ds, task=task, seed=seed, model=name, group=group,
                       n_params=n_params, train_time_s=round(train_time, 2),
                       infer_ms_per_1k=round(1000 * infer_time / max(len(yte), 1) * 1000, 3),
                       val_f1_macro=mv["f1_macro"], val_accuracy=mv["accuracy"], **mt)
            rows.append(row)
            P_val[name], P_test[name] = pva, pte
            np.savez_compressed(os.path.join(sd, f"pred_{safe(name)}.npz"), y_true=yte.astype(np.int16),
                                y_pred=pte.argmax(1).astype(np.int16),
                                score=(pte[:, 1] if nc == 2 else pte.max(1)).astype(np.float32))
            per_class_report(yte, pte, classes).to_csv(os.path.join(sd, f"perclass_{safe(name)}.csv"))
            if hist:
                pd.DataFrame(hist).to_csv(os.path.join(sd, f"history_{safe(name)}.csv"), index=False)
            log(f"    {name:28s} test acc={mt['accuracy']:.4f} F1m={mt['f1_macro']:.4f} "
                f"MCC={mt['mcc']:.4f} | val F1m={mv['f1_macro']:.4f} | {train_time:.1f}s")

        # ------------------------------------------------ classical ML baselines
        for name in ml_names:
            try:
                m, tt = fit_ml(name, Xtr, ytr, Xva, yva, nc, seed, cfg)
                t1 = time.time()
                pte = predict_ml(m, Xte, nc)
                it = time.time() - t1
                record(name, "ML baseline", predict_ml(m, Xva, nc), pte, tt, it)
            except Exception as e:  # keep going if one baseline fails
                log(f"    !! {name} failed: {e}")

        # ------------------------------------------------ DL models
        def run_dl(name, builder, loss, group):
            set_seed(seed)
            model = builder(nf, nc)
            log(f"    training {name} ({count_params(model):,} params, loss={loss})")
            model, hist, tt = train_model(model, Xtr, ytr, Xva, yva, nc, cfg, seed, loss=loss, log=log)
            dev = get_device(cfg.device)
            t1 = time.time()
            pte = predict_proba(model, Xte, dev)
            it = time.time() - t1
            record(name, group, predict_proba(model, Xva, dev), pte, tt, it, count_params(model), hist)
            if name.startswith("UAV-HybridNet"):          # keep weights for later analysis (XAI)
                torch.save(model.state_dict(), os.path.join(sd, safe(name) + ".pt"))
            return model, hist

        for name in dl_names:
            run_dl(name, DL_BASELINES[name], "ce", "DL baseline")

        hist_store = {}
        for name in prop_names:
            builder, loss = PROPOSED[name]
            models_v2[name], hist_store[name] = run_dl(name, builder, loss, "Proposed")
            plot_history(hist_store[name], os.path.join(sd, f"curves_{safe(name)}.png"), f"{ds} | {task} | {name}")

        # ------------------------------------------------ fusion: best deep variant + best tree ensemble
        tree_cands = [n for n in ("LightGBM", "XGBoost", "RF", "ExtraTrees") if n in P_val]
        deep_cands = [n for n in (V3, V2) if n in P_val]
        if deep_cands and tree_cands:
            vf1 = lambda n: f1_score(yva, P_val[n].argmax(1), average="macro")
            dn, gbm = max(deep_cands, key=vf1), max(tree_cands, key=vf1)
            best_w, best_f = 1.0, -1
            # w >= 0.5 keeps the deep model dominant
            for w in np.linspace(1.0, 0.5, 11):
                f = f1_score(yva, (w * P_val[dn] + (1 - w) * P_val[gbm]).argmax(1), average="macro")
                if f > best_f + 1e-6:
                    best_w, best_f = w, f
            tt = next(r["train_time_s"] for r in rows if r["model"] == dn) + \
                next(r["train_time_s"] for r in rows if r["model"] == gbm)
            fuse = lambda p1, p2: best_w * p1 + (1 - best_w) * p2
            record(FUSION, "Proposed", fuse(P_val[dn], P_val[gbm]), fuse(P_test[dn], P_test[gbm]), tt, 0.0)
            rows[-1]["fusion_partner"] = f"{dn} + {gbm}"
            rows[-1]["fusion_weight_dl"] = round(float(best_w), 2)

        # ------------------------------------------------ selection on VALIDATION only
        variants = [v for v in (V3, V2, V1, FUSION) if v in P_val]
        if variants:
            vf = {v: next(r["val_f1_macro"] for r in rows if r["model"] == v) for v in variants}
            chosen = max(variants, key=lambda v: (round(vf[v], 6), -variants.index(v)))
            src = next(r for r in rows if r["model"] == chosen)
            sel = dict(src, model=SELECTED, selected_variant=chosen)
            rows.append(sel)
            P_test[SELECTED] = P_test[chosen]
            base = [r for r in rows if r["group"] in ("ML baseline", "DL baseline")]
            if base:
                bb = max(base, key=lambda r: r["val_f1_macro"])
                log(f"    >> selected variant: {chosen} (val F1m={vf[chosen]:.4f}) vs best baseline "
                    f"{bb['model']} (val F1m={bb['val_f1_macro']:.4f}) | "
                    f"TEST F1m: {sel['f1_macro']:.4f} vs {bb['f1_macro']:.4f} -> "
                    f"{'PROPOSED WINS' if sel['f1_macro'] >= bb['f1_macro'] else 'baseline better'}")

        # ------------------------------------------------ ablation study
        if si < cfg.ablation_seeds and V3 in prop_names:
            for name, (builder, loss) in ABLATIONS.items():
                try:
                    run_dl(name, builder, loss, "Ablation")
                except Exception as e:
                    log(f"    !! {name} failed: {e}")

        # ------------------------------------------------ figures (first seed only)
        if si == 0:
            key = [m for m in (SELECTED, V3, V2, V1) if m in P_test]
            base = [r for r in rows if r["group"] in ("ML baseline", "DL baseline")]
            if base:
                key.append(max(base, key=lambda r: r["val_f1_macro"])["model"])
            for m in dict.fromkeys(key):
                plot_confusion(yte, P_test[m], classes, os.path.join(sd, f"cm_{safe(m)}.png"),
                               f"{ds} | {task} | {m}")
            if nc == 2:
                roc_models = [m for m in dict.fromkeys(key + ["RF", "XGBoost", "DNN"]) if m in P_test]
                plot_roc({m: (yte, P_test[m][:, 1]) for m in roc_models},
                         os.path.join(sd, "roc.png"), f"{ds} | binary ROC")
            att_model = next((m for m in (V3, V2) if m in models_v2), None)
            if att_model:
                dev = get_device(cfg.device)
                n = min(20000, len(Xte))
                att = attention_weights(models_v2[att_model], Xte[:n], dev)
                if att is not None and att.shape[1] == nf:
                    df = pd.DataFrame({c: att[yte[:n] == i].mean(0) if (yte[:n] == i).any() else np.nan
                                       for i, c in enumerate(classes)}, index=fnames)
                    df.to_csv(os.path.join(sd, "attention_feature_importance.csv"))
                    plot_attention(df, os.path.join(sd, "attention_top_features.png"),
                                   f"{ds} | {task} | {att_model} feature attention")

        pd.DataFrame(rows).to_csv(os.path.join(sd, "results.csv"), index=False)


def run_all(S):
    cfg = ExpConfig()
    if S["quick"]:
        cfg.max_per_class, cfg.epochs, cfg.seeds, cfg.patience = 3000, 5, [42], 3
    else:
        cfg.seeds, cfg.epochs, cfg.max_per_class = list(S["seeds"]), S["epochs"], S["max_per_class"]
    cfg.batch_size, cfg.device, cfg.keep_ip = S["batch_size"], S["device"], S["keep_ip"]
    cfg.ablation_seeds = S["ablation_seeds"]
    a = SimpleNamespace(**S)

    os.makedirs(a.out, exist_ok=True)
    log = Tee(os.path.join(a.out, "run_log.txt"))
    log("=" * 90)
    log(time.strftime("%Y-%m-%d %H:%M:%S"), "| device:", get_device(cfg.device))
    log("config:", json.dumps(cfg.to_dict()))
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(cfg.to_dict(), f, indent=2)

    a.root = resolve_root(a.root, log)
    found = find_files(a.root, S.get("paths", {}), log)
    datasets = list(SPECS) if "all" in a.datasets else a.datasets
    for ds in datasets:
        log(f"[files] {ds:18s} -> {found.get(ds, 'NOT FOUND')}")
    ml_names, dl_names, prop_names = model_lists(a.models)

    for ds in datasets:
        if ds not in found:
            log(f"!! skipping {ds}: file not found under {a.root} (add it to SETTINGS['paths'])")
            continue
        log("\n" + "#" * 90 + f"\n# DATASET {ds}\n" + "#" * 90)
        t0 = time.time()
        data = load_dataset(ds, found[ds], cfg)
        rep = data["report"]
        ds_dir = os.path.join(a.out, safe(ds))
        os.makedirs(ds_dir, exist_ok=True)
        save_report(rep, os.path.join(ds_dir, "data_report.json"))
        log(f"loaded in {time.time() - t0:.0f}s | train/val/test = {rep['n_train']}/{rep['n_val']}/{rep['n_test']}"
            f" | features = {rep['n_features_after_cleaning']}")
        for k in ("exact_duplicates_removed", "train_exact_duplicates_removed", "conflicting_rows_removed",
                  "train_conflicting_rows_removed", "merged_classes", "train_merged_classes"):
            if k in rep:
                log(f"  {k}: {rep[k]}")
        log(f"  dropped columns: {len(rep['dropped_columns'])}")
        for c, why in rep["dropped_columns"].items():
            log(f"     - {c}: {why}")
        log(f"  train classes: {rep['class_distribution_train']}")
        if a.profile_only:
            continue
        for task in a.tasks:
            run_task(ds, task, data, cfg, a, ds_dir, ml_names, dl_names, prop_names, log)
        del data
    if not a.profile_only:
        build_report(a.out, log=log)


import os
import json
import time
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score


import os
import time
import numpy as np
import pandas as pd

from sklearn.metrics import f1_score

XGB_SPACE = dict(max_depth=[4, 6, 8, 10, 12], learning_rate=[0.03, 0.05, 0.1, 0.2], subsample=[0.7, 0.85, 1.0],
                 colsample_bytree=[0.6, 0.8, 1.0], min_child_weight=[1, 3, 5], reg_lambda=[0.5, 1.0, 5.0])
LGB_SPACE = dict(num_leaves=[31, 63, 127, 255], learning_rate=[0.03, 0.05, 0.1], min_child_samples=[5, 20, 50],
                 subsample=[0.7, 0.85, 1.0], colsample_bytree=[0.6, 0.8, 1.0], reg_lambda=[0.0, 1.0, 5.0],
                 class_weight=[None, "balanced"])


def _sample(space, rng):
    return {k: v[rng.randint(len(v))] for k, v in space.items()}


def tune_tree(kind, Xtr, ytr, Xva, yva, nc, seed, trials, n_jobs):
    from lightgbm import early_stopping, log_evaluation
    rng = np.random.RandomState(seed)
    best, best_f1, t0 = None, -1, time.time()
    for _ in range(trials):
        if kind == "XGBoost":
            p = _sample(XGB_SPACE, rng)
            m = XGBClassifier(n_estimators=1500, tree_method="hist", n_jobs=n_jobs, random_state=seed,
                              early_stopping_rounds=40, eval_metric="logloss" if nc == 2 else "mlogloss", **p)
            m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        else:
            p = _sample(LGB_SPACE, rng)
            m = LGBMClassifier(n_estimators=3000, subsample_freq=1, n_jobs=n_jobs, random_state=seed, verbose=-1, **p)
            m.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[early_stopping(50, verbose=False), log_evaluation(0)])
        f = f1_score(yva, predict_ml(m, Xva, nc).argmax(1), average="macro")
        if f > best_f1:
            best, best_f1, best_p = m, f, p
    return best, best_p, time.time() - t0


def run_scopus_extras(S):
    cfg = ExpConfig()
    cfg.seeds, cfg.epochs, cfg.max_per_class = list(S["seeds"]), S["epochs"], S["max_per_class"]
    cfg.batch_size, cfg.device = S["batch_size"], S["device"]
    out = S["out"]
    log = Tee(os.path.join(out, "run_log.txt"))
    log("=" * 90)
    log(time.strftime("%Y-%m-%d %H:%M:%S"), "| SCOPUS EXTRAS | device:", get_device(cfg.device))
    root = resolve_root(S["root"], log)
    found = find_files(root, S.get("paths", {}), log)
    datasets = list(SPECS) if "all" in S["datasets"] else S["datasets"]
    for ds in datasets:
        if ds not in found:
            continue
        data = load_dataset(ds, found[ds], cfg)
        for task in S["tasks"]:
            masks, (ytr, yva, yte), classes, normal_idx = task_labels(data, task, cfg.min_class_samples)
            nc = len(classes)
            Xtr_df, Xva_df, Xte_df = (data[f"X_{p}"][m] for p, m in zip(("train", "val", "test"), masks))
            pre = TabularPreprocessor(cfg.onehot_max).fit(Xtr_df)
            Xtr, Xva, Xte = pre.transform(Xtr_df), pre.transform(Xva_df), pre.transform(Xte_df)
            nf = Xtr.shape[1]
            log(f"\n=== {ds} | {task} | features={nf}")
            for seed in cfg.seeds:
                sd = os.path.join(out, safe(ds), task, f"seed{seed}")
                os.makedirs(sd, exist_ok=True)
                fx = os.path.join(sd, "results_extra.csv")
                old = pd.read_csv(fx) if os.path.exists(fx) else pd.DataFrame(columns=["model"])
                done = set(old.model)
                main = os.path.join(sd, "results.csv")
                main_models = set(pd.read_csv(main).model) if os.path.exists(main) else set()
                rows = []
                if len(done):
                    show_saved_run(sd, log, files=("results_extra.csv",), header=f"seed {seed} ")

                def rec(name, group, pva, pte, tt, n_params=None, extra=None):
                    mt = compute_metrics(yte, pte, nc, normal_idx)
                    mv = compute_metrics(yva, pva, nc, normal_idx)
                    rows.append(dict(dataset=ds, task=task, seed=seed, model=name, group=group, n_params=n_params,
                                     train_time_s=round(tt, 2), val_f1_macro=mv["f1_macro"],
                                     val_accuracy=mv["accuracy"], **mt, **(extra or {})))
                    log(f"  seed {seed} {name:28s} test F1m={mt['f1_macro']:.4f} | val F1m={mv['f1_macro']:.4f}")

                if S.get("tune_trees"):
                    for kind in ("XGBoost", "LightGBM"):
                        name = f"{kind} (tuned)"
                        if name in done:
                            continue
                        m, p, tt = tune_tree(kind, Xtr, ytr, Xva, yva, nc, seed, S.get("tune_trials", 15), -1)
                        rec(name, "ML baseline", predict_ml(m, Xva, nc), predict_ml(m, Xte, nc), tt,
                            extra={"best_params": str(p)})
                if S.get("ablation"):
                    dev = get_device(cfg.device)
                    for name, (builder, loss) in ABLATIONS.items():
                        if name in done or name in main_models:
                            continue
                        set_seed(seed)
                        model = builder(nf, nc)
                        model, hist, tt = train_model(model, Xtr, ytr, Xva, yva, nc, cfg, seed, loss=loss,
                                                      log=lambda *a: None)
                        rec(name, "Ablation", predict_proba(model, Xva, dev), predict_proba(model, Xte, dev), tt,
                            count_params(model))
                if rows:
                    pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(fx, index=False)
    build_report(out, log=log)


import os
import json
import time
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.metrics import f1_score


XAI_SEED = 42
LEAK_DATASETS = ["ISOT-Drone", "NIDDS-Case1-UAV", "NIDDS-Case2-AP", "UAVIDS-2025"]


# ------------------------------------------------------------------ attribution
def integrated_gradients(model, X, target, device, steps=32, batch=256):
    """IG with an all-zero baseline (= training mean after standardisation)."""
    model.eval()
    out = []
    with torch.backends.cudnn.flags(enabled=False):   # RNN backward in eval mode
        for i in range(0, len(X), batch):
            x = torch.from_numpy(X[i:i + batch]).to(device)
            t = torch.from_numpy(target[i:i + batch].astype(np.int64)).to(device)
            total = torch.zeros_like(x)
            for s in range(1, steps + 1):
                xi = (x * (s / steps)).detach().requires_grad_(True)
                logit = model(xi).gather(1, t[:, None]).sum()
                g, = torch.autograd.grad(logit, xi)
                total += g
            out.append((x * total / steps).detach().cpu().numpy())
    return np.concatenate(out)


def tree_shap(lgbm, X, target, nc):
    """LightGBM native TreeSHAP; returns per-sample contributions to the target class."""
    c = lgbm.booster_.predict(X, pred_contrib=True)
    f = X.shape[1]
    if nc == 2:
        sv = c[:, :f]
        return np.where(target[:, None] == 1, sv, -sv)
    c = c.reshape(len(X), nc, f + 1)[:, :, :f]
    return c[np.arange(len(X)), target]


def deletion_curve(predict, X, y, ranking, ks):
    """Macro-F1 after setting the top-k ranked features to 0 (training mean)."""
    scores = []
    for k in ks:
        Xd = X.copy()
        if k:
            Xd[:, ranking[:k]] = 0.0
        scores.append(f1_score(y, predict(Xd).argmax(1), average="macro"))
    return np.array(scores)


def _stratified_sample(y, n, seed=0):
    rng = np.random.RandomState(seed)
    idx = []
    for c in np.unique(y):
        ii = np.where(y == c)[0]
        k = max(1, int(round(n * len(ii) / len(y))))
        idx.append(rng.choice(ii, min(k, len(ii)), replace=False))
    return np.sort(np.concatenate(idx))


# ------------------------------------------------------------------ main
def run_xai(S):
    cfg = ExpConfig()
    cfg.epochs, cfg.max_per_class, cfg.batch_size, cfg.device = S["epochs"], S["max_per_class"], S["batch_size"], S["device"]
    out = S["out"]
    xdir = os.path.join(out, "xai")
    os.makedirs(xdir, exist_ok=True)
    log = Tee(os.path.join(xdir, "xai_log.txt"))
    log("=" * 90)
    log(time.strftime("%Y-%m-%d %H:%M:%S"), "| XAI | device:", get_device(cfg.device))
    root = resolve_root(S["root"], log)
    found = find_files(root, S.get("paths", {}), log)
    datasets = list(SPECS) if "all" in S["datasets"] else S["datasets"]
    dev = get_device(cfg.device)
    summary, delete_rows = [], []

    for ds in datasets:
        if ds not in found:
            continue
        data = load_dataset(ds, found[ds], cfg)
        for task in S["tasks"]:
            masks, (ytr, yva, yte), classes, normal_idx = task_labels(data, task, cfg.min_class_samples)
            nc = len(classes)
            Xtr_df, Xva_df, Xte_df = (data[f"X_{p}"][m] for p, m in zip(("train", "val", "test"), masks))
            pre = TabularPreprocessor(cfg.onehot_max).fit(Xtr_df)
            Xtr, Xva, Xte = pre.transform(Xtr_df), pre.transform(Xva_df), pre.transform(Xte_df)
            fn = np.array(pre.feature_names)
            nf = Xtr.shape[1]
            td = os.path.join(xdir, safe(ds), task)
            os.makedirs(td, exist_ok=True)
            log(f"\n=== {ds} | {task} | features={nf} classes={nc}")

            # ---- models: load if saved, otherwise train once and save
            mpath = os.path.join(td, "uav_hybridnet_v3_seed42.pt")
            main_pt = os.path.join(out, safe(ds), task, f"seed{XAI_SEED}", "UAV-HybridNet-v3.pt")
            if not os.path.exists(mpath) and os.path.exists(main_pt):   # saved by the main run
                mpath = main_pt
            builder, loss = PROPOSED["UAV-HybridNet-v3"]
            set_seed(XAI_SEED)
            net = builder(nf, nc)
            if os.path.exists(mpath):
                net.fit_bins(Xtr)
                net.load_state_dict(torch.load(mpath, map_location="cpu"))
                net = net.to(dev)
                log("  UAV-HybridNet-v3 loaded from disk")
            else:
                log("  UAV-HybridNet-v3: weights not found -> training once (seed 42), then saved")
                net, _, tt = train_model(net, Xtr, ytr, Xva, yva, nc, cfg, XAI_SEED, loss=loss, log=log)
                torch.save(net.state_dict(), mpath)
            lpath = os.path.join(td, "lightgbm_seed42.txt")
            lgbm, _ = fit_ml("LightGBM", Xtr, ytr, Xva, yva, nc, XAI_SEED, cfg)   # seconds; deterministic
            lgbm.booster_.save_model(lpath)

            pred_net = lambda X: predict_proba(net, X, dev)
            pred_lgb = lambda X: predict_ml(lgbm, X, nc)
            f_net = f1_score(yte, pred_net(Xte).argmax(1), average="macro")
            f_lgb = f1_score(yte, pred_lgb(Xte).argmax(1), average="macro")
            ref = os.path.join(out, safe(ds), task, f"seed{XAI_SEED}", "results.csv")
            ref_net = ref_lgb = np.nan
            if os.path.exists(ref):
                r = pd.read_csv(ref).set_index("model")["f1_macro"]
                ref_net, ref_lgb = r.get("UAV-HybridNet-v3", np.nan), r.get("LightGBM", np.nan)
            log(f"  reproduction check (test macro-F1): v3 {f_net:.4f} (stored {ref_net:.4f}) | "
                f"LightGBM {f_lgb:.4f} (stored {ref_lgb:.4f})")

            # ---- explanation sample
            idx = _stratified_sample(yte, S.get("n_explain", 2000))
            Xs, ys = Xte[idx], yte[idx]
            tgt_net = pred_net(Xs).argmax(1)
            tgt_lgb = pred_lgb(Xs).argmax(1)
            ig = integrated_gradients(net, Xs, tgt_net, dev, steps=S.get("ig_steps", 32))
            att = attention_weights(net, Xs, dev)
            sh = tree_shap(lgbm, Xs, tgt_lgb, nc)
            imp = pd.DataFrame({"feature": fn,
                                "IG_UAV-HybridNet": np.abs(ig).mean(0),
                                "Attention_UAV-HybridNet": att.mean(0) if att is not None else np.nan,
                                "TreeSHAP_LightGBM": np.abs(sh).mean(0)})
            for c in imp.columns[1:]:
                imp[c] = imp[c] / imp[c].sum()
            imp.sort_values("IG_UAV-HybridNet", ascending=False).to_csv(os.path.join(td, "global_importance.csv"), index=False)

            # ---- agreement
            def agree(a, b, k=10):
                rho = spearmanr(imp[a], imp[b]).correlation
                ta = set(imp.nlargest(k, a).feature); tb = set(imp.nlargest(k, b).feature)
                return rho, len(ta & tb) / k
            r1, o1 = agree("IG_UAV-HybridNet", "Attention_UAV-HybridNet")
            r2, o2 = agree("IG_UAV-HybridNet", "TreeSHAP_LightGBM")
            r3, o3 = agree("Attention_UAV-HybridNet", "TreeSHAP_LightGBM")

            # ---- faithfulness (deletion curves)
            ks = sorted(set([0, 1, 2, 3, 5, 8, 10, 15, 20]) & set(range(0, min(nf, 20) + 1)))
            rank = {m: np.argsort(-imp[m].to_numpy()) for m in imp.columns[1:]}
            rng = np.random.RandomState(0)
            rand_net = np.mean([deletion_curve(pred_net, Xs, ys, rng.permutation(nf), ks) for _ in range(5)], 0)
            rand_lgb = np.mean([deletion_curve(pred_lgb, Xs, ys, rng.permutation(nf), ks) for _ in range(5)], 0)
            curves = {
                ("UAV-HybridNet", "IG"): deletion_curve(pred_net, Xs, ys, rank["IG_UAV-HybridNet"], ks),
                ("UAV-HybridNet", "Attention"): deletion_curve(pred_net, Xs, ys, rank["Attention_UAV-HybridNet"], ks),
                ("UAV-HybridNet", "TreeSHAP (LightGBM)"): deletion_curve(pred_net, Xs, ys, rank["TreeSHAP_LightGBM"], ks),
                ("UAV-HybridNet", "Random"): rand_net,
                ("LightGBM", "TreeSHAP"): deletion_curve(pred_lgb, Xs, ys, rank["TreeSHAP_LightGBM"], ks),
                ("LightGBM", "IG (UAV-HybridNet)"): deletion_curve(pred_lgb, Xs, ys, rank["IG_UAV-HybridNet"], ks),
                ("LightGBM", "Random"): rand_lgb,
            }
            for (mdl, meth), cv in curves.items():
                delete_rows.append(dict(dataset=ds, task=task, model=mdl, ranking=meth,
                                        auc=float(cv.mean()), f1_full=float(cv[0]), f1_after_top5=float(cv[ks.index(5)]) if 5 in ks else np.nan,
                                        **{f"k{k}": float(v) for k, v in zip(ks, cv)}))
            fig, axs = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
            for ax, mdl in zip(axs, ["UAV-HybridNet", "LightGBM"]):
                for (m2, meth), cv in curves.items():
                    if m2 == mdl:
                        ax.plot(ks, cv * 100, marker="o", ms=3, label=meth, ls="--" if meth == "Random" else "-")
                ax.set_title(mdl, fontsize=9); ax.set_xlabel("features removed (top-k)"); ax.grid(lw=0.3)
                ax.legend(fontsize=7)
            axs[0].set_ylabel("macro-F1 (%)")
            fig.suptitle(f"{ds} | {task}: deletion test", fontsize=9)
            plt.tight_layout(); plt.savefig(os.path.join(td, "deletion_curves.png"), dpi=200); plt.close()

            # ---- top features figure
            top = imp.nlargest(15, "IG_UAV-HybridNet")[::-1]
            fig, ax = plt.subplots(figsize=(6.5, 4.6))
            yy = np.arange(len(top)); w = 0.27
            for i, (c, col) in enumerate([("IG_UAV-HybridNet", "#1f4e79"), ("Attention_UAV-HybridNet", "#9dc3e6"), ("TreeSHAP_LightGBM", "#c55a11")]):
                ax.barh(yy + (i - 1) * w, top[c], w, color=col, label=c.replace("_", " "))
            ax.set_yticks(yy); ax.set_yticklabels(top.feature, fontsize=7); ax.set_xlabel("normalised importance")
            ax.legend(fontsize=7); ax.set_title(f"{ds} | {task}: top-15 features (by IG)", fontsize=9)
            plt.tight_layout(); plt.savefig(os.path.join(td, "top_features.png"), dpi=200); plt.close()

            # ---- per-class (multi)
            if nc > 2:
                yt_ig = integrated_gradients(net, Xs, ys, dev, steps=S.get("ig_steps", 32))
                pc = pd.DataFrame({cl: np.abs(yt_ig[ys == i]).mean(0) if (ys == i).any() else np.nan
                                   for i, cl in enumerate(classes)}, index=fn)
                pc.to_csv(os.path.join(td, "per_class_IG.csv"))
                topf = pc.mean(1).nlargest(12).index
                m = pc.loc[topf]; m = m / m.max(0)
                fig, ax = plt.subplots(figsize=(0.55 * nc + 3, 4.2))
                im = ax.imshow(m.values, cmap="viridis", aspect="auto")
                ax.set_xticks(range(nc)); ax.set_xticklabels(classes, rotation=40, ha="right", fontsize=7)
                ax.set_yticks(range(len(topf))); ax.set_yticklabels(topf, fontsize=7)
                plt.colorbar(im, fraction=0.04, label="relative |IG| (per class)")
                ax.set_title(f"{ds}: per-class attributions (UAV-HybridNet)", fontsize=9)
                plt.tight_layout(); plt.savefig(os.path.join(td, "per_class_heatmap.png"), dpi=200); plt.close()
                pc.apply(lambda c: ", ".join(c.nlargest(5).index)).rename("top5_features").to_csv(os.path.join(td, "per_class_top5.csv"))

            auc = {f"{a}|{b}": v["auc"] for a, b, v in [(r["model"], r["ranking"], r) for r in delete_rows if r["dataset"] == ds and r["task"] == task]}
            summary.append(dict(dataset=ds, task=task, f1_v3=f_net, f1_v3_stored=ref_net, f1_lgbm=f_lgb, f1_lgbm_stored=ref_lgb,
                                rho_IG_vs_attention=r1, top10_IG_vs_attention=o1,
                                rho_IG_vs_TreeSHAP=r2, top10_IG_vs_TreeSHAP=o2,
                                rho_attention_vs_TreeSHAP=r3, top10_attention_vs_TreeSHAP=o3, **auc))
            log(f"  agreement rho: IG~Att {r1:.2f}, IG~SHAP {r2:.2f}, Att~SHAP {r3:.2f} | "
                f"deletion AUC (v3): IG {auc.get('UAV-HybridNet|IG', np.nan):.3f} "
                f"Att {auc.get('UAV-HybridNet|Attention', np.nan):.3f} Random {auc.get('UAV-HybridNet|Random', np.nan):.3f}")
            pd.DataFrame(summary).to_csv(os.path.join(xdir, "xai_summary.csv"), index=False)
            pd.DataFrame(delete_rows).to_csv(os.path.join(xdir, "deletion_auc.csv"), index=False)

    # ---- leakage diagnosis with explanations (raw vs clean, LightGBM, fast)
    if S.get("leakage_xai", True):
        lcfg = ExpConfig(); lcfg.max_per_class = 20_000
        rows = []
        for ds in [d for d in LEAK_DATASETS if d in found and d in datasets]:
            clean_rep = load_dataset(ds, found[ds], lcfg)["report"]
            leaked = {c for c, why in clean_rep["dropped_columns"].items() if "constant" not in why}
            for cond in ("raw", "clean"):
                dd = load_dataset(ds, found[ds], lcfg, mode=cond)
                masks, (ytr, yva, yte), classes, _ = task_labels(dd, "multi", 20)
                Xtr_df, Xva_df, Xte_df = (dd[f"X_{p}"][m] for p, m in zip(("train", "val", "test"), masks))
                pre = TabularPreprocessor().fit(Xtr_df)
                Xtr, Xva, Xte = pre.transform(Xtr_df), pre.transform(Xva_df), pre.transform(Xte_df)
                m, _ = fit_ml("LightGBM", Xtr, ytr, Xva, yva, len(classes), XAI_SEED, lcfg)
                idx = _stratified_sample(yte, 2000)
                sh = tree_shap(m, Xte[idx], predict_ml(m, Xte[idx], len(classes)).argmax(1), len(classes))
                imp = pd.Series(np.abs(sh).mean(0), index=pre.feature_names)
                imp = imp / imp.sum()
                share = float(imp[[f for f in imp.index if f in leaked]].sum())
                for rnk, (f, v) in enumerate(imp.nlargest(10).items(), 1):
                    rows.append(dict(dataset=ds, condition=cond, rank=rnk, feature=f, importance=float(v),
                                     leaked_column=f in leaked, total_share_of_leaked_columns=share))
                log(f"  [leakage XAI] {ds} {cond}: share of SHAP mass on leaked columns = {share:.1%}; "
                    f"top-3 = {list(imp.nlargest(3).index)}")
        lt = pd.DataFrame(rows)
        lt.to_csv(os.path.join(xdir, "leakage_shap_raw_vs_clean.csv"), index=False)
        if len(lt):
            dss = lt.dataset.unique()
            fig, axs = plt.subplots(len(dss), 2, figsize=(9, 2.6 * len(dss)))
            axs = np.atleast_2d(axs)
            for i, ds in enumerate(dss):
                for j, cond in enumerate(("raw", "clean")):
                    s = lt[(lt.dataset == ds) & (lt.condition == cond)].sort_values("importance")
                    axs[i, j].barh(s.feature, s.importance, color=["#c00000" if l else "#5b9bd5" for l in s.leaked_column])
                    axs[i, j].set_title(f"{ds} | {cond}", fontsize=8); axs[i, j].tick_params(axis="y", labelsize=6)
            fig.suptitle("TreeSHAP top-10 features (red = column removed by the audit)", fontsize=9)
            plt.tight_layout(); plt.savefig(os.path.join(xdir, "leakage_shap_raw_vs_clean.png"), dpi=200); plt.close()
    log(f"\n[XAI] all outputs in {xdir}")


def show_xai_results(out):
    import IPython.display as ipd
    Image, Markdown, display = ipd.Image, ipd.Markdown, ipd.display
    pd.set_option("display.max_rows", 1000); pd.set_option("display.max_columns", 60)
    xd = os.path.join(out, "xai")
    for f, t in (("xai_summary.csv", "Reproduction check, agreement between methods, deletion AUC"),
                 ("deletion_auc.csv", "Deletion test (lower AUC = more faithful ranking)"),
                 ("leakage_shap_raw_vs_clean.csv", "TreeSHAP on raw vs cleaned data")):
        p = os.path.join(xd, f)
        if os.path.exists(p):
            display(Markdown(f"### {t}")); display(pd.read_csv(p))
    p = os.path.join(xd, "leakage_shap_raw_vs_clean.png")
    if os.path.exists(p):
        display(Image(p, width=800))


def show_results(out, figures=False):
    from IPython.display import Image, Markdown, display
    pd.set_option("display.max_rows", 1000); pd.set_option("display.max_columns", 60)
    rd = os.path.join(out, "paper_tables")
    p = os.path.join(rd, "proposed_vs_best_baseline.csv")
    if not os.path.exists(p):
        print("no results"); return
    display(Markdown("### Proposed vs best baseline (test macro-F1)")); display(pd.read_csv(p))
    display(Markdown("### All results (mean ± std, %)")); display(pd.read_csv(os.path.join(rd, "main_results_mean_std.csv")))
    for f in ("mcnemar_tests.csv", "friedman_average_ranks.csv", "selected_variant_per_run.csv"):
        if os.path.exists(os.path.join(rd, f)):
            display(Markdown(f"### {f}")); display(pd.read_csv(os.path.join(rd, f)))
    for f in ("f1_macro_binary.png", "f1_macro_multi.png", "average_ranks.png"):
        if os.path.exists(os.path.join(rd, f)):
            display(Image(os.path.join(rd, f), width=700))
    if figures:
        for f in sorted(glob.glob(os.path.join(out, "*", "*", "seed*", "cm_UAV-HybridNet_selected.png"))):
            display(Markdown(f"`{f}`")); display(Image(f, width=550))
    print("LaTeX tables:", os.path.join(rd, "tables.tex"))
