import numpy as np
import pandas as pd
from pathlib import Path
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import sys
import argparse
import seaborn as sns
import json
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import re 
from classes import ODESurvMultiple
from scipy.stats import norm

# deephit implementations of metrics
from metrics import c_index, weighted_c_index, CensoringProb
# pycox implementation
from metrics import concordance_td_pycox

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

import rpy2.robjects as ro
from rpy2.robjects import numpy2ri
from rpy2.robjects.conversion import localconverter
from rpy2.rinterface_lib import callbacks
callbacks.consolewrite_print = lambda x: None
callbacks.consolewrite_warnerror = lambda x: None
callbacks.consolewrite_print = sys.stdout.write
callbacks.consolewrite_warnerror = sys.stderr.write

def _scale_mixed(X_tr, X_te):
    # binary columns: values only {0,1}
    bin_mask = np.all((X_tr == 0) | (X_tr == 1), axis=0)

    Xs_tr = X_tr.astype(np.float32, copy=True)
    Xs_te = X_te.astype(np.float32, copy=True)

    scaler = StandardScaler()
    scaler.fit(X_tr[:, ~bin_mask])

    Xs_tr[:, ~bin_mask] = scaler.transform(X_tr[:, ~bin_mask]).astype(np.float32)
    Xs_te[:, ~bin_mask] = scaler.transform(X_te[:, ~bin_mask]).astype(np.float32)

    return Xs_tr, Xs_te, scaler, bin_mask

def load_manifest_times(data_dir: Path):
    man = json.loads((data_dir / "manifest.json").read_text())
    times = np.asarray(json.loads((data_dir / "times.json").read_text()), dtype=np.float32)
    return man, np.unique(np.sort(times))

def load_outer_fold(out_dir: Path, v: int, feature_cols):
    fold_dir = Path(out_dir, f"outer_{v}")
    tr = pd.read_parquet(fold_dir / "train.parquet")
    te = pd.read_parquet(fold_dir / "test.parquet")

    tr_idx = tr["row_id"].astype(str).to_numpy()
    te_idx = te["row_id"].astype(str).to_numpy()

    x_tr = tr[feature_cols].to_numpy(dtype=np.float32)
    x_te = te[feature_cols].to_numpy(dtype=np.float32)

    t_tr = tr["time"].to_numpy(dtype=np.float32)
    e_tr = tr["event"].astype(int).to_numpy()
    t_te = te["time"].to_numpy(dtype=np.float32)
    e_te = te["event"].astype(int).to_numpy()

    return dict(
        fold_dir=fold_dir, x_tr=x_tr, t_tr=t_tr, e_tr=e_tr, tr_idx=tr_idx,
        x_te=x_te, t_te=t_te, e_te=e_te, te_idx=te_idx, tr_df=tr, te_df=te
    )

def load_outer_fold(out_dir: Path, v: int, feature_cols, has_calibration: bool = False):
    fold_dir = Path(out_dir, f"outer_{v}")
    tr = pd.read_parquet(fold_dir / "train.parquet")
    te = pd.read_parquet(fold_dir / "test.parquet")

    tr_idx = tr["row_id"].astype(str).to_numpy()
    te_idx = te["row_id"].astype(str).to_numpy()

    x_tr = tr[feature_cols].to_numpy(dtype=np.float32)
    x_te = te[feature_cols].to_numpy(dtype=np.float32)

    t_tr = tr["time"].to_numpy(dtype=np.float32)
    e_tr = tr["event"].astype(int).to_numpy()
    t_te = te["time"].to_numpy(dtype=np.float32)
    e_te = te["event"].astype(int).to_numpy()

    out = dict(
        fold_dir=fold_dir,
        x_tr=x_tr, t_tr=t_tr, e_tr=e_tr, tr_idx=tr_idx,
        x_te=x_te, t_te=t_te, e_te=e_te, te_idx=te_idx,
        tr_df=tr, te_df=te
    )

    if has_calibration:
        cal_path = fold_dir / "calib.parquet"
        cal = pd.read_parquet(cal_path)

        cal_idx = cal["row_id"].astype(str).to_numpy()
        x_cal = cal[feature_cols].to_numpy(dtype=np.float32)
        t_cal = cal["time"].to_numpy(dtype=np.float32)
        e_cal = cal["event"].astype(int).to_numpy()

        out.update(
            x_cal=x_cal,
            t_cal=t_cal,
            e_cal=e_cal,
            cal_idx=cal_idx,
            cal_df=cal
        )

    return out
    
def build_inner_splits(fold_dir: Path, train_row_ids: np.ndarray):
    inner_dir = fold_dir / "inner"
    sub = sorted(p for p in inner_dir.glob("fold_*") if p.is_dir())
    if not sub:
        raise RuntimeError(f"No inner folds found in {inner_dir}")

    id2pos = {rid: i for i, rid in enumerate(train_row_ids)}
    splits = []
    for sd in sub:
        idx = json.loads((sd / "indices.json").read_text())
        tr = [id2pos[str(r)] for r in idx["train_row_id"]]
        va = [id2pos[str(r)] for r in idx["val_row_id"]]
        splits.append({"train": tr, "val": va})
    return splits

def build_store_paths(root: Path, dataset: str, model: str, v: int) -> Path:
    p = root / dataset / model / f"outer_{v}"
    p.mkdir(parents=True, exist_ok=True)
    return p

def _infer_feature_cols(man: dict, tr_df: pd.DataFrame):
    if "feature_cols" in man and isinstance(man["feature_cols"], list) and len(man["feature_cols"]) > 0:
        return man["feature_cols"]
    drop = {"row_id", "time", "event", "fold", "cause"}
    return [c for c in tr_df.columns if c not in drop]

def _count_risks(e: np.ndarray) -> int:
    labs = np.setdiff1d(np.unique(e), [0])
    return int(labs.size)

def _to_tensor(x, dtype):
    return torch.as_tensor(x, dtype=dtype, device=DEVICE)

def _make_loaders(x_tr, t_tr, e_tr, x_va=None, t_va=None, e_va=None, batch_size=128, shuffle_train=True):
    ds_tr = TensorDataset(_to_tensor(x_tr, torch.float32), _to_tensor(t_tr, torch.float32), _to_tensor(e_tr, torch.long))
    tr_loader = DataLoader(ds_tr, batch_size=batch_size, shuffle=shuffle_train, pin_memory=(DEVICE.type=="cuda"))
    if x_va is None:
        return tr_loader, None
    ds_va = TensorDataset(_to_tensor(x_va, torch.float32), _to_tensor(t_va, torch.float32), _to_tensor(e_va, torch.long))
    va_loader = DataLoader(ds_va, batch_size=batch_size, shuffle=False, pin_memory=(DEVICE.type=="cuda"))
    return tr_loader, va_loader

ro.r('source("../R/ibs_function.R")')
rg_ibs = ro.r['ibs_from_r']

def compute_ibs_from_r(t_va, e_va, cif_va_r, times_abs, causes):
    # to calculate the IBS from R in python for hyperparameter selection
    # not stright forward computation. 
    # we need though the same IBS as in R to do a fair comparison...

    # this might avoid extra copies
    cifF = np.asfortranarray(cif_va_r, dtype=np.float64)

    with localconverter(ro.default_converter +
                        numpy2ri.converter):
        r_out    = ro.conversion.py2rpy(cifF)
        r_times  = ro.conversion.py2rpy(times_abs.astype(np.float64))
        r_causes = ro.conversion.py2rpy(causes.astype(np.int32))
        r_e_va   = ro.conversion.py2rpy(e_va.astype(np.int32))
        r_t_va   = ro.conversion.py2rpy(t_va.astype(np.float64))

    res = rg_ibs(out = r_out, e_va = r_e_va, t_va = r_t_va, 
                    times = r_times, causes = r_causes, 
                    time_col = "time", status_col= "event", quiet = True, debug = True, log_file = "ibs_debug.log")
    
    if hasattr(res, "names") and res.names is not None and "ibs" in list(res.names):
        r_ibs_mat = res.rx2("ibs")
    else:
        r_ibs_mat = res 
    
    # convert R matrix -> numpy array
    with localconverter(ro.default_converter + numpy2ri.converter):
        ibs = ro.conversion.rpy2py(r_ibs_mat)

    return np.asarray(ibs, dtype=float)

# for memory we chunck
@torch.no_grad()
def _predict_cif_chunked(model, X_scaled, times_norm, t_chunk=64):
    N, T = X_scaled.shape[0], times_norm.shape[0]
    out = None
    X_t = _to_tensor(X_scaled, torch.float32)
    for j in range(0, T, t_chunk):
        j2 = min(j + t_chunk, T)
        t_chunk_t = _to_tensor(times_norm[j:j2], torch.float32)   # (t,)
        x_rep = X_t.repeat_interleave(j2 - j, dim=0)              # (N*(t), p)
        t_tile = t_chunk_t.repeat(N)                              # (N*(t),)
        cif_flat, _ = model.predict(x_rep, t_tile)                # (N*(t), K)
        if out is None:
            K = cif_flat.shape[1]
            out = np.empty((N, T, K), dtype=np.float32)
        out[:, j:j2, :] = cif_flat.view(N, j2 - j, out.shape[2]).cpu().numpy()
    return out


_RX_IMP = re.compile(r"^(train|test|val)_imp_(\d+)\.parquet$")

# to pick up if any multiple imputed datasets
# Returns list of (train_path, test_path) for k=1..m if *_imp_k exist,
# else returns [(train.parquet, test.parquet)].
def _split_pairs(dir_path: Path, train_base: str, test_base: str):
    tr1 = dir_path / f"{train_base}_imp_1.parquet"
    te1 = dir_path / f"{test_base}_imp_1.parquet"

    if tr1.exists() and te1.exists():
        ks = []
        for p in dir_path.glob(f"{train_base}_imp_*.parquet"):
            m = re.search(r"_imp_(\d+)\.parquet$", p.name)
            if m:
                ks.append(int(m.group(1)))
        ks = sorted(set(ks))
        if not ks or ks[0] != 1 or ks != list(range(1, max(ks) + 1)):
            raise ValueError(f"Bad imputation numbering in {dir_path} for {train_base}_imp_*.parquet")

        pairs = [(dir_path / f"{train_base}_imp_{k}.parquet",
                  dir_path / f"{test_base}_imp_{k}.parquet") for k in ks]

        for trp, tep in pairs:
            if not trp.exists() or not tep.exists():
                raise FileNotFoundError(f"Missing pair: {trp} / {tep}")
        return pairs

    # legacy
    trp = dir_path / f"{train_base}.parquet"
    tep = dir_path / f"{test_base}.parquet"
    if not trp.exists() or not tep.exists():
        raise FileNotFoundError(f"Missing split files in {dir_path}: {trp.name}, {tep.name}")
    return [(trp, tep)]

# Just as in R, we need to create a one hot encoding of categorixals if there is any
# and make an array
def remake_X(train_df: pd.DataFrame, new_df: pd.DataFrame, feature_cols: list[str]):
    tr = train_df[feature_cols].copy()
    nw = new_df[feature_cols].copy()

    cat_cols = tr.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    num_cols = [c for c in feature_cols if c not in cat_cols]

    # enforce train levels on new (R: factor(levels=levels(train)))
    for c in cat_cols:
        tr_c = tr[c].astype("string")
        nw_c = nw[c].astype("string")

        levels = sorted(tr_c.dropna().unique().tolist())

        unk = pd.Index(nw_c.dropna().unique()).difference(pd.Index(levels))
        if len(unk):
            raise ValueError(f"Unknown levels in '{c}': {unk.tolist()}")

        tr[c] = pd.Categorical(tr_c, categories=levels)
        nw[c] = pd.Categorical(nw_c, categories=levels)

    # numeric coercion
    for c in num_cols:
        tr[c] = pd.to_numeric(tr[c], errors="coerce")
        nw[c] = pd.to_numeric(nw[c], errors="coerce")

    # model.matrix like in R..
    X_tr = pd.get_dummies(tr, columns=cat_cols, drop_first=True, prefix_sep="")
    X_nw = pd.get_dummies(nw, columns=cat_cols, drop_first=True, prefix_sep="")

    # We need the same columns in train thatn in test, otherwise 
    # it can be a mismatch when test does not contain a specific dummy
    X_nw = X_nw.reindex(columns=X_tr.columns, fill_value=0.0)

    # Drop zero variance cols from train
    keep = X_tr.std(ddof=0) > 0
    X_tr = X_tr.loc[:, keep]
    X_nw = X_nw.loc[:, keep]

    # similar to make.names in R
    X_tr.columns = [re.sub(r"[^0-9A-Za-z_.]+", ".", str(c)) for c in X_tr.columns]
    X_nw.columns = X_tr.columns

    tr_id = train_df["row_id"].astype(str).to_numpy(copy=False)
    nw_id = new_df["row_id"].astype(str).to_numpy(copy=False)

    return X_tr.to_numpy(np.float32), X_nw.to_numpy(np.float32), tr_id, nw_id, list(X_tr.columns)

'''def _load_sets(df: pd.DataFrame, feature_cols: list[str]):
    df = df.copy()
    x = df[feature_cols].to_numpy(dtype=np.float32, copy=False)
    t = df["time"].to_numpy(dtype=np.float32, copy=False)
    e = df["event"].to_numpy(dtype=np.int64, copy=False)

    return x, t, e'''


'''def _load_pair(train_path: Path, test_path: Path, feature_cols: list[str]):
    tr_df = pd.read_parquet(train_path)
    te_df = pd.read_parquet(test_path)
    
    t_tr = tr_df["time"].to_numpy(dtype=np.float32, copy=False)
    e_tr = tr_df["event"].to_numpy(dtype=np.int64,   copy=False)
    t_te = te_df["time"].to_numpy(dtype=np.float32, copy=False)
    e_te = te_df["event"].to_numpy(dtype=np.int64,   copy=False)

    x_tr, x_te, tr_id, te_id, colnames = remake_X(tr_df, te_df, feature_cols)

    return {
        "x_tr": x_tr, "t_tr": t_tr, "e_tr": e_tr, "tr_id": tr_id,
        "x_te": x_te, "t_te": t_te, "e_te": e_te, "te_id": te_id, 
        "colnames": colnames
    }'''

def _load_pair(
    train_path: Path,
    test_path: Path,
    feature_cols: list[str],
    calib_path = None,
):
    tr_df = pd.read_parquet(train_path)
    te_df = pd.read_parquet(test_path)

    t_tr = tr_df["time"].to_numpy(dtype=np.float32, copy=False)
    e_tr = tr_df["event"].to_numpy(dtype=np.int64, copy=False)
    t_te = te_df["time"].to_numpy(dtype=np.float32, copy=False)
    e_te = te_df["event"].to_numpy(dtype=np.int64, copy=False)

    x_tr, x_te, tr_id, te_id, colnames = remake_X(tr_df, te_df, feature_cols)

    out = {
        "x_tr": x_tr, "t_tr": t_tr, "e_tr": e_tr, "tr_id": tr_id,
        "x_te": x_te, "t_te": t_te, "e_te": e_te, "te_id": te_id,
        "colnames": colnames,
    }

    if calib_path is not None:
        cal_df = pd.read_parquet(calib_path)

        t_cal = cal_df["time"].to_numpy(dtype=np.float32, copy=False)
        e_cal = cal_df["event"].to_numpy(dtype=np.int64, copy=False)

        _, x_cal, _, cal_id, _ = remake_X(tr_df, cal_df, feature_cols)

        out.update({
            "x_cal": x_cal,
            "t_cal": t_cal,
            "e_cal": e_cal,
            "cal_id": cal_id,
        })

    return out

def _inner_fold_dirs(outer_fold_dir: Path):
    inner_root = outer_fold_dir / "inner"
    if not inner_root.exists():
        return []
    return [p for p in sorted(inner_root.iterdir()) if p.is_dir() and p.name.startswith("fold_")]


def _export_predictions(out_dir, cif, te_idx, t_te, e_te, times_abs, causes, meta, cause_of_interest, split = "test"):
    N, T, K = cif.shape
 
    ii = np.repeat(np.arange(N), T * K)
    jj = np.tile(np.repeat(np.arange(T), K), N)

    if causes is None:
        kk = np.tile(np.arange(1, K + 1, dtype=int), N * T)
    else:
        causes = np.asarray(causes, dtype=int)
        if len(causes) != K:
            raise ValueError(f"len(causes)={len(causes)} must match K={K}")
        kk = np.tile(np.tile(causes, T), N)

    df_cif = pd.DataFrame({
        "row_id": te_idx[ii],
        "time":   times_abs[jj],
        "cause":  kk,
        "cif":    cif.reshape(-1),
    })

    df_out = pd.DataFrame({
        "row_id": te_idx,
        "time":   t_te.astype(float),
        "event":  e_te.astype(int),
    })

    '''out_dir.mkdir(parents=True, exist_ok=True)
    df_cif.to_parquet(out_dir / f"cif_cause_of_interest_{cause_of_interest}.parquet", index=False)
    df_out.to_parquet(out_dir / f"test_outcomes_cause_of_interest_{cause_of_interest}.parquet", index=False)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))'''

    split_tag = "" if split == "test" else f"_{split}"

    df_cif.to_parquet(
        out_dir / f"cif{split_tag}_cause_of_interest_{cause_of_interest}.parquet",
        index=False
    )
    df_out.to_parquet(
        out_dir / f"test_outcomes{split_tag}_cause_of_interest_{cause_of_interest}.parquet",
        index=False
    )

    meta_name = "meta.json" if split == "test" else f"meta{split_tag}.json"
    (out_dir / meta_name).write_text(json.dumps(meta, indent=2))


def perm_importance_delta_ibs(
    predict_cif_raw, 
    x_te_raw, t_te, e_te,
    times_abs, causes,
    cause_of_interest: int,
    seed: int,
    scale: bool,
    n_repeats: int = 5,
):
    x_te_raw = np.asarray(x_te_raw)
    t_te = np.asarray(t_te).reshape(-1)
    e_te = np.asarray(e_te).reshape(-1)
    times_abs = np.asarray(times_abs, float)
    causes = np.asarray(causes, int)

    n, p = x_te_raw.shape
    rng = np.random.default_rng(int(seed))

    # baseline
    cif0 = np.asarray(predict_cif_raw(x_te_raw, times_abs, scale), np.float32) 
    cif0_r = np.transpose(cif0, (0, 2, 1))

    ci = int(np.where(causes == int(cause_of_interest))[0][0])
    ibs0_all = compute_ibs_from_r(t_te, e_te, cif0_r, times_abs, causes)
    ibs0 = float(ibs0_all[ci, -1])

    imprt = np.zeros(p, dtype=float)

    for j in range(p):
        ibs_rep = []
        for _ in range(n_repeats):
            x_p = x_te_raw.copy()
            perm = rng.permutation(n)
            x_p[:, j] = x_p[perm, j]

            cifp = np.asarray(predict_cif_raw(x_p, times_abs, scale), np.float32)
            cifp_r = np.transpose(cifp, (0, 2, 1)) 

            ibsp_all = compute_ibs_from_r(t_te, e_te, cifp_r, times_abs, causes)
            ibsp = float(ibsp_all[ci, -1])
            ibs_rep.append(ibsp)

        imprt[j] = float(np.mean(ibs_rep) - ibs0)

    return imprt, ibs0

def _export_cifshap_t(
    out_dir,
    *,
    shap_values,
    expected_values,
    shap_values_all_imp,
    expected_values_all_imp,
    times_abs,
    cause_of_interest,
    te_id,
    feature_names,
    pooled,
    meta,
):
    np.savez_compressed(
        # used for the constrains check
        #out_dir / f"cifshap_t_{cause_of_interest}.npz",
        out_dir / "cifshap_t.npz",
        shap_values=np.asarray(shap_values, dtype=np.float32), 
        expected_values=np.asarray(expected_values, dtype=np.float32), 
        shap_values_all_imp = np.asarray(shap_values_all_imp, dtype=np.float32),
        expected_values_all_imp = np.asarray(shap_values_all_imp, dtype=np.float32),
        times_abs=np.asarray(times_abs, dtype=np.float32),
        te_id=np.asarray(te_id),
        feature_names=np.asarray(feature_names, dtype=object),
        cause_of_interest=np.asarray([int(cause_of_interest)], dtype=np.int32),
    )

    mean_abs = np.mean(np.abs(shap_values), axis=0)   # (P, T)
    integrated = np.trapz(mean_abs, x=np.asarray(times_abs, float), axis=1)

    payload = {
        "method": "kernel_cifshap_t",
        "cause_of_interest": int(cause_of_interest),
        "pooled": bool(pooled),
        "feature_names": list(feature_names),
        "integrated_importance": integrated.tolist(),
        "meta": meta,
    }
    # used for the constrains check
    #(out_dir / f"cifshap_t_summary_{cause_of_interest}.json").write_text(json.dumps(payload, indent=2))
    (out_dir / "cifshap_t_summary.json").write_text(json.dumps(payload, indent=2))


############# Related with metrics

# R functions translated into R to be able to evaluate python metrics in python 
def score_from_cifs_weighted(
    out,
    train_df,
    test_df,
    times,
    causes,
    time_col="time",
    status_col="event",
    cause_of_interest=None,
    eval_times=None,
    compute_brier=True,
):

    if cause_of_interest is None:
        cause_of_interest = causes[0]

    cause_idx = list(causes).index(cause_of_interest)

    if eval_times is None:
        eval_times = times

    # training data for censoring KM
    T_train = train_df[time_col].to_numpy(dtype=float)
    Y_train = (train_df[status_col].to_numpy() != 0).astype(int)  # 1=any event, 0=censored

    # test data
    T_test_full = test_df[time_col].to_numpy(dtype=float)
    status_test = test_df[status_col].to_numpy()

    ## very important 
    Y_test_ctd = (status_test == cause_of_interest).astype(int)
    
    c_deephit = {}
    brier_res = {} if compute_brier else None

    for t in eval_times:
        # index of closest prediction time <= t
        time_idx = np.searchsorted(times, t, side="right") - 1
         # no predictions before t
        if time_idx < 0:
            continue 

        # cause-specific risk prediction P(T <= t, cause=c)
        pred = out[:, cause_idx, time_idx]

        # C-index from deephit (it is a simpler version of naive Wolbers)
        # it missing the "B" that accounts for competing risks
        # the only reason for calling it competing risks here is that 
        # the cif is for cause 1 (and not another cause)...
        c_val = weighted_c_index(
            T_train=T_train,
            Y_train=Y_train,
            Prediction=pred,
            T_test=T_test_full,
            Y_test=Y_test_ctd,
            Time=t,
        )
        c_deephit[float(t)] = c_val

    ## Antolini's from pycox
    cif_cause = out[:, cause_idx, :].T
    cif_cause = np.ascontiguousarray(cif_cause, dtype=float)

    # index of closest prediction time <= T_i
    cif_idx = np.searchsorted(times, T_test_full, side="right") - 1
    cif_idx = np.clip(cif_idx, 0, len(times) - 1).astype(np.int64)

    ctd_antolini = concordance_td_pycox(
        durations=T_test_full.astype(float),
        events=Y_test_ctd.astype(np.int32),
        cif=cif_cause,
        cif_idx=cif_idx,
        cause_of_interest=cause_of_interest, 
        method = "adj_antolini"

    )

    out_dict = {
        "c_deephit": c_deephit, # horizon-wise weighted_c_index
        "ctd_antolini": ctd_antolini  # single Antolini-style Ctd for this cause
    }

    return out_dict

def score_ctd_cindex(
    cif,
    durations,
    events,
    times,
    causes,
    cause_of_interest,
    method="adj_antolini",
):
    cif = np.asarray(cif, dtype=float)
    durations = np.asarray(durations, dtype=float)
    events = np.asarray(events)
    times = np.asarray(times, dtype=float)
    causes = np.asarray(causes, dtype=int)

    n, T, K = cif.shape

    cause_idx = int(np.where(causes == int(cause_of_interest))[0][0])
    events_cause = (events == int(cause_of_interest)).astype(np.int32)

    cif_cause = np.ascontiguousarray(cif[:, :, cause_idx].T, dtype=float)

    cif_idx = np.searchsorted(times, durations, side="right") - 1
    cif_idx = np.clip(cif_idx, 0, len(times) - 1).astype(np.int64)

    ctd_antolini = concordance_td_pycox(
            durations=durations,
            events=events_cause,
            cif=cif_cause,
            cif_idx=cif_idx,
            method=method,
            cause_of_interest=int(cause_of_interest))

    return ctd_antolini


def reconstruct_cif_array(df_cif, df_test, model, times, causes):
    n = df_test.shape[0]
    K = len(causes)
    Tm = len(times)

    cif_vec = df_cif["cif"].to_numpy()

    R_MODELS = ("RSF", "FGR", "csCPH", "FGRP")

    PYTHON_MODELS = (
        "DeSurv", "DeepHit",
        "DeepHit_fixed_ibs", "DeepHit_early_ibs", "DeepHit_early_loss", "DeepHit_fixed_loss",
        "DeSurv_fixed_ibs", "DeSurv_early_ibs", "DeSurv_early_loss", "DeSurv_fixed_loss"
    )

    if model in R_MODELS:
        return cif_vec.reshape((n, K, Tm), order="F")

    elif model in PYTHON_MODELS:
        row_index = pd.Categorical(
            df_cif["row_id"].astype(str),
            categories=df_test["row_id"].astype(str),
            ordered=True
        ).codes

        cause_index = pd.Categorical(
            df_cif["cause"].astype(int),
            categories=causes.astype(int),
            ordered=True
        ).codes

        time_index = pd.Categorical(
            df_cif["time"].astype(np.float64),
            categories=times.astype(np.float64),
            ordered=True
        ).codes

        out = np.full((n, K, Tm), np.nan, dtype=float)
        out[row_index, cause_index, time_index] = cif_vec
        return out

    else:
        raise ValueError(f"Unknown model: {model}")

def run_all_models(
    data_root="../BenchResults",
    dataset="METABRIC",
    dataset_imputed_from = "", 
    models=("FGR", "RSF", "DeSurv"),
    outer_folds=5,
    time_col="time",
    status_col="event",
    sample_curves = True, 
    seed = 34,
    cause_of_interest=1,
):
    base = Path(data_root) / dataset
    # if we have imputed data
    base_orig = Path(data_root) / dataset_imputed_from if dataset_imputed_from else ""
    results = {m: [None] * outer_folds for m in models}
    
    rng = np.random.default_rng(seed)

    perm_by_model = {m: [] for m in models}
    names_by_model = {}
    for model in models:
        for v in range(1, outer_folds + 1):
            fold_dir_model = base / model / f"outer_{v}"
            
            cif_path = fold_dir_model / f"cif_cause_of_interest_{cause_of_interest}.parquet"
            if not cif_path.exists():
                cif_path = fold_dir_model / f"cif_cause_of_interest_{cause_of_interest}_opt_ibs.parquet"
                #if not cif_path.exists():
                #    cif_path = fold_dir_model / f"cif.parquet"

            fold_dir_common =  base_orig / f"outer_{v}" if dataset_imputed_from else base / f"outer_{v}"
            test_path = fold_dir_common / "test.parquet"
            train_path = fold_dir_common / "train.parquet"

            df_cif = pq.read_table(cif_path).to_pandas()
            ## continue
            df_test = pq.read_table(test_path).to_pandas()
            df_train = pq.read_table(train_path).to_pandas()

            times = np.sort(df_cif["time"].unique())
            causes = np.sort(df_cif["cause"].unique())
            n = df_test.shape[0]
            K = len(causes)
            Tm = len(times)

            if model in ("RSF", "FGR", "csCPH", "FGRP"):
                # R model need an arrangement for correct cifs
                cif_vec = df_cif["cif"].to_numpy()
                # R uses column-major order so that we mimic this with order="F"
                out = cif_vec.reshape((n, K, Tm), order="F")

            elif model in ("DeSurv", "DeepHit","DeepHit_fixed_ibs", "DeepHit_early_ibs", 
                           "DeepHit_early_loss", "DeepHit_fixed_loss", "DeSurv_fixed_ibs", 
                           "DeSurv_early_ibs", "DeSurv_early_loss", "DeSurv_fixed_loss", 
                           "DeepHit_ibs_fixed", "DeepHit_loss_fixed", "DeepHit_ctd_fixed", 
                           "DeepHit_ibs_fixed","DeepHit_ibs_earlystop", "DeSurv_ibs_fixed",
                           "DeSurv_ibs_earlystop"):
                # we need to map because the way the df_test is saved in R
                row_index = pd.Categorical(
                    df_cif["row_id"].astype(str), categories=df_test["row_id"].astype(str), ordered=True
                ).codes
                cause_index = pd.Categorical(
                    df_cif["cause"].astype(int), categories=causes.astype(int), ordered=True
                ).codes
                time_index = pd.Categorical(
                    df_cif["time"].astype(np.float64), categories=times.astype(np.float64), ordered=True
                ).codes

                cif_vec = df_cif["cif"].to_numpy()
                out = np.empty((n, K, Tm), dtype=float)
                out[row_index, cause_index, time_index] = cif_vec
            else: 
                raise ValueError(f"Unknown model")
            
            #perm_path = fold_dir_model / "perm_importance.json"
            perm_path = fold_dir_model / "importance.json"
            if perm_path.exists():
                d = json.loads(perm_path.read_text())

                #imp = np.asarray(d["imp_pooled"], dtype=float)
                #err = np.asarray(d.get("imp_std_between_imp", np.zeros_like(imp)), dtype=float)

                imp = np.asarray(d["imprt_pooled"], dtype=float)
                err = np.asarray(d.get("imprt_std_between_imp", np.zeros_like(imp)), dtype=float)

                names = np.asarray([str(x) for x in d["colnames"]], dtype=object)

                # collect for across-fold plot
                perm_by_model[model].append(imp)
                names_by_model.setdefault(model, names)

                top_k = 10
                imp = np.asarray(imp)
                names = np.asarray(names)

                k = min(top_k, imp.size)
                idx = np.argsort(-imp)[:k]

                names_top = names[idx]
                imp_top   = imp[idx]
                order     = np.argsort(imp_top)

                y = np.arange(k)
                plot_kwargs = {}
                
                if err is not None:
                    err = np.asarray(err)
                    # accept only a vector aligned with imp (reject scalar array(nan))
                    if err.ndim == 1 and err.shape[0] == imp.shape[0] and np.isfinite(err).any():
                        err_top = err[idx]
                        plot_kwargs["xerr"] = err_top[order]

                #plt.figure(figsize=(10, max(4, 0.30 * k)))
                #plt.barh(y, imp_top[order], **plot_kwargs)
                #plt.yticks(y, names_top[order])
                #plt.xlabel("ΔIBS = mean(IBS_perm − IBS_base)  (higher = more important)")
                #plt.title(f"{model} permutation importance (ΔIBS) — fold {v}")
                #plt.grid(True, axis="x", alpha=0.3)
                #plt.tight_layout()
                #plt.show()

            ## plot random curvees
            if sample_curves:
                # choose cause label and its index
                if cause_of_interest is not None:
                    cause_label = cause_of_interest
                else:
                    cause_label = np.sort(causes)[0]

                cause_idx = list(causes).index(cause_label)

                # ids 
                ids = rng.choice(np.arange(n), size=min(50, n), replace=False)

                plt.figure(figsize=(7, 5))
                for i in ids:
                    plt.plot(times, out[i, cause_idx, :], alpha=0.5)

                plt.xlabel("time")
                plt.ylabel(f"CIF (cause {cause_label})")
                plt.title(f"{model} CIFs — fold {v} — cause {cause_label}")
                plt.ylim(0, 1)
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
                plt.show()


            # choose eval_times as all prediction times or a subset
            res_fold = score_from_cifs_weighted(
                out=out,
                train_df=df_train,
                test_df=df_test,
                times=times,
                causes=causes,
                time_col=time_col,
                status_col=status_col,
                cause_of_interest=cause_of_interest,
                eval_times=times, 
                compute_brier=True,
            )
            results[model][v - 1] = res_fold

        if len(perm_by_model[model]) > 0:
            M = np.stack(perm_by_model[model], axis=0)   # (n_folds, n_features)
            imp_mean = M.mean(axis=0)
            imp_std_folds = M.std(axis=0, ddof=1) if M.shape[0] > 1 else np.zeros_like(imp_mean)

            names = np.asarray(names_by_model[model], dtype=object)
            if names.shape[0] != imp_mean.shape[0]:
                names = np.asarray([f"x{j}" for j in range(imp_mean.shape[0])], dtype=object)

            top_k = 10
            k = min(top_k, imp_mean.size)

            idx = np.argsort(-imp_mean)[:k]

            names_top = names[idx]
            mean_top  = imp_mean[idx]
            err_top   = imp_std_folds[idx]

            order = np.argsort(mean_top)
            y = np.arange(k)

            fig, ax = plt.subplots(figsize=(7, 5), dpi=120)

            ax.barh(y, mean_top[order], xerr=err_top[order], color="0.3", 
                    edgecolor="0.1",
                    ecolor="0.1",)
            ax.set_yticks(y)
            ax.set_yticklabels(names_top[order])
            ax.set_xlabel("Mean ΔIBS across outer folds")
            ax.set_title(f"{model} permutation importance (mean ΔIBS) across folds")
            ax.grid(True, axis="x", alpha=0.3)

            fig.tight_layout()
            plt.show()

    return results

### equivalent to R function 
def summarize_out_of_sample(results, cause=1):

    rows = []

    for model, folds in results.items():
        for fold_idx, res_fold in enumerate(folds, start=1):
            for t, val in res_fold.get("c_deephit", {}).items():
                rows.append({
                    "model": model,
                    "fold": fold_idx,
                    "cause": cause,
                    "time": float(t),
                    "metric": "c_deephit",
                    "value": val,
                })

            ### Pycox Antolini does not evaluate at different times. 
            if "ctd_antolini" in res_fold:
                rows.append({
                    "model": model,
                    "fold": fold_idx,
                    "cause": cause,
                    "time": np.nan,
                    "metric": "ctd_antolini",
                    "value": float(res_fold["ctd_antolini"]),
                })

    df = pd.DataFrame(rows)

    df = df.groupby(
        ["model", "fold", "cause", "time", "metric"],
        as_index=False, 
        dropna=False,
    ).agg({"value": "first"})

    return df

### equivalent to R function 
def aggregate_out_of_sample(df, metric):

    d = df[df["metric"] == metric].copy()
    # only time for c_deephit
    use_time = ("time" in d.columns) and d["time"].notna().any()
    
    group_keys = ["model", "cause"]
    if use_time:
        group_keys.append("time")

    grouped = d.groupby(group_keys)["value"]

    summary = grouped.agg(
        mean="mean",
        median="median",
        sd="std",
        n="count"
    )

    # quantiles
    q = grouped.quantile([0.025, 0.975]).unstack(level=-1)
    summary["lwr"] = q[0.025]
    summary["upr"] = q[0.975]

    summary = summary.reset_index()
    return summary

### equivalent to R function 
def aggregate_all_metrics(df):
    out = {}
    for metric in ["c_deephit", "ctd_antolini"]:
        if metric in df.columns:
            out[metric] = aggregate_out_of_sample(df, metric)
    return out


################# more plots

### equivalent to R function 
def plot_out_of_sample(agg, metric="cidx", cause=None):
    df = agg.copy()
    if cause is not None:
        df = df[df["cause"] == cause]

    models = df["model"].unique()

    color_map = {
            "csCPH":   "#F8766D",
            "DeepHit": "#B79F00",
            "DeSurv":  "#00BA38",
            "FGR":     "#00BFC4",
            "FGRP":    "#619CFF",
            "RSF":     "#F564E3"}


    use_time = ("time" in df.columns) and df["time"].notna().any()

    fig, ax = plt.subplots()
    
    if use_time:
        for m in models:
            df_m = df[df["model"] == m].sort_values("time")
            color = color_map.get(m, None)
            ax.plot(df_m["time"], df_m["median"], label=m, color=color)
            ax.fill_between(df_m["time"], df_m["lwr"], df_m["upr"],
                            alpha=0.15, color=color)

        ax.set_xlabel("Time")
        ax.xaxis.set_major_locator(MultipleLocator(15))

    else:
        x = np.arange(len(models))
        for i, m in enumerate(models):
            df_m = df[df["model"] == m]
            row = df_m.iloc[0]
            y = row["median"]
            yerr = [[y - row["lwr"]], [row["upr"] - y]]
            color = color_map.get(m, None)

            ax.errorbar(
                x[i], y,
                yerr=yerr,
                fmt="o",
                color=color,
                capsize=4,
                label=m,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(models)
        ax.set_xlabel("Model")

    ax.set_ylabel(metric.upper())
    ax.set_yticks(np.arange(0.0, 1.01, 0.25))
    ax.set_ylim(0, 1)
    ax.legend(title="Model", ncol=2, frameon=True)
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.show()


'''def plot_shap_time(
    shap_files,
    top_n=10,
    ci_level=0.95,
    absolute_values=True,
    color_map=None
):
    zcrit = norm.ppf(1 - (1 - ci_level) / 2)

    rows = []

    for fold_idx, fpath in enumerate(shap_files, start=1):
        obj = np.load(fpath, allow_pickle=True)

        shap_values = obj["shap_values"]
        times = obj["times_abs"]
        feature_names = list(obj["feature_names"])

        if absolute_values:
            mean_vals = np.mean(np.abs(shap_values), axis=0)
        else:
            mean_vals = np.mean(shap_values, axis=0)

        for j, feat in enumerate(feature_names):
            for t_idx, t in enumerate(times):
                rows.append({
                    "fold": fold_idx,
                    "feature": feat,
                    "time": float(t),
                    "value": float(mean_vals[j, t_idx])
                })

    df = pd.DataFrame(rows)

    # rank features by integrated value
    rank_rows = []
    for (fold, feat), g in df.sort_values(["fold", "feature", "time"]).groupby(["fold", "feature"]):
        vals = g["value"].values
        tt = g["time"].values
        integ = vals[0] if len(vals) == 1 else np.trapezoid(vals, x=tt)
        rank_rows.append({"fold": fold, "feature": feat, "integrated": integ})

    rank_df = pd.DataFrame(rank_rows)

    rank = rank_df.groupby("feature")["integrated"].mean().reset_index()

    if absolute_values:
        rank = rank.sort_values("integrated", ascending=False)
    else:
        rank["abs"] = np.abs(rank["integrated"])
        rank = rank.sort_values("abs", ascending=False)

    keep = rank["feature"].head(top_n).tolist()

    plot_df = (
        df[df["feature"].isin(keep)]
        .groupby(["feature", "time"])
        .agg(
            mean=("value", "mean"),
            sd=("value", lambda x: np.std(x, ddof=1)),
            n=("value", "size")
        )
        .reset_index()
    )

    plot_df["se"] = plot_df["sd"] / np.sqrt(plot_df["n"])
    plot_df["lower"] = plot_df["mean"] - zcrit * plot_df["se"]
    plot_df["upper"] = plot_df["mean"] + zcrit * plot_df["se"]

    plt.figure(figsize=(10, 6))

    for feat in keep:
        sub = plot_df[plot_df["feature"] == feat].sort_values("time")
        col = None if color_map is None else color_map.get(feat)

        line = plt.plot(sub["time"], sub["mean"], label=feat, color=col)[0]
        fill_col = line.get_color()  # ensures CI uses the actual line color
        plt.fill_between(sub["time"], sub["lower"], sub["upper"], alpha=0.15, color=fill_col)

    if not absolute_values:
        plt.axhline(0, linestyle="--")

    plt.xlabel("Time")
    plt.ylabel("Mean |SHAP|" if absolute_values else "Mean SHAP")
    plt.title("SHAP across time")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.show()

    return plot_df, rank'''

from scipy import stats

### with stratification
'''def plot_shap_time(
    shap_files,
    top_n=10,
    ci_level=0.95,
    absolute_values=True,
    color_map=None,
    stratify=False,
    test_data_root=None,
):
    alpha = 1 - ci_level
    rows = []

    for fold, fpath in enumerate(shap_files, start=1):
        obj = np.load(fpath, allow_pickle=True)

        shap_values = obj["shap_values"] 
        times = obj["times_abs"]
        features = list(obj["feature_names"])

        if stratify:
            test_df = pd.read_parquet(Path(test_data_root) / f"outer_{fold}" / "test.parquet")
            event_map = dict(zip(test_df["row_id"].astype(str), test_df["event"]))
            ids = obj["te_id"].astype(str)
            strata = np.array([event_map[i] for i in ids])
        else:
            strata = np.repeat("all", shap_values.shape[0])

        for ev in np.unique(strata):
            idx = np.where(strata == ev)[0]
            vals = shap_values[idx]

            vals = np.abs(vals) if absolute_values else vals
            mean_vals = vals.mean(axis=0) 

            for j, feat in enumerate(features):
                for k, t in enumerate(times):
                    rows.append({
                        "fold": fold,
                        "event": ev,
                        "feature": feat,
                        "time": float(t),
                        "value": float(mean_vals[j, k]),
                    })

    df = pd.DataFrame(rows)

    rank = (
        df.groupby(["fold", "feature"])
        .apply(lambda g: np.trapezoid(g.sort_values("time")["value"],
                                      x=g.sort_values("time")["time"]))
        .reset_index(name="integrated")
    )

    rank = (
        rank.groupby("feature")["integrated"]
        .mean()
        .reset_index()
    )

    rank["rank_value"] = rank["integrated"].abs() if not absolute_values else rank["integrated"]
    rank = rank.sort_values("rank_value", ascending=False)

    keep = rank["feature"].head(top_n).tolist()

    group_cols = ["event", "feature", "time"] if stratify else ["feature", "time"]

    plot_df = (
        df[df["feature"].isin(keep)]
        .groupby(group_cols)["value"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"std": "sd", "count": "n"})
    )

    plot_df["se"] = plot_df["sd"] / np.sqrt(plot_df["n"])

    plot_df["tcrit"] = plot_df["n"].apply(
        lambda n: stats.t.ppf(1 - alpha / 2, df=n - 1) if n > 1 else np.nan
    )

    plot_df["lower"] = plot_df["mean"] - plot_df["tcrit"] * plot_df["se"]
    plot_df["upper"] = plot_df["mean"] + plot_df["tcrit"] * plot_df["se"]

    g = sns.FacetGrid(
        plot_df,
        col="event" if stratify else None,
        hue="feature",
        height=9,
        aspect=0.9,
        sharey=True,
        palette=color_map,
    )

    def draw(data, **kwargs):
        ax = plt.gca()

        for tt in data["time"].unique():
            ax.axvline(
                x=tt,
                linestyle="--",
                color="grey",
                linewidth=0.8,
                alpha=0.5
            )

        for feat, sub in data.groupby("feature"):
            sub = sub.sort_values("time")
            col = None if color_map is None else color_map.get(feat)
            line = ax.plot(sub["time"], sub["mean"], linewidth=2.5, label=feat, color=col)[0]

            ax.fill_between(
                sub["time"],
                sub["lower"],
                sub["upper"],
                alpha=0.15,
                color=line.get_color(),
            )

        if not absolute_values:
            ax.axhline(0, linestyle="--", color="black", linewidth=1,)

        ax.tick_params(axis="both", labelsize=22)
        ax.set_xlabel("Time",fontsize=19)
        tick_times = np.sort(data["time"].unique())
        ax.set_xticks(tick_times)
        #ax.set_xticklabels([f"{x:.1f}" for x in tick_times], rotation=45, ha="right")
        ax.set_xticklabels(
            [f"{x:.1f}" for x in tick_times],
            rotation=45,
            ha="right",
            fontsize=22,
        )
        ax.set_ylabel( "Mean |CifSHAP(t)|" if absolute_values else "Mean CifSHAP(t)", fontsize=18,)


    g.map_dataframe(draw)
    g.set_titles(col_template="Event {col_name:.0f}",size=20)

    g.add_legend()
    legend = g._legend

    if legend is not None:
        legend.set_title("")
        legend._loc = 6 
        legend.set_frame_on(False)
        for txt in legend.texts:
            clean = txt.get_text().replace("_", " ")
            txt.set_text(clean)
            txt.set_fontsize(16)

        for txt in legend.texts:
            txt.set_fontsize(16)

    legend.set_bbox_to_anchor((0.93, 0.5))
    g.fig.subplots_adjust(right=0.92)

    plt.show()

    return plot_df, rank'''

def plot_shap_time(
    shap_files,
    top_n=10,
    ci_level=0.95,
    absolute_values=True,
    color_map=None,
    stratify_by=None,
    test_data_root=None,
    stratum_labels=None,
):
    alpha = 1 - ci_level
    rows = []

    for fold, fpath in enumerate(shap_files, start=1):
        obj = np.load(fpath, allow_pickle=True)

        shap_values = obj["shap_values"]
        times = obj["times_abs"]
        features = list(obj["feature_names"])

        if stratify_by is None:
            strata = np.repeat("All", shap_values.shape[0])
        else:
            if test_data_root is None:
                raise ValueError("test_data_root is required when stratify_by is used.")

            test_df = pd.read_parquet(
                Path(test_data_root) / f"outer_{fold}" / "test.parquet"
            )

            if stratify_by not in test_df.columns:
                raise ValueError(f"'{stratify_by}' not found in test data.")

            value_map = dict(
                zip(
                    test_df["row_id"].astype(str),
                    test_df[stratify_by],
                )
            )

            ids = obj["te_id"].astype(str)
            strata = np.array([value_map[i] for i in ids])

        for stratum in pd.unique(strata):
            idx = np.where(strata == stratum)[0]
            vals = shap_values[idx]

            if absolute_values:
                vals = np.abs(vals)

            mean_vals = np.nanmean(vals, axis=0)

            for j, feature in enumerate(features):
                for k, time in enumerate(times):
                    rows.append({
                        "fold": fold,
                        "stratum": stratum,
                        "feature": feature,
                        "time": float(time),
                        "value": float(mean_vals[j, k]),
                    })

    df = pd.DataFrame(rows)

    rank = (
        df.groupby(["fold", "feature"])
        .apply(
            lambda x: np.trapezoid(
                x.sort_values("time")["value"],
                x=x.sort_values("time")["time"],
            )
        )
        .reset_index(name="integrated")
        .groupby("feature", as_index=False)["integrated"]
        .mean()
    )

    rank["rank_value"] = (
        rank["integrated"]
        if absolute_values
        else rank["integrated"].abs()
    )

    rank = rank.sort_values("rank_value", ascending=False)
    keep = rank["feature"].head(top_n).tolist()

    group_cols = (
        ["stratum", "feature", "time"]
        if stratify_by is not None
        else ["feature", "time"]
    )

    plot_df = (
        df[df["feature"].isin(keep)]
        .groupby(group_cols)["value"]
        .agg(mean="mean", sd="std", n="count")
        .reset_index()
    )

    plot_df["se"] = plot_df["sd"] / np.sqrt(plot_df["n"])
    plot_df["tcrit"] = plot_df["n"].apply(
        lambda n: stats.t.ppf(1 - alpha / 2, n - 1) if n > 1 else np.nan
    )
    plot_df["lower"] = plot_df["mean"] - plot_df["tcrit"] * plot_df["se"]
    plot_df["upper"] = plot_df["mean"] + plot_df["tcrit"] * plot_df["se"]

    g = sns.FacetGrid(
        plot_df,
        col="stratum" if stratify_by is not None else None,
        hue="feature",
        height=9,
        aspect=0.9,
        sharey=True,
        palette=color_map,
    )

    def draw(data, **kwargs):
        ax = plt.gca()
        tick_times = np.sort(data["time"].unique())

        for time in tick_times:
            ax.axvline(
                time,
                linestyle="--",
                color="grey",
                linewidth=0.8,
                alpha=0.5,
            )

        for feature, sub in data.groupby("feature"):
            sub = sub.sort_values("time")
            color = None if color_map is None else color_map.get(feature)

            line = ax.plot(
                sub["time"],
                sub["mean"],
                linewidth=2.5,
                label=feature,
                color=color,
            )[0]

            ax.fill_between(
                sub["time"],
                sub["lower"],
                sub["upper"],
                color=line.get_color(),
                alpha=0.15,
            )

        if not absolute_values:
            ax.axhline(0, linestyle="--", color="black", linewidth=1)

        ax.tick_params(axis="both", labelsize=24)
        ax.set_xlabel("Time", fontsize=22)
        ax.set_ylabel(
            "Mean |CifSHAP(t)|" if absolute_values else "Mean CifSHAP(t)",
            fontsize=24,
        )
        ax.set_xticks(tick_times)
        ax.set_xticklabels(
            [f"{x:.1f}" for x in tick_times],
            rotation=45,
            ha="right",
            fontsize=24,
        )

    g.map_dataframe(draw)

    if stratify_by is not None:
        if stratum_labels is None and stratify_by == "event":
            stratum_labels = {
                0: "Censored",
                1: "Cause 1",
                2: "Cause 2",
            }

        g.set_titles(col_template="{col_name}")

        for ax in g.axes.flat:
            raw = ax.get_title().strip()

            try:
                key = int(float(raw))
            except ValueError:
                key = raw

            label = (
                stratum_labels.get(key, raw)
                if stratum_labels is not None
                else raw
            )

            ax.set_title(
                str(label).replace("_", " "),
                fontsize=24,
            )
    else:
        for ax in g.axes.flat:
            ax.set_title("")

    g.add_legend()
    legend = g._legend

    if legend is not None:
        legend.set_title("")
        legend.set_frame_on(False)
        legend._loc = 6
        legend.set_bbox_to_anchor((0.93, 0.5))

        for text in legend.texts:
            text.set_text(text.get_text().replace("_", " "))
            text.set_fontsize(20)

    g.fig.subplots_adjust(right=0.92, bottom=0.18)
    plt.show()

    return plot_df, rank

def plot_shap_integrated(
    shap_files,
    top_n=10,
    ci_level=0.95,
    use_abs=True
):
    alpha = 1 - ci_level

    rows = []

    for fold_idx, fpath in enumerate(shap_files, start=1):
        obj = np.load(fpath, allow_pickle=True)

        shap_values = obj["shap_values"]
        times = obj["times_abs"]
        feature_names = list(obj["feature_names"])

        if use_abs:
            mean_vals = np.mean(np.abs(shap_values), axis=0)
        else:
            mean_vals = np.mean(shap_values, axis=0)

        integrated = np.trapezoid(mean_vals, x=times, axis=1)

        for j, feat in enumerate(feature_names):
            rows.append({
                "fold": fold_idx,
                "feature": feat,
                "integrated": integrated[j]
            })

    df = pd.DataFrame(rows)

    summ = (
        df.groupby("feature")
        .agg(
            mean=("integrated", "mean"),
            sd=("integrated", lambda x: np.std(x, ddof=1)),
            n=("integrated", "size")
        )
        .reset_index()
    )

    summ["se"] = summ["sd"] / np.sqrt(summ["n"])

    summ["tcrit"] = summ["n"].apply(
        lambda n: stats.t.ppf(1 - alpha / 2, df=n - 1) if n > 1 else np.nan
    )

    summ["lower"] = summ["mean"] - summ["tcrit"] * summ["se"]
    summ["upper"] = summ["mean"] + summ["tcrit"] * summ["se"]

    if use_abs:
        summ = summ.sort_values("mean", ascending=False)
    else:
        summ["abs"] = np.abs(summ["mean"])
        summ = summ.sort_values("abs", ascending=False)

    summ = summ.head(top_n)

    plt.figure(figsize=(8, 5))

    ypos = np.arange(len(summ))
    plt.barh(ypos, summ["mean"], 
             color="0.3",
             edgecolor="0.1",
             ecolor="0.1")

    plt.errorbar(
        summ["mean"],
        ypos,
        xerr=[summ["mean"] - summ["lower"], summ["upper"] - summ["mean"]],
        fmt="none",
        capsize=4,
        ecolor="black"
    )

    plt.yticks(ypos, summ["feature"])
    plt.xlabel("Integrated mean |SHAP|" if use_abs else "Integrated mean SHAP")
    plt.title("SHAP importance")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.show()

    return summ, df


from typing import Optional, Literal

def plot_heatmap_ci(
    root: Path,
    rel: str, 
    datasets: list[str],
    models: list[str], 
    *,
    dataset_label_map: Optional[dict[str, str]] = None,  
    summary: str = "mean",
    cause: int = 1,
    time_mode: str = "common_latest", 
    normalise_models: bool = True,
    higher_is_better: bool = False,
    color_theme: Literal["blue", "orange"] = "blue",
    title: Optional[str] = None,
):
    def norm(s: str) -> str:
        return str(s).strip().lower()

    models_key = [norm(m) for m in models] if normalise_models else [str(m).strip() for m in models]

    def load_one_dataset(ds: str) -> pd.DataFrame:
        p = root / ds / rel
        df = pd.read_parquet(p)

        needed = {"model", "cause", summary, "lwr", "upr"}
        missing = needed - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns in {p}: {missing}. Found: {list(df.columns)}")

        df = df[df["cause"] == cause].copy()

        if normalise_models:
            df["model"] = df["model"].map(norm)
        else:
            df["model"] = df["model"].astype(str).str.strip()

        if df.empty:
            return pd.DataFrame(index=pd.Index([], name="model"), columns=["value", "lwr", "upr"], dtype=float)

        if "time" not in df.columns:
            g = df.groupby("model", as_index=True)[[summary, "lwr", "upr"]].mean()
            g = g.rename(columns={summary: "value"})[["value", "lwr", "upr"]]
            return g.astype(float)

        g = df.groupby(["model", "time"], as_index=False)[[summary, "lwr", "upr"]].mean()

        if time_mode == "global_latest":
            t_star = g["time"].max()
            g = g[g["time"] == t_star]
        elif time_mode == "per_model_latest":
            g = g.sort_values(["model", "time"]).groupby("model", as_index=False).tail(1)
        elif time_mode == "common_latest":
            t_star = g.groupby("model")["time"].max().min()
            g = g[g["time"] == t_star]
        else:
            raise ValueError("time_mode must be: common_latest | global_latest | per_model_latest")

        g = g.set_index("model").rename(columns={summary: "value"})[["value", "lwr", "upr"]]
        return g.astype(float)

    def scale_within_dataset(mat: pd.DataFrame) -> pd.DataFrame:
        # Column-wise min-max scaling
        scaled = mat.astype(float).copy()
        for col in scaled.columns:
            x = scaled[col]
            mn, mx = x.min(skipna=True), x.max(skipna=True)
            if pd.isna(mn) or pd.isna(mx) or mx == mn:
                scaled[col] = 0.5
            else:
                if higher_is_better:
                    scaled[col] = (mx - x) / (mx - mn)   
                else:
                    scaled[col] = (x - mn) / (mx - mn) 
        return scaled

    
    V, L, U = {}, {}, {}
    for ds in datasets:
        g = load_one_dataset(ds).reindex(models_key) 
        V[ds] = g["value"]
        L[ds] = g["lwr"]
        U[ds] = g["upr"]

    val = pd.concat(V, axis=1).reindex(index=models_key, columns=datasets)
    lo  = pd.concat(L, axis=1).reindex(index=models_key, columns=datasets)
    up  = pd.concat(U, axis=1).reindex(index=models_key, columns=datasets)

    # fix model names
    val.index = models
    lo.index = models
    up.index = models

    dataset_label_map = dataset_label_map or {}
    display_cols = [dataset_label_map.get(ds, ds) for ds in datasets]
    val.columns = display_cols
    lo.columns = display_cols
    up.columns = display_cols

    val.index.name = lo.index.name = up.index.name = "Model"
    val.columns.name = lo.columns.name = up.columns.name = "Dataset"

   # Display only the point estimates
    def fmt(v, l, u):
        if pd.isna(v) or pd.isna(l) or pd.isna(u):
            return ""
        return f"{v:.3f}\n({l:.3f}, {u:.3f})"

    annot = pd.DataFrame(
        np.vectorize(fmt)(
            val.to_numpy(),
            lo.to_numpy(),
            up.to_numpy()
        ),
        index=val.index,
        columns=val.columns,
    )

    color = scale_within_dataset(val)

    cmap_map = {
        "blue": "Blues",
        "orange": "Oranges",
    }
    cmap = cmap_map[color_theme]

    fig, ax = plt.subplots(
        figsize=(
            max(7, 1.6 * val.shape[1] + 2),
            max(4, 0.6 * val.shape[0] + 2),
        )
    )

    hm = sns.heatmap(
        color,
        annot=annot,
        fmt="",
        cmap=cmap,
        vmin=0.0,
        vmax=1.0,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={
            "label": "Within-dataset scaled (lighter=better, darker=worse)"
        },
        annot_kws={
            "size": 12,
            "weight": "bold",
        },
        ax=ax,
    )

    cbar = hm.collections[0].colorbar
    cbar.set_ticks([])
    cbar.ax.tick_params(length=0)

    ax.set_xlabel("Dataset", fontsize=12)
    ax.set_ylabel("Model", fontsize=12)

    ax.tick_params(axis="x", labelsize=12)
    ax.tick_params(axis="y", labelsize=12)

    if title is not None:
        ax.set_title(title, fontsize=13)

    fig.tight_layout()
    plt.show()
    return fig, ax