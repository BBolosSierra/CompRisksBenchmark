import sys
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

from classes import ODESurvMultiple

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

# for when hyperparameter tunning is based on its internal loss
def _fit_inner(x_tr, t_tr, e_tr, x_va, t_va, e_va, cfg, max_epochs, patience):
    scaler = StandardScaler().fit(x_tr)
    xs_tr = scaler.transform(x_tr).astype(np.float32)
    xs_va = scaler.transform(x_va).astype(np.float32)

    tmax = float(np.max(t_tr))
    tt_tr = (t_tr / tmax).astype(np.float32)
    tt_va = (t_va / tmax).astype(np.float32)

    tr_loader, va_loader = _make_loaders(xs_tr, tt_tr, e_tr, xs_va, tt_va, e_va, batch_size=cfg["batch_size"])

    model = ODESurvMultiple(
        cfg["lr"],
        xs_tr.shape[1],
        cfg["hidden_dim"],
        _count_risks(e_tr),
        **cfg.get("extra", {})
    ).to(DEVICE)

    model.optimize(tr_loader, n_epochs=max_epochs, logging_freq=1, data_loader_val=va_loader, max_wait=patience)
    model.eval()

    # since we do not want to modify the classes.py 
    # we can compute here the validation losswith the final weights
    if va_loader is None:
        return np.nan
    
    val_loss = 0.0
    with torch.no_grad():
        for x, t, k in va_loader:
            argsort_t = torch.argsort(t)
            x_ = x[argsort_t, :].to(model.odenet.device)
            t_ = t[argsort_t].to(model.odenet.device)
            k_ = k[argsort_t].to(model.odenet.device)

            loss = model.forward(x_, t_, k_)
            val_loss += float(loss.item())

    best_val = float(val_loss)

    return best_val

# for when hyperparameter tunning is based on IBS from riskregression
def _fit_inner2(x_tr, t_tr, e_tr,
               x_va, t_va, e_va,
               cfg, times_abs, causes,
               max_epochs, patience):

    scaler = StandardScaler().fit(x_tr)
    xs_tr = scaler.transform(x_tr).astype(np.float32)
    xs_va = scaler.transform(x_va).astype(np.float32)

    tmax = float(np.max(t_tr))
    tt_tr = (t_tr / tmax).astype(np.float32)
    tt_va = (t_va / tmax).astype(np.float32)
    times_norm = (times_abs / tmax).astype(np.float32)

    tr_loader, va_loader = _make_loaders(xs_tr, tt_tr, e_tr,
                                         xs_va, tt_va, e_va,
                                         batch_size=cfg["batch_size"])

    model = ODESurvMultiple(
        cfg["lr"], xs_tr.shape[1], cfg["hidden_dim"],
        _count_risks(e_tr), **cfg.get("extra", {})
    ).to(DEVICE)

    model.optimize(tr_loader, n_epochs=max_epochs,
                   logging_freq=1, data_loader_val=None,
                   max_wait=patience)
    model.eval()

    cif_va = _predict_cif_chunked(
        model, xs_va, times_norm,
        t_chunk=cfg.get("t_chunk", 64)
    )  # shape (Nval, T, K)

    # rearrange to n × K × T for r
    cif_va_r = np.transpose(cif_va, (0, 2, 1))

    #print("[IBS] calling R…")
    ibs_per_cause = compute_ibs_from_r(
        t_va, e_va, cif_va_r, times_abs, causes
    )
    # per cause we take the last ibs 
    # which is brier score integrated over all time points
    ibs_per_cause = ibs_per_cause[:,-1]
    #print(f"[IBS] R returned  IBS={ibs_per_cause}")

    return ibs_per_cause

def _refit_and_export(x_tr, t_tr, e_tr, x_te, t_te, e_te, te_idx, times_abs, best_cfg, out_dir, max_epochs, patience, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)

    scaler = StandardScaler().fit(x_tr)
    xs_tr = scaler.transform(x_tr).astype(np.float32)
    xs_te = scaler.transform(x_te).astype(np.float32)

    tmax = float(np.max(t_tr))
    tt_tr = (t_tr / tmax).astype(np.float32)
    times_norm = (times_abs / tmax).astype(np.float32)

    tr_loader, _ = _make_loaders(xs_tr, tt_tr, e_tr, batch_size=best_cfg["batch_size"])

    model = ODESurvMultiple(
        best_cfg["lr"],
        xs_tr.shape[1],
        best_cfg["hidden_dim"],
        _count_risks(e_tr),
        **best_cfg.get("extra", {})
    ).to(DEVICE)

    model.optimize(tr_loader, n_epochs=max_epochs, logging_freq=1, data_loader_val=None, max_wait=patience)
    model.eval()

    cif = _predict_cif_chunked(model, xs_te, times_norm, t_chunk=best_cfg.get("t_chunk", 64))  # (N, T, K)
    N, T, K = cif.shape

    ii = np.repeat(np.arange(N), T*K) 
    jj = np.tile(np.repeat(np.arange(T), K), N)
    kk = np.tile(np.arange(1, K+1, dtype=int), N*T)

    #rows = np.repeat(np.arange(N, dtype=int), T*K)
    #t_rep = np.tile(np.repeat(times_abs, K), N)
    #k_rep = np.tile(np.arange(1, K+1, dtype=int), N*T)
    #val = cif.reshape(-1)

    df_cif = pd.DataFrame({
            "row_id": te_idx[ii], 
            "time":   times_abs[jj],
            "cause":  kk,
            "cif":    cif.reshape(-1)
            })
    
    df_out = pd.DataFrame({
        "row_id": te_idx,
        "time":   t_te.astype(float),
        "event":  e_te.astype(int),
    })

    out_dir.mkdir(parents=True, exist_ok=True)
    df_cif.to_parquet(out_dir / "cif.parquet", index=False)
    df_out.to_parquet(out_dir / "test_outcomes.parquet", index=False)

    meta = {
        "tmax": tmax,
        "scaler_mean": scaler.mean_.astype(float).tolist(),
        "scaler_scale": scaler.scale_.astype(float).tolist(),
        "best_cfg": best_cfg,
        "seed": int(seed),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    torch.save(model.state_dict(), out_dir / "model.pt")

def _refit_and_export2(
    x_tr, t_tr, e_tr,
    x_te, t_te, e_te,
    te_idx, times_abs,
    best_cfg, out_dir,
    max_epochs, patience, seed,
    cause_of_interest=1,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    scaler = StandardScaler().fit(x_tr)
    xs_tr = scaler.transform(x_tr).astype(np.float32)
    xs_te = scaler.transform(x_te).astype(np.float32)

    tmax = float(np.max(t_tr))
    tt_tr = (t_tr / tmax).astype(np.float32)
    times_norm = (times_abs / tmax).astype(np.float32)

    best_cfg = best_cfg[cause_of_interest]

    tr_loader, _ = _make_loaders(xs_tr, tt_tr, e_tr, batch_size=best_cfg["batch_size"])

    model = ODESurvMultiple(
        best_cfg["lr"],
        xs_tr.shape[1],
        best_cfg["hidden_dim"],
        _count_risks(e_tr),
        **best_cfg.get("extra", {})
    ).to(DEVICE)

    model.optimize(tr_loader, n_epochs=max_epochs, logging_freq=1, data_loader_val=None, max_wait=patience)
    model.eval()

    cif = _predict_cif_chunked(model, xs_te, times_norm, t_chunk=best_cfg.get("t_chunk", 64))  # (N, T, K)
    N, T, K = cif.shape

    ii = np.repeat(np.arange(N), T*K) 
    jj = np.tile(np.repeat(np.arange(T), K), N)
    kk = np.tile(np.arange(1, K+1, dtype=int), N*T)

    #rows = np.repeat(np.arange(N, dtype=int), T*K)
    #t_rep = np.tile(np.repeat(times_abs, K), N)
    #k_rep = np.tile(np.arange(1, K+1, dtype=int), N*T)
    #val = cif.reshape(-1)

    df_cif = pd.DataFrame({
            "row_id": te_idx[ii], 
            "time":   times_abs[jj],
            "cause":  kk,
            "cif":    cif.reshape(-1)
            })
    
    df_out = pd.DataFrame({
        "row_id": te_idx,
        "time":   t_te.astype(float),
        "event":  e_te.astype(int),
    })

    out_dir.mkdir(parents=True, exist_ok=True)
    df_cif.to_parquet(out_dir / "cif.parquet", index=False)
    df_out.to_parquet(out_dir / "test_outcomes.parquet", index=False)

    meta = {
        "tmax": tmax,
        "scaler_mean": scaler.mean_.astype(float).tolist(),
        "scaler_scale": scaler.scale_.astype(float).tolist(),
        "best_cfg": best_cfg,
        "cause_of_interest": int(cause_of_interest),
        "seed": int(seed),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    torch.save(model.state_dict(), out_dir / "model.pt")

# when the hyperparaameter is based on the loss value
def run_fold(v: int, man: dict, times_abs: np.ndarray, data_dir: Path, out_root: Path,
             dataset: str, model: str, seed_base: int, max_epochs: int, patience: int) -> Path:
    # Load outer data
    # First pass to infer features if not provided in manifest
    tmp = pd.read_parquet(data_dir / f"outer_{v}" / "train.parquet")
    feature_cols = _infer_feature_cols(man, tmp)

    outer = load_outer_fold(data_dir, v, feature_cols)
    tr_df = outer["tr_df"]
    inner = build_inner_splits(outer["fold_dir"], tr_df["row_id"].astype(str).to_numpy())

    x_tr, t_tr, e_tr = outer["x_tr"], outer["t_tr"], outer["e_tr"]
    x_te, t_te, e_te = outer["x_te"], outer["t_te"], outer["e_te"]

    te_idx = outer["te_idx"]
    causes = np.unique(e_tr[e_tr != 0])

    # Hyperparameter grid
    HP_GRID = [
        {"hidden_dim": 32,  "lr": 3e-4,  "batch_size": 128, "extra": {}},
        {"hidden_dim": 32,  "lr": 1e-3,  "batch_size": 128, "extra": {}},
        {"hidden_dim": 64,  "lr": 3e-4,  "batch_size": 128, "extra": {}},
        {"hidden_dim": 64,  "lr": 1e-3,  "batch_size": 128, "extra": {}},
        {"hidden_dim": 128, "lr": 3e-4,  "batch_size": 128, "extra": {}},
        {"hidden_dim": 128, "lr": 1e-3,  "batch_size": 128, "extra": {}},   
    ]

    scores = []
    for cfg in HP_GRID:
        vals = []
        for k, sp in enumerate(inner):
            s = seed_base + 1000*v + k
            torch.manual_seed(s); np.random.seed(s)
            tr_idx = np.asarray(sp["train"], dtype=int)
            va_idx = np.asarray(sp["val"], dtype=int)
            best_val = _fit_inner(
                x_tr[tr_idx], t_tr[tr_idx], e_tr[tr_idx],
                x_tr[va_idx], t_tr[va_idx], e_tr[va_idx],
                cfg, max_epochs=max_epochs, patience=patience
            )
            vals.append(best_val)
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()
        # store
        scores.append({"cfg": cfg, "mean_val": float(np.nanmean(vals)), "std_val": float(np.nanstd(vals))})

    scores = sorted(scores, key=lambda d: (np.isnan(d["mean_val"]), d["mean_val"]))
    best_cfg = dict(scores[0]["cfg"])
    best_cfg.update({"t_chunk": 64})

    out_dir = build_store_paths(out_root, dataset, model, v)
    (out_dir / "selection.json").write_text(json.dumps({"scores": scores, "best_cfg": best_cfg}, indent=2))

    s_refit = seed_base + 777*v
    _refit_and_export(x_tr, t_tr, e_tr, x_te, t_te, 
                      e_te, te_idx, times_abs, best_cfg, 
                      out_dir, max_epochs, patience, s_refit)
    return out_dir

# adapting the run fold to IBS hyperparameter selection
# mirroring the nested_cv.R 
def run_fold2(v: int, man: dict, times_abs: np.ndarray, data_dir: Path, out_root: Path,
             dataset: str, model: str, seed_base: int, max_epochs: int, patience: int,
             cause_of_interest: int) -> Path:
    # Load outer data
    # First pass to infer features if not provided in manifest
    tmp = pd.read_parquet(data_dir / f"outer_{v}" / "train.parquet")
    feature_cols = _infer_feature_cols(man, tmp)

    outer = load_outer_fold(data_dir, v, feature_cols)
    tr_df = outer["tr_df"]
    inner = build_inner_splits(outer["fold_dir"], tr_df["row_id"].astype(str).to_numpy())

    x_tr, t_tr, e_tr = outer["x_tr"], outer["t_tr"], outer["e_tr"]
    x_te, t_te, e_te = outer["x_te"], outer["t_te"], outer["e_te"]

    te_idx = outer["te_idx"]
    causes = np.unique(e_tr[e_tr != 0])
    causes = np.asarray(causes, dtype=int)
    K = len(causes)
    F = len(inner)
    # Hyperparameter grid
    HP_GRID = [
        {"hidden_dim": 32,  "lr": 3e-4,  "batch_size": 128, "extra": {}},
        {"hidden_dim": 32,  "lr": 1e-3,  "batch_size": 128, "extra": {}},
        {"hidden_dim": 64,  "lr": 3e-4,  "batch_size": 128, "extra": {}},
        {"hidden_dim": 64,  "lr": 1e-3,  "batch_size": 128, "extra": {}},
        {"hidden_dim": 128, "lr": 3e-4,  "batch_size": 128, "extra": {}},
        {"hidden_dim": 128, "lr": 1e-3,  "batch_size": 128, "extra": {}},   
    ]
    G = len(HP_GRID)

    # cfg_mat[cause, fold and grid ] = last ibs for that cause of that inner fold
    cfg_mat = np.full((K, F, G), np.nan, dtype=float)

    for gi, cfg in enumerate(HP_GRID):
        for fi, sp in enumerate(inner):
            s = seed_base + 1000*v + fi
            torch.manual_seed(s); np.random.seed(s)

            tr_idx = np.asarray(sp["train"], dtype=int)
            va_idx = np.asarray(sp["val"], dtype=int)

            ibs_out = _fit_inner2(
                x_tr[tr_idx], t_tr[tr_idx], e_tr[tr_idx],
                x_tr[va_idx], t_tr[va_idx], e_tr[va_idx],
                cfg, times_abs = times_abs, causes=causes, max_epochs=max_epochs, patience=patience
            )
            # store the ibs 
            cfg_mat[:, fi, gi] = ibs_out

            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()
        # store
        #scores.append({"cfg": cfg, "mean_val": float(np.nanmean(vals)), "std_val": float(np.nanstd(vals))})
    
    # average ibs across, separated per cause 
    cfg_av = np.nanmean(cfg_mat, axis=1)

    # best grid per cause
    best_idx = np.nanargmin(cfg_av, axis=1)
    
    best_cfg_by_cause = {}
    for ci, k in enumerate(causes):
        cfg = dict(HP_GRID[int(best_idx[ci])])
        cfg["t_chunk"] = 64
        best_cfg_by_cause[int(k)] = cfg
    
    out_dir = build_store_paths(out_root, dataset, model, v)
    selection_payload = {
        "causes": [int(k) for k in causes],
        "HP_GRID": HP_GRID,
        "cfg_av": cfg_av.tolist(),
        "best_idx": best_idx.tolist(),
        "best_cfg_by_cause": best_cfg_by_cause
    }
    (out_dir / "selection.json").write_text(json.dumps(selection_payload, indent=2))

    s_refit = seed_base + 777*v

    #_refit_and_export(x_tr, t_tr, e_tr, x_te, t_te, e_te, te_idx, times_abs, best_cfg, out_dir, max_epochs, patience, s_refit)
    _refit_and_export2(
        x_tr, t_tr, e_tr,
        x_te, t_te, e_te,
        te_idx, times_abs, best_cfg_by_cause,
        out_dir, max_epochs, patience, s_refit, 
        cause_of_interest)
    
    return out_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="../BenchResults/METABRIC")
    ap.add_argument("--out_root", type=str, default="../BenchResults/")
    ap.add_argument("--outer_folds", type=int, default=None, help="override; else read from manifest.json")
    ap.add_argument("--model", type=str, default="DeSurv")
    ap.add_argument("--dataset", type=str, default="METABRIC")
    ap.add_argument("--cause_of_interest", type=int, default=1)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--max_epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=20)
    args = ap.parse_args()

    training = True

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_root = Path(args.out_root)
    data_dir = Path(args.data_dir)

    man, times = load_manifest_times(data_dir)
    V = args.outer_folds or int(man["outer_folds"])

    if training:
        paths = []
        for v in range(1, V + 1):
            # best hyperparameters based on IBS
            p = run_fold2(
                v=v, man=man, times_abs=times, data_dir=data_dir, out_root=out_root,
                dataset=args.dataset, model=args.model, seed_base=args.seed,
                max_epochs=args.max_epochs, patience=args.patience, cause_of_interest = args.cause_of_interest
            )
            # best hyperparameters based on their loss 
            '''p = run_fold(
                v=v, man=man, times_abs=times, data_dir=data_dir, out_root=out_root,
                dataset=args.dataset, model=args.model, seed_base=args.seed,
                max_epochs=args.max_epochs, patience=args.patience
            )'''
            paths.append(p)
    else:
        # Plot random curves when no training is set 
        base = out_root / args.dataset / args.model
        folds = sorted(base.glob("outer_*"))
        print(f"{len(folds)} folds found in {base}")

        plt.figure(figsize=(7, 5))
        pick = None
        cause_label = None

        for fold in folds:
            df = pd.read_parquet(fold / "cif.parquet")
            if cause_label is None:
                cause_label = sorted(df["cause"].unique())[0]
            df_cause1 = df[df["cause"] == cause_label]
            uids = df_cause1["row_id"].unique()
            if pick is None:
                pick = np.random.default_rng(args.seed).choice(uids, size=min(50, len(uids)), replace=False)
            for rid in pick:
                g = df_cause1[df_cause1["row_id"] == rid].sort_values("time")
                plt.plot(g["time"], g["cif"], alpha=0.5)

        if cause_label is None:
            print("No CIF files found. Nothing to plot.")
            return

        plt.xlabel("time")
        plt.ylabel(f"CIF (cause {cause_label})")
        plt.title(f"{args.model} CIFs across folds — cause {cause_label}")
        plt.ylim(0, 1)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    main()
