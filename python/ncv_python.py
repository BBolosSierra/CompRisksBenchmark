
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
import re 
import os

from abc import ABC, abstractmethod

from python_models_register import ModelRegister 
from python_models_register import DeepHitRegister
from python_models_register import DeSurvRegister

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

## import anything else needed
### all the utils and model classes:
#import CifShapT 
import shap

import utils
import utils_DeepHit

import classes # Desurv classes
import class_DeepHit # Deephit classes
import torchtuples as tt
from pycox.models import DeepHit
from pycox.preprocessing.label_transforms import LabTransDiscreteTime

import hyperparam_dics

MODEL_REGISTRY = {}
MODEL_REGISTRY["DeSurv"] = DeSurvRegister() 
MODEL_REGISTRY["DeepHit"] = DeepHitRegister()

# Functions to be used: 

# for when hyperparameter tunning is based on IBS from riskregression
'''def _fit_inner_ibs(registered_model: ModelRegister, 
                x_tr, t_tr, e_tr,
                x_va, t_va, e_va,
                cfg, times_abs, causes,
                seed, max_epochs, patience, 
                cause_of_interest: int):

    cfg = dict(cfg)
    cfg["max_epochs"] = max_epochs
    cfg["patience"] = patience

    cif_va = registered_model.fit_predict_cif(x_tr, t_tr, e_tr, x_va, t_va, e_va, 
                                              times_abs, causes, cfg, seed)
    # rearrange from (N, T, K) to (N, K, T) for r
    cif_va_r = np.transpose(cif_va, (0, 2, 1))

    #print("[IBS] calling R…")
    ibs_per_cause = utils.compute_ibs_from_r(
        t_va, e_va, cif_va_r, times_abs, causes
    )
    # per cause we take the last ibs 
    # which is brier score integrated over all time points
    ibs_per_cause = ibs_per_cause[:,-1]

    return ibs_per_cause

# if we only use the models loss for optimizing... 
def _fit_inner_loss(registered_model: ModelRegister, 
                x_tr, t_tr, e_tr,
                x_va, t_va, e_va,
                cfg, times_abs, causes,
                seed, max_epochs, patience, 
                cause_of_interest: int):

    cfg = dict(cfg)
    cfg["max_epochs"] = max_epochs
    cfg["patience"] = patience

    _ = registered_model.fit_predict_cif(
        x_tr, t_tr, e_tr,
        x_va, t_va, e_va,
        times_abs, causes, cfg, seed
    )

    return float(registered_model.last_meta["best_val_loss"])'''

def _fit_inner(registered_model: ModelRegister, 
               x_tr, t_tr, e_tr,
               x_va, t_va, e_va,
               cfg, times_abs, causes,
               seed, max_epochs, patience, 
               cause_of_interest: int,
               hp_metric: str, 
               train_mode: str, 
               scale: str):

    cfg = dict(cfg)
    cfg["max_epochs"] = max_epochs
    cfg["patience"] = patience
    # we add it to the cfg to make it easier...
    cfg["use_earlystop_val"] = (train_mode == "earlystop")

    cif_va = registered_model.fit_predict_cif(
        x_tr, t_tr, e_tr,
        x_va, t_va, e_va,
        times_abs, causes, cfg, seed, scale
    )

    if hp_metric == "ibs":
        cif_va_r = np.transpose(cif_va, (0, 2, 1))
        ibs_per_cause = utils.compute_ibs_from_r(
            t_va, e_va, cif_va_r, times_abs, causes
        )
        ibs_per_cause = ibs_per_cause[:, -1]
        ci_target = int(np.where(np.asarray(causes) == int(cause_of_interest))[0][0])
        return float(ibs_per_cause[ci_target])

    elif hp_metric == "loss":
        raise RuntimeError(
            f"Errors during implementation, only fixed for now")

    else:
        raise ValueError(f"Unknown hp_metric: {hp_metric}")

def _refit_and_predict_outer(
    registered_model: ModelRegister,
    x_tr, t_tr, e_tr,
    x_te,
    times_abs, causes,
    best_cfg, seed, max_epochs, patience, scale,
):
    cfg = dict(best_cfg)
    cfg["max_epochs"] = max_epochs
    cfg["patience"] = patience
    # no earlystopping in the outer 
    cfg["use_earlystop_val"] = False

    registered_model.fit(
        x_tr=x_tr,
        t_tr=t_tr,
        e_tr=e_tr,
        x_va = None, 
        t_va = None, 
        e_va = None,
        times_abs=times_abs,
        causes=causes,
        cfg=cfg,
        seed=seed,
        scale=scale
    )

    cif = registered_model.predict_cif_raw(x_raw=x_te, 
                                           times_abs = times_abs, 
                                           scale = scale)

    meta = {
        "model": registered_model.name,
        "seed": int(seed),
        "best_cfg": dict(best_cfg),
    }
    if hasattr(registered_model, "last_meta"):
        meta.update(registered_model.last_meta)

    return np.asarray(cif, np.float32), meta

# adapting the run fold to IBS hyperparameter selection
# mirroring the nested_cv.R 
def run_fold(v: int, man: dict, times_abs: np.ndarray, data_dir: Path, out_root: Path,
             dataset: str, model: str, seed_base: int, max_epochs: int, patience: int,
             cause_of_interest: int, HP_GRID: dict, *,do_cifshap_t: bool = False,
             scale: bool = True, 
             hp_metric: str = "ibs",
             train_mode: str = "fixed",
             cifshap_bg_size: int = 50,
             cifshap_n_explain: int = 25,
             cifshap_time_idx=None,
             cifshap_nsamples: int = 100,) -> Path:
    # Load outer data
    # First pass to infer features if not provided in manifest
    # tmp = pd.read_parquet(data_dir / f"outer_{v}" / "train.parquet")
    # feature_cols = _infer_feature_cols(man, tmp)

    #outer = load_outer_fold(data_dir, v, feature_cols)
    #tr_df = outer["tr_df"]
    #inner = build_inner_splits(outer["fold_dir"], tr_df["row_id"].astype(str).to_numpy())

    #x_tr, t_tr, e_tr = outer["x_tr"], outer["t_tr"], outer["e_tr"]
    #x_te, t_te, e_te = outer["x_te"], outer["t_te"], outer["e_te"]

    # te_idx = outer["te_idx"]
    # causes = np.unique(e_tr[e_tr != 0])
    # causes = np.asarray(causes, dtype=int)

    registered_model = MODEL_REGISTRY[model]
    
    outer_fold_dir = data_dir / f"outer_{v}"

    # infer features from either train_imp_1.parquet or train.parquet
    probe = outer_fold_dir / "train_imp_1.parquet"
    if not probe.exists():
        probe = outer_fold_dir / "train.parquet"
    tmp = pd.read_parquet(probe)
    feature_cols = utils._infer_feature_cols(man, tmp)

    # OUTER: list of (train,test) pairs; len = m_outer
    #outer_pairs = utils._split_pairs(outer_fold_dir, "train", "test")
    # after transforming with remake_X
    #outer_items = [utils._load_pair(trp, tep, feature_cols) for (trp, tep) in outer_pairs]
    #m_outer = len(outer_items)
    
    # if conformal...
    has_calibration = bool(man.get("has_calibration", False))
    calib_path = outer_fold_dir / "calib.parquet" if has_calibration else None
    outer_pairs = utils._split_pairs(outer_fold_dir, "train", "test")
    outer_items = [
        utils._load_pair(trp, tep, feature_cols, calib_path=calib_path)
        for (trp, tep) in outer_pairs
    ]
    # reference outer m = 1 just to hget the number of causes present...
    ref = outer_items[0]
    causes = np.unique(ref["e_tr"][ref["e_tr"] != 0]).astype(int)
    #F = len(inner)
    inner_dirs = utils._inner_fold_dirs(outer_fold_dir)
    F = len(inner_dirs)

    # mapping for indices.json fallback
    row_to_pos = {rid: i for i, rid in enumerate(ref["tr_id"])}

    # Hyperparameter grid
    HP_GRID = HP_GRID

    G = len(HP_GRID)

    # cfg_mat[fold and grid ] = last ibs for that inner fold based on cause of interest
    
    cfg_mat = np.full((F, G), np.nan, dtype=float)
    #ci_target = int(np.where(causes == int(cause_of_interest))[0][0])

    for gi, cfg in enumerate(HP_GRID):
        print(f"\n[HP] grid {gi+1}/{len(HP_GRID)} cfg={cfg}")
        for fi, idir in enumerate(inner_dirs):
            s = seed_base + 1000*v + fi
            torch.manual_seed(s); np.random.seed(s)
            print(f"  [HP] inner {fi+1}/{len(inner_dirs)} seed={s} dir={idir}")
            #tr_idx = np.asarray(sp["train"], dtype=int)
            #va_idx = np.asarray(sp["val"], dtype=int)
            tr1 = idir / "train_imp_1.parquet"
            va1 = idir / "val_imp_1.parquet"

            # Inner cv when there are imputed datasets due to missingness...
            if tr1.exists() and va1.exists():
                inner_pairs = utils._split_pairs(idir, "train", "val") 
                #ibs_ks = []
                scores_ks = []
                for kk, (trp, vap) in enumerate(inner_pairs, start=1):
                    s_k = s + 10_000 * kk
                    torch.manual_seed(s_k); np.random.seed(s_k)

                    inner_item = utils._load_pair(trp, vap, feature_cols)

                    score_k = _fit_inner(registered_model, 
                        inner_item["x_tr"], inner_item["t_tr"], inner_item["e_tr"],
                        inner_item["x_te"], inner_item["t_te"], inner_item["e_te"],
                        cfg, times_abs=times_abs, causes=causes,
                        seed = s_k, max_epochs=max_epochs, patience=patience,
                        cause_of_interest=cause_of_interest, hp_metric=hp_metric, 
                        train_mode=train_mode,
                        scale = scale,
                    )
                    #ibs_ks.append(np.asarray(ibs_k, float))
                    #ibs_ks.append(float(np.asarray(ibs_k)[ci_target]))
                    #if hp_metric == "ibs":
                    #    score_k = float(np.asarray(score_k)[ci_target])
                    #else:
                    #    score_k = float(score_k)

                    scores_ks.append(score_k)

                    if DEVICE.type == "cuda":
                        torch.cuda.empty_cache()

                #cfg_mat[:, fi, gi] = np.mean(np.stack(ibs_ks, axis=0), axis=0)
                #cfg_mat[fi, gi] = float(np.mean(ibs_ks))
                cfg_mat[fi, gi] = float(np.mean(scores_ks))

            # Inner cv when there is no imputed datasets (complete data without missing values)
            else:
                idx = json.loads((idir / "indices.json").read_text())
                tr_idx = np.array([row_to_pos[str(x)] for x in idx["train_row_id"]], dtype=np.int64)
                va_idx = np.array([row_to_pos[str(x)] for x in idx["val_row_id"]], dtype=np.int64)

                score_out = _fit_inner(registered_model,
                    ref["x_tr"][tr_idx], ref["t_tr"][tr_idx], ref["e_tr"][tr_idx],
                    ref["x_tr"][va_idx], ref["t_tr"][va_idx], ref["e_tr"][va_idx],
                    cfg, times_abs=times_abs, causes=causes,
                    seed = s, max_epochs=max_epochs, patience=patience,
                    cause_of_interest=cause_of_interest, hp_metric=hp_metric, 
                    train_mode=train_mode,
                    scale = scale,
                )

                cfg_mat[fi, gi] = float(score_out)

                #cfg_mat[:, fi, gi] = ibs_out
                #cfg_mat[fi, gi] = ibs_out[ci_target]
            #if hp_metric == "ibs":
            #    cfg_mat[fi, gi] = float(np.asarray(score_out)[ci_target])
            #else:
            #    cfg_mat[fi, gi] = float(score_out)

            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()
    
    out_dir = utils.build_store_paths(out_root, dataset, model, v)

    cfg_av = np.nanmean(cfg_mat, axis=0)   # mean across inner folds
    best_gi = int(np.nanargmin(cfg_av))

    best_cfg = dict(HP_GRID[best_gi])
    best_cfg["t_chunk"] = 64

    selection_payload = {
        "cause_of_interest": int(cause_of_interest),
        "train_mode": train_mode,
        "hp_metric": hp_metric,
        "HP_GRID": HP_GRID,
        "cfg_scores_by_inner_fold": cfg_mat.tolist(),
        "cfg_av": cfg_av.tolist(),
        "best_idx": best_gi,
        "best_cfg": best_cfg,
    }

    out_dir = utils.build_store_paths(out_root, dataset, model, v)
    #selection_payload = {
    #    "causes": [int(k) for k in causes],
    #    "HP_GRID": HP_GRID,
    #    "cfg_av": cfg_av.tolist(),
    #    "best_idx": best_idx.tolist(),
    #    "best_cfg_by_cause": best_cfg_by_cause
    #}
    (out_dir / "selection.json").write_text(json.dumps(selection_payload, indent=2))

    s_refit = seed_base + 777*v

    ### we want to select our best parameter conf based on the cause of interest
    best_cfg=best_cfg

    colnames = outer_items[0].get("colnames")
    o0 = outer_items[0]

    for o in outer_items[1:]:
        if not np.array_equal(o["te_id"], o0["te_id"]):
            raise RuntimeError("te_id differs across imputations; cannot pool predictions safely.")

    # storage
    preds = []
    metas = []
    # importance
    imprt_items = []

    cifshap_items = []
    cifshap_expected_items = []
    cifshap_te_id = None

    preds_cal = []

    if do_cifshap_t:
        if cifshap_time_idx is None:
            step = max(1, len(times_abs) // 15)
            cifshap_time_idx = np.arange(0, len(times_abs), step, dtype=int)
        else:
            cifshap_time_idx = np.asarray(cifshap_time_idx, dtype=int)

        times_shap = np.asarray(times_abs, dtype=float)[cifshap_time_idx]

        n_te0 = o0["x_te"].shape[0]
        if n_te0 > cifshap_n_explain:
            rng = np.random.default_rng(s_refit + 12345)
            cifshap_ex_idx = np.sort(
                rng.choice(n_te0, size=int(cifshap_n_explain), replace=False)
            )
        else:
            cifshap_ex_idx = np.arange(n_te0)

        cifshap_feature_names = (
            colnames if colnames is not None else [f"x{j}" for j in range(o0["x_te"].shape[1])]
        )

    # going throught the outer loop, which might contain imputed datasets
    for m, o in enumerate(outer_items, start=1):
        s_m = s_refit + 10_000 * m
        torch.manual_seed(s_m)
        np.random.seed(s_m)
        
        # refit and predict uses the best cfg and fits on train
        # and predicts on test
        cif_m, meta_m = _refit_and_predict_outer(
            registered_model,
            o["x_tr"], o["t_tr"], o["e_tr"],
            o["x_te"],
            times_abs=times_abs,
            causes=causes,
            best_cfg=best_cfg,
            seed=s_m,
            max_epochs=max_epochs,
            patience=patience, 
            scale = scale)

        preds.append(np.asarray(cif_m, np.float32))
        metas.append(meta_m)

        # if conformal
        if has_calibration:
            cif_cal_m = registered_model.predict_cif_raw(o["x_cal"], times_abs, scale=scale)
            preds_cal.append(np.asarray(cif_cal_m, np.float32))

        # for test...
        # importance for this imputation
        imp_payload = registered_model.extract_importance(
            x_te=o["x_te"], t_te=o["t_te"], e_te=o["e_te"],
            times_abs=times_abs, causes=causes,
            cause_of_interest=int(cause_of_interest),
            seed=int(s_m),
            scale = scale
        )
        if imp_payload is not None:
            imprt_items.append(imp_payload["imprt"])

        if do_cifshap_t:
            x_bg = np.asarray(o["x_tr"], dtype=float)
            if x_bg.shape[0] > cifshap_bg_size:
                rng = np.random.default_rng(s_m)
                bg_idx = rng.choice(x_bg.shape[0], size=int(cifshap_bg_size), replace=False)
                x_bg = x_bg[bg_idx]

            x_explain = np.asarray(o["x_te"], dtype=float)[cifshap_ex_idx]
            te_id_explain = np.asarray(o["te_id"])[cifshap_ex_idx]

            cifshap_payload = registered_model.extract_cifshap_t(
                x_background=x_bg,
                x_explain=x_explain,
                times_abs=times_shap,
                cause_of_interest=int(cause_of_interest),
                feature_names=cifshap_feature_names,
                nsamples=int(cifshap_nsamples),
                seed=int(s_m),
                scale = scale,
            )

            if cifshap_payload is not None:
                cifshap_items.append(cifshap_payload["shap_values"])
                cifshap_expected_items.append(cifshap_payload["expected_values"])
                if cifshap_te_id is None:
                    cifshap_te_id = te_id_explain

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    # pool across imputations (mean)
    if len(preds) == 1:
        cif = preds[0]
        meta = metas[0]
    else:
        cif = np.mean(np.stack(preds, axis=0), axis=0)
        meta = {
            "pooled": True,
            "m": int(len(preds)),
            "cause_of_interest": int(cause_of_interest),
            "meta_per_imputation": metas,
        }

    utils._export_predictions(
        out_dir,
        cif,
        o0["te_id"],
        o0["t_te"],
        o0["e_te"],
        times_abs,
        causes,
        meta,
        cause_of_interest
    )
        
    if has_calibration and len(preds_cal) > 0:
        if len(preds_cal) == 1:
            cif_cal = preds_cal[0]
            meta_cal = metas[0]
        else:
            cif_cal = np.mean(np.stack(preds_cal, axis=0), axis=0)
            meta_cal = {
                "pooled": True,
                "m": int(len(preds_cal)),
                "cause_of_interest": int(cause_of_interest),
                "meta_per_imputation": metas,
            }
        utils._export_predictions(
            out_dir,
            cif_cal,
            o0["cal_id"],
            o0["t_cal"],
            o0["e_cal"],
            times_abs,
            causes,
            meta_cal,
            cause_of_interest,
            split="calib",
        )

    # pool importance
    if len(imprt_items) > 0:
        imp_arr = np.stack(imprt_items, axis=0) 
        payload = {
            "method": "permutation_delta_ibs",
            "cause_of_interest": int(cause_of_interest),
            "imprt_all_imp": imp_arr.tolist(),
            "imprt_pooled": imp_arr.mean(axis=0).tolist(),
            "imprt_std_between_imp": (imp_arr.std(axis=0, ddof=1).tolist() if imp_arr.shape[0] > 1 else None),
            "colnames": outer_items[0].get("colnames"),
        }
        (out_dir / "importance.json").write_text(json.dumps(payload, indent=2))

    if do_cifshap_t and len(cifshap_items) > 0:
        shap_arr = np.stack(cifshap_items, axis=0) # (M, Nexp, P, Tsub)
        exp_arr = np.stack(cifshap_expected_items, axis=0)  # (M, Tsub)

        shap_pooled = shap_arr.mean(axis=0)
        exp_pooled = exp_arr.mean(axis=0)

        # between-imputation variability
        shap_std_between_imp = (
            shap_arr.std(axis=0, ddof=1)
            if shap_arr.shape[0] > 1 else None
        )

        exp_std_between_imp = (
            exp_arr.std(axis=0, ddof=1)
            if exp_arr.shape[0] > 1 else None
        )

        meta_cifshap = {
            "m": int(len(cifshap_items)),
            "cause_of_interest": int(cause_of_interest),
            "time_idx": cifshap_time_idx.tolist(),
            "times_abs": times_shap.tolist(),
            "n_explained": int(shap_pooled.shape[0]),
            "n_background_max": int(cifshap_bg_size),
            "nsamples": int(cifshap_nsamples),
            "shap_std_between_imp": (shap_std_between_imp.tolist() if shap_std_between_imp is not None else None),
            "expected_std_between_imp": (exp_std_between_imp.tolist() if exp_std_between_imp is not None else None),
        }

        utils._export_cifshap_t(
            out_dir,
            shap_values=shap_pooled,
            expected_values=exp_pooled,
            shap_values_all_imp=shap_arr,
            expected_values_all_imp=exp_arr,
            times_abs=times_shap,
            cause_of_interest=int(cause_of_interest),
            te_id=cifshap_te_id,
            feature_names=cifshap_feature_names,
            pooled=True,
            meta=meta_cifshap,
        )
    
    return out_dir



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="../BenchResults/METABRIC_loss_study")
    ap.add_argument("--hp_metric", type=str, default="ibs", choices=["ibs", "loss"], 
                    help="Metric used for inner-loop hyperparameter selection")
    ap.add_argument("--train_mode", type=str,default="earlystop", choices=["fixed", "earlystop"], help="Whether to use validation-based early stopping during training")
    ap.add_argument("--out_root", type=str, default="../BenchResults/")
    ap.add_argument("--outer_folds", type=int, default=None, help="override; else read from manifest.json")
    ap.add_argument("--model", type=str, default="DeSurv")
    ap.add_argument("--dataset", type=str, default="METABRIC_loss_study")
    ap.add_argument("--cause_of_interest", type=int, default=1)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--max_epochs", type=int, default=300) # 300 epochs used in DeSurv paper
    ap.add_argument("--patience", type=int, default=20) # not used
    ap.add_argument("--scale", type=bool, default=True) # synthetic deephit does need fasle
    args = ap.parse_args()

    training = True

    #rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_root = Path(args.out_root)
    data_dir = Path(args.data_dir)

    man, times = utils.load_manifest_times(data_dir)
    V = args.outer_folds or int(man["outer_folds"])

    # Default hyperparamter grid used for all different datasets
    HP_GRID_DEFAULT_DEEPHIT = hyperparam_dics.HP_GRID_DEFAULT_DEEPHIT
    HP_GRID_DEFAULT_DESURV = hyperparam_dics.HP_GRID_DEFAULT_DESURV
    # Grid used for my own little dataset (not inlcuded in this benchmark)
    HP_GRID_GRI_DESURV = hyperparam_dics.HP_GRID_GRI_DESURV
    HP_GRID_GRI_DEEPHIT = hyperparam_dics.HP_GRID_GRI_DEEPHIT

    datasets = {"METABRIC", "METABRIC_conformal", "METABRIC_loss_study", "HD", "GRI_m_inner_3_imputed_median_mode",
                "FRAMINGHAM", "SYN_DEEPHIT", "PBC_o3_i2_imputed_mice", "GRI_m_inner_3_imputed_mice"}
    if args.dataset in datasets and args.model == "DeepHit":
        HP_GRID = HP_GRID_DEFAULT_DEEPHIT
    elif args.dataset in datasets and args.model == "DeSurv":
        HP_GRID = HP_GRID_DEFAULT_DESURV
    else: 
        print("Hyperparameter grid not given.")
        raise 

    if training:
        paths = []
        for v in range(1, V+1):
            # best hyperparameters based on IBS
            p = run_fold(
                v=v, man=man, times_abs=times, data_dir=data_dir, out_root=out_root, train_mode=args.train_mode,
                dataset=args.dataset, model=args.model, seed_base=args.seed, hp_metric=args.hp_metric, 
                max_epochs=args.max_epochs, patience=args.patience, cause_of_interest = args.cause_of_interest,
                HP_GRID = HP_GRID, 
                # dataset scaling?
                scale = True,
                # shap stuff
                do_cifshap_t=True,
                cifshap_bg_size=50,
                cifshap_n_explain=25,
                cifshap_time_idx=None,
                cifshap_nsamples=250 # previously 100
            )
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
