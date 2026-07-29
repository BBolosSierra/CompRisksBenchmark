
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
from typing import Optional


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

import metrics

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
        if not hasattr(registered_model, "last_meta"):
            raise RuntimeError("Model has no last_meta after fitting.")
        else:
            return float(registered_model.last_meta["last_val_loss"])
        
    elif hp_metric == "cindex":
        ctd = utils.score_ctd_cindex(cif=cif_va,
            durations=t_va,
            events=e_va,
            times=times_abs,
            causes=causes,
            cause_of_interest=cause_of_interest,
            method="adj_antolini",
        )
        # as the higher the better
        print(ctd)
        return -ctd

    else:
        raise ValueError(f"Unknown hp_metric: {hp_metric}")

def _refit_and_predict_outer(
    registered_model: ModelRegister,
    x_tr, t_tr, e_tr,
    x_te,
    times_abs, causes,
    best_cfg, seed, max_epochs, patience, scale,
    save_dir: Optional[Path] = None,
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
        "fit_cfg": dict(cfg),
        "max_epochs": int(max_epochs),
        "patience": int(patience),
        "scale": bool(scale),
        "input_dim": int(np.asarray(x_tr).shape[1]),
        "n_risks": int(len(causes)),
        "causes": [int(c) for c in causes],
    }

    if hasattr(registered_model, "last_meta"):
        meta.update(registered_model.last_meta)

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        registered_model.save_fit(save_dir)
        (save_dir / "fit_info.json").write_text(json.dumps(meta, indent=2))

    return np.asarray(cif, np.float32), meta

def run_fold(v: int, man: dict, times_abs: np.ndarray, data_dir: Path, out_root: Path,
             dataset: str, model: str, seed_base: int, max_epochs: int, patience: int,
             cause_of_interest: int, HP_GRID: dict, *,#do_cifshap_t: bool = False,
             scale: bool = True, 
             hp_metric: str = "ibs",
             train_mode: str = "fixed") -> Path:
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
    #has_calibration = bool(man.get("has_calibration", False))
    #calib_path = outer_fold_dir / "calib.parquet" if has_calibration else None
    outer_pairs = utils._split_pairs(outer_fold_dir, "train", "test")
    outer_items = [
        utils._load_pair(trp, tep, feature_cols)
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

    # going throught the outer loop, which might contain imputed datasets
    for m, o in enumerate(outer_items, start=1):
        s_m = s_refit + 10_000 * m
        torch.manual_seed(s_m)
        np.random.seed(s_m)

        fit_dir = out_dir / "fits" / f"imp_{m}"
        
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
            scale = scale, 
            save_dir=fit_dir)

        preds.append(np.asarray(cif_m, np.float32))
        metas.append(meta_m)


        # if conformal
        #if has_calibration:
        #    cif_cal_m = registered_model.predict_cif_raw(o["x_cal"], times_abs, scale=scale)
        #    preds_cal.append(np.asarray(cif_cal_m, np.float32))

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

    return out_dir

def nested_posthoc_interpretability(
    out_root,
    data_dir,
    dataset,
    model_key,
    outer_fold,
    cause,
    cifshap_times,
    cifshap_bg_size=200,
    cifshap_n_explain=50,
    cifshap_nsamples=100,
    seed=123,
    scale=True,
    background_ids_path=None,
    explain_ids_path=None,
):
    out_root = Path(out_root)
    data_dir = Path(data_dir)

    man, _ = utils.load_manifest_times(data_dir)

    v = outer_fold

    outer_fold_dir = data_dir / f"outer_{v}"
    out_dir = utils.build_store_paths(out_root, dataset, model_key, v)

    selection = json.loads((out_dir / "selection.json").read_text())
    best_cfg = selection["best_cfg"]

    probe = outer_fold_dir / "train_imp_1.parquet"
    if not probe.exists():
        probe = outer_fold_dir / "train.parquet"

    tmp = pd.read_parquet(probe)
    feature_cols = utils._infer_feature_cols(man, tmp)

    outer_pairs = utils._split_pairs(outer_fold_dir, "train", "test")
    outer_items = [
        utils._load_pair(trp, tep, feature_cols)
        for (trp, tep) in outer_pairs
    ]

    o0 = outer_items[0]

    colnames = o0.get("colnames")
    if colnames is None:
        colnames = [f"x{j}" for j in range(o0["x_te"].shape[1])]

    causes = np.unique(o0["e_tr"][o0["e_tr"] != 0]).astype(int)
    input_dim = int(o0["x_tr"].shape[1])
    n_risks = int(len(causes))

    # to match the R ids
    if explain_ids_path is not None:
        explain_ids = (
            pd.read_csv(explain_ids_path)["row_id"]
            .astype(str)
            .to_numpy()
        )
        print(f"[CifSHAP] using pregenerated explained ids of {len(explain_ids)} length.")
    else:
        rng = np.random.default_rng(seed + 9999 * v)
        n_te = o0["x_te"].shape[0]

        print("[CifSHAP] generating random explained ids.")
        
        if n_te > cifshap_n_explain:
            explain_idx = np.sort(
                rng.choice(
                    n_te,
                    size=int(cifshap_n_explain),
                    replace=False,
                )
            )
        else:
            explain_idx = np.arange(n_te)

        explain_ids = np.asarray(o0["te_id"])[explain_idx].astype(str)

    shap_items = []
    expected_items = []

    for m, o in enumerate(outer_items, start=1):
        print(f"  [CifSHAP] imputation {m}")

        fit_dir = out_dir / "fits" / f"imp_{m}"

        registered_model = MODEL_REGISTRY[model_key]
        registered_model.load_fit(
            fit_dir,
            cfg=best_cfg,
            input_dim=input_dim,
            n_risks=n_risks,
        )

        te_id = np.asarray(o["te_id"]).astype(str)

        missing_explain = set(explain_ids) - set(te_id)
        if missing_explain:
            raise ValueError(
                f"Some explain_ids are not in outer test fold {v}: "
                f"{missing_explain}"
            )

        explain_pos = np.array(
            [np.where(te_id == rid)[0][0] for rid in explain_ids],
            dtype=int,
        )

        x_explain = np.asarray(o["x_te"], dtype=float)[explain_pos]

        tr_id = np.asarray(o["tr_id"]).astype(str)

        # we might want specific ids matching with the R ones..
        if background_ids_path is not None:
            
            background_ids = (
                pd.read_csv(background_ids_path)["row_id"]
                .astype(str)
                .to_numpy()
            )
            print(f"[CifSHAP] using pregenerated background ids of {len(background_ids)} length.")
            
            missing_background = set(background_ids) - set(tr_id)
            if missing_background:
                raise ValueError(
                    f"Some background_ids are not in outer train fold {v}, "
                    f"imputation {m}: {missing_background}"
                )

            bg_pos = np.array(
                [np.where(tr_id == rid)[0][0] for rid in background_ids],
                dtype=int,
            )
        else:
            rng_m = np.random.default_rng(seed + 10_000 * v + m)
            n_bg = o["x_tr"].shape[0]
            
            print("[CifSHAP] generating random background ids.")
            
            if n_bg > cifshap_bg_size:
                bg_pos = np.sort(
                    rng_m.choice(
                        n_bg,
                        size=int(cifshap_bg_size),
                        replace=False,
                    )
                )
            else:
                bg_pos = np.arange(n_bg)

        x_background = np.asarray(o["x_tr"], dtype=float)[bg_pos]

        payload = registered_model.extract_cifshap_t(
            x_background=x_background,
            x_explain=x_explain,
            times_abs=np.asarray(cifshap_times, dtype=float),
            cause_of_interest=int(cause),
            feature_names=colnames,
            nsamples=int(cifshap_nsamples),
            seed=int(seed + 100_000 * v + m),
            scale=scale,
        )

        shap_items.append(payload["shap_values"])
        expected_items.append(payload["expected_values"])

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    # ( M background samples, Number of patients explained, covariatse, times)
    shap_arr = np.stack(shap_items, axis=0)
    # (M background, times)
    exp_arr = np.stack(expected_items, axis=0)

    shap_pooled = shap_arr.mean(axis=0)
    exp_pooled = exp_arr.mean(axis=0)

    shap_std_between_imp = (
        shap_arr.std(axis=0, ddof=1)
        if shap_arr.shape[0] > 1
        else None
    )

    exp_std_between_imp = (
        exp_arr.std(axis=0, ddof=1)
        if exp_arr.shape[0] > 1
        else None
    )

    meta = {
        "method": "KernelSHAP_CifSHAP_t",
        "model": model_key,
        "outer_fold": int(v),
        "m": int(len(outer_items)),
        "cause_of_interest": int(cause),
        "times_abs": np.asarray(cifshap_times, dtype=float).tolist(),
        "n_explained": int(shap_pooled.shape[0]),
        "n_background": int(x_background.shape[0]),
        "nsamples": int(cifshap_nsamples),
        "seed": int(seed),
        "pooled": True,
        "background_ids_path": str(background_ids_path)
        if background_ids_path is not None
        else None,
        "explain_ids_path": str(explain_ids_path)
        if explain_ids_path is not None
        else None,
        "shap_std_between_imp": (
            shap_std_between_imp.tolist()
            if shap_std_between_imp is not None
            else None
        ),
        "expected_std_between_imp": (
            exp_std_between_imp.tolist()
            if exp_std_between_imp is not None
            else None
        ),
    }

    utils._export_cifshap_t(
        out_dir,
        shap_values=shap_pooled,
        expected_values=exp_pooled,
        shap_values_all_imp=shap_arr,
        expected_values_all_imp=exp_arr,
        times_abs=np.asarray(cifshap_times, dtype=float),
        cause_of_interest=int(cause),
        te_id=explain_ids,
        feature_names=colnames,
        pooled=True,
        meta=meta,
    )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="../BenchResults/METABRIC")
    ap.add_argument("--hp_metric", type=str, default="ibs", choices=["ibs", "loss", "cindex"], 
                    help="Metric used for inner-loop hyperparameter selection")
    ap.add_argument("--train_mode", type=str,default="fixed", choices=["fixed", "earlystop"], help="Whether to use validation-based early stopping during training")
    ap.add_argument("--out_root", type=str, default="../BenchResults/")
    ap.add_argument("--outer_folds", type=int, default=None, help="override; else read from manifest.json")
    ap.add_argument("--model", type=str, default="DeepHit")
    ap.add_argument("--dataset", type=str, default="METABRIC")
    ap.add_argument("--cause_of_interest", type=int, default=1)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--max_epochs", type=int, default=300) # 300 epochs used in DeSurv paper
    ap.add_argument("--patience", type=int, default=20) # used with earlystopping
    ap.add_argument("--scale", type=bool, default=True) 
    args = ap.parse_args()

    training = False
    interpretability = True
    curves = False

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
                scale = True
            )
            paths.append(p)

    if interpretability:
        # for METABRIC
        times_red = times[::2]

        for v in range(1, V+1):
            out_dir_v = out_root / args.dataset / "FGRP" / f"outer_{v}"
            ids_dir = out_dir_v / "cifshap_ids"

            nested_posthoc_interpretability(
                out_root=out_root,
                data_dir=data_dir,
                dataset=args.dataset,
                model_key=args.model,
                outer_fold=v,
                cause=1,
                cifshap_times=times_red,
                #cifshap_times=times,
                cifshap_bg_size=400,
                cifshap_n_explain=50,
                cifshap_nsamples=100,
                seed=123,
                scale=True,
                background_ids_path=ids_dir / f"background_ids_fold_{v}_imp_1_cause_1.csv",
                explain_ids_path=ids_dir / f"explain_ids_fold_{v}_imp_1_cause_1.csv",
            )

    if curves:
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
