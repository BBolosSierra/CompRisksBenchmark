'''
Template to include more models. 

A new model can be added by customising the fit_predict_cif function.
'''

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

import utils
import utils_DeepHit

import classes # Desurv classes
import class_DeepHit # Deephit classes
import torchtuples as tt
from pycox.models import DeepHit
from pycox.preprocessing.label_transforms import LabTransDiscreteTime
###########

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


#### all the code has been developed was based on DeSurv first, but we
## want to make sure that any other model can be added easily to the benchmark
## Just as done in the R code, we want to "register" the models easily 
## The idea is that we do not need to write the fit_inner and all
## other functions per each model. But make each model use those functions. 
## This can help as a template...

# then using this per each model
# https://docs.python.org/3/library/abc.html
class ModelRegister(ABC):
    name: str
    @abstractmethod
    def fit_predict_cif(self, x_tr, t_tr, e_tr, x_te, times_abs, causes, cfg, seed):
        raise NotImplementedError
MODEL_REGISTRY = {}

# wrapper for deephits vanilla mlp
class Wrap(torch.nn.Module):
    def __init__(self, mlp, K, T):
        super().__init__()
        self.mlp, self.K, self.T = mlp, K, T
    def forward(self, x):
        return self.mlp(x).view(x.size(0), self.K, self.T) 
    
############################## 
# Desurv model 
#############################

# DeSurv fit and predict cif
class DeSurvRegister(ModelRegister):
    name = "DeSurv"

    def fit_predict_cif(self, x_tr, t_tr, e_tr, x_va, t_va, e_va, times_abs, causes, cfg, seed):
        torch.manual_seed(seed)
        np.random.seed(seed)
        #scaler = StandardScaler().fit(x_tr)
        #xs_tr = scaler.transform(x_tr).astype(np.float32)
        #xs_va = scaler.transform(x_va).astype(np.float32)
        xs_tr, xs_va, scaler = utils._scale_mixed(x_tr, x_va)

        tmax = float(np.max(t_tr))
        tt_tr = (t_tr / tmax).astype(np.float32)
        tt_va = (t_va / tmax).astype(np.float32)
        times_norm = (times_abs / tmax).astype(np.float32)

        tr_loader, va_loader = utils._make_loaders(xs_tr, tt_tr, e_tr,
                                            xs_va, tt_va, e_va,
                                            batch_size=cfg["batch_size"])

        model = classes.ODESurvMultiple(
            cfg["lr"], 
            xs_tr.shape[1], 
            cfg["hidden_dim"],
            utils._count_risks(e_tr), 
            **cfg.get("extra", {})
        ).to(DEVICE)

        model.optimize(tr_loader, 
                       n_epochs=cfg["max_epochs"],
                       logging_freq=1, 
                       data_loader_val=None,
                    max_wait=cfg["patience"])
        model.eval()

        #store: 
        self.last_torch_model = model
        self.last_tmax = float(tmax)
        self.scaler = scaler

        cif_va = utils._predict_cif_chunked(
            model, 
            xs_va, 
            times_norm,
            t_chunk=cfg.get("t_chunk", 64)
        ) 
        # maybe we can store this, do not know if it works yet
        self.last_meta = {
            "tmax": tmax,
            # error in json if scaler is in 
            #"scaler": scaler,
            "scaler_mean": scaler.mean_.astype(float).tolist(),
            "scaler_scale": scaler.scale_.astype(float).tolist(),
        }
        self.last_state_dict = model.state_dict()

        return np.asarray(cif_va, dtype=np.float32)
    
MODEL_REGISTRY["DeSurv"] = DeSurvRegister()

################
# Deephit
################

# https://github.com/chl8856/DeepHit/blob/master/get_main.py
# Decided to finally go with pycox https://github.com/havakv/pycox
# https://nbviewer.org/github/havakv/pycox/blob/master/examples/deephit_competing_risks.ipynb
class DeepHitRegister(ModelRegister):
    name = "DeepHit"

    def fit_predict_cif(self, x_tr, t_tr, e_tr, x_va, t_va, e_va, times_abs, causes, cfg, seed):
        # so Deephit has some compatibility isssues with tensorflow 2 and then
        # import tensorflow.compat.v1 as tf
        # https://www.tensorflow.org/api_docs/python/tf/compat/v1#functions
        # the I look at how to run deephit with pycox instead:
        # https://nbviewer.org/github/havakv/pycox/blob/master/examples/deephit_competing_risks.ipynb

        #tf.disable_v2_behavior()

        #tf.reset_default_graph()
        #np.random.seed(seed)
        #tf.set_random_seed(seed)

        # looking at import_data.py, they do standarization too 
        xs_tr, xs_va, scaler = utils._scale_mixed(x_tr, x_va)

        # in Deephit causes are >= 1 (censored is not an Event)
        causes = np.asarray(causes, dtype=int) 
        K = len(causes) # like num_Event
        T = len(times_abs) # like num_Category
        
        x_dim = np.shape(xs_tr)[1]

        t = np.asarray(t_tr, dtype=float).reshape(-1)
        # it needs indexing apparently
        #t_idx = np.searchsorted(times_abs, t, side="right") - 1
        #t_idx = np.clip(t_idx, 0, T - 1).astype(np.int32)
        #time_cat = t_idx[:, None]

        # this needs to be 0, 1, 2 ...  where censored is 0.
        e = np.asarray(e_tr, dtype=int).reshape(-1)
        #label = e[:, None]

        # i think they did the mask for computational purposes with tensorflow?
        # mask 1 is to calculate the log-likelihood loss
        # as in their code it is of: [N, K, T]
        #mask1 = utils_DeepHit.f_get_fc_mask2(time_cat, label, K, T)

        # mask 2 is to calculate the ranking loss
        # in their code and here: [N, T]
        #mask2 = utils_DeepHit.f_get_fc_mask3(time_cat, -1, num_Category=T)

        cuts = np.asarray(times_abs, dtype=float)
        labtrans = LabTransDiscreteTime(cuts=cuts)

        dur_idx, events = labtrans.transform(t_tr, e_tr)
        y_tr = (dur_idx.astype(np.int64), events.astype(np.int64))

        in_features = xs_tr.shape[1]
        num_nodes = [int(cfg["hidden_dim"]), int(cfg["hidden_dim"])]
        dropout = float(cfg.get("extra", {}).get("dropout", 0.0))
        T = int(labtrans.out_features) 
        batch_norm = bool(cfg.get("extra", {}).get("batch_norm", True))
        # just to avoid small minibach: 
        Ntr = xs_tr.shape[0]
        bs = int(cfg["batch_size"])
        
        '''bs = min(bs, Ntr)
        if bs < 2:
            bs = 2  # if Ntr==1, your fold is broken anyway
        if Ntr % bs == 1:
            bs = bs - 1
            if bs < 2:
                bs = 2'''

        # need a vanilla to give to deephit
        mlp = tt.practical.MLPVanilla(
            in_features=in_features,
            num_nodes=num_nodes,
            out_features=labtrans.out_features * K,
            batch_norm=batch_norm,
            dropout= dropout
        )

        net = Wrap(mlp, K, T)

        ex = cfg.get("extra", {})
        opt_name = ex.get("optimizer", "adam").lower()
        lr = float(cfg["lr"])

        if opt_name == "adam":
            wd = float(ex.get("weight_decay", 0.0))
            optimizer = tt.optim.Adam(lr=lr, weight_decay=wd)

        elif opt_name == "adamwr":
            dwd = float(ex.get("decoupled_weight_decay", 0.0))
            cycle_len = int(ex.get("cycle_len", 1))
            cycle_mult = int(ex.get("cycle_multiplier", 2))
            eta_mult = float(ex.get("cycle_eta_multiplier", 0.8))
            # inspired by the pycox notebook
            optimizer = tt.optim.AdamWR(
                lr=lr,
                decoupled_weight_decay=dwd,
                cycle_len=cycle_len,
                cycle_multiplier=cycle_mult,
                cycle_eta_multiplier=eta_mult,
            )
        else:
            raise ValueError(f"Unknown optimizer: {opt_name}")

        alpha = float(ex.get("alpha", 0.2))
        sigma = float(ex.get("sigma", 0.1))

        model = DeepHit(
            net,
            optimizer,
            alpha=alpha,
            sigma=sigma,
            duration_index=labtrans.cuts,
        )
        epochs = int(cfg["max_epochs"])
        patience = int(cfg["patience"])

        #callbacks = [tt.callbacks.EarlyStopping(patience=patience)]
        callbacks = None
        model.fit(xs_tr, y_tr, batch_size=bs, epochs=epochs, callbacks=callbacks, verbose=False)
        
        # save
        self.last_torch_model = model

        # predict
        cif = model.predict_cif(xs_va)
        cif_arr = np.asarray(cif, dtype=np.float32)
        # (K, T, N) -> (N, T, K)
        cif_dim = np.transpose(cif_arr, (2, 1, 0))

        # json-safe meta if you want
        self.last_meta = {
            "scaler_mean": scaler.mean_.astype(float).tolist(),
            "scaler_scale": scaler.scale_.astype(float).tolist(),
        }
        return np.asarray(cif_dim, dtype=np.float32)
    
        '''
        input_dims = {"x_dim": x_dim, "num_Event": K, "num_Category": T}
        
        # get grid 
        extra_cfg = cfg.get("extra", {})

        ACTIVATION_FN = {"relu": tf.nn.relu, "elu": tf.nn.elu, "tanh": tf.nn.tanh}
        act_name = extra_cfg.get("active_fn", "relu")

        network_settings = {
            "h_dim_shared": int(extra_cfg.get("h_dim_shared", cfg["hidden_dim"])),
            "num_layers_shared": int(extra_cfg.get("num_layers_shared", 1)),
            "h_dim_CS": int(extra_cfg.get("h_dim_CS", cfg["hidden_dim"])),
            "num_layers_CS": int(extra_cfg.get("num_layers_CS", 1)),
            "active_fn": ACTIVATION_FN.get(act_name, tf.nn.relu),
            # xavier_initializer fails: tf.contrib.layers.xavier_initializer()
            "initial_W": tf.glorot_uniform_initializer(),
        }

        alpha = float(extra_cfg.get("alpha", 1.0))
        beta  = float(extra_cfg.get("beta", 1.0))
        gamma = float(extra_cfg.get("gamma", 0.0))
        keep_prob = float(extra_cfg.get("keep_prob", 1.0))

        lr = float(cfg["lr"])
        bs = int(cfg["batch_size"])
        epochs = int(cfg["max_epochs"])

        # as in their code
        config = tf.ConfigProto()
        config.gpu_options.allow_growth = True

        with tf.Session(config=config) as sess:
            model = class_DeepHit.Model_DeepHit(sess, "DeepHit", input_dims, network_settings)
            sess.run(tf.global_variables_initializer())

            # in their code, they split around here, 
            # but we alredy did that
            N = xs_tr.shape[0]
            idx = np.arange(N)

            for ep in range(epochs):
                np.random.shuffle(idx)
                for j in range(0, N, bs):
                    b = idx[j:j+bs]
                    #DATA = (xs_tr[b], e[b].astype(np.float32), time_cat[b].astype(np.float32))
                    #MASK = (mask1[b], mask2[b])
                    x_mb = xs_tr[b].astype(np.float32)
                    k_mb = e[b].astype(np.float32).reshape(-1, 1)
                    t_mb = time_cat[b].astype(np.float32).reshape(-1, 1)
                    DATA = (x_mb, k_mb, t_mb)

                    MASK = (mask1[b].astype(np.float32), mask2[b].astype(np.float32))
                    PARAMETERS = (alpha, beta, gamma)
                    model.train(DATA, MASK, PARAMETERS, keep_prob, lr)
        return '''


MODEL_REGISTRY["DeepHit"] = DeepHitRegister()

#################################################


# register here any other model


#################################################

# Functions to be used: 

# for when hyperparameter tunning is based on IBS from riskregression
def _fit_inner2(registered_model: ModelRegister, 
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
    #print(f"[IBS] R returned  IBS={ibs_per_cause}")
    # maybe ? here wer take only for the cause_of interest? 

    return ibs_per_cause


def _refit_and_predict(
    registered_model: ModelRegister,
    x_tr, t_tr, e_tr,
    x_te, t_te, e_te,
    times_abs, causes,
    best_cfg, seed, max_epochs, patience
):
    cfg = dict(best_cfg)
    cfg["max_epochs"] = max_epochs
    cfg["patience"] = patience

    cif = registered_model.fit_predict_cif(x_tr, t_tr, e_tr, x_te, t_te, e_te, times_abs, causes, cfg, seed)

    meta = {
        "model": registered_model.name,
        "seed": int(seed),
        "best_cfg": best_cfg,

    }
    if hasattr(registered_model, "last_meta"):
        meta.update(registered_model.last_meta)

    return np.asarray(cif, np.float32), meta




# adapting the run fold to IBS hyperparameter selection
# mirroring the nested_cv.R 
def run_fold2(v: int, man: dict, times_abs: np.ndarray, data_dir: Path, out_root: Path,
             dataset: str, model: str, seed_base: int, max_epochs: int, patience: int,
             cause_of_interest: int, HP_GRID: dict) -> Path:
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
    outer_pairs = utils._split_pairs(outer_fold_dir, "train", "test")
    # after transforming with remake_X
    outer_items = [utils._load_pair(trp, tep, feature_cols) for (trp, tep) in outer_pairs]
    m_outer = len(outer_items)

    # reference outer m = 1 just to hget the number of causes present...
    ref = outer_items[0]
    causes = np.unique(ref["e_tr"][ref["e_tr"] != 0]).astype(int)

    K = len(causes)
    #F = len(inner)
    inner_dirs = utils._inner_fold_dirs(outer_fold_dir)
    F = len(inner_dirs)

    # mapping for indices.json fallback
    row_to_pos = {rid: i for i, rid in enumerate(ref["tr_id"])}

    # Hyperparameter grid
    HP_GRID = HP_GRID

    G = len(HP_GRID)

    # cfg_mat[cause, fold and grid ] = last ibs for that cause of that inner fold
    cfg_mat = np.full((K, F, G), np.nan, dtype=float)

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

            #ibs_out = _fit_inner2(
            #    x_tr[tr_idx], t_tr[tr_idx], e_tr[tr_idx],
            #    x_tr[va_idx], t_tr[va_idx], e_tr[va_idx],
            #    cfg, times_abs = times_abs, causes=causes, max_epochs=max_epochs, patience=patience
            #)
            # Inner cv when there are imputed datasets
            if tr1.exists() and va1.exists():
                inner_pairs = utils._split_pairs(idir, "train", "val")  # (train,val)
                ibs_ks = []
                for kk, (trp, vap) in enumerate(inner_pairs, start=1):
                    s_k = s + 10_000 * kk
                    torch.manual_seed(s_k); np.random.seed(s_k)

                    inner_item = utils._load_pair(trp, vap, feature_cols)
                    ibs_k =_fit_inner2(registered_model, 
                        inner_item["x_tr"], inner_item["t_tr"], inner_item["e_tr"],
                        inner_item["x_te"], inner_item["t_te"], inner_item["e_te"],
                        cfg, times_abs=times_abs, causes=causes,
                        seed = s_k, max_epochs=max_epochs, patience=patience,
                        cause_of_interest=cause_of_interest
                    )
                    ibs_ks.append(np.asarray(ibs_k, float))

                    if DEVICE.type == "cuda":
                        torch.cuda.empty_cache()

                cfg_mat[:, fi, gi] = np.mean(np.stack(ibs_ks, axis=0), axis=0)
            # Inner cv when there is no imputed datasets (complete data without missing values)
            else:
                idx = json.loads((idir / "indices.json").read_text())
                tr_idx = np.array([row_to_pos[str(x)] for x in idx["train_row_id"]], dtype=np.int64)
                va_idx = np.array([row_to_pos[str(x)] for x in idx["val_row_id"]], dtype=np.int64)

                ibs_out = _fit_inner2(registered_model,
                    ref["x_tr"][tr_idx], ref["t_tr"][tr_idx], ref["e_tr"][tr_idx],
                    ref["x_tr"][va_idx], ref["t_tr"][va_idx], ref["e_tr"][va_idx],
                    cfg, times_abs=times_abs, causes=causes,
                    seed = s, max_epochs=max_epochs, patience=patience,
                    cause_of_interest=cause_of_interest
                )
                cfg_mat[:, fi, gi] = ibs_out

            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()

            # store the ibs 
            #cfg_mat[:, fi, gi] = ibs_out

        # store
        #scores.append({"cfg": cfg, "mean_val": float(np.nanmean(vals)), "std_val": float(np.nanstd(vals))})
    
    # Continue to fit best parameters on the outer folds now. 

    # average ibs across inner folds, separated per cause 
    cfg_av = np.nanmean(cfg_mat, axis=1)

    # best grid per cause
    best_idx = np.nanargmin(cfg_av, axis=1)
    
    best_cfg_by_cause = {}
    for ci, k in enumerate(causes):
        cfg = dict(HP_GRID[int(best_idx[ci])])
        cfg["t_chunk"] = 64
        best_cfg_by_cause[int(k)] = cfg
    
    out_dir = utils.build_store_paths(out_root, dataset, model, v)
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
    #_refit_and_export2(
    #    x_tr, t_tr, e_tr,
    #    x_te, t_te, e_te,
    #    te_idx, times_abs, best_cfg_by_cause,
    #    out_dir, max_epochs, patience, s_refit, 
    #    cause_of_interest)

    ### we want to select our best parameter conf based on the cause of interest
    ### we are storing the best hyperm for both causes, but we will carry on just using 1
    ci = int(np.where(causes == int(cause_of_interest))[0][0])
    # best grid index for that cause
    best_gi = int(np.nanargmin(cfg_av[ci, :]))
    # single flat dict config
    best_cfg_cause_of_interest = dict(HP_GRID[best_gi])
    best_cfg_cause_of_interest["t_chunk"] = 64

    #for k in list(best_cfg_cause_of_interest.keys()):
    #    if type(k) is int and k != cause_of_interest:
    #        del best_cfg_cause_of_interest[k]

    #best_cfg_cause_of_interest = {cause_of_interest : best_cfg_by_cause[cause_of_interest] }
    colnames = outer_items[0].get("colnames")

    ## when there is only 1 single imputation
    if m_outer == 1:
        o = outer_items[0]
        cif, meta = _refit_and_predict(
            registered_model,
            o["x_tr"], o["t_tr"], o["e_tr"],
            o["x_te"], o["t_te"], o["e_te"],
            times_abs=times_abs, causes=causes,
            best_cfg=best_cfg_cause_of_interest,
            seed=s_refit, max_epochs=max_epochs, patience=patience
        )
        utils._export_predictions(out_dir, cif, o["te_id"], o["t_te"], o["e_te"], times_abs, causes, meta)

    # when there is multiple imputed datasets
    else:
        preds = []
        metas = []
        # to store the permutation across imputed datasets delta ibs
        imp_list = []
        ibs_o_list = []
        for kk, o in enumerate(outer_items, start=1):
            s_m = s_refit + 10_000 * kk
            torch.manual_seed(s_m); np.random.seed(s_m)

            cif_m, meta_m = _refit_and_predict(
                registered_model,
                o["x_tr"], o["t_tr"], o["e_tr"],
                o["x_te"], o["t_te"], o["e_te"],
                times_abs=times_abs, causes=causes,
                best_cfg=best_cfg_cause_of_interest,
                seed=s_k, max_epochs=max_epochs, patience=patience
            )
            preds.append(cif_m)
            metas.append(meta_m)

            ## PERMUTATION
            if registered_model.name == "DeSurv":
                # rearrange from (N, T, K) to (N, K, T) for r
                cif_o = np.transpose(cif_m, (0, 2, 1))
                #print("[IBS] calling R…")
                ibs_o = utils.compute_ibs_from_r(
                    o["t_te"], o["e_te"], cif_o, times_abs, causes)
                ibs_o = ibs_o[ci,-1]
                ibs_o_list.append(ibs_o)
                
                # we need a bunch of this
                rng = np.random.default_rng(seed_base)
                torch_model = registered_model.last_torch_model
                tmax = registered_model.last_tmax
                times_norm = (np.asarray(times_abs, float) / tmax).astype(np.float32)
                scaler = registered_model.scaler
                X_tr_raw = o["x_tr"]
                bin_mask = np.all((X_tr_raw == 0) | (X_tr_raw == 1) | np.isnan(X_tr_raw), axis=0)
                num_mask = ~bin_mask 

                xs_te_p = np.asarray(o["x_te"]).copy()
                xs_te_p[:, num_mask] = scaler.transform(xs_te_p[:, num_mask]).astype(np.float32)

                # Perturvate the matrix x_te 
                p = xs_te_p.shape[1]
                imp_m = np.zeros(p, dtype=float)
                
                for j in range(p):
                    deltas = []
                    # n = 5 repeats
                    for _ in range(5):
                        xs_p = xs_te_p.copy()    
                        # generate the array with perm indices
                        perm = rng.permutation(xs_p.shape[0])
                        xs_p[:, j] = xs_p[perm,j]
                        # predict
                        cif_p = utils._predict_cif_chunked(model=torch_model, X_scaled=xs_p, times_norm=times_norm)
                        # traspose for t
                        cif_pt = np.transpose(cif_p, (0, 2, 1))
                        # compute perm IBS
                        ibs_p = utils.compute_ibs_from_r(o["t_te"], o["e_te"], cif_pt, times_abs, causes)
                        ibs_p = ibs_p[ci,-1]
                        deltas.append(ibs_p)
                    # delta IBS: difference between original and permutated.
                    imp_m[j] = float(np.mean(deltas) - ibs_o)
                imp_list.append(imp_m)
        # imp_list as long as many imputed datasets we got
        # imp_pooled is as long as the number of columns
        imp_pooled = np.mean(np.stack(imp_list, axis=0), axis=0) 
        imp_std_between_imp = np.std(np.stack(imp_list, axis=0), axis=0, ddof=1)
        (out_dir / "perm_importance.json").write_text(json.dumps({
            "imp_pooled": imp_pooled.tolist(),
            "imp_std_between_imp": imp_std_between_imp.tolist(),
            "colnames" : colnames
        }, indent=2))

        cif = np.mean(np.stack(preds, axis=0), axis=0)
        o0 = outer_items[0]
        meta = {
            "pooled": True,
            "m": len(outer_items),
            "cause_of_interest": int(cause_of_interest),
            "meta_per_imputation": metas,
        }
        
        utils._export_predictions(out_dir, cif, o0["te_id"], o0["t_te"], o0["e_te"], times_abs, causes, meta)
        
    
    return out_dir



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="../BenchResults/GRI_m_inner_3_imputed_mice")
    ap.add_argument("--out_root", type=str, default="../BenchResults/")
    ap.add_argument("--outer_folds", type=int, default=None, help="override; else read from manifest.json")
    ap.add_argument("--model", type=str, default="DeSurv")
    ap.add_argument("--dataset", type=str, default="GRI_m_inner_3_imputed_mice")
    ap.add_argument("--cause_of_interest", type=int, default=1)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--max_epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=20)
    args = ap.parse_args()

    training = True

    #rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_root = Path(args.out_root)
    data_dir = Path(args.data_dir)

    man, times = utils.load_manifest_times(data_dir)
    V = args.outer_folds or int(man["outer_folds"])

    HP_GRID_METABRIC_DESURV = [
        {"hidden_dim": 32,  "lr": 3e-4,  "batch_size": 128, "extra": {}},
        {"hidden_dim": 32,  "lr": 1e-3,  "batch_size": 128, "extra": {}},
        {"hidden_dim": 64,  "lr": 3e-4,  "batch_size": 128, "extra": {}},
        {"hidden_dim": 64,  "lr": 1e-3,  "batch_size": 128, "extra": {}},
        {"hidden_dim": 128, "lr": 3e-4,  "batch_size": 128, "extra": {}},
        {"hidden_dim": 128, "lr": 1e-3,  "batch_size": 128, "extra": {}},   
    ]

    # for GRI we do not need a big net. We are also using imputed data, a very small inner sets. 
    HP_GRID_GRI_DESURV = [
    # small model, conservative LR
    #{"hidden_dim": 16, "lr": 1e-4, "batch_size": 128, "extra": {"dropout": 0.0, "weight_decay": 1e-4}},
    #{"hidden_dim": 16, "lr": 3e-4, "batch_size": 128, "extra": {"dropout": 0.1, "weight_decay": 1e-4}},

    # medium model, still regularized
    #{"hidden_dim": 32, "lr": 1e-4, "batch_size": 128, "extra": {"dropout": 0.1, "weight_decay": 1e-4}},
    #{"hidden_dim": 32, "lr": 3e-4, "batch_size": 128, "extra": {"dropout": 0.2, "weight_decay": 1e-4}},
    #{"hidden_dim": 32, "lr": 1e-3, "batch_size": 128, "extra": {"dropout": 0.2, "weight_decay": 1e-4}},

    # higher capacity only with stronger regularization
    #{"hidden_dim": 64, "lr": 1e-4, "batch_size": 128, "extra": {"dropout": 0.2, "weight_decay": 1e-4}},
    #{"hidden_dim": 64, "lr": 3e-4, "batch_size": 128, "extra": {"dropout": 0.3, "weight_decay": 1e-4}},
    #{"hidden_dim": 64, "lr": 3e-4, "batch_size": 256, "extra": {"dropout": 0.3, "weight_decay": 1e-4}},
    {"hidden_dim": 16, "lr": 1e-4,  "batch_size": 128, "extra": {"dropout": 0.0, "weight_decay": 1e-4}},

    # test if you need smaller steps (common after imputation + one-hot)
    {"hidden_dim": 16, "lr": 5e-5,  "batch_size": 256, "extra": {"dropout": 0.0, "weight_decay": 1e-4}},
    {"hidden_dim": 16, "lr": 1e-4,  "batch_size": 256, "extra": {"dropout": 0.1, "weight_decay": 1e-4}},
    {"hidden_dim": 16, "lr": 2e-4,  "batch_size": 256, "extra": {"dropout": 0.1, "weight_decay": 1e-4}},
    # probe higher regularization (imputation noise tends to want this)
    {"hidden_dim": 16, "lr": 1e-4,  "batch_size": 256, "extra": {"dropout": 0.1, "weight_decay": 5e-4}},
    {"hidden_dim": 16, "lr": 1e-4,  "batch_size": 256, "extra": {"dropout": 0.2, "weight_decay": 1e-3}},

    # moderate capacity (your runs sometimes prefer this for cause 2)
    {"hidden_dim": 32, "lr": 5e-5,  "batch_size": 256, "extra": {"dropout": 0.1, "weight_decay": 1e-4}},
    {"hidden_dim": 32, "lr": 1e-4,  "batch_size": 256, "extra": {"dropout": 0.1, "weight_decay": 1e-4}},
    {"hidden_dim": 32, "lr": 1e-4,  "batch_size": 256, "extra": {"dropout": 0.2, "weight_decay": 5e-4}},
    {"hidden_dim": 32, "lr": 2e-4,  "batch_size": 256, "extra": {"dropout": 0.2, "weight_decay": 1e-4}},

    # high capacity only under strong regularization + small LR
    {"hidden_dim": 64, "lr": 5e-5,  "batch_size": 256, "extra": {"dropout": 0.2, "weight_decay": 5e-4}},
    {"hidden_dim": 64, "lr": 1e-4,  "batch_size": 256, "extra": {"dropout": 0.3, "weight_decay": 1e-3}},
    ]   

    # based on their code ...
    '''HP_GRID_METABRIC_DEEPHIT = [
    {"lr": 1e-4, "batch_size": 32,  "hidden_dim": 100,
     "extra": {"h_dim_shared": 100, "h_dim_CS": 100, "num_layers_shared": 2, "num_layers_CS": 2,
               "active_fn": "relu", "keep_prob": 0.6, "alpha": 1.0, "beta": 0.1, "gamma": 0.0}},
    {"lr": 1e-4, "batch_size": 32,  "hidden_dim": 100,
     "extra": {"h_dim_shared": 100, "h_dim_CS": 100, "num_layers_shared": 2, "num_layers_CS": 2,
               "active_fn": "relu", "keep_prob": 0.6, "alpha": 1.0, "beta": 0.5, "gamma": 0.0}},
    {"lr": 1e-4, "batch_size": 64,  "hidden_dim": 200,
     "extra": {"h_dim_shared": 200, "h_dim_CS": 200, "num_layers_shared": 2, "num_layers_CS": 2,
               "active_fn": "relu", "keep_prob": 0.6, "alpha": 1.0, "beta": 1.0, "gamma": 0.0}},
    {"lr": 1e-4, "batch_size": 64,  "hidden_dim": 200,
     "extra": {"h_dim_shared": 200, "h_dim_CS": 200, "num_layers_shared": 3, "num_layers_CS": 3,
               "active_fn": "elu",  "keep_prob": 0.6, "alpha": 1.0, "beta": 1.0, "gamma": 0.0}},
    {"lr": 1e-4, "batch_size": 128, "hidden_dim": 300,
     "extra": {"h_dim_shared": 300, "h_dim_CS": 300, "num_layers_shared": 3, "num_layers_CS": 3,
               "active_fn": "tanh", "keep_prob": 0.6, "alpha": 1.0, "beta": 3.0, "gamma": 0.0}},
    {"lr": 1e-4, "batch_size": 128, "hidden_dim": 300,
     "extra": {"h_dim_shared": 300, "h_dim_CS": 300, "num_layers_shared": 5, "num_layers_CS": 5,
               "active_fn": "relu", "keep_prob": 0.6, "alpha": 1.0, "beta": 5.0, "gamma": 0.0}},]'''
    '''
    HP_GRID_METABRIC_DEEPHIT = [
    {"hidden_dim": 64,  "lr": 1e-3, "batch_size": 128, "extra": {"dropout": 0.1, "alpha": 0.2, "sigma": 0.1}},
    {"hidden_dim": 64,  "lr": 3e-4, "batch_size": 128, "extra": {"dropout": 0.1, "alpha": 0.2, "sigma": 0.1}},
    {"hidden_dim": 128, "lr": 1e-3, "batch_size": 256, "extra": {"dropout": 0.2, "alpha": 0.2, "sigma": 0.1}},
    {"hidden_dim": 128, "lr": 3e-4, "batch_size": 256, "extra": {"dropout": 0.2, "alpha": 0.2, "sigma": 0.1}},]'''


    HP_GRID_METABRIC_DEEPHIT = [
    {
        "hidden_dim": 128, "lr": 1e-3, "batch_size": 256,
        "extra": {
            "optimizer": "adam",
            "weight_decay": 1e-4,
            "dropout": 0.2,
            "alpha": 0.2, "sigma": 0.1,
        }
    },
    {
        "hidden_dim": 128, "lr": 1e-2, "batch_size": 256,
        "extra": {
            "optimizer": "adamwr",
            "decoupled_weight_decay": 1e-2,
            "cycle_len": 1,
            "cycle_multiplier": 2,
            "cycle_eta_multiplier": 0.8,
            "dropout": 0.2,
            "alpha": 0.2, "sigma": 0.1,
        }
    }]

    HP_GRID_DEEPHIT = [
    # Adam
    {"hidden_dim": 32, "lr": 3e-4, "batch_size": 128,
     "extra": {"num_layers": 2, "batch_norm": True, "dropout": 0.1,
               "optimizer": "adam", "weight_decay": 1e-4,
               "alpha": 0.2, "sigma": 0.1}},
    {"hidden_dim": 32, "lr": 1e-3, "batch_size": 128,
     "extra": {"num_layers": 2, "batch_norm": True, "dropout": 0.1,
               "optimizer": "adam", "weight_decay": 1e-4,
               "alpha": 0.2, "sigma": 0.1}},

    {"hidden_dim": 64, "lr": 3e-4, "batch_size": 128,
     "extra": {"num_layers": 2, "batch_norm": True, "dropout": 0.2,
               "optimizer": "adam", "weight_decay": 5e-4,
               "alpha": 0.2, "sigma": 0.1}},
    {"hidden_dim": 64, "lr": 1e-3, "batch_size": 128,
     "extra": {"num_layers": 2, "batch_norm": True, "dropout": 0.2,
               "optimizer": "adam", "weight_decay": 5e-4,
               "alpha": 0.2, "sigma": 0.1}},

    {"hidden_dim": 64, "lr": 1e-4, "batch_size": 256,
     "extra": {"num_layers": 3, "batch_norm": True, "dropout": 0.3,
               "optimizer": "adam", "weight_decay": 1e-3,
               "alpha": 0.2, "sigma": 0.1}},
    {"hidden_dim": 128, "lr": 3e-4, "batch_size": 256,
     "extra": {"num_layers": 2, "batch_norm": True, "dropout": 0.3,
               "optimizer": "adam", "weight_decay": 1e-3,
               "alpha": 0.2, "sigma": 0.1}},

    # AdamWR 
    {"hidden_dim": 32, "lr": 1e-2, "batch_size": 128,
     "extra": {"num_layers": 2, "batch_norm": True, "dropout": 0.2,
               "optimizer": "adamwr",
               "decoupled_weight_decay": 1e-2,
               "cycle_len": 1, "cycle_multiplier": 2, "cycle_eta_multiplier": 0.8,
               "alpha": 0.2, "sigma": 0.1}},
    {"hidden_dim": 64, "lr": 1e-2, "batch_size": 128,
     "extra": {"num_layers": 2, "batch_norm": True, "dropout": 0.3,
               "optimizer": "adamwr",
               "decoupled_weight_decay": 1e-2,
               "cycle_len": 1, "cycle_multiplier": 2, "cycle_eta_multiplier": 0.8,
               "alpha": 0.2, "sigma": 0.1}},

    {"hidden_dim": 32, "lr": 5e-3, "batch_size": 256,
     "extra": {"num_layers": 2, "batch_norm": True, "dropout": 0.2,
               "optimizer": "adamwr",
               "decoupled_weight_decay": 5e-3,
               "cycle_len": 1, "cycle_multiplier": 2, "cycle_eta_multiplier": 0.8,
               "alpha": 0.2, "sigma": 0.1}},
    {"hidden_dim": 64, "lr": 5e-3, "batch_size": 256,
     "extra": {"num_layers": 2, "batch_norm": True, "dropout": 0.3,
               "optimizer": "adamwr",
               "decoupled_weight_decay": 5e-3,
               "cycle_len": 1, "cycle_multiplier": 2, "cycle_eta_multiplier": 0.8,
               "alpha": 0.2, "sigma": 0.1}},

    # rank loss temperature
    {"hidden_dim": 64, "lr": 3e-4, "batch_size": 128,
     "extra": {"num_layers": 2, "batch_norm": True, "dropout": 0.2,
               "optimizer": "adam", "weight_decay": 5e-4,
               "alpha": 0.2, "sigma": 0.05}},
    {"hidden_dim": 64, "lr": 3e-4, "batch_size": 128,
     "extra": {"num_layers": 2, "batch_norm": True, "dropout": 0.2,
               "optimizer": "adam", "weight_decay": 5e-4,
               "alpha": 0.2, "sigma": 0.2}},

    # for like metabric this might be useful
    {"hidden_dim": 128, "lr": 1e-3, "batch_size": 256,
     "extra": {"num_layers": 2, "batch_norm": True,
               "optimizer": "adam", "weight_decay": 1e-4,
               "dropout": 0.2, "alpha": 0.2, "sigma": 0.1}},
    {"hidden_dim": 128, "lr": 1e-2, "batch_size": 256,
     "extra": {"num_layers": 2, "batch_norm": True,
               "optimizer": "adamwr",
               "decoupled_weight_decay": 1e-2,
               "cycle_len": 1, "cycle_multiplier": 2, "cycle_eta_multiplier": 0.8,
               "dropout": 0.2, "alpha": 0.2, "sigma": 0.1}},
    ]

    HP_GRID_GRI_DEEPHIT = [
    # tiny nets (good default for small folds)
    {"hidden_dim": 16, "lr": 3e-4, "batch_size": 64,
     "extra": {"num_layers": 1, "batch_norm": False, "dropout": 0.1,
               "optimizer": "adam", "weight_decay": 1e-4,
               "alpha": 0.2, "sigma": 0.1}},
    {"hidden_dim": 16, "lr": 1e-3, "batch_size": 64,
     "extra": {"num_layers": 1, "batch_norm": False, "dropout": 0.2,
               "optimizer": "adam", "weight_decay": 5e-4,
               "alpha": 0.2, "sigma": 0.1}},

    # small nets, 2 layers
    {"hidden_dim": 32, "lr": 3e-4, "batch_size": 64,
     "extra": {"num_layers": 2, "batch_norm": False, "dropout": 0.1,
               "optimizer": "adam", "weight_decay": 1e-4,
               "alpha": 0.2, "sigma": 0.1}},
    {"hidden_dim": 32, "lr": 1e-3, "batch_size": 64,
     "extra": {"num_layers": 2, "batch_norm": False, "dropout": 0.2,
               "optimizer": "adam", "weight_decay": 5e-4,
               "alpha": 0.2, "sigma": 0.1}},
    {"hidden_dim": 32, "lr": 1e-4, "batch_size": 128,
     "extra": {"num_layers": 2, "batch_norm": False, "dropout": 0.3,
               "optimizer": "adam", "weight_decay": 1e-3,
               "alpha": 0.2, "sigma": 0.1}},

    # moderate nets (only if small nets underfit)
    {"hidden_dim": 64, "lr": 3e-4, "batch_size": 64,
     "extra": {"num_layers": 2, "batch_norm": False, "dropout": 0.2,
               "optimizer": "adam", "weight_decay": 5e-4,
               "alpha": 0.2, "sigma": 0.1}},
    {"hidden_dim": 64, "lr": 1e-4, "batch_size": 128,
     "extra": {"num_layers": 2, "batch_norm": False, "dropout": 0.3,
               "optimizer": "adam", "weight_decay": 1e-3,
               "alpha": 0.2, "sigma": 0.1}},
    {"hidden_dim": 64, "lr": 3e-4, "batch_size": 128,
     "extra": {"num_layers": 3, "batch_norm": False, "dropout": 0.3,
               "optimizer": "adam", "weight_decay": 1e-3,
               "alpha": 0.2, "sigma": 0.1}},

    # calibration-leaning variants (more NLL, less ranking)
    {"hidden_dim": 32, "lr": 3e-4, "batch_size": 64,
     "extra": {"num_layers": 2, "batch_norm": False, "dropout": 0.2,
               "optimizer": "adam", "weight_decay": 5e-4,
               "alpha": 0.5, "sigma": 0.1}},
    {"hidden_dim": 32, "lr": 3e-4, "batch_size": 64,
     "extra": {"num_layers": 2, "batch_norm": False, "dropout": 0.2,
               "optimizer": "adam", "weight_decay": 5e-4,
               "alpha": 0.8, "sigma": 0.1}},
    ]   



    #HP_GRID = HP_GRID_METABRIC if args.dataset == "METABRIC" else HP_GRID_GRI

    if args.dataset == "METABRIC" and args.model == "DeepHit":
        HP_GRID = HP_GRID_DEEPHIT
    elif args.dataset == "METABRIC" and args.model == "DeSurv":
        HP_GRID = HP_GRID_METABRIC_DESURV
    elif "GRI" in args.dataset and args.model == "DeSurv":
        HP_GRID = HP_GRID_GRI_DESURV
    elif "GRI" in args.dataset and args.model == "DeepHit":
        #HP_GRID = HP_GRID_GRI_DEEPHIT
        HP_GRID = HP_GRID_METABRIC_DEEPHIT
    else: 
        print("Hyperparameter grid not given.")
        raise 

    if training:
        paths = []
        for v in range(1, V + 1):
            # best hyperparameters based on IBS
            p = run_fold2(
                v=v, man=man, times_abs=times, data_dir=data_dir, out_root=out_root,
                dataset=args.dataset, model=args.model, seed_base=args.seed,
                max_epochs=args.max_epochs, patience=args.patience, cause_of_interest = args.cause_of_interest,
                HP_GRID = HP_GRID
            )
            # best hyperparameters based on their loss 
            '''p = run_fold(
                v=v, man=man, times_abs=times, data_dir=data_dir, out_root=out_root,
                dataset=args.dataset, model=args.model, seed_base=args.seed,
                max_epochs=args.max_epochs, patience=args.patience, HP_GRID = HP_GRID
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
