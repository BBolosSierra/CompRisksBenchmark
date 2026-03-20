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
    supports_importance: bool = False
    perm_repeats: int = 5

    @abstractmethod
    def fit_predict_cif(self, x_tr, t_tr, e_tr, x_te, times_abs, causes, cfg, seed):
        raise NotImplementedError
    
    def extract_importance(self, *, x_te, t_te, e_te, times_abs, causes, cause_of_interest: int, seed: int):
        if not self.supports_importance:
            return None
        imprt, ibs0 = utils.perm_importance_delta_ibs(
            self.predict_cif_raw,
            x_te, t_te, e_te,
            times_abs, causes,
            cause_of_interest=cause_of_interest,
            seed=seed,
            n_repeats=int(self.perm_repeats),
        )
        return {"imprt": imprt, "ibs0": ibs0}
    
    def _kernel_cifshap_t(
        self,
        *,
        x_background,
        x_explain,
        times_abs,
        cause_of_interest: int,
        feature_names=None,
        nsamples=100,
    ):
        """
        Minimal CIF-SHAP(t) using shap.KernelExplainer.
        Assumes predict_cif_raw(x_raw, times_abs) returns shape (N, T, K).
        User-facing cause labels are assumed to be 1..K.
        """
        x_background = np.asarray(x_background, dtype=float)
        x_explain = np.asarray(x_explain, dtype=float)
        times_abs = np.asarray(times_abs, dtype=float)

        if x_background.ndim != 2:
            raise ValueError(f"x_background must be 2D, got shape {x_background.shape}")
        if x_explain.ndim != 2:
            raise ValueError(f"x_explain must be 2D, got shape {x_explain.shape}")

        n_explain, p = x_explain.shape
        T = len(times_abs)

        if feature_names is None:
            feature_names = [f"x{j}" for j in range(p)]
        else:
            feature_names = list(feature_names)

        cause_idx = int(cause_of_interest) - 1
        if cause_idx < 0:
            raise ValueError("cause_of_interest must be >= 1")

        # sanity check on output shape
        test_pred = self.predict_cif_raw(x_explain[: min(2, n_explain)], times_abs[: min(2, T)])
        test_pred = np.asarray(test_pred)

        shap_values = np.zeros((n_explain, p, T), dtype=np.float32)
        expected_values = np.zeros(T, dtype=np.float32)

        for m, t in enumerate(times_abs):
            t_arr = np.array([t], dtype=float)

            def f_scalar(X):
                X = np.asarray(X, dtype=float)
                cif = self.predict_cif_raw(X, t_arr)   # (N, 1, K)
                return np.asarray(cif[:, 0, cause_idx], dtype=float)

            explainer = shap.KernelExplainer(
                model=f_scalar,
                data=x_background
            )

            vals = explainer.shap_values(x_explain, nsamples=nsamples)
            shap_values[:, :, m] = np.asarray(vals, dtype=np.float32)
            expected_values[m] = np.float32(explainer.expected_value)

        mean_abs = np.mean(np.abs(shap_values), axis=0)   # (P, T)
        integrated = np.trapezoid(mean_abs, x=times_abs, axis=1).astype(np.float32)

        return {
            "shap_values": shap_values,                 # (N_explain, P, T)
            "expected_values": expected_values,         # (T,)
            "times_abs": times_abs.astype(np.float32),
            "cause_of_interest": int(cause_of_interest),
            "feature_names": feature_names,
            "integrated_importance": integrated,        # (P,)
        }

    def extract_cifshap_t(
        self,
        *,
        x_background,
        x_explain,
        times_abs,
        cause_of_interest: int,
        feature_names=None,
        nsamples=100,
        seed: int = 0,
    ):
        if not self.supports_cifshap_t:
            return None

        np.random.seed(int(seed))

        return self._kernel_cifshap_t(
            x_background=x_background,
            x_explain=x_explain,
            times_abs=times_abs,
            cause_of_interest=cause_of_interest,
            feature_names=feature_names,
            nsamples=nsamples,
        )
    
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
    supports_importance = True
    supports_cifshap_t = True
    perm_repeats = 5

    def fit_predict_cif(self, x_tr, t_tr, e_tr, x_va, t_va, e_va, times_abs, causes, cfg, seed):
        torch.manual_seed(seed)
        np.random.seed(seed)
        #scaler = StandardScaler().fit(x_tr)
        #xs_tr = scaler.transform(x_tr).astype(np.float32)
        #xs_va = scaler.transform(x_va).astype(np.float32)
        xs_tr, xs_va, scaler, bin_mask = utils._scale_mixed(x_tr, x_va)
        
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
        # keeping track of non-binary, the categoricals have been one-hot-encoded (coverted into binaries by other functions in utils)
        self.num_mask = ~bin_mask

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
    
    def predict_cif_raw(self, x_raw, times_abs):
        x_raw = np.asarray(x_raw)
        xs = x_raw.copy()
        xs[:, self.num_mask] = self.scaler.transform(xs[:, self.num_mask]).astype(np.float32)

        times_norm = (np.asarray(times_abs, float) / self.last_tmax).astype(np.float32)

        cif = utils._predict_cif_chunked(
            model=self.last_torch_model,
            X_scaled=xs.astype(np.float32),
            times_norm=times_norm,
            t_chunk=64
        )
        return np.asarray(cif, np.float32)
    
MODEL_REGISTRY["DeSurv"] = DeSurvRegister()

################
# Deephit
################

# https://github.com/chl8856/DeepHit/blob/master/get_main.py
# Decided to finally go with pycox https://github.com/havakv/pycox
# https://nbviewer.org/github/havakv/pycox/blob/master/examples/deephit_competing_risks.ipynb
class DeepHitRegister(ModelRegister):
    name = "DeepHit"
    supports_importance = True
    supports_cifshap_t: bool = True
    perm_repeats = 5 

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
        xs_tr, xs_va, scaler, bin_mask = utils._scale_mixed(x_tr, x_va)
        self.num_mask = ~bin_mask
        self.scaler = scaler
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
        
        Ntr = xs_tr.shape[0]
        bs = int(cfg["batch_size"])

        # avoiding that there is batch norm when only 1 
        bs = min(bs, Ntr)
        if bs < 2:
            batch_norm = False
            bs = 1
        elif Ntr % bs == 1:
            bs -= 1  # avoid a final batch of size 1
            if bs < 2:
                batch_norm = False
                bs = 1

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
        self.last_duration_index = np.asarray(labtrans.cuts, dtype=np.float32)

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
    # for the extract of features
    def predict_cif_raw(self, x_raw, times_abs):
        x_raw = np.asarray(x_raw)
        xs = x_raw.copy()

        xs[:, self.num_mask] = self.scaler.transform(xs[:, self.num_mask]).astype(np.float32)
        xs = xs.astype(np.float32)

        cif = self.last_torch_model.predict_cif(xs)
        cif_arr = np.asarray(cif, dtype=np.float32)

        cif_dim = np.transpose(cif_arr, (2, 1, 0))
        
        return cif_dim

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
             cause_of_interest: int, HP_GRID: dict, *,do_cifshap_t: bool = False,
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
    outer_pairs = utils._split_pairs(outer_fold_dir, "train", "test")
    # after transforming with remake_X
    outer_items = [utils._load_pair(trp, tep, feature_cols) for (trp, tep) in outer_pairs]
    m_outer = len(outer_items)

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

    ci_target = int(np.where(causes == int(cause_of_interest))[0][0])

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
            # Inner cv when there are imputed datasets due to missingness...
            if tr1.exists() and va1.exists():
                inner_pairs = utils._split_pairs(idir, "train", "val") 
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
                    #ibs_ks.append(np.asarray(ibs_k, float))
                    ibs_ks.append(float(np.asarray(ibs_k)[ci_target]))

                    if DEVICE.type == "cuda":
                        torch.cuda.empty_cache()

                #cfg_mat[:, fi, gi] = np.mean(np.stack(ibs_ks, axis=0), axis=0)
                cfg_mat[fi, gi] = float(np.mean(ibs_ks))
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
                #cfg_mat[:, fi, gi] = ibs_out
                cfg_mat[fi, gi] = ibs_out[ci_target]

            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()

            # store the ibs 
            #cfg_mat[:, fi, gi] = ibs_out

        # store
        #scores.append({"cfg": cfg, "mean_val": float(np.nanmean(vals)), "std_val": float(np.nanstd(vals))})
    
    # Continue to fit best parameters on the outer folds now. 

    # average ibs across inner folds, separated per cause 
    #cfg_av = np.nanmean(cfg_mat, axis=1)

    # best grid per cause
    #best_idx = np.nanargmin(cfg_av, axis=1)
    
    #best_cfg_by_cause = {}
    #for ci, k in enumerate(causes):
    #    cfg = dict(HP_GRID[int(best_idx[ci])])
    #    cfg["t_chunk"] = 64
    #    best_cfg_by_cause[int(k)] = cfg
    
    out_dir = utils.build_store_paths(out_root, dataset, model, v)

    cfg_av = np.nanmean(cfg_mat, axis=0)   # mean across inner folds
    best_gi = int(np.nanargmin(cfg_av))

    best_cfg = dict(HP_GRID[best_gi])
    best_cfg["t_chunk"] = 64

    selection_payload = {
        "cause_of_interest": int(cause_of_interest),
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

    # going throught the outer loop
    for m, o in enumerate(outer_items, start=1):
        s_m = s_refit + 10_000 * m
        torch.manual_seed(s_m)
        np.random.seed(s_m)

        cif_m, meta_m = _refit_and_predict(
            registered_model,
            o["x_tr"], o["t_tr"], o["e_tr"],
            o["x_te"], o["t_te"], o["e_te"],
            times_abs=times_abs,
            causes=causes,
            best_cfg=best_cfg,
            seed=s_m, # s_k before, had a mistake. 
            max_epochs=max_epochs,
            patience=patience
        )

        preds.append(np.asarray(cif_m, np.float32))
        metas.append(meta_m)

        # importance for this imputation
        imp_payload = registered_model.extract_importance(
            x_te=o["x_te"], t_te=o["t_te"], e_te=o["e_te"],
            times_abs=times_abs, causes=causes,
            cause_of_interest=int(cause_of_interest),
            seed=int(s_m),
        )
        if imp_payload is not None:
            imprt_items.append(imp_payload["imprt"])

        ###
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
            )

            if cifshap_payload is not None:
                cifshap_items.append(cifshap_payload["shap_values"])
                cifshap_expected_items.append(cifshap_payload["expected_values"])
                if cifshap_te_id is None:
                    cifshap_te_id = te_id_explain


    # pool importance
    if len(imprt_items) > 0:
        imp_arr = np.stack(imprt_items, axis=0) 
        payload = {
            "method": "permutation_delta_ibs",
            "cause_of_interest": int(cause_of_interest),
            "imprt_pooled": imp_arr.mean(axis=0).tolist(),
            "imprt_std_between_imp": (imp_arr.std(axis=0, ddof=1).tolist() if imp_arr.shape[0] > 1 else None),
            "colnames": outer_items[0].get("colnames"),
        }
        (out_dir / "importance.json").write_text(json.dumps(payload, indent=2))

    if do_cifshap_t and len(cifshap_items) > 0:
        shap_arr = np.stack(cifshap_items, axis=0)        # (M, Nexp, P, Tsub)
        exp_arr = np.stack(cifshap_expected_items, axis=0)  # (M, Tsub)

        shap_pooled = shap_arr.mean(axis=0)
        exp_pooled = exp_arr.mean(axis=0)

        meta_cifshap = {
            "m": int(len(cifshap_items)),
            "cause_of_interest": int(cause_of_interest),
            "time_idx": cifshap_time_idx.tolist(),
            "times_abs": times_shap.tolist(),
            "n_explained": int(shap_pooled.shape[0]),
            "n_background_max": int(cifshap_bg_size),
            "nsamples": int(cifshap_nsamples),
        }

        utils._export_cifshap_t(
            out_dir,
            shap_values=shap_pooled,
            expected_values=exp_pooled,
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
    ap.add_argument("--data_dir", type=str, default="../BenchResults/HD")
    ap.add_argument("--out_root", type=str, default="../BenchResults/")
    ap.add_argument("--outer_folds", type=int, default=None, help="override; else read from manifest.json")
    ap.add_argument("--model", type=str, default="DeepHit")
    ap.add_argument("--dataset", type=str, default="HD")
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

    # Default hyperparamter grid used for all different datasets
    HP_GRID_DEFAULT_DEEPHIT = hyperparam_dics.HP_GRID_DEFAULT_DEEPHIT
    HP_GRID_DEFAULT_DESURV = hyperparam_dics.HP_GRID_DEFAULT_DESURV
    # Grid used for my own little dataset (not inlcuded in this benchmark)
    HP_GRID_GRI_DESURV = hyperparam_dics.HP_GRID_GRI_DESURV
    HP_GRID_GRI_DEEPHIT = hyperparam_dics.HP_GRID_GRI_DEEPHIT

    datasets = {"METABRIC", "HD", "FRAMINGHAM", "SYN_DEEPHIT", "PBC_o3_i2_imputed_mice", "GRI_m_inner_3_imputed_mice"}
    if args.dataset in datasets and args.model == "DeepHit":
        HP_GRID = HP_GRID_DEFAULT_DEEPHIT
    elif args.dataset in datasets and args.model == "DeSurv":
        HP_GRID = HP_GRID_DEFAULT_DESURV
    elif "GRI" in args.dataset and args.model == "DeSurv":
        HP_GRID = HP_GRID_GRI_DESURV
    elif "GRI" in args.dataset and args.model == "DeepHit":
        #HP_GRID = HP_GRID_GRI_DEEPHIT
        HP_GRID = HP_GRID_GRI_DEEPHIT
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
                HP_GRID = HP_GRID, 
                # shap stuff
                do_cifshap_t=False,
                cifshap_bg_size=50,
                cifshap_n_explain=25,
                cifshap_time_idx=None,
                cifshap_nsamples=100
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
