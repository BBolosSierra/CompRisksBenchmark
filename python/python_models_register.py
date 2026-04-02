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
## Just as done in the R code, we want to "register" the models "easily"
## The idea is that we do not need to write the fit_inner and all
## other functions per each model. But make each model use those functions. 

# then using this per each model
# https://docs.python.org/3/library/abc.html
class ModelRegister(ABC):
    name: str
    supports_importance: bool = False
    supports_cifshap_t: bool = False
    perm_repeats: int = 5

    @abstractmethod
    #def fit_predict_cif(self, x_tr, t_tr, e_tr, x_te, times_abs, causes, cfg, seed):
    def fit_predict_cif(self, x_tr, t_tr, e_tr, x_va, t_va, e_va, times_abs, causes, cfg, seed):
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
        Minimal CifSHAP(t) using shap.KernelExplainer.
        Assumes predict_cif_raw(x_raw, times_abs) returns shape (N, T, K).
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

        # sanity check on output shape
        test_pred = self.predict_cif_raw(x_explain[: min(2, n_explain)], times_abs[: min(2, T)])
        test_pred = np.asarray(test_pred)

        shap_values = np.zeros((n_explain, p, T), dtype=np.float32)
        expected_values = np.zeros(T, dtype=np.float32)

        for m, t in enumerate(times_abs):
            t_arr = np.array([t], dtype=float)

            def f_scalar(X):
                X = np.asarray(X, dtype=float)
                cif = self.predict_cif_raw(X, t_arr) 
                return np.asarray(cif[:, 0, cause_idx], dtype=float)

            explainer = shap.KernelExplainer(
                model=f_scalar,
                data=x_background
            )

            # decoposition of the shap check... Fk(t|xi) = expected value + sum(feature contributions(t))
            vals = explainer.shap_values(x_explain, nsamples=nsamples)
            vals_arr = np.asarray(vals, dtype=float)
            pred_now = f_scalar(x_explain)
            recon_now = float(explainer.expected_value) + vals_arr.sum(axis=1)

            print(
                "time =", t,
                "max_abs_error =", np.max(np.abs(pred_now - recon_now)),
                "mean_abs_error =", np.mean(np.abs(pred_now - recon_now))
            )

            shap_values[:, :, m] = np.asarray(vals, dtype=np.float32)
            expected_values[m] = np.float32(explainer.expected_value)

        mean_abs = np.mean(np.abs(shap_values), axis=0) 
        integrated = np.trapezoid(mean_abs, x=times_abs, axis=1).astype(np.float32)

        return {
            "shap_values": shap_values,
            "expected_values": expected_values,
            "times_abs": times_abs.astype(np.float32),
            "cause_of_interest": int(cause_of_interest),
            "feature_names": feature_names,
            "integrated_importance": integrated,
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

        use_val_loss_training = bool(cfg.get("use_val_loss_training", False))

        model.optimize(tr_loader, 
                       n_epochs=cfg["max_epochs"],
                       logging_freq=1, 
                       data_loader_val=va_loader if use_val_loss_training else None,
                       max_wait=cfg["patience"])
        model.eval()

        last_val_loss = model.evaluate_loss(va_loader)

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
        # maybe we can store this
        self.last_meta = {
            "tmax": tmax,
            # error in json if scaler is in 
            #"scaler": scaler,
            "best_val_loss": None if model.best_val_loss is None else float(model.best_val_loss),
            "last_val_loss": last_val_loss,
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

        dur_idx_va, events_va = labtrans.transform(t_va, e_va)
        
        y_va = (dur_idx_va.astype(np.int64), events_va.astype(np.int64))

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
        use_val_loss_training = bool(cfg.get("use_val_loss_training", False))

        best_val_loss = None
        last_val_loss = None

        # https://github.com/havakv/pycox/blob/3eccdd7fd9844a060f50fdcc315659f33a2d2dc1/examples/01_introduction.ipynb#L666
        if use_val_loss_training:
            early_stop = tt.callbacks.EarlyStopping(patience=patience)
            log = model.fit(
                xs_tr, y_tr,
                batch_size=bs,
                epochs=epochs,
                callbacks=[early_stop],
                val_data=(xs_va, y_va),
                verbose=False
            )
            best_val_loss = float(early_stop.cur_best)
        else:
            log = model.fit(
                xs_tr, y_tr,
                batch_size=bs,
                epochs=epochs,
                callbacks=None,
                verbose=False
            )
            # computing the overall validation loss without the early stopping
            last_val_loss = float(model.score_in_batches(xs_va,y_va,
                                          batch_size=bs,
                                          eval_=True,
                                          mean=True,
                                          numpy=False)["loss"].item())

        #model.fit(xs_tr, y_tr, batch_size=bs, epochs=epochs, callbacks=callbacks, verbose=False)
        
        # save
        self.last_torch_model = model
        self.last_duration_index = np.asarray(labtrans.cuts, dtype=np.float32)

        # predict
        cif = model.predict_cif(xs_va)
        cif_arr = np.asarray(cif, dtype=np.float32)
        # (K, T, N) -> (N, T, K)
        cif_dim = np.transpose(cif_arr, (2, 1, 0))
        # json-safe meta 
        self.last_meta = {
            "scaler_mean": scaler.mean_.astype(float).tolist(),
            "scaler_scale": scaler.scale_.astype(float).tolist(),
            "best_val_loss": best_val_loss,
            "last_val_loss": last_val_loss

        }
        #hp_metric="loss", train_mode="fixed" -> uses last_val_loss
        #hp_metric="loss", train_mode="earlystop" -> uses best_val_loss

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

        # just making sure we have the right times.
        model_times = np.asarray(self.last_duration_index, dtype=float)
        req_times = np.asarray(times_abs, dtype=float)

        idx = np.searchsorted(model_times, req_times)

        # require exact match
        if np.any(idx >= len(model_times)) or np.any(model_times[idx] != req_times):
            raise ValueError(
                "Requested times_abs are not exactly contained in DeepHit duration_index. "
                f"Requested={req_times}, model_times={model_times}"
            )
        return cif_dim[:, idx, :]

#################################################


# register here any other model


#################################################

