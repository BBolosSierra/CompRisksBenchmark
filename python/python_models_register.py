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
# we will use the custom from pycox notebook too:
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
    def fit_predict_cif(self, x_tr, t_tr, e_tr, x_va, t_va, e_va, times_abs, causes, cfg, seed, scale):
        raise NotImplementedError
    
    def save_fit(self, path: Path):
        raise NotImplementedError

    def load_fit(self, path: Path, cfg: dict, input_dim: int, n_risks: int):
        raise NotImplementedError
    
    def extract_importance(self, *, x_te, t_te, e_te, times_abs, causes, cause_of_interest: int, seed: int, scale: bool):
        if not self.supports_importance:
            return None
        imprt, ibs0 = utils.perm_importance_delta_ibs(
            self.predict_cif_raw,
            x_te, t_te, e_te,
            times_abs, causes,
            cause_of_interest=cause_of_interest,
            seed=seed,
            n_repeats=int(self.perm_repeats),
            scale = scale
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
        scale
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
        test_pred = self.predict_cif_raw(x_explain[: min(2, n_explain)], times_abs[: min(2, T)], scale = scale)
        test_pred = np.asarray(test_pred)

        shap_values = np.zeros((n_explain, p, T), dtype=np.float32)
        expected_values = np.zeros(T, dtype=np.float32)

        for m, t in enumerate(times_abs):
            t_arr = np.array([t], dtype=float)

            def f_scalar(X):
                X = np.asarray(X, dtype=float)
                cif = self.predict_cif_raw(X, t_arr, scale) 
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
        scale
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
            scale = scale
        )

############################## 
# Desurv model 
#############################
# DeSurv fit and predict cif
class DeSurvRegister(ModelRegister):
    name = "DeSurv"
    supports_importance = True
    supports_cifshap_t = True
    perm_repeats = 5
    
    def fit(self, x_tr, t_tr, e_tr, times_abs, causes, cfg, seed, scale,
            x_va=None, t_va=None, e_va=None): # in case of using early stopping
        torch.manual_seed(seed)
        np.random.seed(seed)

        x_tr = np.asarray(x_tr)
        t_tr = np.asarray(t_tr)
        e_tr = np.asarray(e_tr)

        use_val = bool(cfg.get("use_earlystop_val", False))

        # scaling
        if scale:
            xs_tr, _, scaler, bin_mask = utils._scale_mixed(x_tr, x_tr)
        else:
            xs_tr, _, scaler, bin_mask = x_tr, None, None, None

        tmax = float(np.max(t_tr))
        tt_tr = (t_tr / tmax).astype(np.float32)

        # true when there is earlystop only in the validation
        if use_val:
            x_va = np.asarray(x_va)
            t_va = np.asarray(t_va)
            e_va = np.asarray(e_va)

            if scale:
                xs_va = x_va.copy()
                xs_va[:, ~bin_mask] = scaler.transform(xs_va[:, ~bin_mask]).astype(np.float32)
            else:
                xs_va = x_va

            tt_va = (t_va / tmax).astype(np.float32)

            tr_loader, va_loader = utils._make_loaders(
                xs_tr, tt_tr, e_tr,
                xs_va, tt_va, e_va,
                batch_size=cfg["batch_size"]
            )
        # when there is not early stoping (fixed epochs)
        else:
            tr_loader, _ = utils._make_loaders(
                xs_tr, tt_tr, e_tr,
                xs_tr, tt_tr, e_tr,
                batch_size=cfg["batch_size"]
            )
            va_loader = None

        model = classes.ODESurvMultiple(
            cfg["lr"],
            xs_tr.shape[1],
            cfg["hidden_dim"],
            utils._count_risks(e_tr),
            **cfg.get("extra", {})
        ).to(DEVICE)

        model.optimize(
            tr_loader,
            n_epochs=cfg["max_epochs"],
            logging_freq=1,
            data_loader_val=va_loader, # none if no early stopping
            max_wait=cfg["patience"]
        )
        model.eval()

        # save
        self.last_torch_model = model
        self.last_tmax = float(tmax)
        self.last_t_chunk = int(cfg.get("t_chunk", 64))
        self.scaler = scaler
        self.num_mask = ~bin_mask if scaler else None
        self.last_state_dict = model.state_dict()

        self.last_meta = {
            "tmax": float(tmax),
            "scaler_mean": scaler.mean_.astype(float).tolist() if scaler else None,
            "scaler_scale": scaler.scale_.astype(float).tolist() if scaler else None,
            "used_cfg": dict(cfg),
            "train_n": int(len(x_tr)),
        }

        return self
    
    def save_fit(self, path: Path):
        path.mkdir(parents=True, exist_ok=True)

        torch.save(
            {
                "state_dict": self.last_torch_model.state_dict(),
                "tmax": self.last_tmax,
                "t_chunk": self.last_t_chunk,
                "scaler": self.scaler,
                "num_mask": self.num_mask,
                "meta": self.last_meta,
            },
            path / "fit.pt"
        )

    def load_fit(self, save_dir: Path, cfg: dict, input_dim: int, n_risks: int):
        ckpt = torch.load(save_dir / "fit.pt", map_location=DEVICE)

        model = classes.ODESurvMultiple(
            cfg["lr"],
            input_dim,
            cfg["hidden_dim"],
            n_risks,
            **cfg.get("extra", {})
        ).to(DEVICE)

        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        self.last_torch_model = model
        self.last_tmax = float(ckpt["tmax"])
        self.last_t_chunk = int(ckpt["t_chunk"])
        self.scaler = ckpt["scaler"]
        self.num_mask = ckpt["num_mask"]
        self.last_meta = ckpt["meta"]

        return self

    def fit_predict_cif(self, x_tr, t_tr, e_tr, x_va, t_va, e_va, times_abs, causes, cfg, seed, scale):
        x_va = np.asarray(x_va)
        t_va = np.asarray(t_va)
        e_va = np.asarray(e_va)

        self.fit(
            x_tr=x_tr,
            t_tr=t_tr,
            e_tr=e_tr,
            x_va=x_va, # only really used when ealy stopping
            t_va=t_va, # only really used when ealy stopping
            e_va=e_va, # only really used when ealy stopping
            times_abs=times_abs,
            causes=causes,
            cfg=cfg,
            seed=seed, 
            scale=scale
        )

        cif_va = self.predict_cif_raw(x_va, times_abs, scale)

        return np.asarray(cif_va, dtype=np.float32)


    def predict_cif_raw(self, x_raw, times_abs, scale):
        x_raw = np.asarray(x_raw)
        xs = x_raw.copy()

        if scale:
            xs[:, self.num_mask] = self.scaler.transform(xs[:, self.num_mask]).astype(np.float32)

        xs = xs.astype(np.float32)

        times_norm = (np.asarray(times_abs, dtype=float) / self.last_tmax).astype(np.float32)

        cif = utils._predict_cif_chunked(
            model=self.last_torch_model,
            X_scaled=xs,
            times_norm=times_norm,
            t_chunk=self.last_t_chunk
        )

        return np.asarray(cif, dtype=np.float32)


################
# Deephit
################

# https://github.com/chl8856/DeepHit/blob/master/get_main.py
# Decided to finally go with pycox https://github.com/havakv/pycox
# https://nbviewer.org/github/havakv/pycox/blob/master/examples/deephit_competing_risks.ipynb
# wrapper for deephits vanilla mlp
class SimpleMLP(torch.nn.Module):
    def __init__(self, mlp, K, T):
        super().__init__()
        self.mlp, self.K, self.T = mlp, K, T
    def forward(self, x):
        return self.mlp(x).view(x.size(0), self.K, self.T) 

# this is directly from: https://github.com/havakv/pycox/blob/3eccdd7fd9844a060f50fdcc315659f33a2d2dc1/examples/deephit_competing_risks.ipynb#L59
class CauseSpecificNet(torch.nn.Module):
    """Network structure similar to the DeepHit paper, but without the residual
    connections (for simplicity).
    """
    def __init__(self, in_features, num_nodes_shared, num_nodes_indiv, num_risks,
                 out_features, batch_norm=True, dropout=None):
        super().__init__()
        self.shared_net = tt.practical.MLPVanilla(
            in_features, num_nodes_shared[:-1], num_nodes_shared[-1],
            batch_norm, dropout,
        )
        self.risk_nets = torch.nn.ModuleList()
        for _ in range(num_risks):
            net = tt.practical.MLPVanilla(
                num_nodes_shared[-1], num_nodes_indiv, out_features,
                batch_norm, dropout,
            )
            self.risk_nets.append(net)

    def forward(self, input):
        out = self.shared_net(input)
        out = [net(out) for net in self.risk_nets]
        out = torch.stack(out, dim=1)
        return out

# this is actually very important, borrowed from pycox notebook
class LabTransform(LabTransDiscreteTime):
    def transform(self, durations, events):
        durations, is_event = super().transform(durations, events > 0)
        events[is_event == 0] = 0
        return durations, events.astype('int64')
    
class DeepHitRegister(ModelRegister):
    name = "DeepHit"
    supports_importance = True
    supports_cifshap_t: bool = True
    perm_repeats = 5 
    def fit(self, x_tr, t_tr, e_tr, times_abs, causes, cfg, seed, scale,
            x_va=None, t_va=None, e_va=None): # for the early stopping 
        
        x_tr = np.asarray(x_tr)
        t_tr = np.asarray(t_tr)
        e_tr = np.asarray(e_tr)

        # if early stopping included
        use_val = bool(cfg.get("use_earlystop_val", False))

        if scale:
            xs_tr, _, scaler, bin_mask = utils._scale_mixed(x_tr, x_tr)
            self.num_mask = ~bin_mask
            self.scaler = scaler
        else:
            xs_tr, _, scaler, bin_mask = x_tr, None, None, None
            self.num_mask = None
            self.scaler = None

        causes = np.asarray(causes, dtype=int)
        K = len(causes)

        cuts = np.asarray(times_abs, dtype=np.float32)

        if cuts.ndim != 1:
            raise ValueError("times_abs must be 1D")
        if len(cuts) < 2:
            raise ValueError("times_abs must contain at least 2 time points")
        if not np.all(np.isfinite(cuts)):
            raise ValueError("times_abs contains non-finite values")
        if not np.all(np.diff(cuts) > 0):
            raise ValueError("times_abs must be strictly increasing")
        
        labtrans = LabTransform(cuts=cuts)
        dur_idx, events = labtrans.transform(t_tr, e_tr)
        y_tr = (dur_idx.astype(np.int64), events.astype(np.int64))

        val_data = None
        if use_val:
            x_va = np.asarray(x_va)
            t_va = np.asarray(t_va)
            e_va = np.asarray(e_va)

            if scale:
                xs_va = x_va.copy()
                xs_va[:, self.num_mask] = self.scaler.transform(
                    xs_va[:, self.num_mask]
                ).astype(np.float32)
                xs_va = xs_va.astype(np.float32)
            else:
                xs_va = x_va.astype(np.float32)

            dur_idx_va, events_va = labtrans.transform(t_va, e_va.copy())
            y_va = (
                dur_idx_va.astype(np.int64),
                events_va.astype(np.int64)
            )

            val_data = (xs_va, y_va)

        in_features = xs_tr.shape[1]
        ex = cfg.get("extra", {})
        #num_nodes = [int(cfg["hidden_dim"]), int(cfg["hidden_dim"])]
        dropout = float(ex.get("dropout", 0.0))
        batch_norm = bool(ex.get("batch_norm", True))
        T = int(labtrans.out_features)

        Ntr = xs_tr.shape[0]
        bs = int(cfg["batch_size"])
        bs = min(bs, Ntr)

        if bs < 2:
            batch_norm = False
            bs = 1
        elif Ntr % bs == 1:
            bs -= 1
            if bs < 2:
                batch_norm = False
                bs = 1

        #mlp = tt.practical.MLPVanilla(
        #    in_features=in_features,
        #    num_nodes=num_nodes,
        #    out_features=labtrans.out_features * K,
        #    batch_norm=batch_norm,
        #    dropout=dropout
        #)

        #net = SimpleMLP(mlp, K, T)
        num_layers_shared = int(ex.get("num_layers_shared", 2))
        num_layers_indiv = int(ex.get("num_layers_indiv", 1))
        hidden_dim_shared = int(ex.get("hidden_dim_shared", cfg["hidden_dim"]))
        hidden_dim_indiv = int(ex.get("hidden_dim_indiv", hidden_dim_shared))

        if num_layers_shared < 1:
            raise ValueError("num_layers_shared must be >= 1")
        if num_layers_indiv < 0:
            raise ValueError("num_layers_indiv must be >= 0")

        num_nodes_shared = [hidden_dim_shared] * num_layers_shared
        num_nodes_indiv = [hidden_dim_indiv] * num_layers_indiv

        net = CauseSpecificNet(
            in_features=in_features,
            num_nodes_shared=num_nodes_shared,
            num_nodes_indiv=num_nodes_indiv,
            num_risks=K,
            out_features=T,
            batch_norm=batch_norm,
            dropout=dropout,
    )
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

        callbacks = None
        if use_val:
            if opt_name == "adamwr":
                callbacks = [tt.callbacks.EarlyStoppingCycle()]
            else:
                callbacks = [tt.callbacks.EarlyStopping(patience=int(cfg["patience"]))]

        model.fit(
            xs_tr, y_tr,
            batch_size=bs,
            epochs=epochs,
            callbacks=callbacks, # none when no early stopping
            verbose=False,
        )

        self.last_torch_model = model
        self.last_duration_index = np.asarray(labtrans.cuts, dtype=np.float32)

        self.last_meta = {
            "scaler_mean": scaler.mean_.astype(float).tolist() if scale else None,
            "scaler_scale": scaler.scale_.astype(float).tolist() if scale else None,
            "used_cfg": dict(cfg),
            "train_n": int(len(x_tr)),
        }

        return self

    def save_fit(self, save_dir: Path):
        self.last_torch_model.save_net(str(save_dir / "net.pt"))

        torch.save(
            {
                "duration_index": self.last_duration_index,
                "scaler": self.scaler,
                "num_mask": self.num_mask,
                "meta": self.last_meta,
            },
            save_dir / "fit_meta.pt"
        )
    def load_fit(self, save_dir: Path, cfg: dict, input_dim: int, n_risks: int):
        meta = torch.load(save_dir / "fit_meta.pt", map_location=DEVICE)

        duration_index = np.asarray(meta["duration_index"], dtype=np.float32)
        T = len(duration_index)

        ex = cfg.get("extra", {})
        dropout = float(ex.get("dropout", 0.0))
        batch_norm = bool(ex.get("batch_norm", True))

        num_layers_shared = int(ex.get("num_layers_shared", 2))
        num_layers_indiv = int(ex.get("num_layers_indiv", 1))
        hidden_dim_shared = int(ex.get("hidden_dim_shared", cfg["hidden_dim"]))
        hidden_dim_indiv = int(ex.get("hidden_dim_indiv", hidden_dim_shared))

        num_nodes_shared = [hidden_dim_shared] * num_layers_shared
        num_nodes_indiv = [hidden_dim_indiv] * num_layers_indiv

        net = CauseSpecificNet(
            in_features=input_dim,
            num_nodes_shared=num_nodes_shared,
            num_nodes_indiv=num_nodes_indiv,
            num_risks=n_risks,
            out_features=T,
            batch_norm=batch_norm,
            dropout=dropout,
        )

        lr = float(cfg["lr"])
        optimizer = tt.optim.Adam(lr=lr)

        alpha = float(ex.get("alpha", 0.2))
        sigma = float(ex.get("sigma", 0.1))

        model = DeepHit(
            net,
            optimizer,
            alpha=alpha,
            sigma=sigma,
            duration_index=duration_index,
        )

        model.load_net(str(save_dir / "net.pt"))

        self.last_torch_model = model
        self.last_duration_index = duration_index
        self.scaler = meta["scaler"]
        self.num_mask = meta["num_mask"]
        self.last_meta = meta["meta"]

        return self

    def fit_predict_cif(self, x_tr, t_tr, e_tr, x_va, t_va, e_va, times_abs, causes, cfg, seed, scale):
        x_va = np.asarray(x_va)
        t_va = np.asarray(t_va)
        e_va = np.asarray(e_va)

        self.fit(
            x_tr=x_tr,
            t_tr=t_tr,
            e_tr=e_tr,
            x_va=x_va, 
            t_va=t_va,
            e_va=e_va,
            times_abs=times_abs,
            causes=causes,
            cfg=cfg,
            seed=seed,
            scale=scale
        )
        if scale:
            xs_va = np.asarray(x_va).copy()
            xs_va[:, self.num_mask] = self.scaler.transform(xs_va[:, self.num_mask]).astype(np.float32)
            xs_va = xs_va.astype(np.float32)
        else:
            xs_va = np.asarray(x_va, dtype=np.float32).copy()

        cuts = np.asarray(times_abs, dtype=float)
        #labtrans = LabTransDiscreteTime(cuts=cuts)
        labtrans = LabTransform(cuts=cuts)
        dur_idx_va, events_va = labtrans.transform(t_va, e_va)
        y_va = (dur_idx_va.astype(np.int64), events_va.astype(np.int64))

        # when we want to extract the validation loss
        bs = int(cfg["batch_size"])
        bs = min(bs, max(1, len(xs_va)))

        last_val_loss = float(
            self.last_torch_model.score_in_batches(
                xs_va,
                y_va,
                batch_size=bs,
                eval_=True,
                mean=True,
                numpy=False
            )["loss"].item()
        )

        cif = self.last_torch_model.predict_cif(xs_va)
        cif_arr = np.asarray(cif, dtype=np.float32)
        cif_dim = np.transpose(cif_arr, (2, 1, 0)) 

        self.last_meta["last_val_loss"] = last_val_loss

        assert len(x_va) == len(t_va) == len(e_va), (
            f"VA mismatch inside model: x_va={len(x_va)}, t_va={len(t_va)}, e_va={len(e_va)}"
        )
        assert cif_dim.shape[0] == len(x_va), (
            f"Prediction mismatch inside model: cif_dim.shape={cif_dim.shape}, len(x_va)={len(x_va)}"
        )

        return np.asarray(cif_dim, dtype=np.float32)


    def predict_cif_raw(self, x_raw, times_abs, scale):
        x_raw = np.asarray(x_raw)
        xs = x_raw.copy()

        if scale:
            xs[:, self.num_mask] = self.scaler.transform(xs[:, self.num_mask]).astype(np.float32)
            xs = xs.astype(np.float32)
        else:
            xs = xs.astype(np.float32)

        cif = self.last_torch_model.predict_cif(xs)
        cif_arr = np.asarray(cif, dtype=np.float32)
        cif_dim = np.transpose(cif_arr, (2, 1, 0))

        model_times = np.asarray(self.last_duration_index, dtype=float)
        req_times = np.asarray(times_abs, dtype=float)

        idx = np.searchsorted(model_times, req_times)

        if np.any(idx >= len(model_times)) or np.any(model_times[idx] != req_times):
            raise ValueError(
                "Requested times_abs are not exactly contained in DeepHit duration_index. "
                f"Requested={req_times}, model_times={model_times}"
            )

        return cif_dim[:, idx, :]