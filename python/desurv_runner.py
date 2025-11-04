
from __future__ import annotations
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
from typing import Dict, List, Optional, Tuple

# from classes.py
from classes import ODESurvMultiple


def _seed_all(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def _to_tensor(x: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
    return torch.tensor(x, dtype=dtype)

def _make_loader(x: np.ndarray,
                 t: np.ndarray,
                 e: np.ndarray,
                 batch_size: int,
                 shuffle: bool,
                 drop_last: bool = False) -> DataLoader:
    """Loader to tensors"""
    ds = TensorDataset(_to_tensor(x, torch.float32),
                       _to_tensor(t, torch.float32),
                       _to_tensor(e, torch.long))
    return DataLoader(ds, batch_size=batch_size, pin_memory=True, shuffle=shuffle, drop_last=drop_last)


def _default_search_space(xdim: int) -> List[Dict]:
    """ Default grid for hyperparameter tunning """
    return [
        dict(lr=1e-3,  hidden_dim=32),
        dict(lr=5e-4,  hidden_dim=64),
        dict(lr=1e-3,  hidden_dim=64),
        dict(lr=2e-4,  hidden_dim=128),
    ]

def _standardize_fit(x: np.ndarray):
    x = np.asarray(x, dtype=np.float32)
    mean = x.mean(axis=0, dtype=np.float64)
    std  = x.std(axis=0, dtype=np.float64, ddof=0)
    std[std == 0.0] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)

def _standardize_apply(x: np.ndarray, mean: np.ndarray, std: np.ndarray):
    x = np.asarray(x, dtype=np.float32)
    return ((x - mean) / std).astype(np.float32)

def _normalize_times_fit(t: np.ndarray):
    t = np.asarray(t, dtype=np.float32)
    tmax = float(np.max(t))

    return (t / tmax).astype(np.float32), tmax

def _normalize_times_apply(times_abs: np.ndarray, tmax: float):
    t = np.asarray(times_abs, dtype=np.float32)
    return np.clip(t, 0.0, tmax) / tmax

def _eval_val_loss(model: ODESurvMultiple, loader: DataLoader) -> float:
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for x, t, k in loader:
            idx = torch.argsort(t)
            x_ = x[idx, :].to(model.odenet.device)
            t_ = t[idx].to(model.odenet.device)
            k_ = k[idx].to(model.odenet.device)
            # forwadr pass 
            loss = model.forward(x_, t_, k_) 
            bs = x_.shape[0]
            tot += float(loss.item())
            n += bs
    if n == 0:
        raise ValueError("Validation loader is empty.")
    return tot / n


def tune_and_fit_desurv(x_train: np.ndarray,
                        t_train: np.ndarray,
                        e_train: np.ndarray,
                        inner_splits: List[Dict[str, List[int]]],
                        times: np.ndarray,
                        seed: int = 123,
                        search_space: Optional[List[Dict]] = None,
                        max_epochs: int = 300,
                        patience: int = 20,
                        batch_train: int = 128,
                        batch_val: int = 256) -> Dict:

    _seed_all(seed)

    x_train = np.asarray(x_train, dtype=np.float32)
    t_train = np.asarray(t_train, dtype=np.float32)
    e_train = np.asarray(e_train, dtype=np.int64)
    times = np.asarray(times, dtype=np.float32)

    # standarise columns
    #mean, scale = _standardize_fit(x_train)
    #x_train_s   = _standardize_apply(x_train, mean, scale)

    # shall we normalise time? it is done in the Desurv 
    #tmax = float(np.max(t_train))
    #t_norm = t_train #/ tmax

    t_norm, tmax = _normalize_times_fit(t_train)

    tr_loaders = []
    va_loaders = []

    for sp in inner_splits:
        tr_idx = np.asarray(sp["train"], dtype=int)
        va_idx = np.asarray(sp["val"], dtype=int)
        # loaders
        tr_loaders.append(_make_loader(x_train[tr_idx], t_norm[tr_idx], e_train[tr_idx],
                                       batch_size=batch_train, shuffle=True))
        va_loaders.append(_make_loader(x_train[va_idx], t_norm[va_idx], e_train[va_idx],
                                       batch_size=batch_val, shuffle=False))
    # causes
    K = int(np.max(e_train)) 

    xdim = int(x_train.shape[1])

    # use the default it not given
    search = list(search_space) if search_space is not None else _default_search_space(xdim)

    # as in R just performing hyperparameter tunning...
    best_cfg = None
    best_score = float("inf")

    # similar to grid search
    for cfg in search:
        cfg_lr = float(cfg.get("lr", 1e-3))
        cfg_hd = int(cfg.get("hidden_dim", 32))
        fold_losses = []
        # inner loop
        for trl, val in zip(tr_loaders, va_loaders):
            _seed_all(seed)
            model = ODESurvMultiple(cfg_lr, xdim, cfg_hd, num_risks=K)
            model.optimize(trl, n_epochs=max_epochs, logging_freq=1, data_loader_val=val, max_wait=patience)
            val_loss = _eval_val_loss(model, val)
            # store 
            fold_losses.append(val_loss)
        score = float(np.mean(fold_losses))
        if score < best_score:
            best_score = score
            best_cfg = dict(lr=cfg_lr, hidden_dim=cfg_hd)

    if best_cfg is None:
        raise RuntimeError("No configuration evaluated; check search_space and inner_splits.")

    monitor_val = va_loaders[0] if len(va_loaders) else None

    _seed_all(seed)

    final = ODESurvMultiple(best_cfg["lr"], xdim, best_cfg["hidden_dim"], num_risks=K)
    full_loader = _make_loader(x_train, t_norm, e_train, batch_size=batch_train, shuffle=True)
    final.optimize(full_loader, n_epochs=max_epochs, 
                   logging_freq=1, data_loader_val=monitor_val, 
                   max_wait=patience)
    final.eval()

    handle = {
        "model_state": final.state_dict(),
        "lr": float(best_cfg["lr"]),
        "hidden_dim": int(best_cfg["hidden_dim"]),
        "xdim": xdim,
        "n_risks": K,
        "tmax": float(tmax),
        #"scaler_mean": mean.astype(float).tolist(),
        #"scaler_scale": scale.astype(float).tolist(),
        "best_cfg": best_cfg
    }
    
    return handle

def predict_cif_desurv(fit_handle: Dict,
                       x_new: np.ndarray,
                       times: np.ndarray) -> np.ndarray:
    """Predictions of cif per times. Times can be vector of specific values
    or the whole unique times"""
    x_new = np.asarray(x_new, dtype=np.float32)
    times = np.asarray(times, dtype=np.float32)

    # get the ODESurv for fitting with the right configs
    m = ODESurvMultiple(float(fit_handle["lr"]),
                        int(fit_handle["xdim"]),
                        int(fit_handle["hidden_dim"]),
                        num_risks=int(fit_handle["n_risks"]))
    m.load_state_dict(fit_handle["model_state"])
    m.eval()

    #mean  = np.asarray(fit_handle["scaler_mean"], dtype=np.float32)
    #scale = np.asarray(fit_handle["scaler_scale"], dtype=np.float32)
    #x_new_s = _standardize_apply(x_new, mean, scale)

    tmax = float(fit_handle["tmax"])
    #times_norm = times / tmax
    #times_norm = times
    times_norm = _normalize_times_apply(times, tmax)

    n, _ = x_new.shape
    T = times.shape[0]
    K = int(fit_handle["n_risks"])

    # with no grad generate predictions
    with torch.no_grad():
        t_ = torch.tensor(np.concatenate([times_norm] * n, axis=0), dtype=torch.float32)        # [n*T]
        x_ = torch.tensor(np.repeat(x_new, repeats=times_norm.size, axis=0), dtype=torch.float32)  # [n*T, p]

        preds = m.predict(x_, t_)  # cifs [n*T, K]
        if isinstance(preds, tuple) and len(preds) == 2:
            cif_all, _ = preds
        else:
            cif_all = preds
        if not torch.is_tensor(cif_all):
            cif_all = torch.tensor(cif_all)

        arr = cif_all.detach().cpu().numpy().reshape(n, T, K)  # [n, T, K]
        cif = np.transpose(arr, (0, 2, 1))                     # [n, K, T]
    # return the cifs
    return cif