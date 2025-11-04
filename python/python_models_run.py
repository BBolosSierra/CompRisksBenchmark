import json, os, sys, argparse, glob
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

import pyarrow

import desurv_runner as db 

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
        x_te=x_te, t_te=t_te, e_te=e_te, te_idx=te_idx
    )

def build_inner_splits(fold_dir: Path, train_row_ids: np.ndarray):
    """Return Python inner_splits list with 0-based indices relative to train matrix order."""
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
    """Store paths considering model and dataset"""
    p = root / dataset / model / f"outer_{v}"
    p.mkdir(parents=True, exist_ok=True)
    return p

def remap_events_to_consecutive(e: np.ndarray):
    orig = sorted(int(x) for x in np.unique(e) if x != 0)
    map_dict = {c: i+1 for i, c in enumerate(orig)}
    e_new = np.where(e == 0, 0, [map_dict.get(int(z), 0) for z in e]).astype(np.int64)
    return e_new, map_dict, orig

def save_cif(out_dir: Path, cif: np.ndarray, times: np.ndarray,
                     row_ids: np.ndarray, causes: list[int]) -> Path:
    """Save the cifs"""
    n, K, T = cif.shape

    row_ids = np.asarray(row_ids)
    times   = np.asarray(times)

    rid_col   = np.repeat(row_ids, K * T)
    cause_vec = np.tile(np.repeat(np.arange(1, K+1), T), n)
    time_vec  = np.tile(times, n * K)

    cause_idx = np.arange(1, K+1)
    cause_labels = np.asarray(causes, dtype=int)

    rid_col   = np.repeat(row_ids, K*T)
    cause_vec = np.tile(np.repeat(cause_idx, T), n)
    time_vec  = np.tile(times, n*K)
    cif_vec   = cif.reshape(-1).astype(np.float32)

    df = pd.DataFrame({
        "row_id": rid_col,
        "cause":  cause_labels[cause_vec],
        "time":   time_vec,
        "cif":    cif_vec.astype(np.float32),
    })
    out_pq = out_dir / "cif.parquet"
    df.to_parquet(out_pq, index=False)

    return out_pq

def run_fold(v, man, times, data_dir: Path, out_root: Path, dataset: str, model: str, seed_base: int = 123, max_epochs: int = 300, patience: int = 20):
    feature_cols = man["features"]
    #load outer
    data = load_outer_fold(data_dir, v, feature_cols)
    # build inner
    inner_splits = build_inner_splits(data["fold_dir"], data["tr_idx"])

    e_tr_remap, map_dict, causes_sorted = remap_events_to_consecutive(data["e_tr"])

    # maybe we have to standarize cols

    # standarized time if we do then we need to do it with times too
    tmax_tr = float(np.max(data["t_tr"]))
    times_eval = np.asarray(times, dtype=np.float32)
    times_eval = times_eval[times_eval <= tmax_tr]

    #handle = db.tune_and_fit_desurv(
    #    x_train=data["x_tr"],
    #    t_train=data["t_tr"],
    #    e_train=data["e_tr"],
    #    inner_splits=inner_splits,
    #    times=times,
    #    seed=seed_base + v,
    #    max_epochs=max_epochs,
    #    patience=patience
    #)

    handle = db.tune_and_fit_desurv(
        x_train=data["x_tr"],
        t_train=data["t_tr"],
        e_train=e_tr_remap,
        inner_splits=inner_splits,
        times=times_eval,
        seed=seed_base + v,
        max_epochs=max_epochs,
        patience=patience
    )

    #predict cifs, times is evaluation times, and 
    cif = db.predict_cif_desurv(handle, data["x_te"], times=times)
    store_dir = build_store_paths(out_root, dataset, model, v)
    causes = np.unique(sorted(data["e_tr"]))

    #N, K, T = cif.shape
    #rng = np.random.default_rng(56)
    #m = min(50, N)
    #idx = rng.choice(N, size=m, replace=False)

    #plt.figure(figsize=(7, 5))
    # shape -> (T, m): each column is one patient's curve
    #Y = cif[idx, 0, :].T
    #plt.plot(times, Y, linewidth=1, alpha=0.7)
    #plt.ylim(0, 1)
    #plt.xlabel("time")
    #plt.ylabel("CIF (risk 1)")
    #plt.title(f"Risk 1 CIFs for {m} patients")
    #plt.grid(True, alpha=0.3)
    #plt.tight_layout()
    #plt.show()
    
    pq_path = save_cif(store_dir, cif, times, data["te_idx"], causes)

    # metadata to store the best config too.. 
    (store_dir / "meta.json").write_text(json.dumps({
            "best_cfg": handle.get("best_cfg", None),
            "tmax_train": float(handle["tmax"]),
            # error when it is an array insteasd
            "causes": [int(c) for c in causes], 
            "n_test": int(cif.shape[0]),
            "K": int(cif.shape[1]),
            "T": int(cif.shape[2])
        }, indent=2))

    return str(pq_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="../BenchResults/SyntheticData_2")
    ap.add_argument("--out_root", type=str, default="../BenchResults/")
    ap.add_argument("--outer_folds", type=int, default=None, help="override; else read from manifest.json")
    #ap.add_argument("--model", type=str, required=True, default = "DeSurv") 
    #ap.add_argument("--dataset", type=str, required=True, default= "SyntheticData_1") 
    ap.add_argument("--model", type=str, default = "DeSurv") 
    ap.add_argument("--dataset", type=str, default= "SyntheticData_2")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--max_epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=20)
    args = ap.parse_args()

    training = False

    # get the paths
    out_root = Path(args.out_root)
    data_dir = Path(args.data_dir)

    man, times = load_manifest_times(data_dir)
    V = args.outer_folds or int(man["outer_folds"])

    if training:
        paths = []
        for v in range(1, V + 1):
        # run desurv, this needs to be extended to other mdodels
            p = run_fold(v, man, times, data_dir=data_dir, out_root=out_root, 
                            dataset = args.dataset, model = args.model, seed_base=args.seed, max_epochs=args.max_epochs, patience=args.patience)
            paths.append(p)
    else:
        # plot results
        plt.figure(figsize=(7, 5))

        base = data_dir / Path(args.model)
        folds = sorted(base.glob("outer_*"))
        print(f"{len(folds)} folds found")

        for fold in folds:
            df = pd.read_parquet(fold / "cif.parquet")
            cause_label = sorted(df["cause"].unique())[0]
            df_cause1 = df[df["cause"] == cause_label]
            uids = df_cause1["row_id"].unique()
            rng = np.random.default_rng(args.seed)
            pick = rng.choice(uids, size=min(50, len(uids)), replace=False)

        for rid in pick:
                g = df_cause1[df_cause1["row_id"] == rid].sort_values("time")
                plt.plot(g["time"], g["cif"], alpha=0.5)

        plt.xlabel("time")
        plt.ylabel(f"CIF (cause {cause_label})")
        plt.title("DeSurv CIFs across folds — cause 1")
        plt.ylim(0, 1)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()

    # next couple of things to do about DeSurv, calculate its metrics from R packages
    # look at why do they standarize time, and if we need to do that... I think we do. 
    # store loss
    # best config for which cause? need to read the paper