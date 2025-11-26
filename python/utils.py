import numpy as np
import pandas as pd
from pathlib import Path
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

# deephit implementations
from metrics import c_index, weighted_c_index, CensoringProb

#def cif_df_to_array(df_cif, df_test, model, time_col="time", cause_col="cause", rowid_col="row_id"):
#    return out, times, causes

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

    ctd_res = {}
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
        Y_test_ctd = (status_test == cause_of_interest).astype(int)
        ctd_val = weighted_c_index(
            T_train=T_train,
            Y_train=Y_train,
            Prediction=pred,
            T_test=T_test_full,
            Y_test=Y_test_ctd,
            Time=t,
        )
        ctd_res[float(t)] = ctd_val

    out_dict = {"ctd": ctd_res}
    if compute_brier:
        out_dict["brier"] = brier_res
    return out_dict

def run_all_models(
    data_root="../BenchResults",
    dataset="METABRIC",
    models=("FGR", "RSF", "DeSurv"),
    outer_folds=5,
    time_col="time",
    status_col="event",
    sample_curves = True, 
    seed = 34,
    cause_of_interest=1,
):
    base = Path(data_root) / dataset
    results = {m: [None] * outer_folds for m in models}
    
    rng = np.random.default_rng(seed)

    for model in models:
        for v in range(1, outer_folds + 1):
            fold_dir_model = base / model / f"outer_{v}"
            cif_path = fold_dir_model / "cif.parquet"

            fold_dir_common = base / f"outer_{v}"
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

            if model in ("RSF", "FGR"):
                # R model need an arrangement for correct cifs
                cif_vec = df_cif["cif"].to_numpy()
                # R uses column-major order so that we mimic this with order="F"
                out = cif_vec.reshape((n, K, Tm), order="F")

            elif model in ("DeSurv"):
                # we need to map because the way the df_test is saved in R
                row_index = pd.Categorical(
                    df_cif["row_id"], categories=df_test["row_id"], ordered=True
                ).codes
                cause_index = pd.Categorical(
                    df_cif["cause"], categories=causes, ordered=True
                ).codes
                time_index = pd.Categorical(
                    df_cif["time"], categories=times, ordered=True
                ).codes

                cif_vec = df_cif["cif"].to_numpy()
                out = np.empty((n, K, Tm), dtype=float)
                out[row_index, cause_index, time_index] = cif_vec


            ## plot random curvees
            if sample_curves:
                # choose cause label and its index
                if cause_of_interest is not None:
                    cause_label = cause_of_interest
                else:
                    cause_label = np.sort(causes)[0]

                cause_idx = list(causes).index(cause_label)

                # ids in terms of *row index* (0..n-1), like R's sample(seq_len(n))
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

    return results

### equivalent to R function 
def summarize_out_of_sample(results, cause=1):

    rows = []

    for model, folds in results.items():
        for fold_idx, res_fold in enumerate(folds, start=1):
            # C(t)-index weighted
            for t, val in res_fold.get("ctd", {}).items():
                rows.append({
                    "model": model,
                    "fold": fold_idx,
                    "cause": cause,
                    "time": float(t),
                    "cidx": val,
                })

    df = pd.DataFrame(rows)

    df = (df.groupby(["model", "fold", "cause", "time"], as_index=False)
              .agg({"cidx": "first"}))
    return df

### equivalent to R function 
def aggregate_out_of_sample(df, metric):

    d = df.dropna(subset=[metric])

    grouped = d.groupby(["model", "cause", "time"])[metric]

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
    for metric in ["cidx", "brier"]:
        if metric in df.columns:
            out[metric] = aggregate_out_of_sample(df, metric)
    return out

### equivalent to R function 
def plot_out_of_sample(agg, metric="cidx", cause=None):
    df = agg.copy()
    if cause is not None:
        df = df[df["cause"] == cause]

    models = df["model"].unique()

    fig, ax = plt.subplots()

    for m in models:
        df_m = df[df["model"] == m].sort_values("time")
        ax.plot(df_m["time"], df_m["median"], label=m)
        ax.fill_between(df_m["time"], df_m["lwr"], df_m["upr"], alpha=0.15)

    ax.set_xlabel("Time")
    ax.set_ylabel(metric.upper())
    ax.set_yticks(np.arange(0.0, 1.01, 0.25))
    ax.legend(title="Model")
    ax.set_ylim(0, 1)
    ax.xaxis.set_major_locator(MultipleLocator(50))
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.show()

def main():
    # configuration
    data_root = "../BenchResults"
    dataset = "METABRIC"
    models = ("FGR", "RSF", "DeSurv")
    outer_folds = 5
    cause_of_interest = 1

    # assess performance of all models
    results = run_all_models(
        data_root=data_root,
        dataset=dataset,
        models=models,
        outer_folds=outer_folds,
        time_col="time",
        status_col="event",
        cause_of_interest=cause_of_interest,
        seed=56,
        sample_curves=False,
    )

    # summarise over folds
    df_summ = summarize_out_of_sample(results, cause=cause_of_interest)

    # aggregate C-index over folds
    agg_cidx = aggregate_out_of_sample(df_summ, metric="cidx")

    # plot aggregated C-index
    plot_out_of_sample(agg_cidx, metric="cidx", cause=cause_of_interest)


if __name__ == "__main__":
    main()