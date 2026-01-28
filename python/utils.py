import numpy as np
import pandas as pd
from pathlib import Path
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

# deephit implementations
from metrics import c_index, weighted_c_index, CensoringProb
from metrics import concordance_td_pycox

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

    Y_test_ctd = (status_test == cause_of_interest).astype(int)
    
    c_deephit = {}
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
        c_val = weighted_c_index(
            T_train=T_train,
            Y_train=Y_train,
            Prediction=pred,
            T_test=T_test_full,
            Y_test=Y_test_ctd,
            Time=t,
        )
        c_deephit[float(t)] = c_val

    ## Antolini's from pycox
    cif_cause = out[:, cause_idx, :].T
    cif_cause = np.ascontiguousarray(cif_cause, dtype=float)

    # index of closest prediction time <= T_i
    cif_idx = np.searchsorted(times, T_test_full, side="right") - 1
    cif_idx = np.clip(cif_idx, 0, len(times) - 1).astype(np.int64)

    ctd_antolini = concordance_td_pycox(
        durations=T_test_full.astype(float),
        events=Y_test_ctd.astype(np.int32),
        cif=cif_cause,
        cif_idx=cif_idx
    )

    out_dict = {
        "c_deephit": c_deephit, # horizon-wise weighted_c_index
        "ctd_antolini": ctd_antolini  # single Antolini-style Ctd for this cause
    }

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

                # ids 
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
            for t, val in res_fold.get("c_deephit", {}).items():
                rows.append({
                    "model": model,
                    "fold": fold_idx,
                    "cause": cause,
                    "time": float(t),
                    "metric": "c_deephit",
                    "value": val,
                })

            ### Pycox Antolini does not evaluate at different times. 
            if "ctd_antolini" in res_fold:
                rows.append({
                    "model": model,
                    "fold": fold_idx,
                    "cause": cause,
                    "time": np.nan,
                    "metric": "ctd_antolini",
                    "value": float(res_fold["ctd_antolini"]),
                })

    df = pd.DataFrame(rows)

    df = df.groupby(
        ["model", "fold", "cause", "time", "metric"],
        as_index=False, 
        dropna=False,
    ).agg({"value": "first"})

    return df

### equivalent to R function 
def aggregate_out_of_sample(df, metric):

    d = df[df["metric"] == metric].copy()
    # only time for c_deephit
    use_time = ("time" in d.columns) and d["time"].notna().any()
    
    group_keys = ["model", "cause"]
    if use_time:
        group_keys.append("time")

    grouped = d.groupby(group_keys)["value"]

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
    for metric in ["c_deephit", "ctd_antolini"]:
        if metric in df.columns:
            out[metric] = aggregate_out_of_sample(df, metric)
    return out

### equivalent to R function 
def plot_out_of_sample(agg, metric="cidx", cause=None):
    df = agg.copy()
    if cause is not None:
        df = df[df["cause"] == cause]

    models = df["model"].unique()

    color_map = {
        "DeSurv":"#F8766D",
        "FGR":"#00BA38",
        "RSF":"#619CFF"
    }

    use_time = ("time" in df.columns) and df["time"].notna().any()

    fig, ax = plt.subplots()
    
    if use_time:
        for m in models:
            df_m = df[df["model"] == m].sort_values("time")
            color = color_map.get(m, None)
            ax.plot(df_m["time"], df_m["median"], label=m, color=color)
            ax.fill_between(df_m["time"], df_m["lwr"], df_m["upr"],
                            alpha=0.15, color=color)

        ax.set_xlabel("Time")
        ax.xaxis.set_major_locator(MultipleLocator(50))

    else:
        x = np.arange(len(models))
        for i, m in enumerate(models):
            df_m = df[df["model"] == m]
            row = df_m.iloc[0]
            y = row["median"]
            yerr = [[y - row["lwr"]], [row["upr"] - y]]
            color = color_map.get(m, None)

            ax.errorbar(
                x[i], y,
                yerr=yerr,
                fmt="o",
                color=color,
                capsize=4,
                label=m,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(models)
        ax.set_xlabel("Model")

    ax.set_ylabel(metric.upper())
    ax.set_yticks(np.arange(0.0, 1.01, 0.25))
    ax.set_ylim(0, 1)
    ax.legend(title="Model")
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.show()

def main():
    # configuration
    data_root = "../BenchResults"
    dataset = "GRI_imputed_mice"
    models = ("FGR", "RSF", "DeSurv", "csCPH", "FGRP")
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
    agg_cidx_deephit = aggregate_out_of_sample(df_summ, metric = "c_deephit")
    agg_cidx_antolini = aggregate_out_of_sample(df_summ, metric = "ctd_antolini")
    print(agg_cidx_antolini)
    # plot aggregated C-index
    plot_out_of_sample(agg_cidx_deephit, metric=("c_deephit"), cause=cause_of_interest)
    plot_out_of_sample(agg_cidx_antolini, metric=("ctd_antolini"), cause=cause_of_interest)



if __name__ == "__main__":
    main()