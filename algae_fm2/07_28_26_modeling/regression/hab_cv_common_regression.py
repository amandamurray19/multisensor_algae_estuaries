"""
hab_cv_common_regression.py

Shared data loading, sample weighting, CV loop, and metric utilities for
XGBoost regression on cell_count_log_fin and microcystin_log_fin.

Supports three CV strategies:
  - run_cv:          random stratified CV (cv_random)
  - run_loc_cv:      spatial CV (loc_group)
  - run_temporal_cv: temporal holdout (train < split_year, test >= split_year)

Sample weighting crosses estuary_region with a bloom flag derived from the
RAW target value (see BLOOM_THRESHOLDS), mirroring the classification module,
which crosses estuary_region with the observed `binary` label. Note this
weights observations by where their own outcome falls, so the fitted model
estimates the conditional mean under a reweighted distribution in which
high-concentration observations are over-represented.
"""

import os

import numpy as np
import optuna
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_PATH = os.environ.get(
    "HAB_DATA_PATH",
    "/hpc/home/alm75/ondemand/algae_fm2/07_28_26_download/"
    "embeddings_50pct_native_0729_C.csv",
)
SPLIT_PATH = os.environ.get(
    "HAB_SPLIT_PATH",
    "/hpc/home/alm75/ondemand/algae_fm2/07_28_26_download/csvs/"
    "model_data_withsplit_50pct_0729.csv",
)

FOLDS_COL = "cv_random"
SPLIT_YEAR = 2025

# raw-scale cutoffs used to build the weighting flag. Targets are stored
# log1p-transformed, so these are compared against expm1(target).
BLOOM_THRESHOLDS = {
    "cell_count_log_fin":  20000.0,   # cells/mL
    "microcystin_log_fin": 2.0,       # ug/L
}

ESTUARY_REGION_MAP = {
    "Chesapeake Bay Mainstem":      "Chesapeake_Bay",
    "James River":                  "Chesapeake_Bay",
    "Potomac River":                "Chesapeake_Bay",
    "Rappahannock River":           "Chesapeake_Bay",
    "York River":                   "Chesapeake_Bay",
    "Tangier/Pocomoke Sound":       "Chesapeake_Bay",
    "Patuxent River":               "Chesapeake_Bay",
    "Severn River":                 "Chesapeake_Bay",
    "Chester River":                "Chesapeake_Bay",
    "Piankatank River/Mobjack Bay": "Chesapeake_Bay",
    "Honga River":                  "Chesapeake_Bay",
    "Choptank River":               "Chesapeake_Bay",
    "Eastern Bay":                  "Chesapeake_Bay",
    "Patapsco/Gunpowder Rivers":    "Chesapeake_Upper",
    "Elk/Sassafras Rivers":         "Chesapeake_Upper",
    "Susquehanna River":            "Chesapeake_Upper",
    "Albemarle Sound":              "Albemarle_Pamlico",
    "Neuse River":                  "Albemarle_Pamlico",
    "Pamlico/Pungo Rivers":         "Albemarle_Pamlico",
    "Delaware Bay":                 "Other",
    "Maryland Inland Bays":         "Other",
    "Charleston Harbor":            "Other",
    "Stono/North Edisto Rivers":    "Other",
    "Winyah Bay":                   "Other",
    "Savannah River":               "Other",
}


def get_n_jobs(default=-1):
    cpus = os.environ.get("SLURM_CPUS_PER_TASK")
    return int(cpus) if cpus else default


def load_data(path=DATA_PATH, split_path=SPLIT_PATH):
    df = pd.read_csv(path)
    df_model = pd.read_csv(split_path)
    df["id_dt"] = df["id_dt"].astype(str)
    df_model["id_dt"] = df_model["id_dt"].astype(str)

    df = pd.merge(
        df,
        df_model[["id_dt", "cell_count", "microcystin", "date"]],
        on="id_dt", how="left",
    ).drop_duplicates()

    df["cell_count_log_fin"]  = np.log1p(df["cell_count"])
    df["microcystin_log_fin"] = np.log1p(df["microcystin"])
    df["date"] = pd.to_datetime(df["date"])

    df["estuary_region"] = df["EST_NAME"].map(ESTUARY_REGION_MAP).fillna("Other")
    df["base_id_dt"] = df["id_dt"].astype(str).str.replace("_bef$", "", regex=True)
    emb_cols = [c for c in df.columns if c.startswith("emb_")]
    return df, emb_cols


def bloom_flag(data, target_col, thresholds=BLOOM_THRESHOLDS):
    """1 where the RAW target exceeds its cutoff, else 0.

    Targets are stored log1p-transformed, so expm1 recovers the measured
    value. Rows with a missing target return 0; in practice the training
    frame is filtered to labelled rows before this is called.
    """
    if target_col not in thresholds:
        raise KeyError(f"no bloom threshold defined for {target_col!r}; "
                       f"have {sorted(thresholds)}")
    raw = np.expm1(data[target_col].astype(float).to_numpy())
    return (raw > thresholds[target_col]).astype(int)


def compute_sample_weight(data, bef_weight, balance_power, weight_cap=None,
                          target_col=None, verbose=False):
    """
    Inverse frequency of the crossed (estuary_region, bloom flag) cell, where
    the flag marks raw target values above BLOOM_THRESHOLDS[target_col]. A
    high-concentration observation in a region where those are rare is
    weighted more than one in a region where they are common -- then a flat
    downweight for rows whose id_dt contains "_bef". weight_cap clips extreme
    per-row weights coming from very small cells.

    Cells are counted over ROWS, and no per-observation division is applied,
    so an in situ observation matched to several images contributes several
    times. This matches the classification module.
    """
    if target_col is None:
        raise ValueError("target_col is required to build the bloom flag")

    flag = bloom_flag(data, target_col)
    tmp = pd.DataFrame({"region": data["estuary_region"].to_numpy(),
                        "flag": flag})
    cell_n = tmp.groupby(["region", "flag"])["flag"].transform("size")

    w = cell_n.to_numpy(dtype=float) ** (-balance_power)
    w = w * (len(w) / w.sum())
    if weight_cap is not None:
        w = np.minimum(w, weight_cap)
        w = w * (len(w) / w.sum())

    bef_mask = data["id_dt"].astype(str).str.contains("_bef", na=False).to_numpy()
    w = w * np.where(bef_mask, bef_weight, 1.0)

    if verbose:
        tmp["w"] = w
        print(f"  weighting cells for {target_col} "
              f"(raw cutoff {BLOOM_THRESHOLDS[target_col]:,g}):")
        print(tmp.groupby(["region", "flag"])["w"]
              .agg(["size", "mean"]).round(3).to_string())

    return w


def aggregate_predictions(frame, sensor_col="sensor", debug=False):
    frame = frame.copy()
    frame["id_dt"] = frame["id_dt"].astype(str)
    frame["_is_bef"] = frame["id_dt"].str.contains("_bef$", na=False)
    frame["base_id_dt"] = (
        frame["base_id_dt"]
        .fillna(frame["id_dt"].str.replace("_bef$", "", regex=True))
        .astype(str)
    )
    frame["priority"] = (~frame["_is_bef"]).astype(int)

    # normalize fold col to cv_random for consistent output
    if "cv_random" not in frame.columns:
        for candidate in ["loc_group", "cv_group"]:
            if candidate in frame.columns:
                frame["cv_random"] = frame[candidate]
                break

    agg_dict = dict(
        base_id_dt=("base_id_dt", "first"),
        priority=("priority", "max"),
        pred=("pred", "mean"),
        EST_NAME=("EST_NAME", "first"),
        estuary_class=("estuary_class", "first"),
        estuary_region=("estuary_region", "first"),
        cv_random=("cv_random", "first"),
        sensor=(sensor_col, lambda s: "+".join(sorted(s.unique()))),
        orig_id_dt=("id_dt", "first"),
    )

    for col in ["cell_count_log_fin", "microcystin_log_fin", "binary", "data_type"]:
        if col in frame.columns:
            agg_dict[col] = (col, "first")

    per_id = frame.groupby("id_dt", as_index=False).agg(**agg_dict)
    keep_idx = per_id.groupby("base_id_dt")["priority"].idxmax()
    agg = (
        per_id.loc[keep_idx]
        .drop(columns=["base_id_dt", "priority"])
        .reset_index(drop=True)
    )
    return agg


def regression_metrics(y_true, y_pred):
    mask = ~np.isnan(y_true)
    y_t = y_true[mask]
    y_p = y_pred[mask]
    if len(y_t) < 2:
        return {"rmse": np.nan, "mae": np.nan, "pearson_r": np.nan, "r2": np.nan, "n": len(y_t)}
    rmse = np.sqrt(mean_squared_error(y_t, y_p))
    mae  = mean_absolute_error(y_t, y_p)
    r2   = r2_score(y_t, y_p)
    pr, _ = pearsonr(y_t, y_p)
    return {"rmse": rmse, "mae": mae, "pearson_r": pr, "r2": r2, "n": int(mask.sum())}


def subgroup_metrics(g, target_col):
    y    = g[target_col].to_numpy(dtype=float)
    pred = g["pred"].to_numpy(dtype=float)
    return pd.Series(regression_metrics(y, pred))


def region_rmse_summary(oof, target_col):
    rmses = {}
    for region, g in oof.groupby("estuary_region"):
        valid = g[target_col].notna()
        if valid.sum() >= 5:
            rmses[region] = np.sqrt(
                mean_squared_error(g.loc[valid, target_col], g.loc[valid, "pred"])
            )
        else:
            rmses[region] = np.nan
    mean_rmse = float(np.nanmean(list(rmses.values())))
    return rmses, mean_rmse


def _build_test_fold(test_all, target_col, preds, folds_col):
    keep_cols = [
        "id_dt", "base_id_dt", "sensor", "EST_NAME", "estuary_class",
        "estuary_region", target_col,
    ]
    # Always include cv_random; add fold col under its real name if different
    for col in ["cv_random", folds_col, "binary", "data_type",
                "cell_count_log_fin", "microcystin_log_fin"]:
        if col in test_all.columns and col not in keep_cols:
            keep_cols.append(col)

    test_fold = test_all[[c for c in keep_cols if c in test_all.columns]].copy()

    # Ensure cv_random exists for aggregate_predictions
    if "cv_random" not in test_fold.columns and folds_col in test_fold.columns:
        test_fold["cv_random"] = test_fold[folds_col]

    test_fold["pred"] = preds
    return test_fold


def run_cv(df, feature_cols, target_col, model_factory,
           bef_weight, balance_power, weight_cap, trial=None,
           folds_col=FOLDS_COL):
    """Random stratified CV using folds_col (default: cv_random)."""
    folds = sorted(df[folds_col].unique())
    oof_rows, fold_metrics, running_rmses = [], [], []

    for step, holdout_fold in enumerate(folds):
        train_all = df[df[folds_col] != holdout_fold].copy()
        test_all  = df[df[folds_col] == holdout_fold].copy()

        train = train_all[train_all[target_col].notna()].copy()
        X_train = train[feature_cols]
        y_train = train[target_col].astype(float)
        X_test  = test_all[feature_cols]

        w_train = compute_sample_weight(train, bef_weight, balance_power,
                                        weight_cap, target_col=target_col,
                                        verbose=(step == 0 and trial is None))
        model = model_factory()
        model.fit(X_train, y_train, sample_weight=w_train)
        preds = model.predict(X_test)

        test_fold = _build_test_fold(test_all, target_col, preds, folds_col)
        oof_rows.append(test_fold)

        valid = test_fold[target_col].notna()
        fold_rmse = (
            np.sqrt(mean_squared_error(test_fold.loc[valid, target_col],
                                       test_fold.loc[valid, "pred"]))
            if valid.sum() >= 5 else np.nan
        )
        fold_metrics.append({"fold": holdout_fold, "n": int(valid.sum()), "rmse": fold_rmse})
        running_rmses.append(fold_rmse)

        if trial is not None:
            valid_rmses = [r for r in running_rmses if not np.isnan(r)]
            if valid_rmses:
                trial.report(float(np.mean(valid_rmses)), step=step)
                if trial.should_prune():
                    raise optuna.TrialPruned()

    oof_raw = pd.concat(oof_rows, ignore_index=True)
    oof = aggregate_predictions(oof_raw)
    return oof, pd.DataFrame(fold_metrics), oof_raw


def run_loc_cv(df, feature_cols, target_col, model_factory,
               bef_weight, balance_power, weight_cap, trial=None):
    """Spatial CV using loc_group as the fold column."""
    return run_cv(df, feature_cols, target_col, model_factory,
                  bef_weight, balance_power, weight_cap,
                  trial=trial, folds_col="loc_group")


def run_temporal_cv(df, feature_cols, target_col, model_factory,
                    bef_weight, balance_power, weight_cap,
                    split_year=SPLIT_YEAR):
    """
    Temporal holdout: train on all data before `split_year`, predict on
    `split_year` and later. Requires a 'date' column (datetime) in df.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    train_all = df[df["date"].dt.year < split_year].copy()
    test_all  = df[df["date"].dt.year >= split_year].copy()

    print(f"Temporal CV — train: {len(train_all)} rows "
          f"({train_all['date'].dt.year.min()}–{train_all['date'].dt.year.max()})")
    print(f"Temporal CV — test:  {len(test_all)} rows ({split_year}+)")

    train = train_all[train_all[target_col].notna()].copy()
    X_train = train[feature_cols]
    y_train = train[target_col].astype(float)
    X_test  = test_all[feature_cols]

    w_train = compute_sample_weight(train, bef_weight, balance_power,
                                    weight_cap, target_col=target_col,
                                    verbose=True)
    model = model_factory()
    model.fit(X_train, y_train, sample_weight=w_train)
    preds = model.predict(X_test)

    # add a dummy cv_random for compatibility
    test_all = test_all.copy()
    if "cv_random" not in test_all.columns:
        test_all["cv_random"] = 0

    test_fold = _build_test_fold(test_all, target_col, preds, "cv_random")
    oof = aggregate_predictions(test_fold)

    valid = oof[target_col].notna()
    fold_rmse = (
        np.sqrt(mean_squared_error(oof.loc[valid, target_col], oof.loc[valid, "pred"]))
        if valid.sum() >= 5 else np.nan
    )
    fold_df = pd.DataFrame([{"fold": f"temporal_{split_year}",
                             "n": int(valid.sum()), "rmse": fold_rmse}])
    return oof, fold_df, test_fold


def format_report(model_name, target_col, best_params, combined_score,
                  oof_metrics, region_rmses, mean_region_rmse,
                  fold_df, sensor_metrics, estuary_metrics, cv_type="random"):
    lines = []
    lines.append(f"MODEL: {model_name}")
    lines.append(f"TARGET: {target_col}")
    lines.append(f"CV TYPE: {cv_type}")
    lines.append(f"WEIGHTING CUTOFF: raw value > "
                 f"{BLOOM_THRESHOLDS.get(target_col, float('nan')):,g}")
    lines.append("")
    lines.append("BEST PARAMS")
    for k, v in best_params.items():
        lines.append(f"  {k}: {v}")

    lines.append("")
    lines.append(
        f"Combined objective (0.5*OOF RMSE + 0.5*mean region RMSE): {combined_score:.4f}  [lower is better]"
    )
    lines.append(f"Mean region RMSE: {mean_region_rmse:.4f}")
    for region, rmse in region_rmses.items():
        rmse_str = f"{rmse:.4f}" if not np.isnan(rmse) else "NaN (insufficient data)"
        lines.append(f"  {region}: {rmse_str}")

    lines.append("")
    lines.append(f"Fold RMSE: mean={fold_df['rmse'].mean():.4f}  std={fold_df['rmse'].std():.4f}")

    lines.append("")
    lines.append("OOF METRICS (rows with ground truth)")
    lines.append(f"  RMSE      : {oof_metrics['rmse']:.4f}")
    lines.append(f"  MAE       : {oof_metrics['mae']:.4f}")
    lines.append(f"  Pearson R : {oof_metrics['pearson_r']:.4f}")
    lines.append(f"  R2        : {oof_metrics['r2']:.4f}")
    lines.append(f"  N         : {oof_metrics['n']}")

    lines.append("")
    lines.append("SENSOR METRICS")
    lines.append(sensor_metrics.to_string(index=False))

    lines.append("")
    lines.append("ESTUARY METRICS")
    lines.append(estuary_metrics.to_string(index=False))

    return "\n".join(lines)