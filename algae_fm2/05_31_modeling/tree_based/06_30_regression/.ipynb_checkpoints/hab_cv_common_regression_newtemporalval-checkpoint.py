"""
hab_cv_common_regression.py

Shared data loading, sample weighting, CV loop, and metric utilities for
XGBoost regression on cell_count_log_fin and microcystin_log_fin.

Supports these CV strategies:
  - run_cv:                    random stratified CV (cv_random)
  - run_loc_cv:                spatial CV (loc_group)
  - run_temporal_cv:           global temporal holdout (train < 2025, test >= 2025)
  - run_temporal_cv_by_region: per-region temporal holdout (most recent frac
                               of images within each loc_group)
"""

import os

import numpy as np
import optuna
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_PATH = "/hpc/home/alm75/ondemand/algae_fm2/05_31_modeling/tree_based/embeddings_50pct_proposalB_3.csv"
FOLDS_COL = "cv_random"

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


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    df_model = pd.read_csv("/hpc/home/alm75/ondemand/algae_fm2/05_31_modeling/csvs/model_data_withsplit_50pct_0629.csv")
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


def compute_sample_weight(data, bef_weight, balance_power, weight_cap=None):
    cell_n = data.groupby("estuary_region")["estuary_region"].transform("size")
    w = cell_n.astype(float) ** (-balance_power)
    w = w * (len(w) / w.sum())

    if weight_cap is not None:
        w = np.minimum(w, weight_cap)
        w = w * (len(w) / w.sum())

    bef_mask = data["id_dt"].astype(str).str.contains("_bef", na=False)
    w = w * np.where(bef_mask, bef_weight, 1.0)

    return w.to_numpy()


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

        w_train = compute_sample_weight(train, bef_weight, balance_power, weight_cap)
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
                    bef_weight, balance_power, weight_cap):
    """
    Global temporal holdout: train on all data before 2025, predict on 2025.
    Requires a 'date' column (datetime) in df.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    train_all = df[df["date"].dt.year < 2025].copy()
    test_all  = df[df["date"].dt.year >= 2025].copy()

    print(f"Temporal CV — train: {len(train_all)} rows ({train_all['date'].dt.year.min()}–{train_all['date'].dt.year.max()})")
    print(f"Temporal CV — test:  {len(test_all)} rows (2025)")

    train = train_all[train_all[target_col].notna()].copy()
    X_train = train[feature_cols]
    y_train = train[target_col].astype(float)
    X_test  = test_all[feature_cols]

    w_train = compute_sample_weight(train, bef_weight, balance_power, weight_cap)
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
    fold_df = pd.DataFrame([{"fold": "temporal_2025", "n": int(valid.sum()), "rmse": fold_rmse}])
    return oof, fold_df, test_fold


def run_temporal_cv_by_region(df, feature_cols, target_col, model_factory,
                              bef_weight, balance_power, weight_cap,
                              region_col="loc_group", frac=0.10):
    """
    Per-region temporal holdout: hold out the most recent `frac` of images
    *within each region* (region_col, default loc_group), then train one
    pooled model on the older data and predict the held-out recent slice.

    Because different regions are sampled on different timelines, a single
    global date cut (as in run_temporal_cv) over- or under-represents regions
    depending on when they came online. Slicing the most-recent frac within
    each region gives every region a comparably sized "future" holdout.

    Splitting is done at the base_id_dt level so a sample and its _bef
    partner never straddle the train/test boundary.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    # representative date + region per base_id_dt (prefer the primary row's date)
    is_primary = ~df["id_dt"].astype(str).str.contains("_bef$", na=False)
    prim_date  = df[is_primary].groupby("base_id_dt")["date"].max()
    any_date   = df.groupby("base_id_dt")["date"].max()
    rep_date   = prim_date.reindex(any_date.index).fillna(any_date)
    rep_region = df.groupby("base_id_dt")[region_col].first()

    base = pd.DataFrame({"date": rep_date, region_col: rep_region}).dropna(subset=["date"])

    # most-recent `frac` of base_ids within each region -> test
    test_base_ids = set()
    for region, g in base.groupby(region_col):
        g = g.sort_values("date")
        n = len(g)
        if n < 2:
            continue  # too few to hold out without emptying train
        n_test = min(n - 1, max(1, int(np.ceil(frac * n))))
        test_base_ids.update(g.index[-n_test:])

    is_test   = df["base_id_dt"].isin(test_base_ids)
    train_all = df[~is_test].copy()
    test_all  = df[is_test].copy()

    print(f"Per-region temporal holdout ({region_col}, most recent {frac:.0%})")
    print(f"  train: {len(train_all)} rows / {train_all[region_col].nunique()} regions")
    print(f"  test:  {len(test_all)} rows / {test_all[region_col].nunique()} regions")

    # fit once on pooled history, predict pooled future
    train = train_all[train_all[target_col].notna()].copy()
    X_train, y_train = train[feature_cols], train[target_col].astype(float)
    X_test = test_all[feature_cols]

    w_train = compute_sample_weight(train, bef_weight, balance_power, weight_cap)
    model = model_factory()
    model.fit(X_train, y_train, sample_weight=w_train)
    preds = model.predict(X_test)

    test_all = test_all.copy()
    test_all["pred"] = preds

    # per-region fold table (computed on un-aggregated rows, like run_cv)
    fold_rows = []
    for region, g in test_all.groupby(region_col):
        valid = g[target_col].notna()
        rmse = (np.sqrt(mean_squared_error(g.loc[valid, target_col], g.loc[valid, "pred"]))
                if valid.sum() >= 5 else np.nan)
        fold_rows.append({"fold": region, "n": int(valid.sum()), "rmse": rmse})
    fold_df = pd.DataFrame(fold_rows)

    if "cv_random" not in test_all.columns:
        test_all["cv_random"] = 0
    test_fold = _build_test_fold(test_all, target_col, preds, "cv_random")
    oof = aggregate_predictions(test_fold)
    return oof, fold_df, test_fold


def format_report(model_name, target_col, best_params, combined_score,
                  oof_metrics, region_rmses, mean_region_rmse,
                  fold_df, sensor_metrics, estuary_metrics, cv_type="random"):
    lines = []
    lines.append(f"MODEL: {model_name}")
    lines.append(f"TARGET: {target_col}")
    lines.append(f"CV TYPE: {cv_type}")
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