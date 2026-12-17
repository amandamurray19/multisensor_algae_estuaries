"""
hab_cv_common.py

Shared data loading, sample weighting, prediction de-duplication, and
metric/report utilities used by the per-model Optuna tuning scripts
(tune_xgb.py, tune_rf.py, tune_lgbm.py). Keeping this in one place means
all three model types are evaluated on exactly the same CV folds,
weighting scheme, and de-duplication rules -- only the model itself and
its hyperparameter search space differ between scripts.

Fixes applied Aug 2026
----------------------
* DATA_PATH / SPLIT_PATH are env-overridable, so an eval script cannot
  silently read a different embedding config than the study it came from.
* SPLIT_PATH points at the 0729 split. The 0629 file was built against the
  OLD chip population, so id_dt values present only in the new embeddings
  got date = NaN and then vanished from run_temporal_cv without warning.
* the date merge de-duplicates its right-hand side first. split has one row
  per (id_dt, sensor), so a plain left merge on id_dt was many-to-many and
  could duplicate embedding rows; the old trailing .drop_duplicates() only
  caught byte-identical dupes.
* compute_oof_summary no longer computes an F1-optimal threshold and then
  discards it. THRESHOLD_RULE below selects the behaviour explicitly.
* run_temporal_cv reports rows dropped for an unusable date.

Sample weighting is the ORIGINAL scheme: inverse frequency of the crossed
(estuary_region, binary) cell counted over ROWS, with no per-observation
division. An in situ observation matched to four images therefore carries
roughly four times the weight of a single-image observation. This is a
deliberate choice -- more imagery is treated as more evidence -- and should
be stated as such in the methods, since evaluation aggregates to one
prediction per sampling event.
"""

import os

import numpy as np
import optuna
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    balanced_accuracy_score,
    precision_recall_curve,
)

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------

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

# "f1"  -> threshold that maximises OOF F1 (what the old docstring claimed)
# 0.5   -> fixed cut (what the old code actually did)
# balance_power reweighting leaves probabilities uncalibrated around 0.5, so
# the fixed cut understates F1 and balanced accuracy. AUC and AP are
# unaffected by this choice.
THRESHOLD_RULE = "f1"

BEF_RE = r"_bef$"

ESTUARY_REGION_MAP = {
    # Chesapeake Bay -- main stem and tributaries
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

    # Chesapeake Upper -- freshwater-influenced upper bay tributaries
    "Patapsco/Gunpowder Rivers":    "Chesapeake_Upper",
    "Elk/Sassafras Rivers":         "Chesapeake_Upper",
    "Susquehanna River":            "Chesapeake_Upper",

    # Albemarle-Pamlico -- NC sounds system
    "Albemarle Sound":              "Albemarle_Pamlico",
    "Neuse River":                  "Albemarle_Pamlico",
    "Pamlico/Pungo Rivers":         "Albemarle_Pamlico",

    # Delaware / Maryland coastal bays
    "Delaware Bay":                 "Other",
    "Maryland Inland Bays":         "Other",

    # South Atlantic coast
    "Charleston Harbor":            "Other",
    "Stono/North Edisto Rivers":    "Other",
    "Winyah Bay":                   "Other",
    "Savannah River":               "Other",
}


def get_n_jobs(default=-1):
    """
    Use the SLURM-allocated CPU count if available, so model fits don't
    oversubscribe a shared node; falls back to `default` outside SLURM.
    """
    cpus = os.environ.get("SLURM_CPUS_PER_TASK")
    return int(cpus) if cpus else default


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data(path=DATA_PATH, split_path=SPLIT_PATH, verbose=True):
    df = pd.read_csv(path)
    df = df[df["binary"].notna()].copy()
    df["binary"] = df["binary"].astype(int)
    df["id_dt"] = df["id_dt"].astype(str)
    # df = df[df["sensor"] != "s3"]

    split = pd.read_csv(split_path, dtype={"id_dt": str})

    # de-duplicate before merging: split has one row per (id_dt, sensor), so
    # a left merge on id_dt alone is many-to-many
    split_dates = split[["id_dt", "date"]].drop_duplicates("id_dt")

    n_before = len(df)
    df = df.merge(split_dates, on="id_dt", how="left")
    if len(df) != n_before:
        raise RuntimeError(
            f"date merge changed the row count {n_before} -> {len(df)}; "
            f"{split_path} still has duplicate id_dt values")

    df["estuary_region"] = df["EST_NAME"].map(ESTUARY_REGION_MAP).fillna("Other")
    df["base_id_dt"] = df["id_dt"].str.replace(BEF_RE, "", regex=True)

    if verbose:
        n_missing = int(df["date"].isna().sum())
        print(f"loaded {len(df)} rows from {os.path.basename(path)}")
        print(f"  {df['base_id_dt'].nunique()} sampling events, "
              f"{df['id_dt'].nunique()} id_dt values")
        print(f"  dates merged from {os.path.basename(split_path)}: "
              f"{n_missing} rows without a date"
              + ("   <-- excluded from run_temporal_cv" if n_missing else ""))
        if n_missing:
            print("     by sensor:",
                  df.loc[df["date"].isna(), "sensor"].value_counts().to_dict())
        print("  rows by sensor:", df["sensor"].value_counts().to_dict())

    emb_cols = [c for c in df.columns if c.startswith("emb_")]
    return df, emb_cols


# ---------------------------------------------------------------------------
# Sample weighting
# ---------------------------------------------------------------------------

def compute_sample_weight(data, bef_weight, balance_power, weight_cap=None):
    """
    Inverse frequency of the crossed (estuary_region, binary) cell, so a
    positive in a region where positives are rare is weighted more than a
    positive in a region where positives are common -- then a flat
    downweight for rows whose id_dt contains "_bef". weight_cap clips
    extreme per-row weights coming from very small cells (e.g. one
    positive sample in South_Atlantic).

    Cells are counted over ROWS, and no per-observation division is applied,
    so an in situ observation matched to several images contributes several
    times. See the module docstring.
    """
    cell_n = data.groupby(["estuary_region", "binary"])["binary"].transform("size")
    w = cell_n.astype(float) ** (-balance_power)
    w = w * (len(w) / w.sum())
    if weight_cap is not None:
        w = np.minimum(w, weight_cap)
        w = w * (len(w) / w.sum())
    bef_mask = data["id_dt"].str.contains(BEF_RE, na=False, regex=True)
    w = w * np.where(bef_mask, bef_weight, 1.0)
    return w.to_numpy()


# ---------------------------------------------------------------------------
# Prediction de-duplication
# ---------------------------------------------------------------------------

def aggregate_predictions(frame, sensor_col="sensor", debug=False,
                          FOLDS_COL=FOLDS_COL):
    frame = frame.copy()
    frame["id_dt"] = frame["id_dt"].astype(str)
    frame["_is_bef"] = frame["id_dt"].str.contains(BEF_RE, na=False, regex=True)
    frame["base_id_dt"] = (
        frame["base_id_dt"]
        .fillna(frame["id_dt"].str.replace(BEF_RE, "", regex=True))
        .astype(str)
    )
    frame["priority"] = (~frame["_is_bef"]).astype(int)

    # rename fold col to cv_random for consistent output
    if FOLDS_COL != "cv_random" and FOLDS_COL in frame.columns:
        frame["cv_random"] = frame[FOLDS_COL]

    per_id = (
        frame.groupby("id_dt", as_index=False)
        .agg(
            base_id_dt=("base_id_dt", "first"),
            priority=("priority", "max"),
            pred_prob=("pred_prob", "mean"),
            binary=("binary", "first"),
            EST_NAME=("EST_NAME", "first"),
            estuary_class=("estuary_class", "first"),
            estuary_region=("estuary_region", "first"),
            cv_random=("cv_random", "first"),
            data_type=("data_type", "first"),
            sensor=(sensor_col, lambda s: "+".join(sorted(s.unique()))),
            orig_id_dt=("id_dt", "first"),
        )
    )

    keep_idx = per_id.groupby("base_id_dt")["priority"].idxmax()
    agg = (
        per_id.loc[keep_idx]
        .drop(columns=["base_id_dt", "priority"])
        .reset_index(drop=True)
    )

    if debug:
        print("\n[aggregate_predictions] OUTPUT")
        print("rows:", len(agg))
        print(agg["id_dt"].str.contains(BEF_RE, na=False, regex=True).value_counts())

    return agg


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def subgroup_metrics(g):
    y    = g["binary"]
    p    = g["pred_prob"]
    pred = g["pred"]
    out = {
        "n":          len(g),
        "n_pos":      int(y.sum()),
        "n_neg":      int((y == 0).sum()),
        "prevalence": y.mean(),
    }
    if y.nunique() > 1:
        out["auc"]     = roc_auc_score(y, p)
        out["ap"]      = average_precision_score(y, p)
        out["f1"]      = f1_score(y, pred)
        out["bal_acc"] = balanced_accuracy_score(y, pred)
    else:
        out["auc"] = out["ap"] = out["f1"] = out["bal_acc"] = np.nan
    return pd.Series(out)


def compute_oof_summary(oof, threshold=THRESHOLD_RULE):
    """
    Computes OOF AUC/AP, sets a decision threshold, adds a "pred" column to
    `oof` in place, and returns the summary dict.

    threshold: "f1" to use the F1-optimal cut, or a float to fix it.
    """
    oof_auc = roc_auc_score(oof["binary"], oof["pred_prob"])
    oof_ap  = average_precision_score(oof["binary"], oof["pred_prob"])

    if threshold == "f1":
        precision, recall, thresholds = precision_recall_curve(
            oof["binary"], oof["pred_prob"])
        f1_scores = 2 * precision * recall / (precision + recall + 1e-10)
        best_idx = int(np.argmax(f1_scores))
        # precision_recall_curve returns one more precision/recall value than
        # thresholds, so index 0 has no corresponding threshold
        best_threshold = 0.5 if best_idx == 0 else float(thresholds[best_idx - 1])
        rule = "f1-optimal"
    else:
        best_threshold = float(threshold)
        rule = "fixed"

    oof["pred"] = (oof["pred_prob"] >= best_threshold).astype(int)

    return {
        "auc": oof_auc,
        "ap": oof_ap,
        "f1": f1_score(oof["binary"], oof["pred"]),
        "bal_acc": balanced_accuracy_score(oof["binary"], oof["pred"]),
        "threshold": best_threshold,
        "threshold_rule": rule,
    }


def region_auc_summary(oof):
    """
    Per-region AUC (NaN where a region has only one class present in the
    OOF set) and the mean across regions with a defined AUC. Each region
    counts equally in the mean regardless of sample size -- that's the
    point, so the search can't just chase the large/common regions.
    """
    aucs = {}
    for region, g in oof.groupby("estuary_region"):
        if g["binary"].nunique() > 1:
            aucs[region] = roc_auc_score(g["binary"], g["pred_prob"])
        else:
            aucs[region] = np.nan
    mean_auc = float(np.nanmean(list(aucs.values())))
    return aucs, mean_auc


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------

def run_cv(df, feature_cols, model_factory, bef_weight, balance_power,
           weight_cap, trial=None, FOLDS_COL=FOLDS_COL, verbose=True):
    """
    Spatial CV loop: for each held-out fold, fits a fresh model from
    `model_factory()` on the remaining folds using sample weights from
    compute_sample_weight, predicts on the held-out fold, and collects
    de-duplicated out-of-fold predictions.

    model_factory: zero-arg callable returning an unfit estimator with
    sklearn-style .fit(X, y, sample_weight=...) and .predict_proba(X).

    If `trial` is given (an optuna.Trial), reports the running mean fold
    AUC after each fold and raises optuna.TrialPruned() if Optuna decides
    the trial isn't worth continuing. This prunes on fold AUC as a cheap
    proxy for the full combined objective -- the combined score also
    depends on per-region AUC, which isn't stable until all folds are in.
    """
    folds = sorted(df[FOLDS_COL].unique())
    oof_rows = []
    fold_metrics = []
    running_aucs = []

    for step, holdout_fold in enumerate(folds):
        train = df[df[FOLDS_COL] != holdout_fold].copy()
        test  = df[df[FOLDS_COL] == holdout_fold].copy()

        X_train, y_train = train[feature_cols], train["binary"]
        X_test = test[feature_cols]

        w_train = compute_sample_weight(train, bef_weight, balance_power, weight_cap)

        model = model_factory()
        model.fit(X_train, y_train, sample_weight=w_train)
        probs = model.predict_proba(X_test)[:, 1]

        test_fold = test[[
            "id_dt", "base_id_dt", "sensor", "EST_NAME", "data_type",
            "estuary_class", "estuary_region", "binary", FOLDS_COL,
        ]].copy()
        if FOLDS_COL != "cv_random":
            test_fold["cv_random"] = test_fold[FOLDS_COL]
        test_fold["pred_prob"] = probs

        oof_rows.append(test_fold)

        fold_agg = aggregate_predictions(test_fold, FOLDS_COL=FOLDS_COL)
        if fold_agg["binary"].nunique() > 1:
            fold_auc = roc_auc_score(fold_agg["binary"], fold_agg["pred_prob"])
        else:
            fold_auc = np.nan
        fold_metrics.append({"fold": holdout_fold, "n": len(fold_agg), "auc": fold_auc})

        running_aucs.append(fold_auc)
        if trial is not None:
            valid = [a for a in running_aucs if not np.isnan(a)]
            if valid:
                trial.report(float(np.mean(valid)), step=step)
                if trial.should_prune():
                    raise optuna.TrialPruned()

    oof_raw = pd.concat(oof_rows, ignore_index=True)
    oof = aggregate_predictions(oof_raw, debug=False)

    if verbose:
        print(f"\n[run_cv] raw OOF {len(oof_raw)} rows "
              f"({oof_raw['id_dt'].nunique()} id_dt, "
              f"{oof_raw['base_id_dt'].nunique()} sampling events)")
        print(f"[run_cv] aggregated to {len(oof)} predictions, "
              f"{int(oof['id_dt'].str.contains(BEF_RE, regex=True).sum())} "
              f"from previous-day imagery")

    fold_df = pd.DataFrame(fold_metrics)
    return oof, fold_df, oof_raw


def run_loc_cv(df, feature_cols, model_factory, bef_weight, balance_power,
               weight_cap, trial=None):
    return run_cv(
        df, feature_cols, model_factory,
        bef_weight=bef_weight,
        balance_power=balance_power,
        weight_cap=weight_cap,
        trial=trial,
        FOLDS_COL="loc_group",
    )


def run_group_cv(df, feature_cols, model_factory, bef_weight, balance_power,
                 weight_cap, trial=None):
    return run_cv(
        df, feature_cols, model_factory,
        bef_weight=bef_weight,
        balance_power=balance_power,
        weight_cap=weight_cap,
        trial=trial,
        FOLDS_COL="cv_group",
    )


def run_temporal_cv(df, feature_cols, model_factory, bef_weight, balance_power,
                    weight_cap, split_year=2025):
    """
    Temporal holdout: train on everything before `split_year`, test on it.
    No folding -- a single train/test split by year.

    Rows with an unparseable or missing date used to fall into neither side
    and disappear silently; they are now counted and reported.
    """
    df = df.copy()
    df["year"] = pd.to_datetime(df["date"], errors="coerce").dt.year

    n_nodate = int(df["year"].isna().sum())
    if n_nodate:
        print(f"  ! {n_nodate} rows have no usable date and are excluded from "
              f"both train and test")
        df = df[df["year"].notna()].copy()

    train = df[df["year"] < split_year].copy()
    test  = df[df["year"] >= split_year].copy()

    print(f"Train: {len(train)} rows ({int(train['year'].min())}"
          f"-{int(train['year'].max())})")
    print(f"Test:  {len(test)} rows ({split_year}+)")
    if test.empty:
        raise RuntimeError(f"no rows at or after {split_year}")

    X_train, y_train = train[feature_cols], train["binary"]
    X_test = test[feature_cols]

    w_train = compute_sample_weight(train, bef_weight, balance_power, weight_cap)

    model = model_factory()
    model.fit(X_train, y_train, sample_weight=w_train)
    probs = model.predict_proba(X_test)[:, 1]

    test_fold = test[[
        "id_dt", "base_id_dt", "sensor", "EST_NAME", "data_type",
        "estuary_class", "estuary_region", "binary", FOLDS_COL,
    ]].copy()
    test_fold["pred_prob"] = probs

    return aggregate_predictions(test_fold)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def format_report(model_name, best_params, combined_score, oof_summary,
                  region_aucs, mean_region_auc, fold_df,
                  sensor_metrics, estuary_metrics, datatype_metrics,
                  data_path=DATA_PATH):
    lines = []
    lines.append(f"MODEL: {model_name}")
    lines.append(f"DATA:  {data_path}")
    lines.append("")
    lines.append("BEST PARAMS")
    for k, v in best_params.items():
        lines.append(f"  {k}: {v}")

    lines.append("")
    lines.append(
        f"Combined objective (0.5*OOF AUC + 0.5*mean region AUC): {combined_score:.4f}"
    )
    lines.append(f"Mean region AUC: {mean_region_auc:.4f}")

    for region, auc in region_aucs.items():
        auc_str = f"{auc:.4f}" if not np.isnan(auc) else "NaN (single class)"
        lines.append(f"  {region}: {auc_str}")

    lines.append("")
    if fold_df is not None and "auc" in fold_df:
        lines.append(
            f"Fold AUC: mean={fold_df['auc'].mean():.4f}  "
            f"std={fold_df['auc'].std():.4f}"
        )

    lines.append("")
    lines.append("OOF RESULTS")
    lines.append(f"OOF AUC      : {oof_summary['auc']:.4f}")
    lines.append(f"OOF AP       : {oof_summary['ap']:.4f}")
    lines.append(f"OOF F1       : {oof_summary['f1']:.4f}")
    lines.append(f"OOF Bal Acc  : {oof_summary['bal_acc']:.4f}")
    lines.append(f"Threshold    : {oof_summary['threshold']:.4f} "
                 f"({oof_summary.get('threshold_rule', 'fixed')})")

    lines.append("")
    lines.append("SENSOR METRICS")
    lines.append(sensor_metrics.to_string(index=False))

    lines.append("")
    lines.append("ESTUARY METRICS")
    lines.append(estuary_metrics.to_string(index=False))

    lines.append("")
    lines.append("DATA TYPE METRICS")
    lines.append(datatype_metrics.to_string(index=False))

    return "\n".join(lines)