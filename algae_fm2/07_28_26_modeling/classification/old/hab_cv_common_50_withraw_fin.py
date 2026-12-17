"""
hab_cv_common.py

Shared data loading, sample weighting, prediction de-duplication, and
metric/report utilities used by the per-model Optuna tuning scripts
(tune_xgb.py, tune_rf.py, tune_lgbm.py). Keeping this in one place means
all three model types are evaluated on exactly the same CV folds,
weighting scheme, and de-duplication rules -- only the model itself and
its hyperparameter search space differ between scripts.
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

DATA_PATH = "/hpc/home/alm75/ondemand/algae_fm2/05_31_modeling/tree_based/embeddings_50pct_proposalB_3.csv"
FOLDS_COL = "cv_random"

ESTUARY_REGION_MAP = {
    # Chesapeake Bay — main stem and tributaries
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

    # Chesapeake Upper — freshwater-influenced upper bay tributaries
    "Patapsco/Gunpowder Rivers":    "Chesapeake_Upper",
    "Elk/Sassafras Rivers":         "Chesapeake_Upper",
    "Susquehanna River":            "Chesapeake_Upper",

    # Albemarle-Pamlico — NC sounds system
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


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    df = df[df["binary"].notna()].copy()
    df["binary"] = df["binary"].astype(int)
    # df = df[df["sensor"] != "s3"]
    df_model = pd.read_csv("/hpc/home/alm75/ondemand/algae_fm2/05_31_modeling/csvs/model_data_withsplit_50pct_0629.csv")
    df['id_dt'] = df['id_dt'].astype(str)
    df_model['id_dt'] = df_model['id_dt'].astype(str)

    df = pd.merge(df, df_model[['id_dt','date']], on='id_dt', how='left').drop_duplicates()

    df["estuary_region"] = df["EST_NAME"].map(ESTUARY_REGION_MAP).fillna("Other")
    df["base_id_dt"] = df["id_dt"].astype(str).str.replace("_bef$", "", regex=True)
    emb_cols = [c for c in df.columns if c.startswith("emb_")]
    return df, emb_cols


def compute_sample_weight(data, bef_weight, balance_power, weight_cap=None,
                          dedup_col="id_dt"):
    """
    Inverse frequency of the crossed (estuary_region, binary) cell, then
    each in situ observation's weight is split evenly across the rows that
    represent it (one row per available satellite image), so an observation
    with 4 images doesn't count 4x more than one with a single image.
    """
    # rows sharing the same in situ observation
    n_rows_per_obs = data.groupby(dedup_col)[dedup_col].transform("size").astype(float)

    # count observations, not rows, so image availability doesn't skew balancing
    cell_n = data.groupby(["estuary_region", "binary"])[dedup_col].transform("nunique")

    w = cell_n.astype(float) ** (-balance_power)
    w = w / n_rows_per_obs
    w = w * (len(w) / w.sum())

    if weight_cap is not None:
        w = np.minimum(w, weight_cap)
        w = w * (len(w) / w.sum())

    bef_mask = data["id_dt"].str.contains("_bef", na=False)
    w = w * np.where(bef_mask, bef_weight, 1.0)

    return w.to_numpy()


def aggregate_predictions(frame, sensor_col="sensor", debug=False, FOLDS_COL=FOLDS_COL):
    frame = frame.copy()
    frame["id_dt"] = frame["id_dt"].astype(str)
    frame["_is_bef"] = frame["id_dt"].str.contains("_bef$", na=False)
    frame["base_id_dt"] = (
        frame["base_id_dt"]
        .fillna(frame["id_dt"].str.replace("_bef$", "", regex=True))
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
        print(agg["id_dt"].str.contains("_bef$", na=False).value_counts())

    return agg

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


def compute_oof_summary(oof):
    """
    Computes OOF AUC/AP, picks the F1-optimal threshold, adds a "pred"
    column to `oof` in place, and returns the summary dict.
    """
    oof_auc = roc_auc_score(oof["binary"], oof["pred_prob"])
    oof_ap  = average_precision_score(oof["binary"], oof["pred_prob"])

    precision, recall, thresholds = precision_recall_curve(oof["binary"], oof["pred_prob"])
    f1_scores = 2 * precision * recall / (precision + recall + 1e-10)
    best_idx  = np.argmax(f1_scores)
    # best_threshold = 0.5 if best_idx == 0 else thresholds[best_idx - 1]
    best_threshold = 0.5
     
    oof["pred"] = (oof["pred_prob"] >= best_threshold).astype(int)
    oof_f1      = f1_score(oof["binary"], oof["pred"])
    oof_bal_acc = balanced_accuracy_score(oof["binary"], oof["pred"])

    return {
        "auc": oof_auc,
        "ap": oof_ap,
        "f1": oof_f1,
        "bal_acc": oof_bal_acc,
        "threshold": best_threshold,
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


def run_cv(df, feature_cols, model_factory, bef_weight, balance_power,
           weight_cap, trial=None, FOLDS_COL=FOLDS_COL):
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
    
    print("\n[run_cv] RAW OOF BEFORE FINAL AGG")
    print("rows:", len(oof_raw))
    print("unique id_dt:", oof_raw["id_dt"].nunique())
    print("unique base_id_dt:", oof_raw["base_id_dt"].nunique())
    print(oof_raw["id_dt"].str.contains("_bef$", na=False).value_counts())
    
    # oof_raw.to_csv("test_raw_oof.csv", index=False)
    
    oof = aggregate_predictions(oof_raw, debug=False)
    
    print("\n[run_cv] FINAL OOF AFTER AGG")
    print("rows:", len(oof))
    print("unique id_dt:", oof["id_dt"].nunique())
    print(oof["id_dt"].str.contains("_bef$", na=False).value_counts())
    print(oof[["id_dt", "sensor", "orig_id_dt"]].head(30))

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
    
def run_temporal_cv(df, feature_cols, model_factory, bef_weight, balance_power, weight_cap):
    """
    Temporal holdout: train on all data before 2025, predict on 2025.
    No folding — single train/test split by year.
    """
    df = df.copy()
    df["year"] = pd.to_datetime(df["date"]).dt.year

    train = df[df["year"] < 2025].copy()
    test  = df[df["year"] >= 2025].copy()

    print(f"Train: {len(train)} rows ({train['year'].min()}–{train['year'].max()})")
    print(f"Test:  {len(test)} rows (2025)")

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

    oof = aggregate_predictions(test_fold)

    return oof

def format_report(model_name, best_params, combined_score, oof_summary,
                  region_aucs, mean_region_auc, fold_df,
                  sensor_metrics, estuary_metrics, datatype_metrics):
    lines = []
    lines.append(f"MODEL: {model_name}")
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
    # lines.append(
    #     f"Fold AUC: mean={fold_df['auc'].mean():.4f}  std={fold_df['auc'].std():.4f}"
    # )

    lines.append("")
    lines.append("OOF RESULTS")
    lines.append(f"OOF AUC      : {oof_summary['auc']:.4f}")
    lines.append(f"OOF AP       : {oof_summary['ap']:.4f}")
    lines.append(f"OOF F1       : {oof_summary['f1']:.4f}")
    lines.append(f"OOF Bal Acc  : {oof_summary['bal_acc']:.4f}")
    lines.append(f"Threshold    : {oof_summary['threshold']:.4f}")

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