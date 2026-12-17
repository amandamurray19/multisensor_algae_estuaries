"""
tune_xgb_with_sensor_50.py

Optuna hyperparameter search for the XGBoost HAB classifier, tuning both
the model's hyperparameters and the sample-weighting knobs (BEF_WEIGHT,
BALANCE_POWER, WEIGHT_CAP) jointly. The objective combines overall OOF
AUC with the mean per-region AUC so the search doesn't just chase the
high-prevalence regions at the expense of the rare ones.

Usage:
    python tune_xgb_with_sensor_50.py --n_trials 100 --output xgb_best.txt --study_db xgb_study.db --data_path /path/to/embeddings.csv
"""

import argparse

import optuna
import xgboost as xgb

from hab_cv_common_50_withraw_newweighting import (
    load_data, run_cv, compute_oof_summary, region_auc_summary,
    subgroup_metrics, format_report, get_n_jobs, DATA_PATH,
)

MODEL_NAME = "xgboost"
SCORE_WEIGHTS = (0.5, 0.5)  # (overall OOF AUC, mean region AUC)


def build_model(params):
    return xgb.XGBClassifier(
        n_estimators=params["n_estimators"],
        learning_rate=params["learning_rate"],
        max_depth=params["max_depth"],
        min_child_weight=params["min_child_weight"],
        subsample=params["subsample"],
        colsample_bytree=params["colsample_bytree"],
        reg_alpha=params["reg_alpha"],
        reg_lambda=params["reg_lambda"],
        gamma=params["gamma"],
        max_bin=params["max_bin"],
        tree_method="hist",
        enable_categorical=True,
        eval_metric="auc",
        random_state=42,
        n_jobs=get_n_jobs(),
    )

def suggest_params(trial):
    return {
        "n_estimators":     trial.suggest_int("n_estimators", 200, 1500),
        "learning_rate":    trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
        "max_depth":        trial.suggest_int("max_depth", 2, 8),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 50),
        "subsample":        trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.05, 1.0),
        "reg_alpha":        trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "reg_lambda":       trial.suggest_float("reg_lambda", 1e-3, 20.0, log=True),
        "gamma":            trial.suggest_float("gamma", 1e-3, 5.0, log=True),

        # XGBoost hist-specific
        "max_bin":          trial.suggest_int("max_bin", 64, 512, log=True),

        # Sample weighting knobs
        "bef_weight":       trial.suggest_float("bef_weight", 0.1, 1.0),
        "balance_power":    trial.suggest_float("balance_power", 0.0, 1.0),
        "weight_cap":       trial.suggest_float("weight_cap", 1.5, 50.0, log=True),

        # Feature inclusion knob
        "include_sensor":   trial.suggest_categorical("include_sensor", [True, True]),
    }

def combined_score(oof_auc, mean_region_auc):
    w_overall, w_region = SCORE_WEIGHTS
    return w_overall * oof_auc + w_region * mean_region_auc


def objective(trial, df, emb_cols):
    params = suggest_params(trial)

    feature_cols = emb_cols.copy()
    if params["include_sensor"]:
        feature_cols = feature_cols + ["sensor"]

    oof, _ = run_cv(
        df, feature_cols, lambda: build_model(params),
        bef_weight=params["bef_weight"],
        balance_power=params["balance_power"],
        weight_cap=params["weight_cap"],
        trial=trial,
    )

    oof_summary = compute_oof_summary(oof)
    _, mean_region_auc = region_auc_summary(oof)
    score = combined_score(oof_summary["auc"], mean_region_auc)

    trial.set_user_attr("oof_auc", oof_summary["auc"])
    trial.set_user_attr("mean_region_auc", mean_region_auc)
    trial.set_user_attr("include_sensor", params["include_sensor"])

    return score

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_trials", type=int, default=100)
    parser.add_argument("--timeout", type=int, default=None, help="seconds")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default=f"{MODEL_NAME}_best.txt")
    parser.add_argument("--study_db", type=str, default=None,
                         help="optional sqlite path, lets the study resume if the job is killed")
    parser.add_argument("--data_path", type=str, default=DATA_PATH,
                         help="path to the embeddings CSV to train/tune on")
    args = parser.parse_args()

    df, emb_cols = load_data(path=args.data_path)
    df["sensor"] = df["sensor"].astype("category")

    sampler = optuna.samplers.TPESampler(seed=args.seed)
    pruner = optuna.pruners.MedianPruner(n_warmup_steps=3)
    storage = f"sqlite:///{args.study_db}" if args.study_db else None

    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
        storage=storage,
        study_name=f"hab_{MODEL_NAME}",
        load_if_exists=bool(storage),
    )

    study.optimize(
        lambda trial: objective(trial, df, emb_cols),
        n_trials=args.n_trials,
        timeout=args.timeout,
    )

    best_trial = study.best_trial
    print(f"\nBest trial: {best_trial.number}")
    print(f"Best combined score: {best_trial.value:.4f}")
    print(f"  OOF AUC: {best_trial.user_attrs.get('oof_auc'):.4f}")
    print(f"  Mean region AUC: {best_trial.user_attrs.get('mean_region_auc'):.4f}")
    print(f"Best params: {best_trial.params}")

    # Re-run CV once with the best params to regenerate full diagnostics
    # (sensor/region tables aren't stored per-trial to keep the study lightweight)
    best_params = best_trial.params

    best_feature_cols = emb_cols.copy()
    if best_params["include_sensor"]:
        best_feature_cols = best_feature_cols + ["sensor"]

    oof, fold_df = run_cv(
        df, best_feature_cols, lambda: build_model(best_params),
        bef_weight=best_params["bef_weight"],
        balance_power=best_params["balance_power"],
        weight_cap=best_params["weight_cap"],
    )
    oof_summary = compute_oof_summary(oof)
    region_aucs, mean_region_auc = region_auc_summary(oof)
    score = combined_score(oof_summary["auc"], mean_region_auc)

    sensor_metrics = (
        oof.groupby("sensor").apply(subgroup_metrics).reset_index().sort_values("n", ascending=False)
    )
    estuary_metrics = (
        oof.groupby("estuary_region").apply(subgroup_metrics).reset_index().sort_values("n", ascending=False)
    )

    report = format_report(
        MODEL_NAME, best_params, score, oof_summary,
        region_aucs, mean_region_auc, fold_df,
        sensor_metrics, estuary_metrics,
    )

    with open(args.output, "w") as f:
        f.write(report)

    print(f"\nSaved best-trial report to {args.output}")


if __name__ == "__main__":
    main()