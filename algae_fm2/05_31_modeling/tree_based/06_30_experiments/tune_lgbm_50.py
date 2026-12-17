"""
tune_lgbm_50.py

Optuna hyperparameter search for the LightGBM HAB classifier. See
hab_cv_common_50_withraw.py for the shared CV/weighting/objective design --
only the model and its search space differ here.

Usage:
    python tune_lgbm_50.py --n_trials 100 --output lgbm_best.txt --study_db lgbm_study.db --data_path /path/to/embeddings.csv
"""

import argparse

import optuna
from lightgbm import LGBMClassifier

from hab_cv_common_50_withraw import (
    load_data, run_cv, compute_oof_summary, region_auc_summary,
    subgroup_metrics, format_report, get_n_jobs, DATA_PATH,
)

MODEL_NAME = "lightgbm"
SCORE_WEIGHTS = (0.5, 0.5)  # (overall OOF AUC, mean region AUC)


def build_model(params):
    return LGBMClassifier(
        n_estimators=params["n_estimators"],
        learning_rate=params["learning_rate"],
        num_leaves=params["num_leaves"],
        max_depth=params["max_depth"],
        min_child_samples=params["min_child_samples"],
        subsample=params["subsample"],
        subsample_freq=1 if params["subsample"] < 1.0 else 0,
        colsample_bytree=params["colsample_bytree"],
        reg_alpha=params["reg_alpha"],
        reg_lambda=params["reg_lambda"],
        objective="binary",
        random_state=42,
        n_jobs=get_n_jobs(),
        verbosity=-1,
    )


def suggest_params(trial):
    return {
        "n_estimators":      trial.suggest_int("n_estimators", 200, 2000),
        "learning_rate":     trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
        "num_leaves":        trial.suggest_int("num_leaves", 8, 256),
        "max_depth":         trial.suggest_int("max_depth", -1, 12),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
        "subsample":         trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.05, 1.0),
        "reg_alpha":         trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "reg_lambda":        trial.suggest_float("reg_lambda", 1e-3, 20.0, log=True),
        "bef_weight":        trial.suggest_float("bef_weight", 0.1, 1.0),
        "balance_power":     trial.suggest_float("balance_power", 0.0, 1.0),
        "weight_cap":        trial.suggest_float("weight_cap", 1.5, 50.0, log=True),
    }


def combined_score(oof_auc, mean_region_auc):
    w_overall, w_region = SCORE_WEIGHTS
    return w_overall * oof_auc + w_region * mean_region_auc


def objective(trial, df, feature_cols):
    params = suggest_params(trial)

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

    df, feature_cols = load_data(path=args.data_path)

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
        lambda trial: objective(trial, df, feature_cols),
        n_trials=args.n_trials,
        timeout=args.timeout,
    )

    best_trial = study.best_trial
    print(f"\nBest trial: {best_trial.number}")
    print(f"Best combined score: {best_trial.value:.4f}")
    print(f"  OOF AUC: {best_trial.user_attrs.get('oof_auc'):.4f}")
    print(f"  Mean region AUC: {best_trial.user_attrs.get('mean_region_auc'):.4f}")
    print(f"Best params: {best_trial.params}")

    best_params = best_trial.params
    oof, fold_df = run_cv(
        df, feature_cols, lambda: build_model(best_params),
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