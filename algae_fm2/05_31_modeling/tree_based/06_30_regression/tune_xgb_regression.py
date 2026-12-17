"""
tune_xgb_regression.py

Optuna hyperparameter search for XGBoost regression on either
cell_count_log_fin or microcystin_log_fin.

Usage:
    python tune_xgb_regression.py \
        --target cell_count_log_fin \
        --data_path /path/to/embeddings.csv \
        --n_trials 400 \
        --output results/xgb_cell_count_best.txt \
        --study_db results/xgb_cell_count_study.db
"""

import argparse

import numpy as np
import optuna
import xgboost as xgb

from hab_cv_common_regression import (
    DATA_PATH,
    get_n_jobs,
    load_data,
    run_cv,
    regression_metrics,
    region_rmse_summary,
    subgroup_metrics,
    format_report,
)

MODEL_NAME = "xgboost_regression"
SCORE_WEIGHTS = (0.5, 0.5)  # (overall OOF RMSE, mean region RMSE) — lower is better


def build_model(params):
    return xgb.XGBRegressor(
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
        enable_categorical=True,   # ← add this
        objective="reg:squarederror",
        eval_metric="rmse",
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
        "max_bin":          trial.suggest_int("max_bin", 64, 512, log=True),
        "bef_weight":       trial.suggest_float("bef_weight", 0.1, 1.0),
        "balance_power":    trial.suggest_float("balance_power", 0.0, 1.0),
        "weight_cap":       trial.suggest_float("weight_cap", 1.5, 50.0, log=True),
    }


def combined_score(oof_rmse, mean_region_rmse):
    w_overall, w_region = SCORE_WEIGHTS
    return w_overall * oof_rmse + w_region * mean_region_rmse


def objective(trial, df, feature_cols, target_col):
    params = suggest_params(trial)

    oof, _, _ = run_cv(
        df, feature_cols, target_col,
        lambda: build_model(params),
        bef_weight=params["bef_weight"],
        balance_power=params["balance_power"],
        weight_cap=params["weight_cap"],
        trial=trial,
    )

    valid = oof[target_col].notna()
    oof_metrics = regression_metrics(
        oof.loc[valid, target_col].to_numpy(dtype=float),
        oof.loc[valid, "pred"].to_numpy(dtype=float),
    )
    _, mean_region_rmse = region_rmse_summary(oof, target_col)
    score = combined_score(oof_metrics["rmse"], mean_region_rmse)

    trial.set_user_attr("oof_rmse", oof_metrics["rmse"])
    trial.set_user_attr("oof_r2", oof_metrics["r2"])
    trial.set_user_attr("oof_pearson_r", oof_metrics["pearson_r"])
    trial.set_user_attr("mean_region_rmse", mean_region_rmse)

    return score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--target",
        type=str,
        required=True,
        choices=["cell_count_log_fin", "microcystin_log_fin"],
        help="Target variable to regress on",
    )
    parser.add_argument("--data_path", type=str, default=DATA_PATH)
    parser.add_argument("--n_trials", type=int, default=400)
    parser.add_argument("--timeout", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default=f"{MODEL_NAME}_best.txt")
    parser.add_argument("--study_db", type=str, default=None)
    args = parser.parse_args()

    target_col = args.target

    df, emb_cols = load_data(path=args.data_path)
    df["sensor"] = df["sensor"].astype("category")
    
    has_binary = df["binary"].notna()
    has_cell = df["cell_count_log_fin"].notna()
    has_micro = df["microcystin_log_fin"].notna()
    
    df["data_type"] = np.select(
        [
            has_cell & has_micro,
            has_cell & ~has_micro,
            ~has_cell & has_micro,
            has_binary & ~has_cell & ~has_micro,
        ],
        [
            "cell_count_and_microcystin",
            "cell_count",
            "microcystin",
            "binary_only",
        ],
        default=None,
    )


    # Always include sensor as a feature
    feature_cols = emb_cols + ["sensor"]

    print(f"Target: {target_col}")
    print(f"Rows with target: {df[target_col].notna().sum()} / {len(df)}")

    sampler = optuna.samplers.TPESampler(seed=args.seed)
    pruner  = optuna.pruners.MedianPruner(n_warmup_steps=3)
    storage = f"sqlite:///{args.study_db}" if args.study_db else None

    study = optuna.create_study(
        direction="minimize",   # lower RMSE is better
        sampler=sampler,
        pruner=pruner,
        storage=storage,
        study_name=f"hab_{MODEL_NAME}_{target_col}",
        load_if_exists=bool(storage),
    )

    study.optimize(
        lambda trial: objective(trial, df, feature_cols, target_col),
        n_trials=args.n_trials,
        timeout=args.timeout,
    )

    best_trial = study.best_trial
    print(f"\nBest trial: {best_trial.number}")
    print(f"Best combined score: {best_trial.value:.4f}")
    print(f"  OOF RMSE: {best_trial.user_attrs.get('oof_rmse'):.4f}")
    print(f"  OOF R2:   {best_trial.user_attrs.get('oof_r2'):.4f}")
    print(f"  Mean region RMSE: {best_trial.user_attrs.get('mean_region_rmse'):.4f}")
    print(f"Best params: {best_trial.params}")

    best_params = best_trial.params
    oof, fold_df, oof_raw = run_cv(
        df, feature_cols, target_col,
        lambda: build_model(best_params),
        bef_weight=best_params["bef_weight"],
        balance_power=best_params["balance_power"],
        weight_cap=best_params["weight_cap"],
    )

    valid = oof[target_col].notna()
    oof_metrics = regression_metrics(
        oof.loc[valid, target_col].to_numpy(dtype=float),
        oof.loc[valid, "pred"].to_numpy(dtype=float),
    )
    region_rmses, mean_region_rmse = region_rmse_summary(oof, target_col)
    score = combined_score(oof_metrics["rmse"], mean_region_rmse)

    # Save full OOF predictions (all rows, including null target)
    oof_out = args.output.replace(".txt", "_oof_predictions.csv")
    oof.to_csv(oof_out, index=False)
    print(f"Saved OOF predictions ({len(oof)} rows) → {oof_out}")

    sensor_metrics = (
        oof.groupby("sensor")
        .apply(lambda g: subgroup_metrics(g, target_col))
        .reset_index()
        .sort_values("n", ascending=False)
    )
    estuary_metrics = (
        oof.groupby("estuary_region")
        .apply(lambda g: subgroup_metrics(g, target_col))
        .reset_index()
        .sort_values("n", ascending=False)
    )

    report = format_report(
        MODEL_NAME, target_col, best_params, score,
        oof_metrics, region_rmses, mean_region_rmse, fold_df,
        sensor_metrics, estuary_metrics,
    )

    with open(args.output, "w") as f:
        f.write(report)
    print(f"Saved report → {args.output}")


if __name__ == "__main__":
    main()