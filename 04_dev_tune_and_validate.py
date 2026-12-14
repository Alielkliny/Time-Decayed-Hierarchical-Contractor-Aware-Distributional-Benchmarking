#!/usr/bin/env python3
"""Strictly Development-only hyperparameter tuning and validation for all 9 benchmark families.

NEVER touches test_part1..3.parquet!
Protocol:
  1. Hyperparameter tuning strictly on inner expanding chronological splits inside Dev:
       Fold A: train 2015-2020 -> tune_val 2021 (n=584)
       Fold B: train 2015-2021 -> tune_val 2022 (n=564)
     Selection criterion: equal-weighted average of MAE ($/W) and log_AE across Fold A + Fold B.
  2. Multi-seed (42, 1042, 2042) validation on Dev holdout:
       Primary Dev-Val (2-year horizon matching Test Part 1): train 2015-2021 -> val 2022-2023 (n=1,183)
       Strict Unseen-Year Dev Check: train 2015-2022 -> val 2023 (n=619)
  3. Runs the paired-test script (win_table.py) --split validation and prints full results.
"""
from __future__ import annotations

import os

import importlib.util
import json
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE_DIR = Path(str(Path(__file__).resolve().parents[1]))
RESULTS_DIR = BASE_DIR / "results"
WIN_TABLE_SCRIPT = Path(os.environ.get("PAIRED_TEST_SCRIPT", "win_table.py"))

spec = importlib.util.spec_from_file_location("pipeline_lib", BASE_DIR / "code" / "03_pipeline_lib.py")
plib = importlib.util.module_from_spec(spec)
sys.modules["pipeline_lib"] = plib
spec.loader.exec_module(plib)

SEEDS = [42, 1042, 2042]


def _score_loss(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    m = plib.summarize_metrics(y_true, y_pred)
    # Composite tuning objective: MAE ($/W) + 3.0 * log_AE (roughly equal numeric scale since median $/W ~ 3.0)
    obj = m["mae_usd_per_w"] + 3.0 * m["log_ae"]
    return obj, m["mae_usd_per_w"], m["log_ae"]


def prepare_fold(dev: pd.DataFrame, train_end_year: int, val_years: list[int]) -> dict[str, Any]:
    tr = dev[dev["inst_dt"].dt.year <= train_end_year].copy().reset_index(drop=True)
    va = dev[dev["inst_dt"].dt.year.isin(val_years)].copy().reset_index(drop=True)
    state = plib.fit_base_feature_state(tr)
    X_tr = plib.transform_base_features(tr, state)
    X_va = plib.transform_base_features(va, state)
    return {
        "tr_df": tr,
        "va_df": va,
        "state": state,
        "X_tr": X_tr,
        "X_va": X_va,
        "y_tr_log": tr["log_unit_cost_w"].to_numpy(dtype=float),
        "y_va": va["unit_cost_w"].to_numpy(dtype=float),
        "site_tr": tr["site_day_key"].astype(str).to_numpy(),
    }


def main() -> int:
    t0 = time.time()
    dev = pd.read_parquet(BASE_DIR / "data" / "dev.parquet")
    dev["inst_dt"] = pd.to_datetime(dev["inst_dt"])
    dev["app_dt"] = pd.to_datetime(dev["app_dt"])
    print(f"Loaded Dev strictly: {len(dev):,} rows ({dev['inst_dt'].min().date()} to {dev['inst_dt'].max().date()})", flush=True)

    # Prepare inner tuning folds + Dev-Val holdout folds
    print("Building strictly causal feature matrices for inner tuning folds (2021, 2022) and Dev-Val (2022-2023, 2023)...", flush=True)
    fold_2021 = prepare_fold(dev, 2020, [2021])
    fold_2022 = prepare_fold(dev, 2021, [2022])
    fold_val2 = prepare_fold(dev, 2021, [2022, 2023])
    fold_val23 = prepare_fold(dev, 2022, [2023])
    tune_folds = [fold_2021, fold_2022]
    print(f"  Fold 2021: tr={len(fold_2021['tr_df'])}, va={len(fold_2021['va_df'])}; "
          f"Fold 2022: tr={len(fold_2022['tr_df'])}, va={len(fold_2022['va_df'])}; "
          f"Dev-Val 2022-23: tr={len(fold_val2['tr_df'])}, va={len(fold_val2['va_df'])}; "
          f"Dev-Val 2023: tr={len(fold_val23['tr_df'])}, va={len(fold_val23['va_df'])}", flush=True)

    tuning_log: dict[str, Any] = {}

    def eval_grid(name: str, grid: list[dict[str, Any]], fn) -> dict[str, Any]:
        ts = time.time()
        best_obj = float("inf")
        best_cfg = None
        trials = []
        for idx, cfg in enumerate(grid):
            objs, maes, laes = [], [], []
            for f in tune_folds:
                pred = fn(f, cfg)
                o, mae, lae = _score_loss(f["y_va"], pred)
                objs.append(o)
                maes.append(mae)
                laes.append(lae)
            mean_obj = float(np.mean(objs))
            mean_mae = float(np.mean(maes))
            mean_lae = float(np.mean(laes))
            trials.append({"cfg": cfg, "obj": round(mean_obj, 5), "mae": round(mean_mae, 4), "log_ae": round(mean_lae, 4)})
            if mean_obj < best_obj:
                best_obj = mean_obj
                best_cfg = cfg
        tuning_log[name] = {"grid_size": len(grid), "best_cfg": best_cfg, "best_inner_obj": round(best_obj, 5), "trials": trials}
        best_trial = min(trials, key=lambda x: x["obj"])
        print(f"[TUNE] {name:20s} ({len(grid):2d} cfgs, {time.time()-ts:5.1f}s): best MAE={best_trial['mae']:.4f}, log_AE={best_trial['log_ae']:.4f} | cfg={best_cfg}", flush=True)
        return best_cfg

    # 1. Practice Benchmark
    prac_grid = [{"window_days": w, "min_cell": k} for w in [365.0, 540.0, 730.0, 1095.0] for k in [5, 10, 20]]
    best_prac = eval_grid("Practice_Benchmark", prac_grid, lambda f, c: plib.fit_predict_practice_benchmark(f["tr_df"], f["va_df"], **c))

    # 2. Ridge Spline
    ridge_grid = [
        {"alpha": a, "n_knots": k, "use_huber": False}
        for a in [2.0, 5.0, 15.0, 40.0, 100.0]
        for k in [5, 7]
    ]
    best_ridge = eval_grid("Ridge_Spline", ridge_grid, lambda f, c: plib.fit_predict_ridge_spline(f["X_tr"], f["y_tr_log"], f["X_va"], **c))

    # 3. Static EB LMM
    eb_grid = [
        {"alpha_fixed": a, "n_knots": k, "min_lambda": ml}
        for a in [5.0, 20.0, 60.0]
        for k in [5, 7]
        for ml in [0.5, 2.0, 5.0]
    ]
    best_eb = eval_grid("Static_EB_LMM", eb_grid, lambda f, c: plib.fit_predict_static_eb_lmm(f["X_tr"], f["y_tr_log"], f["X_va"], **c))

    # 4. Random Forest
    rf_grid = [
        {"n_estimators": 350, "max_depth": md, "min_samples_leaf": msl, "te_smooth": ts}
        for md in [16, None]
        for msl in [2, 5]
        for ts in [3.0, 10.0]
    ]
    best_rf = eval_grid("Random_Forest", rf_grid, lambda f, c: plib.fit_predict_random_forest(f["X_tr"], f["y_tr_log"], f["X_va"], f["site_tr"], **c, seed=42))

    # 5. Quantile GBR (L1 HistGradientBoosting)
    qgbr_grid = [
        {"learning_rate": lr, "max_leaf_nodes": ml, "min_samples_leaf": msl, "l2_regularization": l2, "te_smooth": ts, "max_iter": 550}
        for lr in [0.03, 0.05]
        for ml in [23, 31]
        for msl in [15, 30]
        for (l2, ts) in [(1.0, 5.0), (5.0, 15.0)]
    ]
    best_qgbr = eval_grid("Quantile_GBR", qgbr_grid, lambda f, c: plib.fit_predict_quantile_gbr(f["X_tr"], f["y_tr_log"], f["X_va"], f["site_tr"], **c, seed=42))

    # 6. LightGBM (L1 native categorical)
    lgb_grid = [
        {"n_estimators": ne, "learning_rate": lr, "num_leaves": nl, "min_child_samples": mcs, "reg_lambda": rl, "cat_smooth": cs, "cat_l2": 10.0}
        for (ne, lr) in [(700, 0.03), (1000, 0.02)]
        for nl in [23, 31, 47]
        for (mcs, rl) in [(15, 2.0), (25, 8.0)]
        for cs in [5.0, 20.0]
    ]
    best_lgb = eval_grid("LightGBM", lgb_grid, lambda f, c: plib.fit_predict_lightgbm(f["X_tr"], f["y_tr_log"], f["X_va"], c, seed=42))

    # 7. XGBoost (L1 native categorical)
    xgb_grid = [
        {"n_estimators": ne, "learning_rate": lr, "max_depth": md, "min_child_weight": mcw, "reg_lambda": rl, "max_cat_to_onehot": 4, "max_cat_threshold": mct}
        for (ne, lr) in [(700, 0.03), (1000, 0.02)]
        for md in [5, 7]
        for (mcw, rl) in [(8.0, 3.0), (20.0, 10.0)]
        for mct in [32, 64]
    ]
    best_xgb = eval_grid("XGBoost", xgb_grid, lambda f, c: plib.fit_predict_xgboost(f["X_tr"], f["y_tr_log"], f["X_va"], c, seed=42))

    # 8. CatBoost (L1 native ordered target stats)
    cb_grid = [
        {"iterations": it, "learning_rate": lr, "depth": d, "l2_leaf_reg": l2, "one_hot_max_size": 10}
        for (it, lr) in [(900, 0.045), (1400, 0.03)]
        for d in [5, 6, 7]
        for l2 in [3.0, 8.0]
    ]
    best_cb = eval_grid("CatBoost", cb_grid, lambda f, c: plib.fit_predict_catboost(f["X_tr"], f["y_tr_log"], f["X_va"], c, seed=42))

    # 9. Proposed Method: TD_HCB (strictly single-backbone L1 LightGBM + TD-EB hierarchical filter + regularized Stage 2)
    tdhcb_grid = [
        asdict(plib.TDHCBConfig(
            backbone="lgbm",
            s1_n_estimators=600, s1_learning_rate=0.03, s1_num_leaves=31, s1_min_child_samples=20, s1_reg_lambda=3.0,
            half_life_years=hl, fast_half_life_years=max(0.35, hl / 3.0),
            lambda1=l1, lambda2=l2,
            s2_n_estimators=s2n, s2_learning_rate=0.025, s2_num_leaves=s2l, s2_min_child_samples=25, s2_reg_lambda=8.0,
        ))
        for hl in [0.75, 1.5, 2.5]
        for (l1, l2) in [(1.5, 2.5), (3.0, 4.0)]
        for (s2n, s2l) in [(250, 11), (350, 15)]
    ]
    best_tdhcb_dict = eval_grid("TD_HCB", tdhcb_grid, lambda f, c: plib.fit_predict_td_hcb(f["tr_df"], f["X_tr"], f["y_tr_log"], f["va_df"], f["X_va"], plib.TDHCBConfig(**c), seed=42))

    # Save tuning report
    tuned = {
        "tuning_folds": "Fold A: 2015-2020 -> 2021 (n=584); Fold B: 2015-2021 -> 2022 (n=564)",
        "methods": tuning_log,
    }
    (RESULTS_DIR / "tuned_hyperparams.json").write_text(json.dumps(tuned, indent=2), encoding="utf-8")

    # =============================================================================================
    # Multi-Seed Dev-Validation Evaluation (2022-2023 holdout, n=1,183 AND strict unseen 2023, n=619)
    # =============================================================================================
    def run_all_models_on_fold(fold: dict[str, Any], label: str) -> tuple[list[dict], dict[str, dict]]:
        rows = []
        summary = {}
        va_df = fold["va_df"]
        y_va = fold["y_va"]
        units = va_df["unit_id"].astype(str).to_numpy()

        model_runners = {
            "Practice_Benchmark": lambda s: plib.fit_predict_practice_benchmark(fold["tr_df"], va_df, **best_prac),
            "Ridge_Spline": lambda s: plib.fit_predict_ridge_spline(fold["X_tr"], fold["y_tr_log"], fold["X_va"], **best_ridge),
            "Static_EB_LMM": lambda s: plib.fit_predict_static_eb_lmm(fold["X_tr"], fold["y_tr_log"], fold["X_va"], **best_eb),
            "Random_Forest": lambda s: plib.fit_predict_random_forest(fold["X_tr"], fold["y_tr_log"], fold["X_va"], fold["site_tr"], **best_rf, seed=s),
            "Quantile_GBR": lambda s: plib.fit_predict_quantile_gbr(fold["X_tr"], fold["y_tr_log"], fold["X_va"], fold["site_tr"], **best_qgbr, seed=s),
            "LightGBM": lambda s: plib.fit_predict_lightgbm(fold["X_tr"], fold["y_tr_log"], fold["X_va"], best_lgb, seed=s),
            "XGBoost": lambda s: plib.fit_predict_xgboost(fold["X_tr"], fold["y_tr_log"], fold["X_va"], best_xgb, seed=s),
            "CatBoost": lambda s: plib.fit_predict_catboost(fold["X_tr"], fold["y_tr_log"], fold["X_va"], best_cb, seed=s),
            "TD_HCB": lambda s: plib.fit_predict_td_hcb(fold["tr_df"], fold["X_tr"], fold["y_tr_log"], va_df, fold["X_va"], plib.TDHCBConfig(**best_tdhcb_dict), seed=s),
        }

        print(f"\n=== {label} (n={len(va_df)}, 3 seeds) ===", flush=True)
        for m_name, runner in model_runners.items():
            seed_preds = []
            for seed in SEEDS:
                pred = runner(seed)
                seed_preds.append(pred)
                pm = plib.compute_project_metrics(y_va, pred)
                for metric_name, vals in pm.items():
                    for u, v in zip(units, vals):
                        rows.append({
                            "split": "validation",
                            "metric": metric_name,
                            "method": m_name,
                            "unit": u,
                            "seed": seed,
                            "value": f"{v:.8f}",
                        })
            mean_pred = np.mean(seed_preds, axis=0)
            s_agg = plib.summarize_metrics(y_va, mean_pred)
            # Exact seed-averaged project-level metrics (matching win_table.py averaging per unit across seeds)
            seed_maes = [plib.summarize_metrics(y_va, p)["mae_usd_per_w"] for p in seed_preds]
            seed_laes = [plib.summarize_metrics(y_va, p)["log_ae"] for p in seed_preds]
            s_agg["mae_seed_mean"] = float(np.mean(seed_maes))
            s_agg["log_ae_seed_mean"] = float(np.mean(seed_laes))
            summary[m_name] = s_agg
            print(f"  {m_name:20s} | MAE={s_agg['mae_seed_mean']:.4f} | log_AE={s_agg['log_ae_seed_mean']:.4f} | "
                  f"MdAE={s_agg['mdae_usd_per_w']:.4f} | APE={s_agg['ape_pct']:.2f}% | "
                  f"W15={100*s_agg['within_15pct']:.1f}% | Asym={s_agg['asym_overbid_loss']:.4f} | R2_log={s_agg['r2_log']:.4f}", flush=True)
        return rows, summary

    val2_rows, val2_summary = run_all_models_on_fold(fold_val2, "DEV VALIDATION (2022-2023, train 2015-2021)")
    val23_rows, val23_summary = run_all_models_on_fold(fold_val23, "STRICT UNSEEN-YEAR DEV CHECK (2023, train 2015-2022)")

    val_scores_path = RESULTS_DIR / "val_scores.csv"
    pd.DataFrame(val2_rows).to_csv(val_scores_path, index=False)
    val23_scores_path = RESULTS_DIR / "val23_scores.csv"
    pd.DataFrame(val23_rows).to_csv(val23_scores_path, index=False)

    (RESULTS_DIR / "val_summary.json").write_text(json.dumps({
        "dev_val_2022_2023": val2_summary,
        "dev_val_2023_unseen": val23_summary,
        "elapsed_sec": round(time.time() - t0, 1),
    }, indent=2), encoding="utf-8")

    # Run the paired-test script on BOTH Dev Validation splits!
    for label, sp, outd in [
        ("DEV VALIDATION 2022-2023", val_scores_path, RESULTS_DIR / "val_win_table"),
        ("STRICT UNSEEN 2023 CHECK", val23_scores_path, RESULTS_DIR / "val23_win_table"),
    ]:
        print(f"\n--- win_table.py ({label}) ---", flush=True)
        cmd = [
            sys.executable, str(WIN_TABLE_SCRIPT),
            "--plan", str(BASE_DIR / "study_plan.json"),
            "--scores", str(sp),
            "--split", "validation",
            "--out-dir", str(outd),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        print(res.stdout.strip(), flush=True)
        if res.stderr.strip():
            print("STDERR:", res.stderr.strip(), flush=True)

    print(f"\nTotal tuning + validation time: {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
