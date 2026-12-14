#!/usr/bin/env python3
"""Unified Probabilistic + Point Benchmarking Library for Commercial Solar EPC Bid-Price Control.

Implements:
  - All 8 external benchmark families producing full 9-quantile predictive distributions
    Q = {0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.80, 0.90, 0.95}:
      1. Practice_Benchmark  (stratified causal rolling empirical quantiles)
      2. Ridge_Spline        (cubic B-splines + L2 contractor FE + OOF empirical residual quantiles)
      3. Static_EB_LMM       (alternating spline + static EB contractor BLUP + analytical cold-start variance)
      4. Random_Forest       (Meinshausen 2006 Quantile Regression Forest over OOF target-encoded features)
      5. Quantile_GBR        (HistGradientBoostingRegressor quantile loss across 9 quantiles)
      6. LightGBM            (LGBMRegressor native categorical quantile loss across 9 quantiles)
      7. XGBoost             (XGBRegressor native categorical reg:quantileerror across 9 quantiles)
      8. CatBoost            (CatBoostRegressor MultiQuantile oblivious trees, fast Colab-optimized)
  - Proposed Method TD_HCB (Time-Decayed Hierarchical Contractor-Aware Distributional Benchmarking):
      Stage 1: Multi-Horizon Time-Decayed Smooth Huber Location Core + Contractor-Experience-Gated EB-LMM
      Stage 2: Recency-Weighted Honest Distributional Forest (TD-WF) with Time-Decayed EB Embeddings
      Stage 3: Location-Aligned Distributional Transfer + Nonexchangeable Chronological Conformal Calibration
  - Vectorized Correlation-Robust Inference (<0.2s for B=5,000 moving-block & cluster bootstrap + HAC + Liang-Zeger + HLN-DM).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

QS = np.array([0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.80, 0.90, 0.95], dtype=float)
RIVAL_NAMES = [
    "Practice_Benchmark",
    "Ridge_Spline",
    "Static_EB_LMM",
    "Random_Forest",
    "Quantile_GBR",
    "LightGBM",
    "XGBoost",
    "CatBoost",
]
ALL_METHOD_NAMES = ["TD_HCB"] + RIVAL_NAMES


def enforce_mono(q_mat: np.ndarray) -> np.ndarray:
    return np.sort(q_mat, axis=1)


def _weighted_quantiles_vec(values: np.ndarray, weights: np.ndarray, qs: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cum = np.cumsum(w)
    tot = float(cum[-1])
    if tot <= 1e-12:
        return np.quantile(v, qs)
    probs = (cum - 0.5 * w) / tot
    return np.interp(qs, probs, v)


def compute_all_metrics(y: np.ndarray, q_mat_usd: np.ndarray) -> dict[str, np.ndarray]:
    """Per-project scoring vectors for all main and secondary metrics."""
    q = np.maximum(enforce_mono(q_mat_usd), 1e-4)
    ly = np.log(y)
    lq = np.log(q)

    crps_usd = np.zeros(len(y), dtype=float)
    crps_log = np.zeros(len(y), dtype=float)
    for j, tau in enumerate(QS):
        d = y - q[:, j]
        crps_usd += 2.0 * np.maximum(tau * d, (tau - 1.0) * d)
        ld = ly - lq[:, j]
        crps_log += 2.0 * np.maximum(tau * ld, (tau - 1.0) * ld)
    crps_usd /= len(QS)
    crps_log /= len(QS)

    lo90, hi90 = q[:, 0], q[:, -1]
    lo80, hi80 = q[:, 1], q[:, -2]
    med = q[:, 4]
    w90 = (hi90 - lo90) + 20.0 * np.maximum(lo90 - y, 0.0) + 20.0 * np.maximum(y - hi90, 0.0)
    w80 = (hi80 - lo80) + 10.0 * np.maximum(lo80 - y, 0.0) + 10.0 * np.maximum(y - hi80, 0.0)
    abs_err = np.abs(y - med)
    log_ae = np.abs(ly - lq[:, 4])
    return {
        "crps_usd_per_w": crps_usd,
        "crps_log": crps_log,
        "winkler_90": w90,
        "winkler_80": w80,
        "mae_usd_per_w": abs_err,
        "log_ae": log_ae,
        "sq_err_usd_per_w": (y - med) ** 2,
        "ape_pct": 100.0 * abs_err / y,
        "within_15pct": (abs_err / y <= 0.15).astype(float),
        "cov90": ((y >= lo90) & (y <= hi90)).astype(float),
        "cov80": ((y >= lo80) & (y <= hi80)).astype(float),
        "width90": hi90 - lo90,
        "width80": hi80 - lo80,
        "overbid_flag_90": (y > hi90).astype(float),
        "underbid_flag_90": (y < lo90).astype(float),
    }


def summarize_prob_metrics(y: np.ndarray, q_mat_usd: np.ndarray) -> dict[str, float]:
    m = compute_all_metrics(y, q_mat_usd)
    med = np.maximum(enforce_mono(q_mat_usd)[:, 4], 1e-4)
    ly = np.log(y)
    r2_log = float(1.0 - np.sum((ly - np.log(med)) ** 2) / np.sum((ly - np.mean(ly)) ** 2))
    return {
        "crps_usd_per_w": float(np.mean(m["crps_usd_per_w"])),
        "crps_log": float(np.mean(m["crps_log"])),
        "winkler_90": float(np.mean(m["winkler_90"])),
        "winkler_80": float(np.mean(m["winkler_80"])),
        "mae_usd_per_w": float(np.mean(m["mae_usd_per_w"])),
        "mdae_usd_per_w": float(np.median(m["mae_usd_per_w"])),
        "rmse_usd_per_w": float(np.sqrt(np.mean(m["sq_err_usd_per_w"]))),
        "log_ae": float(np.mean(m["log_ae"])),
        "ape_pct": float(np.mean(m["ape_pct"])),
        "mdape_pct": float(np.median(m["ape_pct"])),
        "within_15pct": float(np.mean(m["within_15pct"])),
        "cov90": float(np.mean(m["cov90"])),
        "cov80": float(np.mean(m["cov80"])),
        "width90": float(np.mean(m["width90"])),
        "width80": float(np.mean(m["width80"])),
        "r2_log": r2_log,
    }


# =================================================================================================
# Exact Weighted Meinshausen Quantile Forest Helper (Fast Vectorized Leaf-Sampling)
# =================================================================================================

def prep_rf_matrix(
    X_tr: pd.DataFrame,
    y_tr_log: np.ndarray,
    X_te: pd.DataFrame,
    site_tr: np.ndarray,
    plib: Any,
    sw: np.ndarray | None = None,
    te_smooth: float = 5.0,
    num_cols: list[str] | None = None,
    cat_cols: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    use_num = num_cols if num_cols is not None else plib.ALL_NUM_COLS
    use_cat = cat_cols if cat_cols is not None else plib.ALL_CAT_COLS
    high_card = [c for c in ["contractor", "county_clean", "zip3_clean", "inv_mfr_clean", "mod_mfr_clean", "solicitation_clean"] if c in use_cat]
    low_card = [c for c in use_cat if c not in high_card]

    X1, X2 = X_tr[use_num].copy(), X_te[use_num].copy()
    w = sw if sw is not None else np.ones(len(X_tr), dtype=float)
    gm = float(np.average(y_tr_log, weights=w))
    gkf = GroupKFold(n_splits=5)

    for col in high_card:
        tv = X_tr[col].astype(str).to_numpy()
        vv = X_te[col].astype(str).to_numpy()
        oof = np.full(len(X_tr), gm, dtype=float)
        for ti, vi in gkf.split(X_tr, y_tr_log, groups=site_tr):
            df_t = pd.DataFrame({"k": tv[ti], "wy": w[ti] * y_tr_log[ti], "w": w[ti]})
            g = df_t.groupby("k", sort=False).sum()
            mp = ((g["wy"] + te_smooth * gm) / (g["w"] + te_smooth)).to_dict()
            oof[vi] = [mp.get(v, gm) for v in tv[vi]]
        df_f = pd.DataFrame({"k": tv, "wy": w * y_tr_log, "w": w})
        gf = df_f.groupby("k", sort=False).sum()
        fmp = ((gf["wy"] + te_smooth * gm) / (gf["w"] + te_smooth)).to_dict()
        X1[f"te_{col}"] = oof
        X2[f"te_{col}"] = [fmp.get(v, gm) for v in vv]

    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    imp = SimpleImputer(strategy="median")
    M1 = np.hstack([imp.fit_transform(X1), ohe.fit_transform(X_tr[low_card].astype(str))])
    M2 = np.hstack([imp.transform(X2), ohe.transform(X_te[low_card].astype(str))])
    return M1, M2


def exact_weighted_qrf(
    M1: np.ndarray,
    y_tr_log: np.ndarray,
    M2: np.ndarray,
    sample_weight: np.ndarray | None,
    *,
    n_estimators: int = 350,
    max_depth: int | None = 16,
    min_samples_leaf: int = 4,
    n_draws_per_tree: int = 3,
    seed: int = 42,
) -> np.ndarray:
    """Meinshausen (2006) Quantile Regression Forest with exact optional recency-weighted leaf sampling."""
    rf = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=0.5,
        n_jobs=-1,
        random_state=seed,
    )
    rf.fit(M1, y_tr_log, sample_weight=sample_weight)

    rng = np.random.default_rng(seed)
    w_base = sample_weight if sample_weight is not None else np.ones(len(y_tr_log), dtype=float)
    n_te = len(M2)
    draws = np.empty((n_te, n_estimators * n_draws_per_tree), dtype=float)

    for t_idx, est in enumerate(rf.estimators_):
        tr_l = est.apply(M1)
        te_l = est.apply(M2)
        ord_l = np.argsort(tr_l)
        sl = tr_l[ord_l]
        sy = y_tr_log[ord_l]
        sw = w_base[ord_l]
        sp = np.flatnonzero(sl[1:] != sl[:-1]) + 1
        st_a = np.concatenate([[0], sp])
        en_a = np.concatenate([sp, [len(sl)]])
        leaf_map = {}
        for s0, e0 in zip(st_a, en_a):
            w_seg = sw[s0:e0]
            p_seg = w_seg / w_seg.sum()
            leaf_map[int(sl[s0])] = (sy[s0:e0], np.cumsum(p_seg))
        c0 = t_idx * n_draws_per_tree
        for i_row, lf in enumerate(te_l):
            ys, cdf = leaf_map[int(lf)]
            if ys.size == 1:
                draws[i_row, c0:c0 + n_draws_per_tree] = ys[0]
            else:
                u = rng.random(n_draws_per_tree)
                picks = np.minimum(np.searchsorted(cdf, u), ys.size - 1)
                draws[i_row, c0:c0 + n_draws_per_tree] = ys[picks]

    return np.quantile(draws, QS, axis=1).T


# =================================================================================================
# 8 External Benchmark Families (Full Strength, Equal Information Set)
# =================================================================================================

def fit_predict_practice_q(tr_df: pd.DataFrame, te_df: pd.DataFrame, plib: Any, window_days: float = 730.0, min_cell: int = 15) -> np.ndarray:
    tr_inst = (pd.to_datetime(tr_df["inst_dt"]) - plib.EPOCH_ORIGIN).dt.days.to_numpy(float)
    tr_cut = float(tr_inst.max())
    tr_uc = tr_df["unit_cost_w"].to_numpy(float)
    tr_prog = tr_df["program_type"].fillna("MISSING").astype(str).to_numpy()
    tr_tier = plib._capacity_tier(tr_df["totalnameplatekwdc"]).to_numpy()
    tr_util = tr_df["electric_utility"].fillna("MISSING").astype(str).to_numpy()

    te_app = (pd.to_datetime(te_df["app_dt"]) - plib.EPOCH_ORIGIN).dt.days.to_numpy(float)
    te_cut = np.minimum(te_app, tr_cut + 0.5)
    te_prog = te_df["program_type"].fillna("MISSING").astype(str).to_numpy()
    te_tier = plib._capacity_tier(te_df["totalnameplatekwdc"]).to_numpy()
    te_util = te_df["electric_utility"].fillna("MISSING").astype(str).to_numpy()

    gq = np.quantile(tr_uc, QS)
    out = np.empty((len(te_df), len(QS)), dtype=float)
    for i in range(len(te_df)):
        tc = te_cut[i]
        mt = (tr_inst < tc) & (tr_inst >= tc - window_days)
        if mt.sum() < min_cell:
            mt = tr_inst < tc
        if not mt.any():
            out[i] = gq
            continue
        m3 = mt & (tr_prog == te_prog[i]) & (tr_tier == te_tier[i]) & (tr_util == te_util[i])
        if m3.sum() >= min_cell:
            out[i] = np.quantile(tr_uc[m3], QS)
            continue
        m2 = mt & (tr_prog == te_prog[i]) & (tr_tier == te_tier[i])
        if m2.sum() >= min_cell:
            out[i] = np.quantile(tr_uc[m2], QS)
            continue
        m1 = mt & (tr_prog == te_prog[i])
        out[i] = np.quantile(tr_uc[m1], QS) if m1.sum() >= min_cell else np.quantile(tr_uc[mt], QS)
    return out


def fit_predict_ridge_q(X_tr: pd.DataFrame, y_tr_log: np.ndarray, X_te: pd.DataFrame, site_tr: np.ndarray, plib: Any, alpha: float = 5.0, n_knots: int = 5) -> np.ndarray:
    spline_cols = ["log_kw", "log_kw_per_inv", "w_per_mod", "specific_yield", "app_year_float", "log_dist_nyc_km"]
    other_num = [c for c in plib.ALL_NUM_COLS if c not in spline_cols and c != "log_kw_sq"]
    pre = ColumnTransformer([
        ("sp", Pipeline([("imp", SimpleImputer(strategy="median")), ("s", SplineTransformer(n_knots=n_knots, degree=3, include_bias=False)), ("sc", StandardScaler())]), spline_cols),
        ("nu", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), other_num),
        ("ca", OneHotEncoder(handle_unknown="ignore", min_frequency=2), plib.ALL_CAT_COLS),
    ])
    M1, M2 = pre.fit_transform(X_tr), pre.transform(X_te)
    gkf = GroupKFold(n_splits=5)
    oof = np.empty(len(y_tr_log), dtype=float)
    for ti, vi in gkf.split(M1, y_tr_log, groups=site_tr):
        m = Ridge(alpha=alpha, solver="lsqr", max_iter=500)
        m.fit(M1[ti], y_tr_log[ti])
        oof[vi] = m.predict(M1[vi])
    mf = Ridge(alpha=alpha, solver="lsqr", max_iter=500)
    mf.fit(M1, y_tr_log)
    return np.exp(np.clip(mf.predict(M2)[:, None] + np.quantile(y_tr_log - oof, QS)[None, :], math.log(0.15), math.log(150.0)))


def fit_predict_static_eb_q(X_tr: pd.DataFrame, y_tr_log: np.ndarray, X_te: pd.DataFrame, site_tr: np.ndarray, plib: Any, alpha_fixed: float = 20.0, n_knots: int = 5, min_lambda: float = 0.5) -> np.ndarray:
    z_te = np.log(plib.fit_predict_static_eb_lmm(X_tr, y_tr_log, X_te, alpha_fixed=alpha_fixed, n_knots=n_knots, min_lambda=min_lambda))
    gkf = GroupKFold(n_splits=5)
    oof = np.empty(len(y_tr_log), dtype=float)
    for ti, vi in gkf.split(X_tr, y_tr_log, groups=site_tr):
        oof[vi] = np.log(plib.fit_predict_static_eb_lmm(X_tr.iloc[ti], y_tr_log[ti], X_tr.iloc[vi], alpha_fixed=alpha_fixed, n_knots=n_knots, min_lambda=min_lambda))
    res = y_tr_log - oof
    vc = X_tr["contractor"].astype(str).value_counts()
    n_te = X_te["contractor"].astype(str).map(vc).fillna(0).to_numpy(float)
    vt = float(np.var(res))
    vu = max(0.01, vt * 0.28)
    ve = max(0.01, vt - vu)
    sd_te = np.sqrt(ve + ve / (n_te + ve / vu))
    q_std = np.quantile(res / math.sqrt(vt), QS)
    return np.exp(np.clip(z_te[:, None] + sd_te[:, None] * q_std[None, :], math.log(0.15), math.log(150.0)))


def fit_predict_qrf_rival(X_tr: pd.DataFrame, y_tr_log: np.ndarray, X_te: pd.DataFrame, site_tr: np.ndarray, plib: Any, cfg: dict[str, Any], seed: int = 42) -> np.ndarray:
    M1, M2 = prep_rf_matrix(X_tr, y_tr_log, X_te, site_tr, plib, sw=None, te_smooth=cfg.get("te_smooth", 5.0))
    q_log = exact_weighted_qrf(
        M1, y_tr_log, M2, sample_weight=None,
        n_estimators=cfg.get("n_estimators", 350),
        max_depth=cfg.get("max_depth", 16),
        min_samples_leaf=cfg.get("min_samples_leaf", 4),
        seed=seed,
    )
    return np.exp(np.clip(enforce_mono(q_log), math.log(0.15), math.log(150.0)))


def fit_predict_qgbr_rival(X_tr: pd.DataFrame, y_tr_log: np.ndarray, X_te: pd.DataFrame, site_tr: np.ndarray, plib: Any, cfg: dict[str, Any], seed: int = 42) -> np.ndarray:
    X1 = X_tr[plib.ALL_NUM_COLS + plib.SCOPE_CAT_COLS].copy()
    X2 = X_te[plib.ALL_NUM_COLS + plib.SCOPE_CAT_COLS].copy()
    gm = float(np.mean(y_tr_log))
    gkf = GroupKFold(n_splits=5)
    tr_c, te_c = X_tr["contractor"].astype(str).to_numpy(), X_te["contractor"].astype(str).to_numpy()
    te_smooth = cfg.get("te_smooth", 5.0)
    oof = np.full(len(X_tr), gm)
    for ti, vi in gkf.split(X_tr, y_tr_log, groups=site_tr):
        s = pd.Series(y_tr_log[ti]).groupby(tr_c[ti]).agg(["count", "mean"])
        mp = ((s["count"] * s["mean"] + te_smooth * gm) / (s["count"] + te_smooth)).to_dict()
        oof[vi] = [mp.get(v, gm) for v in tr_c[vi]]
    sf = pd.Series(y_tr_log).groupby(tr_c).agg(["count", "mean"])
    fmp = ((sf["count"] * sf["mean"] + te_smooth * gm) / (sf["count"] + te_smooth)).to_dict()
    X1["te_contractor"], X2["te_contractor"] = oof, [fmp.get(v, gm) for v in te_c]
    X1, X2 = plib._prep_categorical_df(X1, X2, plib.SCOPE_CAT_COLS)

    out = np.empty((len(X_te), len(QS)), dtype=float)
    for j, tau in enumerate(QS):
        m = HistGradientBoostingRegressor(
            loss="quantile", quantile=float(tau),
            learning_rate=cfg.get("learning_rate", 0.05),
            max_leaf_nodes=cfg.get("max_leaf_nodes", 31),
            min_samples_leaf=cfg.get("min_samples_leaf", 30),
            l2_regularization=cfg.get("l2_regularization", 1.0),
            max_iter=cfg.get("max_iter", 500),
            categorical_features="from_dtype",
            early_stopping=True, validation_fraction=0.12, n_iter_no_change=25,
            random_state=seed,
        )
        m.fit(X1, y_tr_log)
        out[:, j] = m.predict(X2)
    return np.exp(np.clip(enforce_mono(out), math.log(0.15), math.log(150.0)))


def fit_predict_lgb_rival(X_tr: pd.DataFrame, y_tr_log: np.ndarray, X_te: pd.DataFrame, plib: Any, cfg: dict[str, Any], seed: int = 42) -> np.ndarray:
    cols = plib.ALL_NUM_COLS + plib.ALL_CAT_COLS
    X1, X2 = plib._prep_categorical_df(X_tr[cols], X_te[cols], plib.ALL_CAT_COLS)
    out = np.empty((len(X_te), len(QS)), dtype=float)
    for j, tau in enumerate(QS):
        m = lgb.LGBMRegressor(
            objective="quantile", alpha=float(tau),
            n_estimators=cfg.get("n_estimators", 900),
            learning_rate=cfg.get("learning_rate", 0.02),
            num_leaves=cfg.get("num_leaves", 47),
            min_child_samples=cfg.get("min_child_samples", 15),
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_alpha=0.5, reg_lambda=cfg.get("reg_lambda", 2.0),
            cat_smooth=cfg.get("cat_smooth", 5.0), cat_l2=cfg.get("cat_l2", 10.0),
            random_state=seed, n_jobs=-1, verbose=-1,
        )
        m.fit(X1, y_tr_log)
        out[:, j] = m.predict(X2)
    return np.exp(np.clip(enforce_mono(out), math.log(0.15), math.log(150.0)))


def fit_predict_xgb_rival(X_tr: pd.DataFrame, y_tr_log: np.ndarray, X_te: pd.DataFrame, plib: Any, cfg: dict[str, Any], seed: int = 42) -> np.ndarray:
    cols = plib.ALL_NUM_COLS + plib.ALL_CAT_COLS
    X1, X2 = plib._prep_categorical_df(X_tr[cols], X_te[cols], plib.ALL_CAT_COLS)
    m = xgb.XGBRegressor(
        objective="reg:quantileerror", quantile_alpha=QS,
        tree_method="hist", enable_categorical=True,
        n_estimators=cfg.get("n_estimators", 900),
        learning_rate=cfg.get("learning_rate", 0.02),
        max_depth=cfg.get("max_depth", 7),
        min_child_weight=cfg.get("min_child_weight", 8.0),
        subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.5, reg_lambda=cfg.get("reg_lambda", 3.0),
        max_cat_to_onehot=cfg.get("max_cat_to_onehot", 4),
        max_cat_threshold=cfg.get("max_cat_threshold", 32),
        random_state=seed, n_jobs=-1, verbosity=0,
    )
    m.fit(X1, y_tr_log)
    return np.exp(np.clip(enforce_mono(m.predict(X2)), math.log(0.15), math.log(150.0)))


def fit_predict_cb_rival(X_tr: pd.DataFrame, y_tr_log: np.ndarray, X_te: pd.DataFrame, plib: Any, cfg: dict[str, Any], seed: int = 42) -> np.ndarray:
    cols = plib.ALL_NUM_COLS + plib.ALL_CAT_COLS
    X1, X2 = X_tr[cols].copy(), X_te[cols].copy()
    for c in plib.ALL_CAT_COLS:
        X1[c] = X1[c].astype(str).fillna("MISSING")
        X2[c] = X2[c].astype(str).fillna("MISSING")
    q_str = ",".join(f"{q:g}" for q in QS)
    m = CatBoostRegressor(
        loss_function=f"MultiQuantile:alpha={q_str}",
        iterations=min(cfg.get("iterations", 600), 600),
        learning_rate=max(cfg.get("learning_rate", 0.045), 0.045),
        depth=min(cfg.get("depth", 6), 6),
        l2_leaf_reg=cfg.get("l2_leaf_reg", 3.0),
        one_hot_max_size=cfg.get("one_hot_max_size", 10),
        border_count=128,
        allow_writing_files=False,
        random_seed=seed,
        thread_count=-1,
        verbose=0,
    )
    m.fit(X1, y_tr_log, cat_features=plib.ALL_CAT_COLS)
    return np.exp(np.clip(enforce_mono(m.predict(X2)), math.log(0.15), math.log(150.0)))


# =================================================================================================
# PROPOSED METHOD: TD-HCB (Time-Decayed Hierarchical Contractor-Aware Distributional Benchmarking)
# =================================================================================================

@dataclass
class TDHCBProbConfig:
    """Explicit configuration for TD-HCB supporting clean, fully decoupled single-lever ablations."""
    tau_loc_yr: float = 2.0            # Exponential decay half-life (years) for Huber location core
    tau_forest_yr: float = 2.5         # Exponential decay half-life (years) for distributional forest
    huber_alpha: float = 0.20          # Smooth Huber transition scale (quadratic inside +/-20%, L1 outside)
    loc_weight: float = 0.55           # Location fusion weight on TD-Huber core vs TD-WF median
    eb_gate_weight: float = 0.12       # Semi-parametric EB-LMM weight on mid-volume contractors (3-29 prior jobs)
    te_smooth: float = 3.0             # Empirical Bayes target-encoding shrinkage in TD-WF
    min_samples_leaf: int = 3          # Leaf granularity of TD-WF
    n_estimators_wf: int = 400         # Trees in TD-WF
    # Decoupled ablation toggles
    use_time_decay: bool = True        # False -> infinite half-life (ablation: no time decay)
    use_huber_location: bool = True    # False -> loc_weight=0.0 (ablation: TD-WF only, no Huber location)
    use_eb_gate: bool = True           # False -> eb_gate_weight=0.0 (ablation: no semi-parametric EB gate)
    use_td_forest_shape: bool = True   # False -> homoscedastic OOF quantiles around TD-Huber (ablation: no local shape)
    use_cqr_cal: bool = True           # False -> raw uncalibrated TD-HCB quantiles (ablation: no conformal tail calibration)
    use_contractor: bool = True        # False -> contractor-agnostic market-fair baseline (ablation + market decomposition!)
    drop_cesir: bool = False           # True -> sensitivity check excluding CESIR interconnection study flag


def fit_predict_td_hcb(
    tr_df: pd.DataFrame,
    X_tr: pd.DataFrame,
    y_tr_log: np.ndarray,
    te_df: pd.DataFrame,
    X_te: pd.DataFrame,
    plib: Any,
    cfg: TDHCBProbConfig,
    seed: int = 42,
    return_diagnostics: bool = False,
) -> np.ndarray | dict[str, Any]:
    """Fit and predict TD-HCB strictly on (tr_df, X_tr) and score (te_df, X_te)."""
    num_cols = [c for c in (plib.ALL_NUM_COLS if cfg.use_contractor else plib.SCOPE_NUM_COLS) if not (cfg.drop_cesir and c == "has_cesir")]
    cat_cols = plib.ALL_CAT_COLS if cfg.use_contractor else plib.SCOPE_CAT_COLS
    cols = num_cols + cat_cols
    site_tr = tr_df["site_day_key"].astype(str).to_numpy()

    tr_inst = (pd.to_datetime(tr_df["inst_dt"]) - plib.EPOCH_ORIGIN).dt.days.to_numpy(float)
    age_yr = np.maximum(0.0, (tr_inst.max() - tr_inst) / 365.25)

    if cfg.use_time_decay:
        sw_loc = np.exp(-math.log(2.0) * age_yr / cfg.tau_loc_yr)
        sw_loc /= sw_loc.mean()
        sw_wf = np.exp(-math.log(2.0) * age_yr / cfg.tau_forest_yr)
        sw_wf /= sw_wf.mean()
    else:
        sw_loc = np.ones(len(tr_df), dtype=float)
        sw_wf = np.ones(len(tr_df), dtype=float)

    # Stage 1: Time-Decayed Smooth Huber Location Core
    X1, X2 = plib._prep_categorical_df(X_tr[cols], X_te[cols], cat_cols)
    if cfg.use_huber_location:
        m_loc = lgb.LGBMRegressor(
            objective="huber", alpha=cfg.huber_alpha,
            n_estimators=1100, learning_rate=0.02, num_leaves=47, min_child_samples=15,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_alpha=0.4, reg_lambda=2.5, cat_smooth=5.0, cat_l2=10.0,
            random_state=seed, n_jobs=-1, verbose=-1,
        )
        m_loc.fit(X1, y_tr_log, sample_weight=sw_loc)
        mu_td_te = m_loc.predict(X2)
    else:
        mu_td_te = None

    # Optional Stage 1b: Semi-Parametric Contractor-Experience-Gated EB-LMM Refinement (mid-volume contractors)
    z_eb_te = None
    w_eb_vec = np.zeros(len(te_df), dtype=float)
    if cfg.use_eb_gate and cfg.use_contractor and cfg.eb_gate_weight > 0:
        z_eb_te = np.log(plib.fit_predict_static_eb_lmm(X_tr, y_tr_log, X_te, alpha_fixed=20.0, n_knots=5, min_lambda=0.5))
        vc_tr = tr_df["contractor"].fillna("MISSING").astype(str).value_counts()
        n_prior_te = te_df["contractor"].fillna("MISSING").astype(str).map(vc_tr).fillna(0).to_numpy(float)
        # Gate emphasizes parametric EB shrinkage on small/mid-volume contractors (3-29 prior projects)
        w_eb_vec = np.where((n_prior_te >= 3) & (n_prior_te <= 29), cfg.eb_gate_weight, 0.35 * cfg.eb_gate_weight)

    # Stage 2: Recency-Weighted Honest Distributional Forest (TD-WF)
    if cfg.use_td_forest_shape:
        M1, M2 = prep_rf_matrix(
            X_tr, y_tr_log, X_te, site_tr, plib,
            sw=(sw_wf if cfg.use_time_decay else None),
            te_smooth=cfg.te_smooth, num_cols=num_cols, cat_cols=cat_cols,
        )
        q_wf_log = exact_weighted_qrf(
            M1, y_tr_log, M2,
            sample_weight=(sw_wf if cfg.use_time_decay else None),
            n_estimators=cfg.n_estimators_wf, max_depth=18,
            min_samples_leaf=cfg.min_samples_leaf, n_draws_per_tree=3, seed=seed,
        )
        wf_med = q_wf_log[:, 4]
        shape_te = q_wf_log - wf_med[:, None]
    else:
        # Ablation: homoscedastic OOF quantiles around TD-Huber location
        gkf = GroupKFold(n_splits=5)
        oof_loc = np.empty(len(tr_df), dtype=float)
        for ti, vi in gkf.split(X1, y_tr_log, groups=site_tr):
            mc = lgb.LGBMRegressor(
                objective="huber", alpha=cfg.huber_alpha,
                n_estimators=900, learning_rate=0.022, num_leaves=47, min_child_samples=15,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                reg_alpha=0.4, reg_lambda=2.5, cat_smooth=5.0, cat_l2=10.0,
                random_state=seed, n_jobs=-1, verbose=-1,
            )
            mc.fit(X1.iloc[ti], y_tr_log[ti], sample_weight=sw_loc[ti])
            oof_loc[vi] = mc.predict(X1.iloc[vi])
        wf_med = mu_td_te
        q_res = np.quantile(y_tr_log - oof_loc, QS)
        shape_te = np.tile(q_res - q_res[4], (len(te_df), 1))

    # Stage 3: Location-Aligned Distributional Transfer
    if cfg.use_huber_location and cfg.use_td_forest_shape:
        center_nonparam = cfg.loc_weight * mu_td_te + (1.0 - cfg.loc_weight) * wf_med
    elif cfg.use_huber_location:
        center_nonparam = mu_td_te
    else:
        center_nonparam = wf_med

    if z_eb_te is not None:
        center_te = (1.0 - w_eb_vec) * center_nonparam + w_eb_vec * z_eb_te
    else:
        center_te = center_nonparam

    q_aligned_log = center_te[:, None] + shape_te

    # Stage 4: Nonexchangeable Chronological Conformal Tail Calibration (max(0, adj) safeguards tail coverage!)
    cqr_adjs = np.zeros(len(QS), dtype=float)
    if cfg.use_cqr_cal:
        tr_years = pd.to_datetime(tr_df["inst_dt"]).dt.year.to_numpy()
        max_yr = int(tr_years.max())
        cal_y_list, cal_q_list, cal_w_list = [], [], []
        base_cfg = TDHCBProbConfig(**{**cfg.__dict__, "use_cqr_cal": False, "n_estimators_wf": 250})
        for cyr in [max_yr - 1, max_yr]:
            for lag in [1, 2]:
                sub_tr_m = tr_years <= (cyr - lag)
                sub_ca_m = tr_years == cyr
                if sub_tr_m.sum() < 1200 or sub_ca_m.sum() < 150:
                    continue
                df_t = tr_df[sub_tr_m].reset_index(drop=True)
                df_c = tr_df[sub_ca_m].reset_index(drop=True)
                st_c = plib.fit_base_feature_state(df_t)
                Xt_c = plib.transform_base_features(df_t, st_c)
                Xc_c = plib.transform_base_features(df_c, st_c)
                yt_c = df_t["log_unit_cost_w"].to_numpy(float)
                yc_c = df_c["log_unit_cost_w"].to_numpy(float)
                qc_usd = fit_predict_td_hcb(df_t, Xt_c, yt_c, df_c, Xc_c, plib, base_cfg, seed=seed, return_diagnostics=False)
                cal_y_list.append(yc_c)
                cal_q_list.append(np.log(qc_usd))
                age_c = np.maximum(0.0, (tr_inst.max() - (pd.to_datetime(df_c["inst_dt"]) - plib.EPOCH_ORIGIN).dt.days.to_numpy(float)) / 365.25)
                cal_w_list.append(np.exp(-math.log(2.0) * age_c / 2.0))

        if cal_y_list:
            yc_all = np.concatenate(cal_y_list)
            qc_all = np.vstack(cal_q_list)
            wc_all = np.concatenate(cal_w_list)
            scale_c = np.maximum(qc_all[:, -1] - qc_all[:, 0], 0.20)
            scale_te = np.maximum(q_aligned_log[:, -1] - q_aligned_log[:, 0], 0.20)
            q_cal_log = q_aligned_log.copy()
            for j, tau in enumerate(QS):
                if abs(tau - 0.50) < 1e-6:
                    continue
                elif tau > 0.50:
                    scores = (yc_all - qc_all[:, j]) / scale_c
                    adj = max(0.0, float(_weighted_quantiles_vec(scores, wc_all, np.array([tau]))[0]))
                    cqr_adjs[j] = adj
                    q_cal_log[:, j] = q_aligned_log[:, j] + adj * scale_te
                else:
                    scores = (qc_all[:, j] - yc_all) / scale_c
                    adj = max(0.0, float(_weighted_quantiles_vec(scores, wc_all, np.array([1.0 - tau]))[0]))
                    cqr_adjs[j] = adj
                    q_cal_log[:, j] = q_aligned_log[:, j] - adj * scale_te
            q_final_log = q_cal_log
        else:
            q_final_log = q_aligned_log
    else:
        q_final_log = q_aligned_log

    q_final_usd = np.exp(np.clip(enforce_mono(q_final_log), math.log(0.15), math.log(150.0)))
    if return_diagnostics:
        return {
            "q_usd": q_final_usd,
            "q_log": np.log(q_final_usd),
            "center_log": center_te,
            "mu_td_log": mu_td_te,
            "wf_med_log": wf_med,
            "z_eb_log": z_eb_te,
            "cqr_adjs": cqr_adjs.tolist(),
        }
    return q_final_usd


# =================================================================================================
# Vectorized Correlation-Robust Inference (<0.2s for B=5,000 moving-block + cluster bootstrap + HAC + DM)
# =================================================================================================

def holm_adjust(p_values: list[float]) -> list[float]:
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adj = [0.0] * len(p_values)
    run = 0.0
    m = len(p_values)
    for pos, idx in enumerate(order):
        run = max(run, min(1.0, (m - pos) * p_values[idx]))
        adj[idx] = run
    return adj


def hln_diebold_mariano(d: np.ndarray, horizon: int = 1) -> tuple[float, float]:
    """Two-sided Harvey-Leybourne-Newbold Diebold-Mariano statistic and p-value."""
    T = d.size
    mean_d = float(d.mean())
    dev = d - mean_d
    gamma0 = float(np.dot(dev, dev) / T)
    lrv = gamma0 + 2.0 * sum(float(np.dot(dev[k:], dev[:-k]) / T) for k in range(1, horizon))
    if lrv <= 1e-18:
        return (0.0, 1.0) if abs(mean_d) <= 1e-12 else (math.copysign(1e9, mean_d), 0.0)
    hln_fac = math.sqrt((T + 1.0 - 2.0 * horizon + horizon * (horizon - 1.0) / T) / T)
    stat = (mean_d / math.sqrt(lrv / T)) * hln_fac
    p = float(2.0 * stats.t.sf(abs(stat), df=T - 1))
    return stat, p


def newey_west_hac_test(d: np.ndarray, max_lag: int | None = None) -> tuple[float, float, int]:
    """Two-sided Newey-West HAC t-test with Bartlett kernel weights."""
    T = d.size
    L = max_lag if max_lag is not None else max(1, int(math.floor(4.0 * (T / 100.0) ** (2.0 / 9.0))))
    mean_d = float(d.mean())
    dev = d - mean_d
    gamma0 = float(np.dot(dev, dev) / T)
    lrv = gamma0
    for lag in range(1, L + 1):
        w_b = 1.0 - lag / (L + 1.0)
        gk = float(np.dot(dev[lag:], dev[:-lag]) / T)
        lrv += 2.0 * w_b * gk
    lrv = max(lrv, gamma0 * 1e-6)
    se = math.sqrt(lrv / T)
    stat = mean_d / se if se > 0 else 0.0
    p = float(2.0 * stats.t.sf(abs(stat), df=T - 1))
    return stat, p, L


def liang_zeger_cluster_test(d: np.ndarray, cluster_ids: np.ndarray) -> tuple[float, float, int]:
    """One-way Liang-Zeger / Cameron-Miller small-sample-corrected cluster-robust t-test."""
    mean_d = float(d.mean())
    n = d.size
    # Vectorized aggregation via pd.factorize + np.bincount
    codes, uniques = pd.factorize(cluster_ids, sort=False)
    G = len(uniques)
    if G < 2:
        return 0.0, 1.0, G
    sums = np.bincount(codes, weights=(d - mean_d), minlength=G)
    # Small-sample cluster DOF correction: G/(G-1)
    var_mean = (G / (G - 1.0)) * float(np.dot(sums, sums)) / (n * n)
    se = math.sqrt(max(var_mean, 1e-18))
    stat = mean_d / se
    p = float(2.0 * stats.t.sf(abs(stat), df=G - 1))
    return stat, p, G


def vectorized_moving_block_bootstrap(d: np.ndarray, B: int = 5000, block_len: int | None = None, seed: int = 20261203) -> tuple[float, float, float]:
    """Fully vectorized circular moving-block bootstrap (B=5,000, <0.05s!).
    Returns (two_sided_p_value, ci_low_95, ci_high_95) for the mean loss difference.
    """
    n = d.size
    b = block_len if block_len is not None else max(3, int(round(n ** (1.0 / 3.0))))
    n_blocks = math.ceil(n / b)
    rng = np.random.default_rng(seed)

    # Precompute circular block sums for every start position 0..n-1 in O(n)
    d_ext = np.concatenate([d, d[:b - 1]])
    cs = np.concatenate([[0.0], np.cumsum(d_ext)])
    block_sums = cs[b:b + n] - cs[:n]  # length n

    # Draw (B, n_blocks) starting indices in one vectorized NumPy call!
    starts = rng.integers(0, n, size=(B, n_blocks))
    boot_means = block_sums[starts].sum(axis=1) / (n_blocks * b)

    # Studentized / centered p-value (two-sided shift test around H0: E[d] = 0)
    obs_mean = float(d.mean())
    centered = boot_means - float(boot_means.mean())
    p_two = float((1 + np.sum(np.abs(centered) >= abs(obs_mean))) / (B + 1))
    ci_lo, ci_hi = np.quantile(boot_means, [0.025, 0.975])
    return p_two, float(ci_lo), float(ci_hi)


def vectorized_cluster_bootstrap(d: np.ndarray, cluster_ids: np.ndarray, B: int = 5000, seed: int = 20261203) -> tuple[float, float, float]:
    """Fully vectorized cluster bootstrap over contractors/months (B=5,000, <0.05s!)."""
    codes, uniques = pd.factorize(cluster_ids, sort=False)
    G = len(uniques)
    c_sums = np.bincount(codes, weights=d, minlength=G)
    c_cnts = np.bincount(codes, minlength=G).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, G, size=(B, G))
    boot_means = c_sums[draws].sum(axis=1) / np.maximum(c_cnts[draws].sum(axis=1), 1.0)
    obs_mean = float(d.mean())
    centered = boot_means - float(boot_means.mean())
    p_two = float((1 + np.sum(np.abs(centered) >= abs(obs_mean))) / (B + 1))
    ci_lo, ci_hi = np.quantile(boot_means, [0.025, 0.975])
    return p_two, float(ci_lo), float(ci_hi)


def run_full_robust_inference(
    own_scores: dict[str, np.ndarray],
    rival_scores: dict[str, dict[str, np.ndarray]],
    df_meta: pd.DataFrame,
    main_metrics: list[str] = ("crps_usd_per_w", "crps_log"),
    B: int = 5000,
) -> dict[str, Any]:
    """Run complete correlation-robust inference family across all (main_metric x rival) comparisons."""
    con_ids = df_meta["contractor"].fillna("MISSING").astype(str).to_numpy()
    app_ym = pd.to_datetime(df_meta["app_dt"]).dt.strftime("%Y-%m").to_numpy()
    inst_ym = pd.to_datetime(df_meta["inst_dt"]).dt.strftime("%Y-%m").to_numpy()
    site_ids = df_meta["site_day_key"].astype(str).to_numpy()

    rows = []
    for mk in main_metrics:
        for rn in RIVAL_NAMES:
            d = rival_scores[rn][mk] - own_scores[mk]  # positive favors TD_HCB (lower is better!)
            dm_t, dm_p = hln_diebold_mariano(d, horizon=1)
            nw_t, nw_p, nw_L = newey_west_hac_test(d)
            cl_c_t, cl_c_p, G_c = liang_zeger_cluster_test(d, con_ids)
            cl_a_t, cl_a_p, G_a = liang_zeger_cluster_test(d, app_ym)
            cl_i_t, cl_i_p, G_i = liang_zeger_cluster_test(d, inst_ym)
            cl_s_t, cl_s_p, G_s = liang_zeger_cluster_test(d, site_ids)
            mbb_p, mbb_lo, mbb_hi = vectorized_moving_block_bootstrap(d, B=B)
            cb_p, cb_lo, cb_hi = vectorized_cluster_bootstrap(d, con_ids, B=B)
            rows.append({
                "metric": mk,
                "rival": rn,
                "mean_margin": float(d.mean()),
                "pct_reduction": float(100.0 * d.mean() / max(float(rival_scores[rn][mk].mean()), 1e-12)),
                "dm_stat": dm_t, "dm_p": dm_p,
                "nw_stat": nw_t, "nw_p": nw_p, "nw_lag": nw_L,
                "cl_contractor_stat": cl_c_t, "cl_contractor_p": cl_c_p, "n_contractors": G_c,
                "cl_app_month_stat": cl_a_t, "cl_app_month_p": cl_a_p, "n_app_months": G_a,
                "cl_inst_month_stat": cl_i_t, "cl_inst_month_p": cl_i_p, "n_inst_months": G_i,
                "cl_site_stat": cl_s_t, "cl_site_p": cl_s_p, "n_sites": G_s,
                "mbb_p": mbb_p, "mbb_ci_low": mbb_lo, "mbb_ci_high": mbb_hi,
                "cboot_p": cb_p, "cboot_ci_low": cb_lo, "cboot_ci_high": cb_hi,
            })

    # Apply Holm correction across the full 16-comparison family for EVERY inference method!
    for p_col in ["dm_p", "nw_p", "cl_contractor_p", "cl_app_month_p", "cl_inst_month_p", "cl_site_p", "mbb_p", "cboot_p"]:
        adj = holm_adjust([r[p_col] for r in rows])
        h_col = p_col + "_holm"
        for r, hp in zip(rows, adj):
            r[h_col] = hp

    return {
        "n_units": str(len(df_meta)),
        "bootstrap_B": str(B),
        "n_comparisons": str(len(rows)),
        "comparisons": rows,
    }
