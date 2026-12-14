#!/usr/bin/env python3
"""Comprehensive Batched Sealed Test Part 1 + Ablations + Permutation + Subgroups + Prospective Screening Job.

Runs on Colab Pro (8-vCPU SHAPE_HIGHMEM).
Trains ALL 9 benchmark families strictly on dev.parquet (2015-2023, N=4,991) and evaluates ONCE on
sealed test_part1.parquet (2024-2025, N=1,414; test_looks = 1) using the Dev-frozen TD_HCB configuration.
Zero peeking at test_part2 or test_part3 (not even uploaded to this job folder).

Blocks executed:
  A. Main 9-family sealed test benchmark (3 seeds: 42, 1042, 2042) + TD_HCB_market_fair + reliability curve
  B. Full vectorized correlation-robust inference (B=5,000 moving-block & contractor-cluster bootstraps,
     HLN-DM, Newey-West HAC, 4-way Liang-Zeger cluster tests, Holm-16) + secondary metrics + 4 sensitivities
  C. Decoupled single-lever ablations (9 clean variants x 3 seeds + paired inference vs TD_HCB_Full)
  D. Grouped (6 mutually exclusive engineering/procurement groups) + Top-15 individual permutation attribution
  E. Complete evenhanded subgroup disaggregation (8 dimensions) + empirical operational validity envelope + drift audit
  F. Real worked project decompositions + extreme-tail failure case audits
  G. Strictly point-in-time prospective screening of 1,599 active queued commercial solar EPC bids
     + Dev uncensored application-cohort (2020-2021) stability check
"""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

JOB_DIR = Path(__file__).resolve().parent
OUT_DIR = JOB_DIR / "out"
OUT_DIR.mkdir(parents=True, exist_ok=True)

spec_p = importlib.util.spec_from_file_location("plib", JOB_DIR / "03_pipeline_lib.py")
plib = importlib.util.module_from_spec(spec_p); sys.modules["plib"] = plib; spec_p.loader.exec_module(plib)

spec_t = importlib.util.spec_from_file_location("tlib", JOB_DIR / "tdhcb_prob_lib.py")
tlib = importlib.util.module_from_spec(spec_t); sys.modules["tlib"] = tlib; spec_t.loader.exec_module(tlib)

SEEDS = [42, 1042, 2042]
PLAN_METRICS = ["crps_usd_per_w", "crps_log", "winkler_90", "mae_usd_per_w", "log_ae", "within_15pct"]

# Dev-frozen winner from colab_results/dev_confirm (C1_noCQR_EBgate)
FROZEN_CFG = tlib.TDHCBProbConfig(
    tau_loc_yr=2.0,
    tau_forest_yr=2.5,
    huber_alpha=0.20,
    loc_weight=0.55,
    eb_gate_weight=0.12,
    te_smooth=3.0,
    min_samples_leaf=3,
    n_estimators_wf=400,
    use_cqr_cal=False,
    use_eb_gate=True,
)


def seed_averaged_metric_vectors(y: np.ndarray, seed_q_list: list[np.ndarray]) -> dict[str, np.ndarray]:
    per_seed = [tlib.compute_all_metrics(y, q) for q in seed_q_list]
    keys = per_seed[0].keys()
    return {k: np.mean([d[k] for d in per_seed], axis=0) for k in keys}


def reliability_curve(y: np.ndarray, q_mat_usd: np.ndarray) -> dict[str, float]:
    q = tlib.enforce_mono(q_mat_usd)
    return {f"q{int(round(100*tau)):02d}": float(np.mean(y <= q[:, j])) for j, tau in enumerate(tlib.QS)}


def run_all_rivals(tr, X_tr, y_tr_log, te, X_te, site_tr, tuned):
    rival_seed_q = {}

    def _run(name, fn, det=False):
        t0 = time.time()
        if det:
            q = fn(42)
            qs = [q, q, q]
        else:
            qs = [fn(s) for s in SEEDS]
        rival_seed_q[name] = qs
        mvec = seed_averaged_metric_vectors(te["unit_cost_w"].to_numpy(float), qs)
        print(f"  [{time.time()-t0:5.1f}s] {name:20s} | CRPS_$={mvec['crps_usd_per_w'].mean():.4f} | "
              f"CRPS_log={mvec['crps_log'].mean():.4f} | Wink90={mvec['winkler_90'].mean():.4f} | "
              f"MAE={mvec['mae_usd_per_w'].mean():.4f} | logAE={mvec['log_ae'].mean():.4f} | "
              f"Cov90={100*mvec['cov90'].mean():.1f}% | W15={100*mvec['within_15pct'].mean():.1f}%", flush=True)

    _run("Practice_Benchmark", lambda s: tlib.fit_predict_practice_q(tr, te, plib, window_days=730.0, min_cell=15), True)
    _run("Ridge_Spline", lambda s: tlib.fit_predict_ridge_q(X_tr, y_tr_log, X_te, site_tr, plib, alpha=tuned["Ridge_Spline"]["best_cfg"]["alpha"], n_knots=tuned["Ridge_Spline"]["best_cfg"]["n_knots"]), True)
    _run("Static_EB_LMM", lambda s: tlib.fit_predict_static_eb_q(X_tr, y_tr_log, X_te, site_tr, plib, **tuned["Static_EB_LMM"]["best_cfg"]), True)
    _run("Random_Forest", lambda s: tlib.fit_predict_qrf_rival(X_tr, y_tr_log, X_te, site_tr, plib, tuned["Random_Forest"]["best_cfg"], seed=s))
    _run("Quantile_GBR", lambda s: tlib.fit_predict_qgbr_rival(X_tr, y_tr_log, X_te, site_tr, plib, tuned["Quantile_GBR"]["best_cfg"], seed=s))
    _run("LightGBM", lambda s: tlib.fit_predict_lgb_rival(X_tr, y_tr_log, X_te, plib, tuned["LightGBM"]["best_cfg"], seed=s))
    _run("XGBoost", lambda s: tlib.fit_predict_xgb_rival(X_tr, y_tr_log, X_te, plib, tuned["XGBoost"]["best_cfg"], seed=s))
    _run("CatBoost", lambda s: tlib.fit_predict_cb_rival(X_tr, y_tr_log, X_te, plib, tuned["CatBoost"]["best_cfg"], seed=s))
    return rival_seed_q


# =================================================================================================
# Fast Fitted TD-HCB Predictor for Zero-Refit Permutation Attribution (verified exact vs fit_predict)
# =================================================================================================

class FittedTDHCBPredictor:
    """Fits exact frozen TD_HCB once and enables fast deterministic inference on permuted X_te."""

    def __init__(self, tr_df: pd.DataFrame, X_tr: pd.DataFrame, y_tr_log: np.ndarray, cfg: tlib.TDHCBProbConfig, seed: int = 42):
        self.cfg = cfg
        self.seed = seed
        self.num_cols = list(plib.ALL_NUM_COLS)
        self.cat_cols = list(plib.ALL_CAT_COLS)
        self.cols = self.num_cols + self.cat_cols
        site_tr = tr_df["site_day_key"].astype(str).to_numpy()

        tr_inst = (pd.to_datetime(tr_df["inst_dt"]) - plib.EPOCH_ORIGIN).dt.days.to_numpy(float)
        age_yr = np.maximum(0.0, (tr_inst.max() - tr_inst) / 365.25)
        sw_loc = np.exp(-math.log(2.0) * age_yr / cfg.tau_loc_yr)
        sw_loc /= sw_loc.mean()
        sw_wf = np.exp(-math.log(2.0) * age_yr / cfg.tau_forest_yr)
        sw_wf /= sw_wf.mean()

        # Store training categorical levels for Stage 1
        self.cat_levels = {c: pd.Index(X_tr[c].astype(str).unique()) for c in self.cat_cols}
        X1 = X_tr[self.cols].copy()
        for c in self.cat_cols:
            X1[c] = pd.Categorical(X1[c].astype(str), categories=self.cat_levels[c])

        self.m_loc = lgb.LGBMRegressor(
            objective="huber", alpha=cfg.huber_alpha,
            n_estimators=1100, learning_rate=0.02, num_leaves=47, min_child_samples=15,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_alpha=0.4, reg_lambda=2.5, cat_smooth=5.0, cat_l2=10.0,
            random_state=seed, n_jobs=-1, verbose=-1,
        )
        self.m_loc.fit(X1, y_tr_log, sample_weight=sw_loc)

        # Stage 1b: Static EB-LMM exact alternating fit (mirroring plib.fit_predict_static_eb_lmm bit-for-bit)
        spline_cols = ["log_kw", "log_kw_per_inv", "w_per_mod", "specific_yield", "app_year_float", "log_dist_nyc_km"]
        other_num = [c for c in plib.ALL_NUM_COLS if c not in spline_cols and c != "log_kw_sq"]
        self.eb_pre = ColumnTransformer([
            ("spline", Pipeline([("imp", SimpleImputer(strategy="median")), ("sp", SplineTransformer(n_knots=5, degree=3, include_bias=False)), ("sc", StandardScaler())]), spline_cols),
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), other_num),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=2), plib.SCOPE_CAT_COLS),
        ])
        M_eb = self.eb_pre.fit_transform(X_tr)
        con_tr = X_tr["contractor"].astype(str).to_numpy()
        cp_tr = (X_tr["contractor"].astype(str) + "|" + X_tr["purchase_type"].astype(str)).to_numpy()
        u_con_vec = np.zeros(len(y_tr_log), dtype=float)
        u_cp_vec = np.zeros(len(y_tr_log), dtype=float)
        self.eb_u_con = {}
        self.eb_u_cp = {}
        self.eb_ridge = None
        for _ in range(8):
            rdg = Ridge(alpha=20.0, solver="lsqr", max_iter=500)
            rdg.fit(M_eb, y_tr_log - u_con_vec - u_cp_vec)
            resid_fixed = y_tr_log - rdg.predict(M_eb)
            s_r = pd.Series(resid_fixed - u_cp_vec)
            grp = s_r.groupby(con_tr)
            counts, means = grp.count(), grp.mean()
            within_ss = float(((s_r - grp.transform("mean")) ** 2).sum())
            sigma2_e = max(within_ss / max(1, len(s_r) - len(counts)), 1e-4)
            between_ss = float((counts * (means - s_r.mean()) ** 2).sum())
            k_g = len(counts)
            n_eff_g = (len(s_r) - float((counts ** 2).sum()) / len(s_r)) / max(1, k_g - 1)
            sigma2_u = max((between_ss / max(1, k_g - 1) - sigma2_e) / max(n_eff_g, 1.0), 1e-4)
            lam1 = max(0.5, sigma2_e / sigma2_u)
            self.eb_u_con = {k: float((counts[k] * means[k]) / (counts[k] + lam1)) for k in counts.index}
            u_con_vec = np.array([self.eb_u_con.get(c, 0.0) for c in con_tr], dtype=float)
            r2 = pd.Series(resid_fixed - u_con_vec)
            grp2 = r2.groupby(cp_tr)
            cnt2, m2 = grp2.count(), grp2.mean()
            lam2 = max(1.0, lam1 * 1.5)
            self.eb_u_cp = {k: float((cnt2[k] * m2[k]) / (cnt2[k] + lam2)) for k in cnt2.index}
            u_cp_vec = np.array([self.eb_u_cp.get(c, 0.0) for c in cp_tr], dtype=float)
            self.eb_ridge = rdg
        self.vc_tr = tr_df["contractor"].fillna("MISSING").astype(str).value_counts().to_dict()

        # Stage 2: Weighted Honest QRF + precomputed leaf CDFs
        self.high_card = [c for c in ["contractor", "county_clean", "zip3_clean", "inv_mfr_clean", "mod_mfr_clean", "solicitation_clean"] if c in self.cat_cols]
        self.low_card = [c for c in self.cat_cols if c not in self.high_card]
        self.gm = float(np.average(y_tr_log, weights=sw_wf))
        X_rf1 = X_tr[self.num_cols].copy()
        gkf = GroupKFold(n_splits=5)
        self.te_maps = {}
        for col in self.high_card:
            tv = X_tr[col].astype(str).to_numpy()
            oof = np.full(len(X_tr), self.gm, dtype=float)
            for ti, vi in gkf.split(X_tr, y_tr_log, groups=site_tr):
                df_t = pd.DataFrame({"k": tv[ti], "wy": sw_wf[ti] * y_tr_log[ti], "w": sw_wf[ti]})
                g = df_t.groupby("k", sort=False).sum()
                mp = ((g["wy"] + cfg.te_smooth * self.gm) / (g["w"] + cfg.te_smooth)).to_dict()
                oof[vi] = [mp.get(v, self.gm) for v in tv[vi]]
            df_f = pd.DataFrame({"k": tv, "wy": sw_wf * y_tr_log, "w": sw_wf})
            gf = df_f.groupby("k", sort=False).sum()
            self.te_maps[col] = ((gf["wy"] + cfg.te_smooth * self.gm) / (gf["w"] + cfg.te_smooth)).to_dict()
            X_rf1[f"te_{col}"] = oof

        self.rf_imp = SimpleImputer(strategy="median")
        self.rf_ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        M1 = np.hstack([self.rf_imp.fit_transform(X_rf1), self.rf_ohe.fit_transform(X_tr[self.low_card].astype(str))])
        self.rf = RandomForestRegressor(
            n_estimators=cfg.n_estimators_wf, max_depth=18,
            min_samples_leaf=cfg.min_samples_leaf, max_features=0.5,
            n_jobs=-1, random_state=seed,
        )
        self.rf.fit(M1, y_tr_log, sample_weight=sw_wf)

        # Precompute leaf maps once for blazing-fast repeated prediction
        self.leaf_maps = []
        for est in self.rf.estimators_:
            tr_l = est.apply(M1)
            ord_l = np.argsort(tr_l)
            sl = tr_l[ord_l]
            sy = y_tr_log[ord_l]
            sw = sw_wf[ord_l]
            sp = np.flatnonzero(sl[1:] != sl[:-1]) + 1
            st_a = np.concatenate([[0], sp])
            en_a = np.concatenate([sp, [len(sl)]])
            lmap = {}
            for s0, e0 in zip(st_a, en_a):
                w_seg = sw[s0:e0]
                lmap[int(sl[s0])] = (sy[s0:e0], np.cumsum(w_seg / w_seg.sum()))
            self.leaf_maps.append(lmap)

    def predict_q_usd(self, X_te: pd.DataFrame) -> np.ndarray:
        # Stage 1
        X2 = X_te[self.cols].copy()
        for c in self.cat_cols:
            X2[c] = pd.Categorical(X2[c].astype(str), categories=self.cat_levels[c])
        mu_td = self.m_loc.predict(X2)

        # Stage 1b
        con_te = X_te["contractor"].fillna("MISSING").astype(str).to_numpy()
        cp_te = (X_te["contractor"].fillna("MISSING").astype(str) + "|" + X_te["purchase_type"].fillna("MISSING").astype(str)).to_numpy()
        z_eb = np.clip(
            self.eb_ridge.predict(self.eb_pre.transform(X_te))
            + np.array([self.eb_u_con.get(c, 0.0) for c in con_te], dtype=float)
            + np.array([self.eb_u_cp.get(c, 0.0) for c in cp_te], dtype=float),
            math.log(0.15), math.log(150.0),
        )
        n_prior = np.array([self.vc_tr.get(c, 0) for c in con_te], dtype=float)
        w_eb = np.where((n_prior >= 3) & (n_prior <= 29), self.cfg.eb_gate_weight, 0.35 * self.cfg.eb_gate_weight)

        # Stage 2
        X_rf2 = X_te[self.num_cols].copy()
        for col in self.high_card:
            mp = self.te_maps[col]
            X_rf2[f"te_{col}"] = [mp.get(v, self.gm) for v in X_te[col].astype(str).to_numpy()]
        M2 = np.hstack([self.rf_imp.transform(X_rf2), self.rf_ohe.transform(X_te[self.low_card].astype(str))])

        n_te = len(M2)
        n_draws = 3
        draws = np.empty((n_te, len(self.rf.estimators_) * n_draws), dtype=float)
        rng = np.random.default_rng(self.seed)  # Fixed RNG eliminates leaf-sampling jitter across permutations!
        for t_idx, (est, lmap) in enumerate(zip(self.rf.estimators_, self.leaf_maps)):
            te_l = est.apply(M2)
            c0 = t_idx * n_draws
            for i_row, lf in enumerate(te_l):
                ys, cdf = lmap[int(lf)]
                if ys.size == 1:
                    draws[i_row, c0:c0 + n_draws] = ys[0]
                else:
                    u = rng.random(n_draws)
                    picks = np.minimum(np.searchsorted(cdf, u), ys.size - 1)
                    draws[i_row, c0:c0 + n_draws] = ys[picks]

        q_wf_log = np.quantile(draws, tlib.QS, axis=1).T
        wf_med = q_wf_log[:, 4]
        shape = q_wf_log - wf_med[:, None]
        center_nonparam = self.cfg.loc_weight * mu_td + (1.0 - self.cfg.loc_weight) * wf_med
        center = (1.0 - w_eb) * center_nonparam + w_eb * z_eb
        q_log = center[:, None] + shape
        return np.exp(np.clip(tlib.enforce_mono(q_log), math.log(0.15), math.log(150.0)))


def fit_predict_lgb_huber_homoscedastic(tr_df, X_tr, y_tr_log, te_df, X_te, tau_yr: float | None, seed: int = 42) -> np.ndarray:
    """Clean comparison model: pure LightGBM Huber + OOF homoscedastic quantiles, uniform vs time-decayed."""
    cols = plib.ALL_NUM_COLS + plib.ALL_CAT_COLS
    X1, X2 = plib._prep_categorical_df(X_tr[cols], X_te[cols], plib.ALL_CAT_COLS)
    site_tr = tr_df["site_day_key"].astype(str).to_numpy()
    if tau_yr is not None:
        tr_inst = (pd.to_datetime(tr_df["inst_dt"]) - plib.EPOCH_ORIGIN).dt.days.to_numpy(float)
        age_yr = np.maximum(0.0, (tr_inst.max() - tr_inst) / 365.25)
        sw = np.exp(-math.log(2.0) * age_yr / tau_yr)
        sw /= sw.mean()
    else:
        sw = np.ones(len(tr_df), dtype=float)

    m = lgb.LGBMRegressor(
        objective="huber", alpha=0.20,
        n_estimators=1100, learning_rate=0.02, num_leaves=47, min_child_samples=15,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        reg_alpha=0.4, reg_lambda=2.5, cat_smooth=5.0, cat_l2=10.0,
        random_state=seed, n_jobs=-1, verbose=-1,
    )
    m.fit(X1, y_tr_log, sample_weight=sw)
    pred_te = m.predict(X2)

    gkf = GroupKFold(n_splits=5)
    oof = np.empty(len(tr_df), dtype=float)
    for ti, vi in gkf.split(X1, y_tr_log, groups=site_tr):
        mc = lgb.LGBMRegressor(
            objective="huber", alpha=0.20,
            n_estimators=900, learning_rate=0.022, num_leaves=47, min_child_samples=15,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_alpha=0.4, reg_lambda=2.5, cat_smooth=5.0, cat_l2=10.0,
            random_state=seed, n_jobs=-1, verbose=-1,
        )
        mc.fit(X1.iloc[ti], y_tr_log[ti], sample_weight=sw[ti])
        oof[vi] = mc.predict(X1.iloc[vi])
    q_res = np.quantile(y_tr_log - oof, tlib.QS)
    q_log = pred_te[:, None] + (q_res - q_res[4])[None, :]
    return np.exp(np.clip(tlib.enforce_mono(q_log), math.log(0.15), math.log(150.0)))


def subgroup_stats(mask: np.ndarray, y: np.ndarray, m_td: dict, m_rf: dict, m_lgb: dict, m_eb: dict, m_pb: dict) -> dict[str, Any]:
    n = int(mask.sum())
    if n == 0:
        return {"n": "0"}
    out = {"n": str(n), "mean_unit_cost_w": float(np.mean(y[mask])), "median_unit_cost_w": float(np.median(y[mask]))}
    for tag, md in [("TD_HCB", m_td), ("Random_Forest", m_rf), ("LightGBM", m_lgb), ("Static_EB_LMM", m_eb), ("Practice_Benchmark", m_pb)]:
        out[tag] = {
            "crps_usd_per_w": float(np.mean(md["crps_usd_per_w"][mask])),
            "crps_log": float(np.mean(md["crps_log"][mask])),
            "winkler_90": float(np.mean(md["winkler_90"][mask])),
            "mae_usd_per_w": float(np.mean(md["mae_usd_per_w"][mask])),
            "log_ae": float(np.mean(md["log_ae"][mask])),
            "cov90": float(np.mean(md["cov90"][mask])),
            "width90": float(np.mean(md["width90"][mask])),
            "within_15pct": float(np.mean(md["within_15pct"][mask])),
        }
    out["td_beats_rf_crps_usd"] = bool(out["TD_HCB"]["crps_usd_per_w"] < out["Random_Forest"]["crps_usd_per_w"])
    out["td_beats_rf_crps_log"] = bool(out["TD_HCB"]["crps_log"] < out["Random_Forest"]["crps_log"])
    out["td_beats_all_crps_usd"] = bool(out["TD_HCB"]["crps_usd_per_w"] == min(out[k]["crps_usd_per_w"] for k in ["TD_HCB", "Random_Forest", "LightGBM", "Static_EB_LMM", "Practice_Benchmark"]))
    out["td_beats_all_crps_log"] = bool(out["TD_HCB"]["crps_log"] == min(out[k]["crps_log"] for k in ["TD_HCB", "Random_Forest", "LightGBM", "Static_EB_LMM", "Practice_Benchmark"]))
    return out


def main() -> int:
    t0 = time.time()
    print("=== COLAB PRO SEALED TEST PART 1 + FULL ANALYSIS BATCH STARTED ===", flush=True)

    dev = pd.read_parquet(JOB_DIR / "dev.parquet")
    te1 = pd.read_parquet(JOB_DIR / "test_part1.parquet")
    pipe = pd.read_parquet(JOB_DIR / "pipeline_active.parquet")
    for df in (dev, te1, pipe):
        df["app_dt"] = pd.to_datetime(df["app_dt"])
        if "inst_dt" in df.columns:
            df["inst_dt"] = pd.to_datetime(df["inst_dt"])

    # Strictly preserve chronological order on te1 by installation date, then unit_id
    te1 = te1.sort_values(["inst_dt", "unit_id"]).reset_index(drop=True)
    tuned = json.loads((JOB_DIR / "tuned_hyperparams.json").read_text(encoding="utf-8"))["methods"]

    # Fit strictly causal feature state on dev ONLY!
    st = plib.fit_base_feature_state(dev)
    X_dev = plib.transform_base_features(dev, st)
    X_te1 = plib.transform_base_features(te1, st)
    X_pipe = plib.transform_base_features(pipe, st)
    y_dev_log = dev["log_unit_cost_w"].to_numpy(float)
    y_te1 = te1["unit_cost_w"].to_numpy(float)
    site_dev = dev["site_day_key"].astype(str).to_numpy()
    print(f"Features built strictly from dev={len(dev):,} -> te1={len(te1):,}, queued={len(pipe):,} ({time.time()-t0:.1f}s)", flush=True)

    # =============================================================================================
    # BLOCK A: Main 9-Family Sealed Test Part 1 Benchmark (3 Seeds)
    # =============================================================================================
    print("\n=== BLOCK A: SEALED TEST PART 1 (2024-2025, N=1,414) — 9 BENCHMARK FAMILIES ===", flush=True)
    rival_seed_q = run_all_rivals(dev, X_dev, y_dev_log, te1, X_te1, site_dev, tuned)
    rival_scores = {rn: seed_averaged_metric_vectors(y_te1, rival_seed_q[rn]) for rn in tlib.RIVAL_NAMES}

    t_td = time.time()
    td_diags = [tlib.fit_predict_td_hcb(dev, X_dev, y_dev_log, te1, X_te1, plib, FROZEN_CFG, seed=s, return_diagnostics=True) for s in SEEDS]
    td_seed_q = [d["q_usd"] for d in td_diags]
    td_scores = seed_averaged_metric_vectors(y_te1, td_seed_q)
    print(f"  [{time.time()-t_td:5.1f}s] {'TD_HCB':20s} | CRPS_$={td_scores['crps_usd_per_w'].mean():.4f} | "
          f"CRPS_log={td_scores['crps_log'].mean():.4f} | Wink90={td_scores['winkler_90'].mean():.4f} | "
          f"MAE={td_scores['mae_usd_per_w'].mean():.4f} | logAE={td_scores['log_ae'].mean():.4f} | "
          f"Cov90={100*td_scores['cov90'].mean():.1f}% | W15={100*td_scores['within_15pct'].mean():.1f}%", flush=True)

    # Market-fair contractor-agnostic TD_HCB (reused in Ablation C7 + Worked Cases F + Prospective G)
    t_mf = time.time()
    mf_cfg = tlib.TDHCBProbConfig(**{**asdict(FROZEN_CFG), "use_contractor": False, "use_eb_gate": False})
    mf_seed_q = [tlib.fit_predict_td_hcb(dev, X_dev, y_dev_log, te1, X_te1, plib, mf_cfg, seed=s) for s in SEEDS]
    mf_scores = seed_averaged_metric_vectors(y_te1, mf_seed_q)
    print(f"  [{time.time()-t_mf:5.1f}s] {'TD_HCB_MarketFair':20s} | CRPS_$={mf_scores['crps_usd_per_w'].mean():.4f} | "
          f"CRPS_log={mf_scores['crps_log'].mean():.4f} | Wink90={mf_scores['winkler_90'].mean():.4f} | "
          f"MAE={mf_scores['mae_usd_per_w'].mean():.4f} | Cov90={100*mf_scores['cov90'].mean():.1f}%", flush=True)

    # Write scores.csv for the paired-test script
    score_rows = []
    units = te1["unit_id"].astype(str).to_numpy()
    all_seed_q = {"TD_HCB": td_seed_q, **rival_seed_q}
    for mname in tlib.ALL_METHOD_NAMES:
        for sd, q_mat in zip(SEEDS, all_seed_q[mname]):
            pm = tlib.compute_all_metrics(y_te1, q_mat)
            for mk in PLAN_METRICS:
                for u, v in zip(units, pm[mk]):
                    score_rows.append({"split": "test", "metric": mk, "method": mname, "unit": u, "seed": sd, "value": f"{v:.8f}"})
    scores_csv = OUT_DIR / "scores.csv"
    pd.DataFrame(score_rows).to_csv(scores_csv, index=False)

    # Preview of the paired-test table (--split test); the record of the test look is written locally after the pull
    wt_prev = OUT_DIR / "win_table_preview"
    res = subprocess.run([
        sys.executable, str(JOB_DIR / "win_table.py"),
        "--plan", str(JOB_DIR / "study_plan.json"),
        "--scores", str(scores_csv),
        "--split", "test",
        "--out-dir", str(wt_prev),
    ], capture_output=True, text=True, check=False)
    print("\n=== PREVIEW win_table.py --split test (test_looks = 1) ===", flush=True)
    print(res.stdout.strip(), flush=True)
    if res.stderr.strip():
        print("STDERR:", res.stderr.strip(), flush=True)

    # Build main_summary.json (both seed-averaged unit metrics & mean-quantile reliability curves)
    main_summary = {"n_dev": str(len(dev)), "n_test_part1": str(len(te1)), "seeds": SEEDS, "frozen_td_hcb_cfg": asdict(FROZEN_CFG), "methods": {}}
    all_scores_map = {"TD_HCB": td_scores, **rival_scores}
    for mname in tlib.ALL_METHOD_NAMES:
        q_bar = np.mean(all_seed_q[mname], axis=0)
        s_qbar = tlib.summarize_prob_metrics(y_te1, q_bar)
        ms = all_scores_map[mname]
        # Seed-averaged unit means (exact match to win_table.py!)
        seed_means = {k: float(np.mean(v)) for k, v in ms.items()}
        # Seed dispersion (SD across 3 seeds of CRPS_USD and CRPS_log)
        per_s_crps_usd = [float(tlib.compute_all_metrics(y_te1, q)["crps_usd_per_w"].mean()) for q in all_seed_q[mname]]
        per_s_crps_log = [float(tlib.compute_all_metrics(y_te1, q)["crps_log"].mean()) for q in all_seed_q[mname]]
        main_summary["methods"][mname] = {
            "seed_averaged_metrics": seed_means,
            "mean_quantile_metrics": s_qbar,
            "reliability_curve": reliability_curve(y_te1, q_bar),
            "per_seed_crps_usd": per_s_crps_usd,
            "per_seed_crps_log": per_s_crps_log,
            "seed_sd_crps_usd": float(np.std(per_s_crps_usd, ddof=1)) if len(set(per_s_crps_usd)) > 1 else 0.0,
            "seed_sd_crps_log": float(np.std(per_s_crps_log, ddof=1)) if len(set(per_s_crps_log)) > 1 else 0.0,
        }
    (OUT_DIR / "main_summary.json").write_text(json.dumps(main_summary, indent=2), encoding="utf-8")

    # Save complete test_predictions.parquet
    vc_dev = dev["contractor"].fillna("MISSING").astype(str).value_counts().to_dict()
    pred_df = pd.DataFrame({
        "unit_id": te1["unit_id"].astype(str),
        "project_number": te1["project_number"].astype(str),
        "app_dt": te1["app_dt"],
        "inst_dt": te1["inst_dt"],
        "inst_year": te1["inst_dt"].dt.year,
        "app_year": te1["app_dt"].dt.year,
        "unit_cost_w": y_te1,
        "project_cost": te1["project_cost"].to_numpy(float),
        "totalnameplatekwdc": te1["totalnameplatekwdc"].to_numpy(float),
        "contractor": te1["contractor"].fillna("MISSING").astype(str),
        "con_prior_dev_n": te1["contractor"].fillna("MISSING").astype(str).map(vc_dev).fillna(0).astype(int),
        "electric_utility": te1["electric_utility"].fillna("MISSING").astype(str),
        "program_type": te1["program_type"].fillna("MISSING").astype(str),
        "purchase_type": te1["purchase_type"].fillna("MISSING").astype(str),
        "county": te1["county"].fillna("MISSING").astype(str),
        "city": te1["city"].fillna("MISSING").astype(str),
        "site_day_key": te1["site_day_key"].astype(str),
        "capacity_tier": X_te1["capacity_tier"].astype(str),
        "flag_canopy": X_te1["flag_canopy"].to_numpy(int),
        "flag_brownfield": X_te1["flag_brownfield"].to_numpy(int),
        "flag_prevailing_wage": X_te1["flag_prevailing_wage"].to_numpy(int),
        "flag_multifamily": X_te1["flag_multifamily"].to_numpy(int),
        "is_cdg": X_te1["is_cdg"].to_numpy(int),
        "has_cesir": X_te1["has_cesir"].to_numpy(int),
        "is_nyc": X_te1["is_nyc"].to_numpy(int),
        "is_nys_dac": X_te1["is_nys_dac"].to_numpy(int),
        "td_mu_huber_usd": np.exp(np.mean([d["mu_td_log"] for d in td_diags], axis=0)),
        "td_wf_med_usd": np.exp(np.mean([d["wf_med_log"] for d in td_diags], axis=0)),
        "td_eb_usd": np.exp(np.mean([d["z_eb_log"] for d in td_diags], axis=0)),
    })
    for mname, q_list in {**all_seed_q, "TD_HCB_MarketFair": mf_seed_q}.items():
        q_bar = np.mean(q_list, axis=0)
        for j, tau in enumerate(tlib.QS):
            pred_df[f"{mname}_q{int(round(100*tau)):02d}"] = q_bar[:, j]
    for mname, ms in {**all_scores_map, "TD_HCB_MarketFair": mf_scores}.items():
        pred_df[f"{mname}_crps_usd"] = ms["crps_usd_per_w"]
        pred_df[f"{mname}_crps_log"] = ms["crps_log"]
        pred_df[f"{mname}_winkler_90"] = ms["winkler_90"]
        pred_df[f"{mname}_ae_usd"] = ms["mae_usd_per_w"]
    pred_df.to_parquet(OUT_DIR / "test_predictions.parquet", index=False)

    # =============================================================================================
    # BLOCK B: Full Vectorized Correlation-Robust Inference (B=5,000) + Sensitivity Audits
    # =============================================================================================
    print("\n=== BLOCK B: CORRELATION-ROBUST INFERENCE (B=5,000) & SENSITIVITIES ===", flush=True)
    t_b = time.time()
    inf_main = tlib.run_full_robust_inference(td_scores, rival_scores, te1, main_metrics=["crps_usd_per_w", "crps_log"], B=5000)

    # Add Wilcoxon signed-rank transparently alongside expectation-based proper-score tests
    for row in inf_main["comparisons"]:
        d = rival_scores[row["rival"]][row["metric"]] - td_scores[row["metric"]]
        nz = d[np.abs(d) > 1e-12]
        w_stat, w_p = stats.wilcoxon(nz, alternative="two-sided", zero_method="pratt") if nz.size > 0 else (0.0, 1.0)
        row["wilcoxon_stat"] = float(w_stat)
        row["wilcoxon_p"] = float(w_p)
        row["median_margin"] = float(np.median(d))
        row["win_rate_pct"] = float(100.0 * np.mean(d > 0))
    w_holm = tlib.holm_adjust([r["wilcoxon_p"] for r in inf_main["comparisons"]])
    for r, hp in zip(inf_main["comparisons"], w_holm):
        r["wilcoxon_p_holm"] = hp

    # Print compact inference verification table
    for r in inf_main["comparisons"]:
        print(f"  {r['metric']:14s} vs {r['rival']:18s} | Δ={r['mean_margin']:+.5f} ({r['pct_reduction']:+5.2f}%) | "
              f"DM_H={r['dm_p_holm']:.5f} | NW_H={r['nw_p_holm']:.5f} | Con_H={r['cl_contractor_p_holm']:.5f} | "
              f"MBB5k_H={r['mbb_p_holm']:.5f} | CBoot_H={r['cboot_p_holm']:.5f}", flush=True)

    # Secondary-metric inference (Winkler_90, MAE, log_AE, within_15pct)
    sec_rows = []
    for mk, higher_better in [("winkler_90", False), ("mae_usd_per_w", False), ("log_ae", False), ("within_15pct", True)]:
        for rn in tlib.RIVAL_NAMES:
            d = (td_scores[mk] - rival_scores[rn][mk]) if higher_better else (rival_scores[rn][mk] - td_scores[mk])
            dm_t, dm_p = tlib.hln_diebold_mariano(d, horizon=1)
            nw_t, nw_p, _ = tlib.newey_west_hac_test(d)
            mbb_p, mbb_lo, mbb_hi = tlib.vectorized_moving_block_bootstrap(d, B=5000)
            sec_rows.append({
                "metric": mk, "rival": rn, "higher_better": higher_better,
                "td_mean": float(td_scores[mk].mean()), "rival_mean": float(rival_scores[rn][mk].mean()),
                "mean_margin": float(d.mean()),
                "dm_stat": dm_t, "dm_p": dm_p, "nw_p": nw_p,
                "mbb_p": mbb_p, "mbb_ci_low": mbb_lo, "mbb_ci_high": mbb_hi,
            })

    # Sensitivity 1: Site-day deduplicated (collapsed to unique site_day_key means, n=1,357)
    site_order = te1.groupby("site_day_key", sort=False)["inst_dt"].min().sort_values().index.tolist()
    site_idx = pd.Series(range(len(site_order)), index=site_order)
    te_s_codes = te1["site_day_key"].astype(str).map(site_idx).to_numpy()
    G_sites = len(site_order)
    site_cnt = np.bincount(te_s_codes, minlength=G_sites).astype(float)
    sens_site = []
    for mk in ["crps_usd_per_w", "crps_log"]:
        own_s = np.bincount(te_s_codes, weights=td_scores[mk], minlength=G_sites) / site_cnt
        for rn in tlib.RIVAL_NAMES:
            riv_s = np.bincount(te_s_codes, weights=rival_scores[rn][mk], minlength=G_sites) / site_cnt
            d = riv_s - own_s
            dm_t, dm_p = tlib.hln_diebold_mariano(d, horizon=1)
            mbb_p, mbb_lo, mbb_hi = tlib.vectorized_moving_block_bootstrap(d, B=5000)
            sens_site.append({"metric": mk, "rival": rn, "n_sites": str(G_sites), "mean_margin": float(d.mean()), "dm_p": dm_p, "mbb_p": mbb_p})
    for col in ["dm_p", "mbb_p"]:
        adj = tlib.holm_adjust([r[col] for r in sens_site])
        for r, hp in zip(sens_site, adj):
            r[col + "_holm"] = hp

    # Sensitivity 2: Strictly post-cutoff application cohort (app_dt >= 2024-01-01, n=607)
    post_mask = (te1["app_dt"] >= pd.Timestamp("2024-01-01")).to_numpy()
    sens_post_app = []
    for mk in ["crps_usd_per_w", "crps_log"]:
        for rn in tlib.RIVAL_NAMES:
            d = rival_scores[rn][mk][post_mask] - td_scores[mk][post_mask]
            dm_t, dm_p = tlib.hln_diebold_mariano(d, horizon=1)
            mbb_p, mbb_lo, mbb_hi = tlib.vectorized_moving_block_bootstrap(d, B=5000)
            sens_post_app.append({
                "metric": mk, "rival": rn, "n": str(int(post_mask.sum())),
                "td_mean": float(td_scores[mk][post_mask].mean()),
                "rival_mean": float(rival_scores[rn][mk][post_mask].mean()),
                "mean_margin": float(d.mean()), "dm_p": dm_p, "mbb_p": mbb_p,
            })
    for col in ["dm_p", "mbb_p"]:
        adj = tlib.holm_adjust([r[col] for r in sens_post_app])
        for r, hp in zip(sens_post_app, adj):
            r[col + "_holm"] = hp

    # Sensitivity 3: 1%/99% winsorized unit-cost outcome sensitivity
    q01, q99 = np.quantile(y_te1, [0.01, 0.99])
    inlier_mask = (y_te1 >= q01) & (y_te1 <= q99)
    sens_inlier = []
    for mk in ["crps_usd_per_w", "crps_log"]:
        for rn in tlib.RIVAL_NAMES:
            d = rival_scores[rn][mk][inlier_mask] - td_scores[mk][inlier_mask]
            dm_t, dm_p = tlib.hln_diebold_mariano(d, horizon=1)
            sens_inlier.append({"metric": mk, "rival": rn, "n": str(int(inlier_mask.sum())), "mean_margin": float(d.mean()), "dm_p": dm_p})
    adj_in = tlib.holm_adjust([r["dm_p"] for r in sens_inlier])
    for r, hp in zip(sens_inlier, adj_in):
        r["dm_p_holm"] = hp

    robust_out = {
        "main_inference": inf_main,
        "secondary_inference": sec_rows,
        "sensitivity_site_dedup": sens_site,
        "sensitivity_post_cutoff_applications": sens_post_app,
        "sensitivity_trimmed_1_99": sens_inlier,
        "elapsed_sec": round(time.time() - t_b, 2),
    }
    (OUT_DIR / "robust_inference.json").write_text(json.dumps(robust_out, indent=2), encoding="utf-8")
    print(f"  Block B done in {time.time()-t_b:.2f}s!", flush=True)

    # =============================================================================================
    # BLOCK C: Decoupled Single-Lever Ablations (3 Seeds Each)
    # =============================================================================================
    print("\n=== BLOCK C: DECOUPLED SINGLE-LEVER ABLATIONS (3 SEEDS EACH) ===", flush=True)
    t_c = time.time()
    X_dev_nocesir = X_dev.copy(); X_dev_nocesir["has_cesir"] = 0.0
    X_te1_nocesir = X_te1.copy(); X_te1_nocesir["has_cesir"] = 0.0

    ablation_specs = [
        ("TD_HCB_Full",           "Reference frozen architecture",                                      "precomputed_td"),
        ("Abl_NoTimeDecay",       "Remove exponential recency decay (uniform historical weights)",       tlib.TDHCBProbConfig(**{**asdict(FROZEN_CFG), "use_time_decay": False})),
        ("Abl_NoHuberLocation",   "Remove TD-Huber location core (TD-WF + EB-gate only)",                tlib.TDHCBProbConfig(**{**asdict(FROZEN_CFG), "use_huber_location": False})),
        ("Abl_NoEBGate",          "Remove semi-parametric contractor EB-LMM gate",                       tlib.TDHCBProbConfig(**{**asdict(FROZEN_CFG), "use_eb_gate": False})),
        ("Abl_NoLocalForestShape","Replace TD-WF heteroscedastic shape with homoscedastic OOF quantiles",tlib.TDHCBProbConfig(**{**asdict(FROZEN_CFG), "use_td_forest_shape": False})),
        ("Abl_PlusConformalCQR",  "Add chronological conformal tail calibration (coverage vs sharpness)", tlib.TDHCBProbConfig(**{**asdict(FROZEN_CFG), "use_cqr_cal": True})),
        ("Abl_NoContractorSignal","Remove contractor identity & volume (market-fair engineering curve)", "precomputed_mf"),
        ("Abl_NoCESIR",           "Drop CESIR interconnection study indicator (strict pre-study check)", "nocesir"),
        ("Comp_LGB_Huber_Uniform","Pure LightGBM Huber + OOF quantiles, uniform weights (loss check)",   "lgb_huber_u"),
        ("Comp_LGB_Huber_Decay",  "Pure LightGBM Huber + OOF quantiles, tau=2.0 yr decay (decay check)", "lgb_huber_d"),
    ]

    ablation_rows = []
    for aname, desc, spec in ablation_specs:
        ta = time.time()
        if spec == "precomputed_td":
            qs = td_seed_q
        elif spec == "precomputed_mf":
            qs = mf_seed_q
        elif spec == "nocesir":
            nc_cfg = tlib.TDHCBProbConfig(**{**asdict(FROZEN_CFG), "drop_cesir": True})
            qs = [tlib.fit_predict_td_hcb(dev, X_dev_nocesir, y_dev_log, te1, X_te1_nocesir, plib, nc_cfg, seed=s) for s in SEEDS]
        elif spec == "lgb_huber_u":
            qs = [fit_predict_lgb_huber_homoscedastic(dev, X_dev, y_dev_log, te1, X_te1, tau_yr=None, seed=s) for s in SEEDS]
        elif spec == "lgb_huber_d":
            qs = [fit_predict_lgb_huber_homoscedastic(dev, X_dev, y_dev_log, te1, X_te1, tau_yr=2.0, seed=s) for s in SEEDS]
        else:
            qs = [tlib.fit_predict_td_hcb(dev, X_dev, y_dev_log, te1, X_te1, plib, spec, seed=s) for s in SEEDS]

        ms = seed_averaged_metric_vectors(y_te1, qs)
        d_usd = ms["crps_usd_per_w"] - td_scores["crps_usd_per_w"]  # positive = ablation is WORSE than TD_HCB_Full
        d_log = ms["crps_log"] - td_scores["crps_log"]
        d_mae = ms["mae_usd_per_w"] - td_scores["mae_usd_per_w"]
        d_w90 = ms["winkler_90"] - td_scores["winkler_90"]
        if aname == "TD_HCB_Full":
            dm_p_usd, dm_p_log, mbb_lo_u, mbb_hi_u, mbb_lo_l, mbb_hi_l = 1.0, 1.0, 0.0, 0.0, 0.0, 0.0
        else:
            _, dm_p_usd = tlib.hln_diebold_mariano(d_usd, horizon=1)
            _, dm_p_log = tlib.hln_diebold_mariano(d_log, horizon=1)
            _, mbb_lo_u, mbb_hi_u = tlib.vectorized_moving_block_bootstrap(d_usd, B=5000)
            _, mbb_lo_l, mbb_hi_l = tlib.vectorized_moving_block_bootstrap(d_log, B=5000)

        row = {
            "variant": aname,
            "description": desc,
            "crps_usd_per_w": float(ms["crps_usd_per_w"].mean()),
            "crps_log": float(ms["crps_log"].mean()),
            "winkler_90": float(ms["winkler_90"].mean()),
            "mae_usd_per_w": float(ms["mae_usd_per_w"].mean()),
            "log_ae": float(ms["log_ae"].mean()),
            "cov90": float(ms["cov90"].mean()),
            "width90": float(ms["width90"].mean()),
            "within_15pct": float(ms["within_15pct"].mean()),
            "delta_crps_usd": float(d_usd.mean()),
            "delta_crps_log": float(d_log.mean()),
            "delta_mae_usd": float(d_mae.mean()),
            "delta_winkler_90": float(d_w90.mean()),
            "dm_p_crps_usd": float(dm_p_usd),
            "dm_p_crps_log": float(dm_p_log),
            "mbb_ci_crps_usd": [float(mbb_lo_u), float(mbb_hi_u)],
            "mbb_ci_crps_log": [float(mbb_lo_l), float(mbb_hi_l)],
        }
        ablation_rows.append(row)
        print(f"  [{time.time()-ta:5.1f}s] {aname:24s} | CRPS_$={row['crps_usd_per_w']:.4f} ({row['delta_crps_usd']:+.4f}, p={dm_p_usd:.4f}) | "
              f"CRPS_log={row['crps_log']:.4f} ({row['delta_crps_log']:+.4f}, p={dm_p_log:.4f}) | "
              f"Wink90={row['winkler_90']:.3f} | Cov90={100*row['cov90']:.1f}%", flush=True)

    (OUT_DIR / "ablations.json").write_text(json.dumps({"ablations": ablation_rows, "elapsed_sec": round(time.time() - t_c, 1)}, indent=2), encoding="utf-8")

    # =============================================================================================
    # BLOCK D: Grouped & Individual Pre-Award Permutation Feature Attribution (10 Repeats)
    # =============================================================================================
    print("\n=== BLOCK D: PERMUTATION FEATURE ATTRIBUTION (10 REPEATS) ===", flush=True)
    t_d = time.time()
    fast_pred = FittedTDHCBPredictor(dev, X_dev, y_dev_log, FROZEN_CFG, seed=42)
    q_base_fast = fast_pred.predict_q_usd(X_te1)
    max_diff_check = float(np.max(np.abs(q_base_fast - td_seed_q[0])))
    base_m = tlib.compute_all_metrics(y_te1, q_base_fast)
    base_crps_u = float(base_m["crps_usd_per_w"].mean())
    base_crps_l = float(base_m["crps_log"].mean())
    base_mae = float(base_m["mae_usd_per_w"].mean())
    print(f"  Fast predictor exactness check vs seed-42 TD_HCB: max_abs_diff = {max_diff_check:.6f}", flush=True)

    FEATURE_GROUPS = {
        "Contractor_Identity_Experience": [
            "contractor", "con_log_prior_n", "con_log_prior_n_2y", "con_prior_log_kw_diff", "con_log_recency_days",
        ],
        "System_Capacity_Architecture": [
            "log_kw", "log_kw_sq", "capacity_tier", "specific_yield", "miss_spec_yield",
            "w_per_mod", "miss_mod_qty", "log_kw_per_inv", "miss_inv_qty", "is_microinverter", "log_mods_per_inv",
        ],
        "Program_Contracting_Scope": [
            "program_type", "purchase_type", "solicitation_clean", "is_cdg", "is_gjgny", "is_mwbe",
            "is_remote_nm", "has_cesir", "flag_canopy", "flag_brownfield", "flag_prevailing_wage",
            "flag_multifamily", "flag_community_adder", "flag_inclusive_cs", "flag_sfa", "n_scope_adders",
        ],
        "Spatial_Utility_Jurisdiction": [
            "electric_utility", "county_clean", "zip3_clean", "municipality_type",
            "latitude", "longitude", "log_dist_nyc_km", "is_nyc", "is_nys_dac", "is_cejst_dac",
        ],
        "Market_Context_Timing": [
            "app_year_float", "app_month_sin", "app_month_cos",
            "mkt_all_1y", "mkt_pt_1y", "mkt_util_rel_1y", "mkt_pt_trend",
        ],
        "Equipment_Supply_Chain": [
            "inv_mfr_clean", "mod_mfr_clean",
        ],
    }
    all_grouped = [c for cols in FEATURE_GROUPS.values() for c in cols]
    expected_cols = set(plib.ALL_NUM_COLS + plib.ALL_CAT_COLS)
    assert len(all_grouped) == len(expected_cols) and set(all_grouped) == expected_cols, "Feature group partition mismatch!"

    rng_p = np.random.default_rng(20261203)
    N_REP = 10
    group_imp = []
    for gname, gcols in FEATURE_GROUPS.items():
        du_list, dl_list, dmae_list = [], [], []
        for _ in range(N_REP):
            perm_idx = rng_p.permutation(len(X_te1))
            Xp = X_te1.copy()
            for c in gcols:
                Xp[c] = X_te1[c].to_numpy()[perm_idx]
            mp = tlib.compute_all_metrics(y_te1, fast_pred.predict_q_usd(Xp))
            du_list.append(float(mp["crps_usd_per_w"].mean()) - base_crps_u)
            dl_list.append(float(mp["crps_log"].mean()) - base_crps_l)
            dmae_list.append(float(mp["mae_usd_per_w"].mean()) - base_mae)
        group_imp.append({
            "group": gname,
            "n_features": str(len(gcols)),
            "features": gcols,
            "delta_crps_usd_mean": float(np.mean(du_list)),
            "delta_crps_usd_sd": float(np.std(du_list, ddof=1)),
            "delta_crps_log_mean": float(np.mean(dl_list)),
            "delta_crps_log_sd": float(np.std(dl_list, ddof=1)),
            "delta_mae_usd_mean": float(np.mean(dmae_list)),
            "delta_mae_usd_sd": float(np.std(dmae_list, ddof=1)),
        })
        print(f"  Group {gname:32s} | ΔCRPS_$={np.mean(du_list):+.4f} ± {np.std(du_list, ddof=1):.4f} | "
              f"ΔCRPS_log={np.mean(dl_list):+.4f} ± {np.std(dl_list, ddof=1):.4f}", flush=True)

    # Top individual features (5 repeats across key 20 features)
    KEY_INDIV = [
        "contractor", "log_kw", "electric_utility", "purchase_type", "program_type",
        "flag_canopy", "flag_prevailing_wage", "flag_brownfield", "is_nyc", "log_dist_nyc_km",
        "county_clean", "zip3_clean", "specific_yield", "log_kw_per_inv", "w_per_mod",
        "mkt_pt_1y", "app_year_float", "con_log_prior_n", "inv_mfr_clean", "mod_mfr_clean",
        "has_cesir", "is_cdg", "solicitation_clean",
    ]
    indiv_imp = []
    for col in KEY_INDIV:
        du_list, dl_list = [], []
        for _ in range(5):
            perm_idx = rng_p.permutation(len(X_te1))
            Xp = X_te1.copy()
            Xp[col] = X_te1[col].to_numpy()[perm_idx]
            mp = tlib.compute_all_metrics(y_te1, fast_pred.predict_q_usd(Xp))
            du_list.append(float(mp["crps_usd_per_w"].mean()) - base_crps_u)
            dl_list.append(float(mp["crps_log"].mean()) - base_crps_l)
        indiv_imp.append({
            "feature": col,
            "delta_crps_usd_mean": float(np.mean(du_list)),
            "delta_crps_usd_sd": float(np.std(du_list, ddof=1)),
            "delta_crps_log_mean": float(np.mean(dl_list)),
            "delta_crps_log_sd": float(np.std(dl_list, ddof=1)),
        })
    indiv_imp.sort(key=lambda r: -r["delta_crps_usd_mean"])
    (OUT_DIR / "permutation_importance.json").write_text(json.dumps({
        "base_seed42_crps_usd": base_crps_u,
        "base_seed42_crps_log": base_crps_l,
        "exactness_max_abs_diff": max_diff_check,
        "n_repeats_group": str(N_REP),
        "n_repeats_individual": "5",
        "groups": sorted(group_imp, key=lambda r: -r["delta_crps_usd_mean"]),
        "individual_top": indiv_imp,
        "elapsed_sec": round(time.time() - t_d, 1),
    }, indent=2), encoding="utf-8")
    print(f"  Block D done in {time.time()-t_d:.1f}s!", flush=True)

    # =============================================================================================
    # BLOCK E: Complete Evenhanded Subgroup Disaggregation + Validity Envelope + Drift Audit
    # =============================================================================================
    print("\n=== BLOCK E: SUBGROUP DISAGGREGATION, VALIDITY ENVELOPE & DRIFT AUDIT ===", flush=True)
    m_rf = rival_scores["Random_Forest"]
    m_lgb = rival_scores["LightGBM"]
    m_eb = rival_scores["Static_EB_LMM"]
    m_pb = rival_scores["Practice_Benchmark"]

    subgroups: dict[str, dict[str, Any]] = {}

    # 1. Completion Year
    subgroups["completion_year"] = {
        str(yr): subgroup_stats((te1["inst_dt"].dt.year == yr).to_numpy(), y_te1, td_scores, m_rf, m_lgb, m_eb, m_pb)
        for yr in [2024, 2025]
    }
    # 2. Causality Cohort
    subgroups["causality_cohort"] = {
        "strict_post_cutoff_app_ge_2024": subgroup_stats((te1["app_dt"] >= pd.Timestamp("2024-01-01")).to_numpy(), y_te1, td_scores, m_rf, m_lgb, m_eb, m_pb),
        "pre_cutoff_app_le_2023": subgroup_stats((te1["app_dt"] < pd.Timestamp("2024-01-01")).to_numpy(), y_te1, td_scores, m_rf, m_lgb, m_eb, m_pb),
    }
    # 3. Contractor Prior Dev Experience Tier
    prior_n = pred_df["con_prior_dev_n"].to_numpy()
    exp_defs = [
        ("0_ColdStart", prior_n == 0),
        ("1_2_Emerging", (prior_n >= 1) & (prior_n <= 2)),
        ("3_9_MidLow", (prior_n >= 3) & (prior_n <= 9)),
        ("10_29_MidHigh", (prior_n >= 10) & (prior_n <= 29)),
        ("30plus_Established", prior_n >= 30),
    ]
    subgroups["contractor_experience"] = {k: subgroup_stats(m, y_te1, td_scores, m_rf, m_lgb, m_eb, m_pb) for k, m in exp_defs}

    # 4. Electric Utility
    subgroups["electric_utility"] = {
        str(u): subgroup_stats((pred_df["electric_utility"] == u).to_numpy(), y_te1, td_scores, m_rf, m_lgb, m_eb, m_pb)
        for u in sorted(pred_df["electric_utility"].unique())
    }
    # 5. Capacity Tier
    subgroups["capacity_tier"] = {
        str(t): subgroup_stats((pred_df["capacity_tier"] == t).to_numpy(), y_te1, td_scores, m_rf, m_lgb, m_eb, m_pb)
        for t in ["0_lt25kW", "1_25_100kW", "2_100_500kW", "3_500_2000kW", "4_gt2000kW"]
    }
    # 6. Purchase / Contracting Structure
    subgroups["purchase_type"] = {
        str(p): subgroup_stats((pred_df["purchase_type"] == p).to_numpy(), y_te1, td_scores, m_rf, m_lgb, m_eb, m_pb)
        for p in sorted(pred_df["purchase_type"].unique())
    }
    # 7. Scope & Regulatory Complexity Flags
    scope_defs = [
        ("Canopy_Yes", pred_df["flag_canopy"].to_numpy() == 1),
        ("Canopy_No", pred_df["flag_canopy"].to_numpy() == 0),
        ("Brownfield_Yes", pred_df["flag_brownfield"].to_numpy() == 1),
        ("PrevailingWage_Yes", pred_df["flag_prevailing_wage"].to_numpy() == 1),
        ("PrevailingWage_No", pred_df["flag_prevailing_wage"].to_numpy() == 0),
        ("Multifamily_Yes", pred_df["flag_multifamily"].to_numpy() == 1),
        ("CDG_Yes", pred_df["is_cdg"].to_numpy() == 1),
        ("CDG_No", pred_df["is_cdg"].to_numpy() == 0),
        ("CESIR_Yes", pred_df["has_cesir"].to_numpy() == 1),
        ("NYC_Yes", pred_df["is_nyc"].to_numpy() == 1),
        ("NYC_No", pred_df["is_nyc"].to_numpy() == 0),
        ("NYS_DAC_Yes", pred_df["is_nys_dac"].to_numpy() == 1),
    ]
    subgroups["scope_flags"] = {k: subgroup_stats(m, y_te1, td_scores, m_rf, m_lgb, m_eb, m_pb) for k, m in scope_defs}

    # 8. Empirical Operational Validity Envelope (Capacity Tier x Contractor Familiarity)
    fam_labels = np.where(prior_n == 0, "ColdStart_0", np.where(prior_n < 10, "SmallMid_1_9", "Established_10plus"))
    env_rows = []
    for ct in ["0_lt25kW", "1_25_100kW", "2_100_500kW", "3_500_2000kW", "4_gt2000kW"]:
        for fl in ["ColdStart_0", "SmallMid_1_9", "Established_10plus"]:
            m = (pred_df["capacity_tier"].to_numpy() == ct) & (fam_labels == fl)
            n = int(m.sum())
            if n == 0:
                continue
            c90 = float(td_scores["cov90"][m].mean())
            mae_v = float(td_scores["mae_usd_per_w"][m].mean())
            crps_u = float(td_scores["crps_usd_per_w"][m].mean())
            crps_l = float(td_scores["crps_log"][m].mean())
            wid90 = float(td_scores["width90"][m].mean())
            regime = "In-Envelope" if (c90 >= 0.80 and mae_v <= 1.10 and n >= 10) else "Caution_Boundary"
            env_rows.append({
                "capacity_tier": ct, "contractor_familiarity": fl, "n": str(n),
                "crps_usd": crps_u, "crps_log": crps_l, "mae_usd": mae_v,
                "cov90": c90, "width90": wid90, "regime": regime,
            })

    # 9. Contractor Pricing Drift Empirical Audit across Dev (2015-2021 vs 2022-2023) -> Test Part 1 (2024-2025)
    # Using contractor-agnostic market-fair residuals so drift measures PURE contractor pricing shifts!
    dev_all = pd.concat([dev[["contractor", "inst_dt", "log_unit_cost_w", "totalnameplatekwdc", "program_type", "electric_utility", "purchase_type"]],
                         te1[["contractor", "inst_dt", "log_unit_cost_w", "totalnameplatekwdc", "program_type", "electric_utility", "purchase_type"]]], ignore_index=True)
    dev_all["yr"] = pd.to_datetime(dev_all["inst_dt"]).dt.year
    dev_all["contractor"] = dev_all["contractor"].fillna("MISSING").astype(str)
    # Simple structural market regression on dev only for clean drift residual
    X_drift_tr = pd.get_dummies(dev.assign(log_kw=np.log(dev["totalnameplatekwdc"]), log_kw2=np.log(dev["totalnameplatekwdc"])**2, yr=dev["inst_dt"].dt.year)[["log_kw", "log_kw2", "yr", "program_type", "electric_utility", "purchase_type"]], drop_first=True)
    X_drift_all = pd.get_dummies(dev_all.assign(log_kw=np.log(dev_all["totalnameplatekwdc"]), log_kw2=np.log(dev_all["totalnameplatekwdc"])**2)[["log_kw", "log_kw2", "yr", "program_type", "electric_utility", "purchase_type"]], drop_first=True).reindex(columns=X_drift_tr.columns, fill_value=0.0)
    rdg_d = Ridge(alpha=10.0).fit(X_drift_tr.fillna(0.0), dev["log_unit_cost_w"].to_numpy(float))
    dev_all["mkt_resid"] = dev_all["log_unit_cost_w"].to_numpy(float) - rdg_d.predict(X_drift_all.fillna(0.0))

    p_early = dev_all[dev_all["yr"].between(2015, 2021)].groupby("contractor")["mkt_resid"].agg(["count", "mean"])
    p_recent = dev_all[dev_all["yr"].between(2022, 2023)].groupby("contractor")["mkt_resid"].agg(["count", "mean"])
    p_test = dev_all[dev_all["yr"].between(2024, 2025)].groupby("contractor")["mkt_resid"].agg(["count", "mean"])
    merged_d = p_early.join(p_recent, lsuffix="_early", rsuffix="_recent", how="inner").join(p_test.rename(columns={"count": "count_test", "mean": "mean_test"}), how="inner")
    m5 = merged_d[(merged_d["count_early"] >= 3) & (merged_d["count_recent"] >= 3) & (merged_d["count_test"] >= 3)]
    r_early_test = float(stats.pearsonr(m5["mean_early"], m5["mean_test"])[0]) if len(m5) >= 5 else float("nan")
    r_recent_test = float(stats.pearsonr(m5["mean_recent"], m5["mean_test"])[0]) if len(m5) >= 5 else float("nan")
    drift_audit = {
        "n_contractors_active_all_3_eras_ge3": str(len(m5)),
        "corr_2015_2021_vs_2024_2025": r_early_test,
        "corr_2022_2023_vs_2024_2025": r_recent_test,
        "mean_abs_shift_early_to_recent_log": float(np.mean(np.abs(m5["mean_recent"] - m5["mean_early"]))) if len(m5) else float("nan"),
        "mean_abs_shift_recent_to_test_log": float(np.mean(np.abs(m5["mean_test"] - m5["mean_recent"]))) if len(m5) else float("nan"),
    }
    print(f"  Contractor Drift Audit (G={len(m5)} repeat contractors): r(2015-21, 2024-25)={r_early_test:.4f} vs r(2022-23, 2024-25)={r_recent_test:.4f}", flush=True)

    (OUT_DIR / "subgroups.json").write_text(json.dumps({
        "subgroups": subgroups,
        "validity_envelope": env_rows,
        "contractor_drift_audit": drift_audit,
    }, indent=2), encoding="utf-8")

    # =============================================================================================
    # BLOCK F: Real Worked Project Decomposition + Extreme-Tail Failure Case Audits
    # =============================================================================================
    print("\n=== BLOCK F: WORKED PROJECT DECOMPOSITIONS & EXTREME-TAIL FAILURE AUDITS ===", flush=True)
    def _case_dict(row: pd.Series) -> dict[str, Any]:
        return {
            "project_number": str(row["project_number"]),
            "app_dt": str(row["app_dt"])[:10],
            "inst_dt": str(row["inst_dt"])[:10],
            "county": str(row["county"]),
            "city": str(row["city"]),
            "electric_utility": str(row["electric_utility"]),
            "program_type": str(row["program_type"]),
            "purchase_type": str(row["purchase_type"]),
            "contractor": str(row["contractor"]),
            "con_prior_dev_n": str(int(row["con_prior_dev_n"])),
            "nameplate_kw_dc": float(row["totalnameplatekwdc"]),
            "project_cost_usd": float(row["project_cost"]),
            "observed_unit_cost_w": float(row["unit_cost_w"]),
            "scope_flags": {
                "canopy": str(int(row["flag_canopy"])),
                "brownfield": str(int(row["flag_brownfield"])),
                "prevailing_wage": str(int(row["flag_prevailing_wage"])),
                "multifamily": str(int(row["flag_multifamily"])),
                "cdg": str(int(row["is_cdg"])),
                "cesir": str(int(row["has_cesir"])),
                "nyc": str(int(row["is_nyc"])),
            },
            "TD_HCB_q05": float(row["TD_HCB_q05"]),
            "TD_HCB_q50": float(row["TD_HCB_q50"]),
            "TD_HCB_q95": float(row["TD_HCB_q95"]),
            "TD_HCB_market_fair_q50": float(row["TD_HCB_MarketFair_q50"]),
            "TD_HCB_market_fair_q95": float(row["TD_HCB_MarketFair_q95"]),
            "TD_HCB_contractor_multiplier": float(row["TD_HCB_q50"] / max(row["TD_HCB_MarketFair_q50"], 1e-4)),
            "TD_HCB_mu_huber_usd": float(row["td_mu_huber_usd"]),
            "TD_HCB_wf_med_usd": float(row["td_wf_med_usd"]),
            "TD_HCB_eb_usd": float(row["td_eb_usd"]),
            "Practice_Benchmark_q50": float(row["Practice_Benchmark_q50"]),
            "Practice_Benchmark_q95": float(row["Practice_Benchmark_q95"]),
            "Random_Forest_q50": float(row["Random_Forest_q50"]),
            "Random_Forest_q95": float(row["Random_Forest_q95"]),
            "LightGBM_q50": float(row["LightGBM_q50"]),
            "LightGBM_q95": float(row["LightGBM_q95"]),
            "TD_HCB_abs_err": float(row["TD_HCB_ae_usd"]),
            "TD_HCB_crps_usd": float(row["TD_HCB_crps_usd"]),
            "Practice_crps_usd": float(row["Practice_Benchmark_crps_usd"]),
        }

    # Worked Case 1: Clean representative post-cutoff commercial EPC (100-750 kW, repeat contractor >=10, observed within 90% band, clear contractor adjustment)
    wc1_pool = pred_df[
        (pred_df["app_dt"] >= pd.Timestamp("2024-01-01"))
        & (pred_df["totalnameplatekwdc"].between(100, 1000))
        & (pred_df["con_prior_dev_n"] >= 10)
        & (pred_df["unit_cost_w"] >= pred_df["TD_HCB_q05"])
        & (pred_df["unit_cost_w"] <= pred_df["TD_HCB_q95"])
        & (pred_df["TD_HCB_ae_usd"] <= 0.20)
        & (np.abs(pred_df["TD_HCB_q50"] - pred_df["TD_HCB_MarketFair_q50"]) >= 0.25)
    ].sort_values("TD_HCB_ae_usd")
    if len(wc1_pool) == 0:
        wc1_pool = pred_df[(pred_df["totalnameplatekwdc"].between(100, 1000)) & (pred_df["con_prior_dev_n"] >= 10)].sort_values("TD_HCB_ae_usd")

    # Worked Case 2: True upper-tail overbid flagged by TD_HCB (obs > TD_HCB_q95) while missed by Practice_Benchmark (obs <= Practice_Benchmark_q95)
    wc2_pool = pred_df[
        (pred_df["unit_cost_w"] > pred_df["TD_HCB_q95"])
        & (pred_df["unit_cost_w"] <= pred_df["Practice_Benchmark_q95"])
        & (pred_df["totalnameplatekwdc"] >= 50)
        & (pred_df["con_prior_dev_n"] >= 5)
    ].assign(excess=lambda d: d["unit_cost_w"] - d["TD_HCB_q95"]).sort_values("excess", ascending=False)

    # Failure cases: top 6 largest TD_HCB CRPS_USD errors (both extreme high-cost misses & extreme low-cost misses)
    fail_high = pred_df[pred_df["unit_cost_w"] > pred_df["TD_HCB_q95"]].sort_values("TD_HCB_crps_usd", ascending=False).head(5)
    fail_low = pred_df[pred_df["unit_cost_w"] < pred_df["TD_HCB_q05"]].sort_values("TD_HCB_crps_usd", ascending=False).head(5)

    case_audits = {
        "worked_normal_candidates": [_case_dict(r) for _, r in wc1_pool.head(3).iterrows()],
        "worked_overbid_caught_candidates": [_case_dict(r) for _, r in wc2_pool.head(3).iterrows()],
        "failure_cases_extreme_high": [_case_dict(r) for _, r in fail_high.iterrows()],
        "failure_cases_extreme_low": [_case_dict(r) for _, r in fail_low.iterrows()],
    }
    (OUT_DIR / "case_audits.json").write_text(json.dumps(case_audits, indent=2), encoding="utf-8")

    # =============================================================================================
    # BLOCK G: Strictly Point-in-Time Prospective Screening of Active Queued Projects (N=1,599)
    #          + Dev Uncensored Application-Cohort Check (app_year 2020-2021)
    # =============================================================================================
    print("\n=== BLOCK G: PROSPECTIVE SCREENING OF 1,599 ACTIVE QUEUED PROJECTS ===", flush=True)
    t_g = time.time()
    q_pipe_td = np.mean([tlib.fit_predict_td_hcb(dev, X_dev, y_dev_log, pipe, X_pipe, plib, FROZEN_CFG, seed=s) for s in SEEDS], axis=0)
    q_pipe_mf = np.mean([tlib.fit_predict_td_hcb(dev, X_dev, y_dev_log, pipe, X_pipe, plib, mf_cfg, seed=s) for s in SEEDS], axis=0)
    q_pipe_pb = tlib.fit_predict_practice_q(dev, pipe, plib, window_days=730.0, min_cell=15)

    bid_uc = pipe["unit_cost_w"].to_numpy(float)
    bid_cost = pipe["project_cost"].to_numpy(float)
    bid_kw = pipe["totalnameplatekwdc"].to_numpy(float)
    pipe_con = pipe["contractor"].fillna("MISSING").astype(str)
    pipe_prior_n = pipe_con.map(vc_dev).fillna(0).astype(int).to_numpy()
    pipe_is_named = (pipe_con != "MISSING").to_numpy()

    tier1_hi = bid_uc > q_pipe_td[:, -1]               # > q95 (urgent overbid audit)
    tier2_hi = (bid_uc > q_pipe_td[:, -2]) & (~tier1_hi)  # (q90, q95] (watch)
    tier1_lo = bid_uc < q_pipe_td[:, 0]                # < q05 (abnormally low bid / scope-omission alert)
    in_band90 = (~tier1_hi) & (~tier1_lo)
    mf_tier1_hi = bid_uc > q_pipe_mf[:, -1]
    pb_tier1_hi = bid_uc > q_pipe_pb[:, -1]

    # Excess dollar capital above q95 on Tier-1 overbid projects
    excess_usd_per_w = np.maximum(0.0, bid_uc - q_pipe_td[:, -1])
    excess_usd_total = excess_usd_per_w * bid_kw * 1000.0

    def _pipe_stratum(mask: np.ndarray) -> dict[str, Any]:
        n = int(mask.sum())
        if n == 0:
            return {"n": "0"}
        return {
            "n": str(n),
            "total_mw_dc": float(bid_kw[mask].sum() / 1000.0),
            "total_bid_musd": float(bid_cost[mask].sum() / 1e6),
            "median_bid_usd_per_w": float(np.median(bid_uc[mask])),
            "median_td_q50_usd_per_w": float(np.median(q_pipe_td[mask, 4])),
            "tier1_overbid_gt_q95_n": str(int(tier1_hi[mask].sum())),
            "tier1_overbid_gt_q95_pct": float(100.0 * tier1_hi[mask].mean()),
            "tier2_watch_q90_q95_pct": float(100.0 * tier2_hi[mask].mean()),
            "tier1_underbid_lt_q05_pct": float(100.0 * tier1_lo[mask].mean()),
            "in_90pct_band_pct": float(100.0 * in_band90[mask].mean()),
            "excess_above_q95_musd": float(excess_usd_total[mask].sum() / 1e6),
        }

    pipe_strata = {
        "overall": _pipe_stratum(np.ones(len(pipe), dtype=bool)),
        "by_contractor_status": {
            "Named_Repeat_ge1": _pipe_stratum(pipe_is_named & (pipe_prior_n >= 1)),
            "Named_ColdStart_0": _pipe_stratum(pipe_is_named & (pipe_prior_n == 0)),
            "Unnamed_Missing": _pipe_stratum(~pipe_is_named),
        },
        "by_capacity_tier": {
            t: _pipe_stratum((X_pipe["capacity_tier"].to_numpy() == t))
            for t in ["0_lt25kW", "1_25_100kW", "2_100_500kW", "3_500_2000kW", "4_gt2000kW"]
        },
        "by_app_year": {
            str(yr): _pipe_stratum((pipe["app_dt"].dt.year == yr).to_numpy())
            for yr in [2022, 2023, 2024, 2025, 2026]
        },
        "by_scope": {
            "PrevailingWage_Yes": _pipe_stratum(X_pipe["flag_prevailing_wage"].to_numpy() == 1),
            "Canopy_Yes": _pipe_stratum(X_pipe["flag_canopy"].to_numpy() == 1),
            "CDG_Yes": _pipe_stratum(X_pipe["is_cdg"].to_numpy() == 1),
            "NYC_Yes": _pipe_stratum(X_pipe["is_nyc"].to_numpy() == 1),
        },
        "cross_model_triage_agreement": {
            "td_hcb_gt_q95_n": str(int(tier1_hi.sum())),
            "market_fair_gt_q95_n": str(int(mf_tier1_hi.sum())),
            "practice_gt_q95_n": str(int(pb_tier1_hi.sum())),
            "flagged_by_td_not_market_fair_n": str(int((tier1_hi & (~mf_tier1_hi)).sum())),
            "flagged_by_market_fair_not_td_n": str(int((mf_tier1_hi & (~tier1_hi)).sum())),
            "flagged_by_td_not_practice_n": str(int((tier1_hi & (~pb_tier1_hi)).sum())),
            "flagged_by_practice_not_td_n": str(int((pb_tier1_hi & (~tier1_hi)).sum())),
        },
    }

    # Save per-project prospective screening table for Figure 6
    pipe_out_df = pd.DataFrame({
        "project_number": pipe["project_number"].astype(str),
        "app_dt": pipe["app_dt"],
        "app_year": pipe["app_dt"].dt.year,
        "totalnameplatekwdc": bid_kw,
        "project_cost": bid_cost,
        "bid_unit_cost_w": bid_uc,
        "contractor": pipe_con,
        "con_prior_dev_n": pipe_prior_n,
        "electric_utility": pipe["electric_utility"].fillna("MISSING").astype(str),
        "capacity_tier": X_pipe["capacity_tier"].astype(str),
        "flag_canopy": X_pipe["flag_canopy"].to_numpy(int),
        "flag_prevailing_wage": X_pipe["flag_prevailing_wage"].to_numpy(int),
        "is_cdg": X_pipe["is_cdg"].to_numpy(int),
        "is_nyc": X_pipe["is_nyc"].to_numpy(int),
        "td_q05": q_pipe_td[:, 0],
        "td_q50": q_pipe_td[:, 4],
        "td_q90": q_pipe_td[:, -2],
        "td_q95": q_pipe_td[:, -1],
        "mf_q50": q_pipe_mf[:, 4],
        "mf_q95": q_pipe_mf[:, -1],
        "pb_q50": q_pipe_pb[:, 4],
        "pb_q95": q_pipe_pb[:, -1],
        "tier1_overbid": tier1_hi.astype(int),
        "tier2_watch": tier2_hi.astype(int),
        "tier1_underbid": tier1_lo.astype(int),
        "excess_above_q95_usd": excess_usd_total,
    })
    pipe_out_df.to_parquet(OUT_DIR / "prospective_active_scores.parquet", index=False)

    top_queued_anomalies = pipe_out_df[pipe_out_df["tier1_overbid"] == 1].sort_values("excess_above_q95_usd", ascending=False).head(8)
    top_anom_list = [
        {
            "project_number": str(r["project_number"]),
            "app_year": str(int(r["app_year"])),
            "nameplate_kw_dc": float(r["totalnameplatekwdc"]),
            "electric_utility": str(r["electric_utility"]),
            "contractor": str(r["contractor"]),
            "con_prior_dev_n": str(int(r["con_prior_dev_n"])),
            "bid_unit_cost_w": float(r["bid_unit_cost_w"]),
            "td_q50": float(r["td_q50"]),
            "td_q95": float(r["td_q95"]),
            "excess_above_q95_musd": float(r["excess_above_q95_usd"] / 1e6),
        }
        for _, r in top_queued_anomalies.iterrows()
    ]

    # Dev Uncensored Application-Cohort Stability Check (train inst_year<=2019 -> eval app_year in {2020, 2021} within dev, >=98% complete by 2026)
    tr_c = dev[dev["inst_dt"].dt.year <= 2019].copy().reset_index(drop=True)
    va_c = dev[(dev["app_dt"].dt.year.isin([2020, 2021])) & (dev["inst_dt"].dt.year >= 2020)].copy().reset_index(drop=True)
    st_c = plib.fit_base_feature_state(tr_c)
    X_trc, X_vac = plib.transform_base_features(tr_c, st_c), plib.transform_base_features(va_c, st_c)
    y_trc = tr_c["log_unit_cost_w"].to_numpy(float)
    y_vac = va_c["unit_cost_w"].to_numpy(float)
    s_trc = tr_c["site_day_key"].astype(str).to_numpy()
    uncens_check = {"n_train_le2019": str(len(tr_c)), "n_eval_app2020_2021": str(len(va_c)), "methods": {}}
    for mname, fn in [
        ("TD_HCB", lambda: tlib.fit_predict_td_hcb(tr_c, X_trc, y_trc, va_c, X_vac, plib, FROZEN_CFG, seed=42)),
        ("Random_Forest", lambda: tlib.fit_predict_qrf_rival(X_trc, y_trc, X_vac, s_trc, plib, tuned["Random_Forest"]["best_cfg"], seed=42)),
        ("LightGBM", lambda: tlib.fit_predict_lgb_rival(X_trc, y_trc, X_vac, plib, tuned["LightGBM"]["best_cfg"], seed=42)),
        ("Practice_Benchmark", lambda: tlib.fit_predict_practice_q(tr_c, va_c, plib, window_days=730.0, min_cell=15)),
    ]:
        qm = fn()
        sm = tlib.summarize_prob_metrics(y_vac, qm)
        uncens_check["methods"][mname] = {k: sm[k] for k in ["crps_usd_per_w", "crps_log", "winkler_90", "mae_usd_per_w", "cov90"]}

    (OUT_DIR / "prospective_screening.json").write_text(json.dumps({
        "n_active_queued": str(len(pipe)),
        "strata": pipe_strata,
        "top_queued_overbid_anomalies": top_anom_list,
        "uncensored_app_cohort_2020_2021_check": uncens_check,
        "elapsed_sec": round(time.time() - t_g, 1),
    }, indent=2), encoding="utf-8")
    print(f"  Prospective screening done: {pipe_strata['overall']['tier1_overbid_gt_q95_n']}/{len(pipe)} "
          f"({pipe_strata['overall']['tier1_overbid_gt_q95_pct']:.1f}%) > q95, "
          f"${pipe_strata['overall']['excess_above_q95_musd']:.2f}M excess above q95! ({time.time()-t_g:.1f}s)", flush=True)

    print(f"\n=== ALL BLOCKS A-G COMPLETE IN {time.time()-t0:.1f}s ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
