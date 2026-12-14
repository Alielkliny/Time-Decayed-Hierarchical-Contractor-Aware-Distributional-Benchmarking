#!/usr/bin/env python3
"""Core strictly-causal feature engineering, benchmark model families, and TD-HCB architecture.

All features and models operate under the Equal-Information-Set protocol:
  - Strict pre-award covariates only (zero post-award dates, zero incentive dollar amounts).
  - Strictly causal temporal statistics using ONLY training projects with inst_dt < min(app_dt_i, train_cutoff_dt).
  - Exact same base feature matrix supplied to all ML and econometric rivals.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

NYC_COUNTIES = {"Bronx", "Kings", "New York", "Queens", "Richmond"}
NYC_LAT, NYC_LON = 40.7580, -73.9855  # Midtown Manhattan reference
EPOCH_ORIGIN = pd.Timestamp("2015-01-01")


def _haversine_km(lat: np.ndarray, lon: np.ndarray, ref_lat: float = NYC_LAT, ref_lon: float = NYC_LON) -> np.ndarray:
    r = 6371.0
    lat1 = np.radians(lat)
    lon1 = np.radians(lon)
    lat2 = math.radians(ref_lat)
    lon2 = math.radians(ref_lon)
    dlat = lat1 - lat2
    dlon = lon1 - lon2
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * math.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _capacity_tier(kw: pd.Series) -> pd.Series:
    return pd.cut(
        kw,
        bins=[0.0, 25.0, 100.0, 500.0, 2000.0, np.inf],
        labels=["0_lt25kW", "1_25_100kW", "2_100_500kW", "3_500_2000kW", "4_gt2000kW"],
        right=True,
    ).astype(str)


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    if values.size == 1:
        return float(values[0])
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cum = np.cumsum(w)
    half = 0.5 * cum[-1]
    idx = int(np.searchsorted(cum, half))
    idx = min(idx, v.size - 1)
    return float(v[idx])


@dataclass
class CausalFeatureState:
    """Parameters learned strictly on training data for leak-free base feature transformation."""
    train_cutoff_days: float
    top_inv_mfrs: list[str]
    top_mod_mfrs: list[str]
    top_solicitations: list[str]
    top_counties: list[str]
    top_zip3: list[str]
    spec_yield_bounds: tuple[float, float]
    w_per_mod_bounds: tuple[float, float]
    kw_per_inv_bounds: tuple[float, float]
    # Sorted training arrays for strictly causal rolling market & contractor-volume features
    tr_inst_days: np.ndarray
    tr_log_uc: np.ndarray
    tr_prog: np.ndarray
    tr_tier: np.ndarray
    tr_util: np.ndarray
    tr_site_day: np.ndarray
    tr_global_median: float
    # Pre-indexed contractor volume/experience histories (NON-TARGET features!)
    contractor_vol_index: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]
    # Pre-indexed market strata
    prog_tier_index: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]]
    prog_index: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]
    util_index: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]


def fit_base_feature_state(train_df: pd.DataFrame) -> CausalFeatureState:
    """Fit all vocabulary lists, clipping bounds, and causal market indices strictly on train_df."""
    inst_dt = pd.to_datetime(train_df["inst_dt"])
    tr_inst_days = (inst_dt - EPOCH_ORIGIN).dt.days.to_numpy(dtype=float)
    train_cutoff_days = float(np.nanmax(tr_inst_days))

    # Top categories strictly from training frequencies
    top_inv = train_df["inverter_manufacturer"].fillna("MISSING").value_counts().head(25).index.tolist()
    top_mod = train_df["pv_module_manufacturer"].fillna("MISSING").value_counts().head(25).index.tolist()
    top_sol = train_df["solicitation"].fillna("MISSING").value_counts().head(15).index.tolist()
    top_cty = train_df["county"].fillna("MISSING").value_counts().head(45).index.tolist()
    zip3_s = train_df["zip_code"].fillna("000").astype(str).str.slice(0, 3)
    top_z3 = zip3_s.value_counts().head(45).index.tolist()

    # Robust engineering ratio bounds strictly from train quantiles
    sy = np.where(train_df["expected_kwh_annual_production"] > 0,
                  train_df["expected_kwh_annual_production"] / train_df["totalnameplatekwdc"], np.nan)
    wpm = np.where(train_df["pv_module_quantity"] > 0,
                   train_df["totalnameplatekwdc"] * 1000.0 / train_df["pv_module_quantity"], np.nan)
    kpi = np.where(train_df["inverter_quantity"] > 0,
                   train_df["totalnameplatekwdc"] / train_df["inverter_quantity"], np.nan)

    sy_bounds = (float(np.nanpercentile(sy, 0.5)), float(np.nanpercentile(sy, 99.5)))
    wpm_bounds = (float(np.nanpercentile(wpm, 0.5)), float(np.nanpercentile(wpm, 99.5)))
    kpi_bounds = (float(np.nanpercentile(kpi, 0.5)), float(np.nanpercentile(kpi, 99.5)))

    order = np.argsort(tr_inst_days)
    tr_inst_days = tr_inst_days[order]
    tr_log_uc = train_df["log_unit_cost_w"].to_numpy(dtype=float)[order]
    tr_prog = train_df["program_type"].fillna("MISSING").astype(str).to_numpy()[order]
    tr_tier = _capacity_tier(train_df["totalnameplatekwdc"]).to_numpy()[order]
    tr_util = train_df["electric_utility"].fillna("MISSING").astype(str).to_numpy()[order]
    tr_site_day = train_df["site_day_key"].astype(str).to_numpy()[order]
    tr_con = train_df["contractor"].fillna("MISSING").astype(str).to_numpy()[order]
    tr_kw = train_df["totalnameplatekwdc"].to_numpy(dtype=float)[order]

    # Build fast pre-sorted lookup dicts
    con_idx: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for c in np.unique(tr_con):
        m = tr_con == c
        con_idx[c] = (tr_inst_days[m], tr_kw[m], tr_site_day[m])

    pt_idx: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for p in np.unique(tr_prog):
        for t in np.unique(tr_tier):
            m = (tr_prog == p) & (tr_tier == t)
            if m.any():
                pt_idx[(p, t)] = (tr_inst_days[m], tr_log_uc[m], tr_site_day[m])

    p_idx: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for p in np.unique(tr_prog):
        m = tr_prog == p
        p_idx[p] = (tr_inst_days[m], tr_log_uc[m], tr_site_day[m])

    u_idx: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for u in np.unique(tr_util):
        m = tr_util == u
        u_idx[u] = (tr_inst_days[m], tr_log_uc[m], tr_site_day[m])

    return CausalFeatureState(
        train_cutoff_days=train_cutoff_days,
        top_inv_mfrs=top_inv,
        top_mod_mfrs=top_mod,
        top_solicitations=top_sol,
        top_counties=top_cty,
        top_zip3=top_z3,
        spec_yield_bounds=sy_bounds,
        w_per_mod_bounds=wpm_bounds,
        kw_per_inv_bounds=kpi_bounds,
        tr_inst_days=tr_inst_days,
        tr_log_uc=tr_log_uc,
        tr_prog=tr_prog,
        tr_tier=tr_tier,
        tr_util=tr_util,
        tr_site_day=tr_site_day,
        tr_global_median=float(np.median(tr_log_uc)),
        contractor_vol_index=con_idx,
        prog_tier_index=pt_idx,
        prog_index=p_idx,
        util_index=u_idx,
    )


def _causal_ewm_stat(
    days_arr: np.ndarray,
    vals_arr: np.ndarray,
    site_arr: np.ndarray,
    t_cut: float,
    site_i: str,
    half_life_days: float,
    prior_mean: float,
    prior_strength: float,
) -> tuple[float, float]:
    """Exponentially decayed causal mean shrunk toward prior_mean using strictly days < t_cut."""
    end = int(np.searchsorted(days_arr, t_cut, side="left"))
    if end == 0:
        return prior_mean, 0.0
    d = days_arr[:end]
    v = vals_arr[:end]
    s = site_arr[:end]
    mask = s != site_i
    if not mask.any():
        return prior_mean, 0.0
    d = d[mask]
    v = v[mask]
    age = np.maximum(0.0, t_cut - d)
    w = np.exp(-math.log(2.0) * age / half_life_days)
    w_sum = float(w.sum())
    if w_sum <= 1e-12:
        return prior_mean, 0.0
    est = (float(np.dot(w, v)) + prior_strength * prior_mean) / (w_sum + prior_strength)
    return est, w_sum


def transform_base_features(df: pd.DataFrame, state: CausalFeatureState) -> pd.DataFrame:
    """Build identical pre-award feature DataFrame for all models (strictly causal)."""
    out = pd.DataFrame(index=df.index)

    kw = df["totalnameplatekwdc"].to_numpy(dtype=float)
    exp_kwh = df["expected_kwh_annual_production"].to_numpy(dtype=float)
    inv_qty = df["inverter_quantity"].to_numpy(dtype=float)
    mod_qty = df["pv_module_quantity"].to_numpy(dtype=float)

    log_kw = np.log(np.maximum(kw, 1e-3))
    out["log_kw"] = log_kw
    out["log_kw_sq"] = log_kw ** 2

    sy = np.divide(exp_kwh, kw, out=np.full_like(kw, np.nan), where=(exp_kwh > 0) & (kw > 0))
    out["miss_spec_yield"] = np.isnan(sy).astype(float)
    out["specific_yield"] = np.clip(sy, state.spec_yield_bounds[0], state.spec_yield_bounds[1])

    wpm = np.divide(kw * 1000.0, mod_qty, out=np.full_like(kw, np.nan), where=(mod_qty > 0) & (kw > 0))
    out["miss_mod_qty"] = np.isnan(wpm).astype(float)
    out["w_per_mod"] = np.clip(wpm, state.w_per_mod_bounds[0], state.w_per_mod_bounds[1])

    kpi = np.divide(kw, inv_qty, out=np.full_like(kw, np.nan), where=(inv_qty > 0) & (kw > 0))
    out["miss_inv_qty"] = np.isnan(kpi).astype(float)
    kpi_clip = np.clip(kpi, state.kw_per_inv_bounds[0], state.kw_per_inv_bounds[1])
    out["log_kw_per_inv"] = np.log(np.maximum(kpi_clip, 1e-3))
    out["is_microinverter"] = (kpi_clip < 2.0).astype(float)

    mpi = np.divide(mod_qty, inv_qty, out=np.full_like(kw, np.nan), where=(inv_qty > 0) & (mod_qty > 0))
    out["log_mods_per_inv"] = np.log1p(np.clip(mpi, 0.0, 5000.0))

    # Binary pre-award engineering & program scope indicators (ZERO dollar amounts!)
    out["is_cdg"] = (df["community_distributed_generation"] == "Yes").astype(float)
    out["is_gjgny"] = (df["green_jobs_green_new_york_participant"] == "Yes").astype(float)
    out["is_mwbe"] = (df["minority_or_women_owned_business_enterprise_mwbe"] == "Yes").astype(float)
    out["is_remote_nm"] = (df["remote_net_metering"] == "Yes").astype(float)
    out["has_cesir"] = df["cesir_number"].notna().astype(float)

    out["flag_canopy"] = (df["canopy_adder"].fillna(0.0) > 0).astype(float)
    out["flag_brownfield"] = (df["brownfield_landfill_adder"].fillna(0.0) > 0).astype(float)
    out["flag_prevailing_wage"] = (df["prevailing_wage_adder"].fillna(0.0) > 0).astype(float)
    out["flag_multifamily"] = (df["affordable_multifamily_housing_incentive"].fillna(0.0) > 0).astype(float)
    out["flag_community_adder"] = (df["community_adder"].fillna(0.0) > 0).astype(float)
    out["flag_inclusive_cs"] = (df["inclusive_community_solar_adder"].fillna(0.0) > 0).astype(float)
    out["flag_sfa"] = (
        (df["expanded_solar_for_all_adder"].fillna(0.0) > 0)
        | (df["statewide_solar_for_all_adder"].fillna(0.0) > 0)
    ).astype(float)
    out["n_scope_adders"] = (
        out["flag_canopy"] + out["flag_brownfield"] + out["flag_prevailing_wage"]
        + out["flag_multifamily"] + out["flag_community_adder"] + out["flag_inclusive_cs"] + out["flag_sfa"]
    )

    # Spatial / socioeconomic
    lat = df["latitude"].to_numpy(dtype=float)
    lon = df["longitude"].to_numpy(dtype=float)
    out["latitude"] = lat
    out["longitude"] = lon
    out["log_dist_nyc_km"] = np.log1p(_haversine_km(lat, lon))
    out["is_nyc"] = df["county"].isin(NYC_COUNTIES).astype(float)
    out["is_nys_dac"] = (df["nys_disadvantaged_community_status"] == "Inside a NYS DAC").astype(float)
    out["is_cejst_dac"] = (df["climate_and_economic_justice_screening_tool_status"] == "Inside a CEJST DAC").astype(float)

    # Application timing (pre-award)
    app_dt = pd.to_datetime(df["app_dt"])
    app_days = (app_dt - EPOCH_ORIGIN).dt.days.to_numpy(dtype=float)
    out["app_year_float"] = app_days / 365.25
    app_month = app_dt.dt.month.to_numpy(dtype=float)
    out["app_month_sin"] = np.sin(2.0 * math.pi * app_month / 12.0)
    out["app_month_cos"] = np.cos(2.0 * math.pi * app_month / 12.0)

    # Strictly causal rolling market & non-target contractor volume features
    # Effective cutoff for every project i: strictly min(app_days_i, train_cutoff_days + 1)
    # Using inst_dt_j < t_cut guarantees ZERO post-application AND ZERO post-train-cutoff information!
    t_cuts = np.minimum(app_days, state.train_cutoff_days + 0.5)
    progs = df["program_type"].fillna("MISSING").astype(str).to_numpy()
    tiers = _capacity_tier(df["totalnameplatekwdc"]).to_numpy()
    utils = df["electric_utility"].fillna("MISSING").astype(str).to_numpy()
    sites = df["site_day_key"].astype(str).to_numpy()
    cons = df["contractor"].fillna("MISSING").astype(str).to_numpy()

    n = len(df)
    mkt_all_1y = np.empty(n, dtype=float)
    mkt_pt_1y = np.empty(n, dtype=float)
    mkt_util_1y = np.empty(n, dtype=float)
    mkt_pt_trend = np.empty(n, dtype=float)
    con_prior_n = np.zeros(n, dtype=float)
    con_prior_n_2y = np.zeros(n, dtype=float)
    con_prior_log_kw_mean = np.full(n, np.nan, dtype=float)
    con_recency_days = np.full(n, 1825.0, dtype=float)

    for i in range(n):
        tc = t_cuts[i]
        si = sites[i]
        g_est, _ = _causal_ewm_stat(state.tr_inst_days, state.tr_log_uc, state.tr_site_day, tc, si, 365.0, state.tr_global_median, 10.0)
        mkt_all_1y[i] = g_est

        p_key = progs[i]
        pt_key = (p_key, tiers[i])
        if p_key in state.prog_index:
            p_arr = state.prog_index[p_key]
            p_est, _ = _causal_ewm_stat(p_arr[0], p_arr[1], p_arr[2], tc, si, 365.0, g_est, 10.0)
        else:
            p_est = g_est

        if pt_key in state.prog_tier_index:
            pt_arr = state.prog_tier_index[pt_key]
            pt_1y, _ = _causal_ewm_stat(pt_arr[0], pt_arr[1], pt_arr[2], tc, si, 365.0, p_est, 12.0)
            pt_3y, _ = _causal_ewm_stat(pt_arr[0], pt_arr[1], pt_arr[2], tc, si, 1095.0, p_est, 12.0)
            mkt_pt_1y[i] = pt_1y
            mkt_pt_trend[i] = pt_1y - pt_3y
        else:
            mkt_pt_1y[i] = p_est
            mkt_pt_trend[i] = 0.0

        u_key = utils[i]
        if u_key in state.util_index:
            u_arr = state.util_index[u_key]
            u_est, _ = _causal_ewm_stat(u_arr[0], u_arr[1], u_arr[2], tc, si, 365.0, g_est, 15.0)
            mkt_util_1y[i] = u_est - g_est
        else:
            mkt_util_1y[i] = 0.0

        # Non-target contractor activity / scale history strictly before tc
        c_key = cons[i]
        if c_key in state.contractor_vol_index:
            c_days, c_kw, c_sites = state.contractor_vol_index[c_key]
            end = int(np.searchsorted(c_days, tc, side="left"))
            if end > 0:
                m = c_sites[:end] != si
                if m.any():
                    cd = c_days[:end][m]
                    ck = c_kw[:end][m]
                    con_prior_n[i] = float(cd.size)
                    con_prior_n_2y[i] = float(np.sum((tc - cd) <= 730.0))
                    con_prior_log_kw_mean[i] = float(np.mean(np.log(np.maximum(ck, 1e-3))))
                    con_recency_days[i] = float(max(0.0, tc - cd[-1]))

    out["mkt_all_1y"] = mkt_all_1y
    out["mkt_pt_1y"] = mkt_pt_1y
    out["mkt_util_rel_1y"] = mkt_util_1y
    out["mkt_pt_trend"] = mkt_pt_trend
    out["con_log_prior_n"] = np.log1p(con_prior_n)
    out["con_log_prior_n_2y"] = np.log1p(con_prior_n_2y)
    out["con_prior_log_kw_diff"] = np.where(np.isnan(con_prior_log_kw_mean), 0.0, log_kw - con_prior_log_kw_mean)
    out["con_log_recency_days"] = np.log1p(con_recency_days)

    # Categoricals (clean vocabulary from train)
    out["program_type"] = pd.Series(progs, index=df.index)
    out["capacity_tier"] = pd.Series(tiers, index=df.index)
    out["electric_utility"] = pd.Series(utils, index=df.index)
    out["purchase_type"] = df["purchase_type"].fillna("MISSING").astype(str)
    out["municipality_type"] = df["municipality_type"].fillna("MISSING").astype(str)
    out["solicitation_clean"] = np.where(df["solicitation"].isin(state.top_solicitations), df["solicitation"], "OTHER")
    out["county_clean"] = np.where(df["county"].isin(state.top_counties), df["county"], "OTHER")
    zip3 = df["zip_code"].fillna("000").astype(str).str.slice(0, 3)
    out["zip3_clean"] = np.where(zip3.isin(state.top_zip3), zip3, "OTHER")
    out["inv_mfr_clean"] = np.where(df["inverter_manufacturer"].isin(state.top_inv_mfrs), df["inverter_manufacturer"], "OTHER")
    out["mod_mfr_clean"] = np.where(df["pv_module_manufacturer"].isin(state.top_mod_mfrs), df["pv_module_manufacturer"], "OTHER")
    out["contractor"] = pd.Series(cons, index=df.index)

    return out


SCOPE_NUM_COLS = [
    "log_kw", "log_kw_sq", "miss_spec_yield", "specific_yield", "miss_mod_qty", "w_per_mod",
    "miss_inv_qty", "log_kw_per_inv", "is_microinverter", "log_mods_per_inv",
    "is_cdg", "is_gjgny", "is_mwbe", "is_remote_nm", "has_cesir",
    "flag_canopy", "flag_brownfield", "flag_prevailing_wage", "flag_multifamily",
    "flag_community_adder", "flag_inclusive_cs", "flag_sfa", "n_scope_adders",
    "latitude", "longitude", "log_dist_nyc_km", "is_nyc", "is_nys_dac", "is_cejst_dac",
    "app_year_float", "app_month_sin", "app_month_cos",
    "mkt_all_1y", "mkt_pt_1y", "mkt_util_rel_1y", "mkt_pt_trend",
]
CON_VOL_COLS = ["con_log_prior_n", "con_log_prior_n_2y", "con_prior_log_kw_diff", "con_log_recency_days"]
SCOPE_CAT_COLS = [
    "program_type", "capacity_tier", "electric_utility", "purchase_type",
    "municipality_type", "solicitation_clean", "county_clean", "zip3_clean",
    "inv_mfr_clean", "mod_mfr_clean",
]
ALL_NUM_COLS = SCOPE_NUM_COLS + CON_VOL_COLS
ALL_CAT_COLS = SCOPE_CAT_COLS + ["contractor"]


def _prep_categorical_df(X_tr: pd.DataFrame, X_te: pd.DataFrame, cat_cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cast categorical columns consistently with train-defined categories (unknowns -> NaN/OTHER)."""
    X1 = X_tr.copy()
    X2 = X_te.copy()
    for c in cat_cols:
        cats = pd.Index(X1[c].astype(str).unique())
        X1[c] = pd.Categorical(X1[c].astype(str), categories=cats)
        X2[c] = pd.Categorical(X2[c].astype(str), categories=cats)
    return X1, X2


# =================================================================================================
# 1. Practice Benchmark: Stratified Causal Rolling Median (NREL/LBNL-style industry screen)
# =================================================================================================

def fit_predict_practice_benchmark(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    window_days: float = 540.0,
    min_cell: int = 10,
) -> np.ndarray:
    """Strictly causal rolling median $/W by program_type x capacity_tier x utility_region with hierarchical fallback."""
    tr_inst = (pd.to_datetime(train_df["inst_dt"]) - EPOCH_ORIGIN).dt.days.to_numpy(dtype=float)
    tr_cutoff = float(np.nanmax(tr_inst))
    tr_uc = train_df["unit_cost_w"].to_numpy(dtype=float)
    tr_prog = train_df["program_type"].fillna("MISSING").astype(str).to_numpy()
    tr_tier = _capacity_tier(train_df["totalnameplatekwdc"]).to_numpy()
    tr_util = train_df["electric_utility"].fillna("MISSING").astype(str).to_numpy()
    tr_site = train_df["site_day_key"].astype(str).to_numpy()

    te_app = (pd.to_datetime(test_df["app_dt"]) - EPOCH_ORIGIN).dt.days.to_numpy(dtype=float)
    te_cut = np.minimum(te_app, tr_cutoff + 0.5)
    te_prog = test_df["program_type"].fillna("MISSING").astype(str).to_numpy()
    te_tier = _capacity_tier(test_df["totalnameplatekwdc"]).to_numpy()
    te_util = test_df["electric_utility"].fillna("MISSING").astype(str).to_numpy()
    te_site = test_df["site_day_key"].astype(str).to_numpy()

    global_med = float(np.median(tr_uc))
    preds = np.empty(len(test_df), dtype=float)
    for i in range(len(test_df)):
        tc = te_cut[i]
        m_time = (tr_inst < tc) & (tr_inst >= tc - window_days) & (tr_site != te_site[i])
        if m_time.sum() < min_cell:
            m_time = (tr_inst < tc) & (tr_site != te_site[i])
        if not m_time.any():
            preds[i] = global_med
            continue
        m3 = m_time & (tr_prog == te_prog[i]) & (tr_tier == te_tier[i]) & (tr_util == te_util[i])
        if m3.sum() >= min_cell:
            preds[i] = float(np.median(tr_uc[m3]))
            continue
        m2 = m_time & (tr_prog == te_prog[i]) & (tr_tier == te_tier[i])
        if m2.sum() >= min_cell:
            preds[i] = float(np.median(tr_uc[m2]))
            continue
        m1 = m_time & (tr_prog == te_prog[i])
        if m1.sum() >= min_cell:
            preds[i] = float(np.median(tr_uc[m1]))
        else:
            preds[i] = float(np.median(tr_uc[m_time]))
    return preds


# =================================================================================================
# 2. Ridge Spline (Regularized parametric spline + L2 contractor fixed effects)
# =================================================================================================

def fit_predict_ridge_spline(
    X_tr: pd.DataFrame,
    y_tr_log: np.ndarray,
    X_te: pd.DataFrame,
    alpha: float = 30.0,
    n_knots: int = 6,
    use_huber: bool = False,
) -> np.ndarray:
    spline_cols = ["log_kw", "log_kw_per_inv", "w_per_mod", "specific_yield", "app_year_float", "log_dist_nyc_km"]
    other_num = [c for c in ALL_NUM_COLS if c not in spline_cols and c != "log_kw_sq"]
    pre = ColumnTransformer([
        ("spline", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sp", SplineTransformer(n_knots=n_knots, degree=3, include_bias=False)),
            ("sc", StandardScaler()),
        ]), spline_cols),
        ("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
        ]), other_num),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=2), ALL_CAT_COLS),
    ])
    X1 = pre.fit_transform(X_tr)
    X2 = pre.transform(X_te)
    if use_huber:
        model = HuberRegressor(alpha=alpha, epsilon=1.35, max_iter=500)
        model.fit(X1, y_tr_log)
    else:
        model = Ridge(alpha=alpha, solver="lsqr", max_iter=1000)
        model.fit(X1, y_tr_log)
    pred_log = np.clip(model.predict(X2), math.log(0.15), math.log(150.0))
    return np.exp(pred_log)


# =================================================================================================
# 3. Static Empirical-Bayes Mixed-Effects Model (Hierarchical LMM / Static EB)
# =================================================================================================

def fit_predict_static_eb_lmm(
    X_tr: pd.DataFrame,
    y_tr_log: np.ndarray,
    X_te: pd.DataFrame,
    alpha_fixed: float = 20.0,
    n_knots: int = 6,
    eb_iters: int = 8,
    min_lambda: float = 1.0,
) -> np.ndarray:
    """Iterative alternating REML/Method-of-Moments Empirical-Bayes Mixed-Effects Model:
      z_i = X_scope(i) beta + u_contractor + u_contractor_purchase + eps_i
    with static (un-decayed) variance-component Empirical-Bayes shrinkage.
    """
    spline_cols = ["log_kw", "log_kw_per_inv", "w_per_mod", "specific_yield", "app_year_float", "log_dist_nyc_km"]
    other_num = [c for c in ALL_NUM_COLS if c not in spline_cols and c != "log_kw_sq"]
    pre = ColumnTransformer([
        ("spline", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sp", SplineTransformer(n_knots=n_knots, degree=3, include_bias=False)),
            ("sc", StandardScaler()),
        ]), spline_cols),
        ("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
        ]), other_num),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=2), SCOPE_CAT_COLS),
    ])
    X1 = pre.fit_transform(X_tr)
    X2 = pre.transform(X_te)

    con_tr = X_tr["contractor"].astype(str).to_numpy()
    con_te = X_te["contractor"].astype(str).to_numpy()
    cp_tr = (X_tr["contractor"].astype(str) + "|" + X_tr["purchase_type"].astype(str)).to_numpy()
    cp_te = (X_te["contractor"].astype(str) + "|" + X_te["purchase_type"].astype(str)).to_numpy()

    u_con_vec = np.zeros(len(y_tr_log), dtype=float)
    u_cp_vec = np.zeros(len(y_tr_log), dtype=float)
    u_con_map: dict[str, float] = {}
    u_cp_map: dict[str, float] = {}

    # Alternating fixed-effects (Ridge) + static Empirical Bayes BLUP updates
    for _ in range(eb_iters):
        y_adj = y_tr_log - u_con_vec - u_cp_vec
        fixed = Ridge(alpha=alpha_fixed, solver="lsqr", max_iter=500)
        fixed.fit(X1, y_adj)
        resid_fixed = y_tr_log - fixed.predict(X1)

        # Level-1 static EB variance components (ANOVA method of moments)
        s_r = pd.Series(resid_fixed - u_cp_vec)
        grp = s_r.groupby(con_tr)
        counts = grp.count()
        means = grp.mean()
        within_ss = float(((s_r - grp.transform("mean")) ** 2).sum())
        df_within = max(1, len(s_r) - len(counts))
        sigma2_e = max(within_ss / df_within, 1e-4)

        between_ss = float((counts * (means - s_r.mean()) ** 2).sum())
        k_g = len(counts)
        n_eff_g = (len(s_r) - float((counts ** 2).sum()) / len(s_r)) / max(1, k_g - 1)
        sigma2_u = max((between_ss / max(1, k_g - 1) - sigma2_e) / max(n_eff_g, 1.0), 1e-4)
        lam1 = max(min_lambda, sigma2_e / sigma2_u)

        u_con_map = {k: float((counts[k] * means[k]) / (counts[k] + lam1)) for k in counts.index}
        u_con_vec = np.array([u_con_map.get(c, 0.0) for c in con_tr], dtype=float)

        # Level-2 static EB for contractor x purchase_type
        r2 = pd.Series(resid_fixed - u_con_vec)
        grp2 = r2.groupby(cp_tr)
        cnt2 = grp2.count()
        m2 = grp2.mean()
        lam2 = max(min_lambda * 2.0, lam1 * 1.5)
        u_cp_map = {k: float((cnt2[k] * m2[k]) / (cnt2[k] + lam2)) for k in cnt2.index}
        u_cp_vec = np.array([u_cp_map.get(cp, 0.0) for cp in cp_tr], dtype=float)

    pred_log = (
        fixed.predict(X2)
        + np.array([u_con_map.get(c, 0.0) for c in con_te], dtype=float)
        + np.array([u_cp_map.get(cp, 0.0) for cp in cp_te], dtype=float)
    )
    return np.exp(np.clip(pred_log, math.log(0.15), math.log(150.0)))


# =================================================================================================
# 4. Random Forest (Bagged Ensemble with OOF-Smoothed Target Encoding for High-Card Categoricals)
# =================================================================================================

def fit_predict_random_forest(
    X_tr: pd.DataFrame,
    y_tr_log: np.ndarray,
    X_te: pd.DataFrame,
    site_tr: np.ndarray,
    n_estimators: int = 400,
    max_depth: int | None = 18,
    min_samples_leaf: int = 3,
    te_smooth: float = 10.0,
    seed: int = 42,
) -> np.ndarray:
    """Random Forest on log($/W) with GroupKFold out-of-fold smoothed target encoding for high-card cols."""
    high_card = ["contractor", "county_clean", "zip3_clean", "inv_mfr_clean", "mod_mfr_clean", "solicitation_clean"]
    low_card = [c for c in ALL_CAT_COLS if c not in high_card]

    X1 = X_tr[ALL_NUM_COLS].copy()
    X2 = X_te[ALL_NUM_COLS].copy()
    global_mean = float(np.mean(y_tr_log))

    gkf = GroupKFold(n_splits=5)
    for col in high_card:
        tr_vals = X_tr[col].astype(str).to_numpy()
        te_vals = X_te[col].astype(str).to_numpy()
        oof_enc = np.full(len(X_tr), global_mean, dtype=float)
        for tr_i, va_i in gkf.split(X_tr, y_tr_log, groups=site_tr):
            s = pd.Series(y_tr_log[tr_i]).groupby(tr_vals[tr_i]).agg(["count", "mean"])
            enc_map = ((s["count"] * s["mean"] + te_smooth * global_mean) / (s["count"] + te_smooth)).to_dict()
            oof_enc[va_i] = [enc_map.get(v, global_mean) for v in tr_vals[va_i]]
        s_full = pd.Series(y_tr_log).groupby(tr_vals).agg(["count", "mean"])
        full_map = ((s_full["count"] * s_full["mean"] + te_smooth * global_mean) / (s_full["count"] + te_smooth)).to_dict()
        X1[f"te_{col}"] = oof_enc
        X2[f"te_{col}"] = [full_map.get(v, global_mean) for v in te_vals]

    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    ohe_tr = ohe.fit_transform(X_tr[low_card].astype(str))
    ohe_te = ohe.transform(X_te[low_card].astype(str))
    imp = SimpleImputer(strategy="median")
    M1 = np.hstack([imp.fit_transform(X1), ohe_tr])
    M2 = np.hstack([imp.transform(X2), ohe_te])

    rf = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=0.5,
        n_jobs=-1,
        random_state=seed,
    )
    rf.fit(M1, y_tr_log)
    return np.exp(np.clip(rf.predict(M2), math.log(0.15), math.log(150.0)))


# =================================================================================================
# 5. Quantile / L1 Histogram Gradient Boosting (sklearn HistGradientBoostingRegressor)
# =================================================================================================

def fit_predict_quantile_gbr(
    X_tr: pd.DataFrame,
    y_tr_log: np.ndarray,
    X_te: pd.DataFrame,
    site_tr: np.ndarray,
    learning_rate: float = 0.04,
    max_leaf_nodes: int = 31,
    min_samples_leaf: int = 20,
    l2_regularization: float = 1.0,
    te_smooth: float = 10.0,
    max_iter: int = 500,
    seed: int = 42,
) -> np.ndarray:
    """L1 Median Histogram Gradient Boosting with native scope categoricals + GroupKFold OOF contractor encoding."""
    X1 = X_tr[ALL_NUM_COLS + SCOPE_CAT_COLS].copy()
    X2 = X_te[ALL_NUM_COLS + SCOPE_CAT_COLS].copy()
    global_mean = float(np.mean(y_tr_log))
    gkf = GroupKFold(n_splits=5)
    tr_c = X_tr["contractor"].astype(str).to_numpy()
    te_c = X_te["contractor"].astype(str).to_numpy()
    oof_c = np.full(len(X_tr), global_mean, dtype=float)
    for tr_i, va_i in gkf.split(X_tr, y_tr_log, groups=site_tr):
        s = pd.Series(y_tr_log[tr_i]).groupby(tr_c[tr_i]).agg(["count", "mean"])
        mp = ((s["count"] * s["mean"] + te_smooth * global_mean) / (s["count"] + te_smooth)).to_dict()
        oof_c[va_i] = [mp.get(v, global_mean) for v in tr_c[va_i]]
    s_full = pd.Series(y_tr_log).groupby(tr_c).agg(["count", "mean"])
    full_mp = ((s_full["count"] * s_full["mean"] + te_smooth * global_mean) / (s_full["count"] + te_smooth)).to_dict()
    X1["te_contractor"] = oof_c
    X2["te_contractor"] = [full_mp.get(v, global_mean) for v in te_c]
    X1, X2 = _prep_categorical_df(X1, X2, SCOPE_CAT_COLS)

    model = HistGradientBoostingRegressor(
        loss="absolute_error",
        learning_rate=learning_rate,
        max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=min_samples_leaf,
        l2_regularization=l2_regularization,
        max_iter=max_iter,
        categorical_features="from_dtype",
        early_stopping=True,
        validation_fraction=0.12,
        n_iter_no_change=25,
        random_state=seed,
    )
    model.fit(X1, y_tr_log)
    return np.exp(np.clip(model.predict(X2), math.log(0.15), math.log(150.0)))


# =================================================================================================
# 6. LightGBM (L1 Leaf-Wise GBDT with Native Fisher Categorical Partitioning)
# =================================================================================================

def fit_predict_lightgbm(
    X_tr: pd.DataFrame,
    y_tr_log: np.ndarray,
    X_te: pd.DataFrame,
    params: dict[str, Any],
    seed: int = 42,
) -> np.ndarray:
    cols = ALL_NUM_COLS + ALL_CAT_COLS
    X1, X2 = _prep_categorical_df(X_tr[cols], X_te[cols], ALL_CAT_COLS)
    model = lgb.LGBMRegressor(
        objective="regression_l1",
        n_estimators=params.get("n_estimators", 800),
        learning_rate=params.get("learning_rate", 0.03),
        num_leaves=params.get("num_leaves", 31),
        min_child_samples=params.get("min_child_samples", 20),
        subsample=params.get("subsample", 0.8),
        subsample_freq=1,
        colsample_bytree=params.get("colsample_bytree", 0.8),
        reg_alpha=params.get("reg_alpha", 0.5),
        reg_lambda=params.get("reg_lambda", 2.0),
        cat_smooth=params.get("cat_smooth", 15.0),
        cat_l2=params.get("cat_l2", 10.0),
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(X1, y_tr_log)
    return np.exp(np.clip(model.predict(X2), math.log(0.15), math.log(150.0)))


# =================================================================================================
# 7. XGBoost (L1 Depth-Wise GBDT with Native Optimal Categorical Partitioning)
# =================================================================================================

def fit_predict_xgboost(
    X_tr: pd.DataFrame,
    y_tr_log: np.ndarray,
    X_te: pd.DataFrame,
    params: dict[str, Any],
    seed: int = 42,
) -> np.ndarray:
    cols = ALL_NUM_COLS + ALL_CAT_COLS
    X1, X2 = _prep_categorical_df(X_tr[cols], X_te[cols], ALL_CAT_COLS)
    model = xgb.XGBRegressor(
        objective="reg:absoluteerror",
        tree_method="hist",
        enable_categorical=True,
        n_estimators=params.get("n_estimators", 800),
        learning_rate=params.get("learning_rate", 0.03),
        max_depth=params.get("max_depth", 6),
        min_child_weight=params.get("min_child_weight", 10.0),
        subsample=params.get("subsample", 0.8),
        colsample_bytree=params.get("colsample_bytree", 0.8),
        reg_alpha=params.get("reg_alpha", 0.5),
        reg_lambda=params.get("reg_lambda", 5.0),
        max_cat_to_onehot=params.get("max_cat_to_onehot", 4),
        max_cat_threshold=params.get("max_cat_threshold", 64),
        random_state=seed,
        n_jobs=-1,
        verbosity=0,
    )
    model.fit(X1, y_tr_log)
    return np.exp(np.clip(model.predict(X2), math.log(0.15), math.log(150.0)))


# =================================================================================================
# 8. CatBoost (L1 Oblivious Trees with Native Ordered Target Statistics)
# =================================================================================================

def fit_predict_catboost(
    X_tr: pd.DataFrame,
    y_tr_log: np.ndarray,
    X_te: pd.DataFrame,
    params: dict[str, Any],
    seed: int = 42,
) -> np.ndarray:
    cols = ALL_NUM_COLS + ALL_CAT_COLS
    X1 = X_tr[cols].copy()
    X2 = X_te[cols].copy()
    for c in ALL_CAT_COLS:
        X1[c] = X1[c].astype(str).fillna("MISSING")
        X2[c] = X2[c].astype(str).fillna("MISSING")
    model = CatBoostRegressor(
        loss_function="MAE",
        iterations=params.get("iterations", 1200),
        learning_rate=params.get("learning_rate", 0.04),
        depth=params.get("depth", 6),
        l2_leaf_reg=params.get("l2_leaf_reg", 5.0),
        one_hot_max_size=params.get("one_hot_max_size", 10),
        random_seed=seed,
        thread_count=-1,
        verbose=False,
    )
    model.fit(X1, y_tr_log, cat_features=ALL_CAT_COLS)
    return np.exp(np.clip(model.predict(X2), math.log(0.15), math.log(150.0)))


# =================================================================================================
# 9. PROPOSED METHOD: TD-HCB (Time-Decayed Hierarchical Contractor-Aware Benchmarking)
# =================================================================================================

@dataclass
class TDHCBConfig:
    """Explicit configuration for TD-HCB supporting clean decoupled ablations."""
    # Stage 1 structural scope backbone ('lgbm', 'catboost', or 'ridge')
    backbone: str = "lgbm"
    s1_n_estimators: int = 600
    s1_learning_rate: float = 0.03
    s1_num_leaves: int = 31
    s1_min_child_samples: int = 20
    s1_reg_lambda: float = 3.0
    s1_cat_smooth: float = 20.0
    # TD-EB hierarchical contractor-residual filter parameters
    use_contractor_filter: bool = True
    use_orthogonal_residuals: bool = True   # False -> naive raw target residuals (ablation!)
    use_time_decay: bool = True             # False -> infinite half-life static EB (ablation!)
    use_level2_interactions: bool = True    # False -> Level-1 contractor only (ablation!)
    use_stage2_interaction: bool = True     # False -> additive Stage1 + TD-EB only (ablation!)
    half_life_years: float = 1.5
    fast_half_life_years: float = 0.5
    lambda1: float = 2.5                    # Level-1 EB shrinkage strength
    lambda2: float = 3.5                    # Level-2 nested interaction shrinkage strength
    lambda_equip: float = 10.0              # Secondary equipment/county drift EB shrinkage
    resid_clip: float = 1.2                 # Winsorization bound on historical log-residuals
    causal_mode: str = "app_dt"             # 'app_dt' (strictly inst_dt < min(app_dt_i, T_cut))
    # Stage 2 residual-coupled booster parameters
    s2_n_estimators: int = 350
    s2_learning_rate: float = 0.025
    s2_num_leaves: int = 15
    s2_min_child_samples: int = 25
    s2_reg_lambda: float = 8.0
    s2_reg_alpha: float = 1.0
    s2_colsample: float = 0.75
    s2_subsample: float = 0.8
    anchor_weight: float = 1.0              # Weight on Level-1/2 hierarchical anchor before Stage 2 residual


def _build_tdeb_index(
    df: pd.DataFrame,
    resid: np.ndarray,
    resid_clip: float,
) -> dict[str, Any]:
    """Pre-index sorted completed training residuals by contractor, level-2 strata, and equipment."""
    inst_days = (pd.to_datetime(df["inst_dt"]) - EPOCH_ORIGIN).dt.days.to_numpy(dtype=float)
    order = np.argsort(inst_days)
    inst_days = inst_days[order]
    r_clip = np.clip(resid[order], -resid_clip, resid_clip)
    sites = df["site_day_key"].astype(str).to_numpy()[order]
    cons = df["contractor"].fillna("MISSING").astype(str).to_numpy()[order]
    purch = df["purchase_type"].fillna("MISSING").astype(str).to_numpy()[order]
    prog = df["program_type"].fillna("MISSING").astype(str).to_numpy()[order]
    util = df["electric_utility"].fillna("MISSING").astype(str).to_numpy()[order]
    mod_mfr = df["pv_module_manufacturer"].fillna("MISSING").astype(str).to_numpy()[order]
    inv_mfr = df["inverter_manufacturer"].fillna("MISSING").astype(str).to_numpy()[order]
    county = df["county"].fillna("MISSING").astype(str).to_numpy()[order]

    def _group_index(keys: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        idx: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        # Fast grouping via pandas factorize / argsort
        u_order = np.argsort(keys, kind="mergesort")
        s_keys = keys[u_order]
        splits = np.flatnonzero(s_keys[1:] != s_keys[:-1]) + 1
        starts = np.concatenate([[0], splits])
        ends = np.concatenate([splits, [len(keys)]])
        for st, en in zip(starts, ends):
            sl = u_order[st:en]
            # sl is already sorted by inst_days due to mergesort!
            idx[s_keys[st]] = (inst_days[sl], r_clip[sl], sites[sl])
        return idx

    cp_keys = np.array([f"{c}|{p}" for c, p in zip(cons, purch)], dtype=object)
    cg_keys = np.array([f"{c}|{g}" for c, g in zip(cons, prog)], dtype=object)
    cu_keys = np.array([f"{c}|{u}" for c, u in zip(cons, util)], dtype=object)

    return {
        "cutoff_days": float(inst_days[-1]),
        "global_var": float(np.var(r_clip)),
        "con": _group_index(cons),
        "cp": _group_index(cp_keys),
        "cg": _group_index(cg_keys),
        "cu": _group_index(cu_keys),
        "mod": _group_index(mod_mfr),
        "inv": _group_index(inv_mfr),
        "cty": _group_index(county),
    }


def _query_tdeb_features(
    df: pd.DataFrame,
    idx: dict[str, Any],
    cfg: TDHCBConfig,
) -> pd.DataFrame:
    """Compute strictly causal Time-Decayed Hierarchical Empirical-Bayes posteriors for each row."""
    n = len(df)
    app_days = (pd.to_datetime(df["app_dt"]) - EPOCH_ORIGIN).dt.days.to_numpy(dtype=float)
    # Strictly causal cutoff: min(app_dt_i, train_cutoff + 0.5)
    t_cuts = np.minimum(app_days, idx["cutoff_days"] + 0.5)

    sites = df["site_day_key"].astype(str).to_numpy()
    cons = df["contractor"].fillna("MISSING").astype(str).to_numpy()
    purch = df["purchase_type"].fillna("MISSING").astype(str).to_numpy()
    prog = df["program_type"].fillna("MISSING").astype(str).to_numpy()
    util = df["electric_utility"].fillna("MISSING").astype(str).to_numpy()
    mod_mfr = df["pv_module_manufacturer"].fillna("MISSING").astype(str).to_numpy()
    inv_mfr = df["inverter_manufacturer"].fillna("MISSING").astype(str).to_numpy()
    county = df["county"].fillna("MISSING").astype(str).to_numpy()

    hl_days = cfg.half_life_years * 365.25 if cfg.use_time_decay else 1e9
    fast_hl_days = cfg.fast_half_life_years * 365.25 if cfg.use_time_decay else 1e9
    lam1 = cfg.lambda1
    lam2 = cfg.lambda2
    lam_eq = cfg.lambda_equip
    g_var = max(idx["global_var"], 0.04)

    u_c_mean = np.zeros(n, dtype=float)
    u_c_med = np.zeros(n, dtype=float)
    u_c_fast = np.zeros(n, dtype=float)
    u_c_drift = np.zeros(n, dtype=float)
    u_c_std = np.full(n, math.sqrt(g_var), dtype=float)
    n_eff_c = np.zeros(n, dtype=float)
    u_cp = np.zeros(n, dtype=float)
    u_cg = np.zeros(n, dtype=float)
    u_cu = np.zeros(n, dtype=float)
    n_eff_cp = np.zeros(n, dtype=float)
    u_hier_anchor = np.zeros(n, dtype=float)
    u_mod = np.zeros(n, dtype=float)
    u_inv = np.zeros(n, dtype=float)
    u_cty = np.zeros(n, dtype=float)

    def _eval_group(
        store: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
        key: str,
        tc: float,
        si: str,
        hl: float,
        prior: float,
        lam: float,
    ) -> tuple[float, float, float, float]:
        """Returns (eb_mean, shrunk_w_median, n_eff, shrunk_std)."""
        entry = store.get(key)
        if entry is None:
            return prior, prior, 0.0, math.sqrt(g_var)
        d_arr, r_arr, s_arr = entry
        end = int(np.searchsorted(d_arr, tc, side="left"))
        if end == 0:
            return prior, prior, 0.0, math.sqrt(g_var)
        d = d_arr[:end]
        r = r_arr[:end]
        s = s_arr[:end]
        m = s != si
        if not m.any():
            return prior, prior, 0.0, math.sqrt(g_var)
        d = d[m]
        r = r[m]
        age = np.maximum(0.0, tc - d)
        w = np.exp(-math.log(2.0) * age / hl) if hl < 1e8 else np.ones_like(age)
        ne = float(w.sum())
        if ne <= 1e-12:
            return prior, prior, 0.0, math.sqrt(g_var)
        w_sum_r = float(np.dot(w, r))
        eb_m = (w_sum_r + lam * prior) / (ne + lam)
        w_med = _weighted_median(r, w)
        eb_med = (ne * w_med + lam * prior) / (ne + lam)
        # Shrunk weighted std (conjugate prior strength = 4)
        w_mean_raw = w_sum_r / ne
        w_var = float(np.dot(w, (r - w_mean_raw) ** 2))
        post_std = math.sqrt((w_var + 4.0 * g_var) / (ne + 4.0))
        return eb_m, eb_med, ne, post_std

    for i in range(n):
        tc = t_cuts[i]
        si = sites[i]

        if cfg.use_contractor_filter:
            m1, med1, ne1, sd1 = _eval_group(idx["con"], cons[i], tc, si, hl_days, 0.0, lam1)
            mf, _, _, _ = _eval_group(idx["con"], cons[i], tc, si, fast_hl_days, m1, lam1 * 0.8)
            u_c_mean[i] = m1
            u_c_med[i] = med1
            u_c_fast[i] = mf
            u_c_drift[i] = mf - m1
            u_c_std[i] = sd1
            n_eff_c[i] = ne1

            if cfg.use_level2_interactions:
                v_cp, _, ne_cp, _ = _eval_group(idx["cp"], f"{cons[i]}|{purch[i]}", tc, si, hl_days, m1, lam2)
                v_cg, _, ne_cg, _ = _eval_group(idx["cg"], f"{cons[i]}|{prog[i]}", tc, si, hl_days, m1, lam2)
                v_cu, _, ne_cu, _ = _eval_group(idx["cu"], f"{cons[i]}|{util[i]}", tc, si, hl_days, m1, lam2)
                u_cp[i] = v_cp
                u_cg[i] = v_cg
                u_cu[i] = v_cu
                n_eff_cp[i] = ne_cp
                # Precision-weighted hierarchical anchor combining Level-1 median/mean & Level-2 regime refinements
                base_l1 = 0.5 * m1 + 0.5 * med1
                w_l2 = ne_cp / (ne_cp + lam2)
                u_hier_anchor[i] = (1.0 - 0.5 * w_l2) * base_l1 + (0.5 * w_l2) * v_cp
            else:
                u_cp[i] = m1
                u_cg[i] = m1
                u_cu[i] = m1
                u_hier_anchor[i] = 0.5 * m1 + 0.5 * med1

        # Secondary time-decayed residual drift for equipment & county
        u_mod[i], _, _, _ = _eval_group(idx["mod"], mod_mfr[i], tc, si, hl_days * 1.5, 0.0, lam_eq)
        u_inv[i], _, _, _ = _eval_group(idx["inv"], inv_mfr[i], tc, si, hl_days * 1.5, 0.0, lam_eq)
        u_cty[i], _, _, _ = _eval_group(idx["cty"], county[i], tc, si, hl_days * 1.5, 0.0, lam_eq)

    return pd.DataFrame({
        "tdeb_u_c_mean": u_c_mean,
        "tdeb_u_c_med": u_c_med,
        "tdeb_u_c_fast": u_c_fast,
        "tdeb_u_c_drift": u_c_drift,
        "tdeb_u_c_std": u_c_std,
        "tdeb_log_neff_c": np.log1p(n_eff_c),
        "tdeb_u_cp": u_cp,
        "tdeb_u_cg": u_cg,
        "tdeb_u_cu": u_cu,
        "tdeb_log_neff_cp": np.log1p(n_eff_cp),
        "tdeb_u_anchor": u_hier_anchor,
        "tdeb_u_mod": u_mod,
        "tdeb_u_inv": u_inv,
        "tdeb_u_cty": u_cty,
    }, index=df.index)


def _fit_stage1_scope_learner(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    cfg: TDHCBConfig,
    seed: int,
) -> np.ndarray:
    """Fit contractor-agnostic Stage-1 structural scope baseline f_scope(X_scope)."""
    cols = SCOPE_NUM_COLS + SCOPE_CAT_COLS
    if cfg.backbone == "lgbm":
        X1, X2 = _prep_categorical_df(X_tr[cols], X_va[cols], SCOPE_CAT_COLS)
        m = lgb.LGBMRegressor(
            objective="regression_l1",
            n_estimators=cfg.s1_n_estimators,
            learning_rate=cfg.s1_learning_rate,
            num_leaves=cfg.s1_num_leaves,
            min_child_samples=cfg.s1_min_child_samples,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=cfg.s1_reg_lambda,
            cat_smooth=cfg.s1_cat_smooth,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
        m.fit(X1, y_tr)
        return m.predict(X2)
    elif cfg.backbone == "catboost":
        X1 = X_tr[cols].copy()
        X2 = X_va[cols].copy()
        for c in SCOPE_CAT_COLS:
            X1[c] = X1[c].astype(str).fillna("MISSING")
            X2[c] = X2[c].astype(str).fillna("MISSING")
        m = CatBoostRegressor(
            loss_function="MAE",
            iterations=900,
            learning_rate=0.04,
            depth=6,
            l2_leaf_reg=6.0,
            random_seed=seed,
            thread_count=-1,
            verbose=False,
        )
        m.fit(X1, y_tr, cat_features=SCOPE_CAT_COLS)
        return m.predict(X2)
    elif cfg.backbone == "ridge":
        spline_cols = ["log_kw", "log_kw_per_inv", "w_per_mod", "specific_yield", "app_year_float", "log_dist_nyc_km"]
        other_num = [c for c in SCOPE_NUM_COLS if c not in spline_cols and c != "log_kw_sq"]
        pre = ColumnTransformer([
            ("spline", Pipeline([("imp", SimpleImputer(strategy="median")),
                                 ("sp", SplineTransformer(n_knots=6, degree=3, include_bias=False)),
                                 ("sc", StandardScaler())]), spline_cols),
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), other_num),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=2), SCOPE_CAT_COLS),
        ])
        M1 = pre.fit_transform(X_tr[cols])
        M2 = pre.transform(X_va[cols])
        m = HuberRegressor(alpha=20.0, epsilon=1.35, max_iter=400)
        m.fit(M1, y_tr)
        return m.predict(M2)
    else:
        raise ValueError(f"Unknown backbone: {cfg.backbone}")


def fit_predict_td_hcb(
    train_df: pd.DataFrame,
    X_tr: pd.DataFrame,
    y_tr_log: np.ndarray,
    test_df: pd.DataFrame,
    X_te: pd.DataFrame,
    cfg: TDHCBConfig,
    seed: int = 42,
    return_components: bool = False,
) -> np.ndarray | dict[str, Any]:
    """Fit and predict TD-HCB strictly on (train_df, X_tr) and score (test_df, X_te)."""
    site_tr = train_df["site_day_key"].astype(str).to_numpy()

    # Step 1: Cross-fitted out-of-fold Stage-1 structural scope baseline (grouped by site_day_key)
    gkf = GroupKFold(n_splits=5)
    f_scope_oof = np.empty(len(train_df), dtype=float)
    for tr_i, va_i in gkf.split(X_tr, y_tr_log, groups=site_tr):
        f_scope_oof[va_i] = _fit_stage1_scope_learner(
            X_tr.iloc[tr_i], y_tr_log[tr_i], X_tr.iloc[va_i], cfg, seed=seed
        )
    f_scope_te = _fit_stage1_scope_learner(X_tr, y_tr_log, X_te, cfg, seed=seed)

    # Step 2: Build strictly causal Time-Decayed Hierarchical Empirical-Bayes filter
    if cfg.use_orthogonal_residuals:
        hist_resid = y_tr_log - f_scope_oof
    else:
        # Ablation: naive residuals relative to causal market baseline instead of Stage-1 scope model
        hist_resid = y_tr_log - X_tr["mkt_pt_1y"].to_numpy(dtype=float)

    tdeb_idx = _build_tdeb_index(train_df, hist_resid, resid_clip=cfg.resid_clip)
    F_tr = _query_tdeb_features(train_df, tdeb_idx, cfg)
    F_te = _query_tdeb_features(test_df, tdeb_idx, cfg)

    anchor_tr = f_scope_oof + cfg.anchor_weight * F_tr["tdeb_u_anchor"].to_numpy(dtype=float)
    anchor_te = f_scope_te + cfg.anchor_weight * F_te["tdeb_u_anchor"].to_numpy(dtype=float)

    if not cfg.use_stage2_interaction:
        pred_log_te = np.clip(anchor_te, math.log(0.15), math.log(150.0))
        pred_uc_te = np.exp(pred_log_te)
        if return_components:
            return {
                "pred_uc": pred_uc_te,
                "pred_log": pred_log_te,
                "market_fair_uc": np.exp(f_scope_te),
                "f_scope_te": f_scope_te,
                "f_scope_oof": f_scope_oof,
                "tdeb_tr": F_tr,
                "tdeb_te": F_te,
                "anchor_tr": anchor_tr,
                "anchor_te": anchor_te,
                "pred_log_oof": anchor_tr,
            }
        return pred_uc_te

    # Step 3: Stage-2 Residual-Coupled Regularized Interaction Booster (same single backbone!)
    # Train strictly on residual target (y_tr_log - anchor_tr) with strong regularization
    # Only pass compact scope covariates + TD-EB hierarchical posterior features
    s2_base_cols = [
        "log_kw", "log_kw_per_inv", "is_microinverter", "w_per_mod", "specific_yield",
        "is_cdg", "has_cesir", "flag_canopy", "flag_brownfield", "flag_prevailing_wage",
        "flag_multifamily", "n_scope_adders", "log_dist_nyc_km", "is_nyc",
        "app_year_float", "mkt_pt_1y", "mkt_pt_trend",
        "con_log_prior_n", "con_log_prior_n_2y", "con_prior_log_kw_diff", "con_log_recency_days",
    ]
    s2_cat_cols = ["program_type", "electric_utility", "purchase_type", "capacity_tier"]

    S2_tr = pd.concat([X_tr[s2_base_cols + s2_cat_cols], F_tr], axis=1)
    S2_te = pd.concat([X_te[s2_base_cols + s2_cat_cols], F_te], axis=1)
    S2_tr["f_scope_pred"] = f_scope_oof
    S2_te["f_scope_pred"] = f_scope_te
    S2_tr_c, S2_te_c = _prep_categorical_df(S2_tr, S2_te, s2_cat_cols)

    resid_target_tr = y_tr_log - anchor_tr

    # Cross-fit Stage 2 on train to also obtain leak-free OOF residual predictions for conformal calibration!
    s2_oof_delta = np.zeros(len(train_df), dtype=float)
    if return_components:
        for tr_i, va_i in gkf.split(S2_tr_c, resid_target_tr, groups=site_tr):
            m_cv = lgb.LGBMRegressor(
                objective="regression_l1",
                n_estimators=cfg.s2_n_estimators,
                learning_rate=cfg.s2_learning_rate,
                num_leaves=cfg.s2_num_leaves,
                min_child_samples=cfg.s2_min_child_samples,
                subsample=cfg.s2_subsample,
                subsample_freq=1,
                colsample_bytree=cfg.s2_colsample,
                reg_alpha=cfg.s2_reg_alpha,
                reg_lambda=cfg.s2_reg_lambda,
                random_state=seed,
                n_jobs=-1,
                verbose=-1,
            )
            m_cv.fit(S2_tr_c.iloc[tr_i], resid_target_tr[tr_i])
            s2_oof_delta[va_i] = m_cv.predict(S2_tr_c.iloc[va_i])

    m_s2 = lgb.LGBMRegressor(
        objective="regression_l1",
        n_estimators=cfg.s2_n_estimators,
        learning_rate=cfg.s2_learning_rate,
        num_leaves=cfg.s2_num_leaves,
        min_child_samples=cfg.s2_min_child_samples,
        subsample=cfg.s2_subsample,
        subsample_freq=1,
        colsample_bytree=cfg.s2_colsample,
        reg_alpha=cfg.s2_reg_alpha,
        reg_lambda=cfg.s2_reg_lambda,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    m_s2.fit(S2_tr_c, resid_target_tr)
    delta_te = m_s2.predict(S2_te_c)

    pred_log_te = np.clip(anchor_te + delta_te, math.log(0.15), math.log(150.0))
    pred_uc_te = np.exp(pred_log_te)

    if return_components:
        return {
            "pred_uc": pred_uc_te,
            "pred_log": pred_log_te,
            "market_fair_uc": np.exp(f_scope_te),
            "f_scope_te": f_scope_te,
            "f_scope_oof": f_scope_oof,
            "tdeb_tr": F_tr,
            "tdeb_te": F_te,
            "anchor_tr": anchor_tr,
            "anchor_te": anchor_te,
            "delta_te": delta_te,
            "pred_log_oof": anchor_tr + s2_oof_delta,
            "s2_model": m_s2,
            "s2_features": list(S2_te_c.columns),
        }
    return pred_uc_te


# =================================================================================================
# Metrics Helpers
# =================================================================================================

def compute_project_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, np.ndarray]:
    """Compute per-project score vectors for all study_plan metrics."""
    y_p = np.maximum(y_pred, 1e-4)
    abs_err = np.abs(y_true - y_p)
    log_ae = np.abs(np.log(y_true) - np.log(y_p))
    ape_pct = 100.0 * abs_err / y_true
    diff = y_true - y_p
    asym = np.maximum(0.70 * diff, -0.30 * diff)
    within15 = (abs_err / y_true <= 0.15).astype(float)
    return {
        "mae_usd_per_w": abs_err,
        "log_ae": log_ae,
        "ape_pct": ape_pct,
        "asym_overbid_loss": asym,
        "within_15pct": within15,
    }


def summarize_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    m = compute_project_metrics(y_true, y_pred)
    return {
        "mae_usd_per_w": float(np.mean(m["mae_usd_per_w"])),
        "mdae_usd_per_w": float(np.median(m["mae_usd_per_w"])),
        "rmse_usd_per_w": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
        "log_ae": float(np.mean(m["log_ae"])),
        "ape_pct": float(np.mean(m["ape_pct"])),
        "mdape_pct": float(np.median(m["ape_pct"])),
        "asym_overbid_loss": float(np.mean(m["asym_overbid_loss"])),
        "within_15pct": float(np.mean(m["within_15pct"])),
        "r2_log": float(1.0 - np.sum((np.log(y_true) - np.log(np.maximum(y_pred, 1e-4))) ** 2) / np.sum((np.log(y_true) - np.mean(np.log(y_true))) ** 2)),
    }
