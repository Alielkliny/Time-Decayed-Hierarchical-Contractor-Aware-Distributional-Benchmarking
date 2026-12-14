#!/usr/bin/env python3
"""Forensic screening of the NYSERDA NY-Sun Non-Residential Solar EPC dataset (3x8r-34rs).

Reads cached data/raw_ny_sun_nonres.parquet if present (or downloads via Socrata API),
and produces results/screening_report.json plus a clean console audit covering:
  - Row counts, duplicates, missingness (Complete vs Pipeline)
  - Potential leakage checks (incentive/cost ratio, CESIR in Pipeline vs Complete)
  - Right-censoring audit (Complete vs Pipeline by application year)
  - Distribution & outlier audit of $/W DC, kW DC, project_cost, duration_days
  - Contractor concentration, repeat rate, and chronological overlap across years
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(str(Path(__file__).resolve().parents[1]))
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
RAW_PARQUET = DATA_DIR / "raw_ny_sun_nonres.parquet"


def main() -> int:
    df = pd.read_parquet(RAW_PARQUET)
    print(f"Loaded {len(df):,} rows x {df.shape[1]} columns from {RAW_PARQUET}")

    # Parse numeric columns
    num_fields = [
        "project_cost",
        "total_nyserda_incentive",
        "affordable_solar_residential_adder",
        "affordable_multifamily_housing_incentive",
        "community_adder",
        "inclusive_community_solar_adder",
        "expanded_solar_for_all_adder",
        "statewide_solar_for_all_adder",
        "brownfield_landfill_adder",
        "canopy_adder",
        "floating_solar_adder",
        "prevailing_wage_adder",
        "totalnameplatekwdc",
        "expected_kwh_annual_production",
        "inverter_quantity",
        "pv_module_quantity",
        "latitude",
        "longitude",
    ]
    for c in num_fields:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["app_dt"] = pd.to_datetime(df["date_application_received"], errors="coerce")
    df["inst_dt"] = pd.to_datetime(df["date_install"], errors="coerce")
    df["app_year"] = df["app_dt"].dt.year
    df["inst_year"] = df["inst_dt"].dt.year

    df["unit_cost_w"] = np.where(
        (df["project_cost"] > 0) & (df["totalnameplatekwdc"] > 0),
        df["project_cost"] / (df["totalnameplatekwdc"] * 1000.0),
        np.nan,
    )
    df["duration_days"] = (df["inst_dt"] - df["app_dt"]).dt.days
    df["incentive_per_w"] = np.where(
        (df["total_nyserda_incentive"] >= 0) & (df["totalnameplatekwdc"] > 0),
        df["total_nyserda_incentive"] / (df["totalnameplatekwdc"] * 1000.0),
        np.nan,
    )
    df["incentive_cost_ratio"] = np.where(
        (df["project_cost"] > 0) & (df["total_nyserda_incentive"] >= 0),
        df["total_nyserda_incentive"] / df["project_cost"],
        np.nan,
    )
    df["specific_yield"] = np.where(
        (df["expected_kwh_annual_production"] > 0) & (df["totalnameplatekwdc"] > 0),
        df["expected_kwh_annual_production"] / df["totalnameplatekwdc"],
        np.nan,
    )

    comp = df[df["project_status"] == "Complete"].copy()
    pipe = df[df["project_status"] == "Pipeline"].copy()

    # 1. Duplicate audit
    dup_proj_all = int(df["project_number"].duplicated().sum())
    dup_proj_comp = int(comp["project_number"].duplicated().sum())
    dup_exact_all = int(df.duplicated().sum())
    # Near-duplicate check: same street_address + totalnameplatekwdc + date_application_received + project_cost
    near_dup_cols = ["street_address", "zip_code", "totalnameplatekwdc", "date_application_received", "project_cost"]
    near_dup_comp = int(comp.duplicated(subset=near_dup_cols, keep=False).sum())

    # 2. Right-censoring check by application year
    censor_table = []
    for yr in sorted(df["app_year"].dropna().unique()):
        sub = df[df["app_year"] == yr]
        n_c = int((sub["project_status"] == "Complete").sum())
        n_p = int((sub["project_status"] == "Pipeline").sum())
        sub_c = sub[sub["project_status"] == "Complete"]
        censor_table.append({
            "app_year": int(yr),
            "complete": n_c,
            "pipeline": n_p,
            "total": n_c + n_p,
            "complete_pct": round(100.0 * n_c / (n_c + n_p), 2) if (n_c + n_p) else 0.0,
            "median_kw_complete": round(float(sub_c["totalnameplatekwdc"].median()), 2) if n_c else None,
            "median_uc_complete": round(float(sub_c["unit_cost_w"].median()), 3) if (n_c and int(yr) <= 2023) else None,
            "median_dur_complete": round(float(sub_c["duration_days"].median()), 1) if (n_c and int(yr) <= 2023) else None,
        })

    # 3. Completed by install year (outcome summaries strictly masked for >= 2024 to prevent test peeking)
    install_table = []
    for yr in sorted(comp["inst_year"].dropna().unique()):
        sub = comp[comp["inst_year"] == yr]
        uc = sub["unit_cost_w"].dropna()
        dur = sub["duration_days"].dropna()
        is_pre = int(yr) <= 2023
        install_table.append({
            "inst_year": int(yr),
            "n_total": int(len(sub)),
            "n_valid_uc": int(len(uc)),
            "n_with_contractor": int(sub["contractor"].notna().sum()),
            "n_unique_contractors": int(sub["contractor"].nunique(dropna=True)),
            "median_kw": round(float(sub["totalnameplatekwdc"].median()), 2),
            "median_uc": round(float(uc.median()), 3) if (len(uc) and is_pre) else None,
            "mean_uc": round(float(uc.mean()), 3) if (len(uc) and is_pre) else None,
            "iqr_uc": round(float(uc.quantile(0.75) - uc.quantile(0.25)), 3) if (len(uc) and is_pre) else None,
            "median_dur": round(float(dur.median()), 1) if (len(dur) and is_pre) else None,
            "p90_dur": round(float(dur.quantile(0.90)), 1) if (len(dur) and is_pre) else None,
            "n_cesir": int(sub["cesir_number"].notna().sum()),
            "n_cdg": int((sub["community_distributed_generation"] == "Yes").sum()),
        })

    # 4. Leakage audit strictly on pre-2024 completed projects + covariate missingness on all
    comp_pre = comp[comp["inst_year"] <= 2023].copy()
    ratio = comp_pre["incentive_cost_ratio"].dropna()
    leakage_audit = {
        "evaluated_on": "inst_year <= 2023 only (zero peeking at >=2024 outcomes)",
        "incentive_cost_ratio_p50": float(ratio.median()),
        "incentive_cost_ratio_p95": float(ratio.quantile(0.95)),
        "incentive_cost_ratio_p99": float(ratio.quantile(0.99)),
        "incentive_cost_ratio_max": float(ratio.max()),
        "pct_exact_round_caps": {
            "ratio_0.25_to_0.251": float(((ratio >= 0.249) & (ratio <= 0.251)).mean()),
            "ratio_0.499_to_0.501": float(((ratio >= 0.499) & (ratio <= 0.501)).mean()),
            "ratio_0.699_to_0.701": float(((ratio >= 0.699) & (ratio <= 0.701)).mean()),
            "ratio_ge_0.99": float((ratio >= 0.99).mean()),
        },
        "corr_incentive_per_w_vs_unit_cost_w": float(comp_pre[["incentive_per_w", "unit_cost_w"]].corr().iloc[0, 1]),
        "pipeline_nonnull_rates": {
            "project_cost": float(pipe["project_cost"].notna().mean()),
            "total_nyserda_incentive": float(pipe["total_nyserda_incentive"].notna().mean()),
            "contractor": float(pipe["contractor"].notna().mean()),
            "cesir_number": float(pipe["cesir_number"].notna().mean()),
            "inverter_manufacturer": float(pipe["inverter_manufacturer"].notna().mean()),
            "pv_module_manufacturer": float(pipe["pv_module_manufacturer"].notna().mean()),
            "purchase_type": float(pipe["purchase_type"].notna().mean()),
        },
        "complete_nonnull_rates": {
            "project_cost": float(comp["project_cost"].notna().mean()),
            "total_nyserda_incentive": float(comp["total_nyserda_incentive"].notna().mean()),
            "contractor": float(comp["contractor"].notna().mean()),
            "cesir_number": float(comp["cesir_number"].notna().mean()),
            "inverter_manufacturer": float(comp["inverter_manufacturer"].notna().mean()),
            "pv_module_manufacturer": float(comp["pv_module_manufacturer"].notna().mean()),
            "purchase_type": float(comp["purchase_type"].notna().mean()),
        },
    }

    # 5. Adder prevalence (Complete vs Pipeline)
    adder_cols = [
        "affordable_solar_residential_adder",
        "affordable_multifamily_housing_incentive",
        "community_adder",
        "inclusive_community_solar_adder",
        "expanded_solar_for_all_adder",
        "statewide_solar_for_all_adder",
        "brownfield_landfill_adder",
        "canopy_adder",
        "floating_solar_adder",
        "prevailing_wage_adder",
    ]
    adder_stats = {}
    for ac in adder_cols:
        adder_stats[ac] = {
            "complete_gt0": int((comp[ac] > 0).sum()),
            "pipeline_gt0": int((pipe[ac] > 0).sum()),
            "complete_2022plus_gt0": int((comp[comp["inst_year"] >= 2022][ac] > 0).sum()),
        }

    # 6. Quantiles & anomalies strictly on pre-2024 Complete (plus row-completeness counts on all Complete)
    uc_all = comp_pre["unit_cost_w"].dropna()
    dur_all = comp_pre["duration_days"].dropna()
    anomalies = {
        "complete_total_all_years": int(len(comp)),
        "complete_pre2024_total": int(len(comp_pre)),
        "missing_project_cost_all": int(comp["project_cost"].isna().sum()),
        "zero_or_neg_project_cost_all": int((comp["project_cost"] <= 0).sum()),
        "zero_or_neg_kw_all": int((comp["totalnameplatekwdc"] <= 0).sum()),
        "pre2024_uc_lt_0.5": int((uc_all < 0.5).sum()),
        "pre2024_uc_lt_0.75": int((uc_all < 0.75).sum()),
        "pre2024_uc_gt_15": int((uc_all > 15.0).sum()),
        "pre2024_uc_gt_20": int((uc_all > 20.0).sum()),
        "pre2024_dur_lt_0": int((dur_all < 0).sum()),
        "pre2024_dur_eq_0": int((dur_all == 0).sum()),
        "pre2024_dur_gt_1825": int((dur_all > 1825).sum()),
        "pre2024_dur_gt_2555": int((dur_all > 2555).sum()),
        "pre2024_specific_yield_lt_400": int((comp_pre["specific_yield"] < 400).sum()),
        "pre2024_specific_yield_gt_2000": int((comp_pre["specific_yield"] > 2000).sum()),
    }

    quantiles = {}
    for name, s in [
        ("pre2024_unit_cost_w", uc_all),
        ("pre2024_totalnameplatekwdc", comp_pre["totalnameplatekwdc"].dropna()),
        ("pre2024_project_cost", comp_pre["project_cost"].dropna()),
        ("pre2024_duration_days", dur_all),
        ("pre2024_specific_yield", comp_pre["specific_yield"].dropna()),
    ]:
        qs = [0.001, 0.005, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.995, 0.999]
        quantiles[name] = {
            "n": int(len(s)),
            "min": float(s.min()),
            "max": float(s.max()),
            "mean": float(s.mean()),
            "std": float(s.std()),
            **{f"p{q*100:g}": float(s.quantile(q)) for q in qs},
        }

    # 7. Contractor overlap across chronological windows (recent cohorts 2023-2026 vs prior!)
    overlap_stats = {}
    for cut_year in [2022, 2023, 2024, 2025]:
        prior = comp[(comp["inst_year"] < cut_year) & comp["contractor"].notna()]
        later = comp[(comp["inst_year"] >= cut_year) & comp["contractor"].notna()]
        prior_set = set(prior["contractor"])
        in_prior = later["contractor"].isin(prior_set)
        # Also check strict causal: prior projects installed BEFORE later project's app_dt
        overlap_stats[f"inst_year_ge_{cut_year}"] = {
            "n_later_total": int(len(comp[comp["inst_year"] >= cut_year])),
            "n_later_with_contractor": int(len(later)),
            "pct_rows_seen_contractor": round(100.0 * float(in_prior.mean()), 2) if len(later) else 0.0,
            "n_unique_later_contractors": int(later["contractor"].nunique()),
            "n_seen_contractors": int(len(set(later["contractor"]) & prior_set)),
        }

    # 8. Categorical breakdowns
    cats = {}
    for c in ["program_type", "electric_utility", "purchase_type", "community_distributed_generation",
              "municipality_type", "nys_disadvantaged_community_status",
              "minority_or_women_owned_business_enterprise_mwbe", "solicitation"]:
        if c in comp.columns:
            cats[c] = comp[c].value_counts(dropna=False).head(15).to_dict()

    # 9. Quick check of variance decomposition (contractor vs utility vs program_type vs capacity) on 2015-2023 dev proxy
    dev_proxy = comp[(comp["inst_year"] >= 2015) & (comp["inst_year"] <= 2023) & comp["unit_cost_w"].between(0.5, 15.0)].copy()
    vc_dev = dev_proxy["contractor"].value_counts()
    top_c = vc_dev[vc_dev >= 5].index
    sub_c = dev_proxy[dev_proxy["contractor"].isin(top_c)]
    # Between-contractor variance share (one-way ANOVA R2 / ICC proxy)
    grand_uc = sub_c["unit_cost_w"].mean()
    ss_tot = ((sub_c["unit_cost_w"] - grand_uc) ** 2).sum()
    grp_means = sub_c.groupby("contractor")["unit_cost_w"].transform("mean")
    ss_bet = ((grp_means - grand_uc) ** 2).sum()
    r2_contractor_uc = float(ss_bet / ss_tot) if ss_tot > 0 else 0.0

    sub_d = sub_c[sub_c["duration_days"].between(1, 2000)]
    grand_d = sub_d["duration_days"].mean()
    ss_tot_d = ((sub_d["duration_days"] - grand_d) ** 2).sum()
    grp_means_d = sub_d.groupby("contractor")["duration_days"].transform("mean")
    ss_bet_d = ((grp_means_d - grand_d) ** 2).sum()
    r2_contractor_dur = float(ss_bet_d / ss_tot_d) if ss_tot_d > 0 else 0.0

    # Also log($/W) and log(duration)
    sub_c_log = np.log(sub_c["unit_cost_w"])
    r2_contractor_log_uc = float(((sub_c_log.groupby(sub_c["contractor"]).transform("mean") - sub_c_log.mean()) ** 2).sum() / ((sub_c_log - sub_c_log.mean()) ** 2).sum())
    sub_d_log = np.log(sub_d["duration_days"])
    r2_contractor_log_dur = float(((sub_d_log.groupby(sub_d["contractor"]).transform("mean") - sub_d_log.mean()) ** 2).sum() / ((sub_d_log - sub_d_log.mean()) ** 2).sum())

    signal_check = {
        "dev_proxy_window": "inst_year 2015-2023 (NOT touching 2024-2026)",
        "n_dev_proxy": int(len(dev_proxy)),
        "n_contractors_ge5": int(len(top_c)),
        "n_rows_contractors_ge5": int(len(sub_c)),
        "contractor_r2_unit_cost_w": round(r2_contractor_uc, 4),
        "contractor_r2_log_unit_cost_w": round(r2_contractor_log_uc, 4),
        "contractor_r2_duration_days": round(r2_contractor_dur, 4),
        "contractor_r2_log_duration_days": round(r2_contractor_log_dur, 4),
    }

    report = {
        "screened_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "raw_rows": int(len(df)),
        "complete_rows": int(len(comp)),
        "pipeline_rows": int(len(pipe)),
        "duplicates": {
            "project_number_all": dup_proj_all,
            "project_number_complete": dup_proj_comp,
            "exact_row_all": dup_exact_all,
            "near_dup_complete": near_dup_comp,
        },
        "date_bounds_complete": {
            "app_min": str(comp["app_dt"].min().date()),
            "app_max": str(comp["app_dt"].max().date()),
            "inst_min": str(comp["inst_dt"].min().date()),
            "inst_max": str(comp["inst_dt"].max().date()),
        },
        "date_bounds_pipeline": {
            "app_min": str(pipe["app_dt"].min().date()),
            "app_max": str(pipe["app_dt"].max().date()),
        },
        "censoring_by_app_year": censor_table,
        "complete_by_install_year": install_table,
        "leakage_audit": leakage_audit,
        "adder_stats": adder_stats,
        "anomalies": anomalies,
        "quantiles_complete": quantiles,
        "contractor_overlap": overlap_stats,
        "categorical_summary": cats,
        "dev_proxy_contractor_signal": signal_check,
    }

    out = RESULTS_DIR / "screening_report.json"
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    # Concise console summary
    print("\n=== DUPLICATES ===", report["duplicates"])
    print("\n=== DATE BOUNDS ===")
    print("Complete:", report["date_bounds_complete"])
    print("Pipeline:", report["date_bounds_pipeline"])
    print("\n=== ANOMALIES ===", anomalies)
    print("\n=== LEAKAGE AUDIT ===")
    print(json.dumps(leakage_audit, indent=2))
    print("\n=== DEV PROXY CONTRACTOR SIGNAL (2015-2023 ONLY) ===")
    print(json.dumps(signal_check, indent=2))
    print("\n=== COMPLETE BY INSTALL YEAR (2014-2026) ===")
    for row in install_table:
        if row["inst_year"] >= 2014:
            print(row)
    print("\n=== CENSORING BY APP YEAR (2018-2026) ===")
    for row in censor_table:
        if row["app_year"] >= 2018:
            print(row)
    print("\n=== CONTRACTOR OVERLAP ===")
    print(json.dumps(overlap_stats, indent=2))
    print("\n=== ADDER STATS ===")
    print(json.dumps(adder_stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
