#!/usr/bin/env python3
"""Prepare clean, objective, outcome-blind splits and seal them with a hash record (seal_parts.py).

Produces:
  - data/dev.parquet              (date_install 2015-01-01 to 2023-12-31)
  - data/test_part1.parquet       (date_install 2024-01-01 to 2025-12-31)
  - data/test_part2.parquet       (date_install 2026-01-01 to 2026-05-31)
  - data/test_part3.parquet       (date_install 2026-06-01 to 2026-10-31)
  - data/pipeline_active.parquet  (active Pipeline projects for prospective triage ONLY)
  - results/data_reconciliation.json (exact accounting of all 12,295 raw rows; NO test outcomes read)
"""
from __future__ import annotations

import os

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(str(Path(__file__).resolve().parents[1]))
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
SEAL_SCRIPT = Path(os.environ.get("SEAL_SCRIPT", "seal_parts.py"))


def main() -> int:
    raw = pd.read_parquet(DATA_DIR / "raw_ny_sun_nonres.parquet")
    n_raw = len(raw)

    # Numeric conversions
    num_cols = [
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
    for c in num_cols:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")

    raw["app_dt"] = pd.to_datetime(raw["date_application_received"], errors="coerce")
    raw["inst_dt"] = pd.to_datetime(raw["date_install"], errors="coerce")
    raw["date_install_str"] = raw["inst_dt"].dt.strftime("%Y-%m-%d")
    raw["date_app_str"] = raw["app_dt"].dt.strftime("%Y-%m-%d")

    # Site bundle identifier (for cluster-robust inference and sensitivity audit)
    addr_norm = raw["street_address"].fillna("").str.strip().str.upper()
    zip_norm = raw["zip_code"].fillna("").str.strip()
    raw["site_key"] = np.where(addr_norm != "", addr_norm + "|" + zip_norm, "NOADDR|" + raw["project_number"].astype(str))
    raw["site_day_key"] = raw["site_key"] + "|" + raw["date_app_str"].fillna("NA")

    # Separate Complete vs Pipeline
    comp = raw[raw["project_status"] == "Complete"].copy()
    pipe = raw[raw["project_status"] == "Pipeline"].copy()
    n_comp_raw = len(comp)
    n_pipe_raw = len(pipe)

    # Objective, outcome-blind eligibility filters on Complete
    # Step 1: Modern NY-Sun MW Block era (inst_dt >= 2015-01-01)
    m_era = comp["inst_dt"] >= pd.Timestamp("2015-01-01")
    n_excl_pre2015 = int((~m_era).sum())
    comp = comp[m_era].copy()

    # Step 2: Valid positive project_cost & totalnameplatekwdc
    m_pos = (comp["project_cost"] > 0) & (comp["totalnameplatekwdc"] > 0)
    n_excl_cost_kw = int((~m_pos).sum())
    comp = comp[m_pos].copy()

    # Step 3: Valid non-negative duration (inst_dt >= app_dt) and non-null dates
    m_dates = comp["app_dt"].notna() & comp["inst_dt"].notna() & (comp["inst_dt"] >= comp["app_dt"])
    n_excl_neg_dur = int((~m_dates).sum())
    comp = comp[m_dates].copy()

    # Step 4: Check duplicate project_number
    n_dup = int(comp["project_number"].duplicated().sum())
    if n_dup > 0:
        comp = comp.drop_duplicates(subset=["project_number"], keep="first").copy()

    # Derived target columns (note: outcomes are NEVER printed or summarized for test parts!)
    comp["unit_cost_w"] = comp["project_cost"] / (comp["totalnameplatekwdc"] * 1000.0)
    comp["log_unit_cost_w"] = np.log(comp["unit_cost_w"])
    comp["duration_days"] = (comp["inst_dt"] - comp["app_dt"]).dt.days

    # Chronologically sortable unique unit ID
    comp = comp.sort_values(["inst_dt", "app_dt", "project_number"]).reset_index(drop=True)
    comp["unit_id"] = comp["inst_dt"].dt.strftime("%Y%m%d") + "_" + comp["project_number"].astype(str)

    # Clean active pipeline for prospective screening (positive cost & kW)
    pipe_valid = pipe[(pipe["project_cost"] > 0) & (pipe["totalnameplatekwdc"] > 0) & pipe["app_dt"].notna()].copy()
    pipe_valid["unit_cost_w"] = pipe_valid["project_cost"] / (pipe_valid["totalnameplatekwdc"] * 1000.0)
    pipe_valid["log_unit_cost_w"] = np.log(pipe_valid["unit_cost_w"])
    pipe_valid = pipe_valid.sort_values(["app_dt", "project_number"]).reset_index(drop=True)
    pipe_valid["unit_id"] = pipe_valid["app_dt"].dt.strftime("%Y%m%d") + "_" + pipe_valid["project_number"].astype(str)

    # Chronological splits by date_install
    dev = comp[comp["inst_dt"] <= pd.Timestamp("2023-12-31")].copy()
    t1 = comp[(comp["inst_dt"] >= pd.Timestamp("2024-01-01")) & (comp["inst_dt"] <= pd.Timestamp("2025-12-31"))].copy()
    t2 = comp[(comp["inst_dt"] >= pd.Timestamp("2026-01-01")) & (comp["inst_dt"] <= pd.Timestamp("2026-05-31"))].copy()
    t3 = comp[comp["inst_dt"] >= pd.Timestamp("2026-06-01")].copy()

    assert len(dev) + len(t1) + len(t2) + len(t3) == len(comp), "Split counts do not sum to total!"

    # Save parquet files
    dev_path = DATA_DIR / "dev.parquet"
    t1_path = DATA_DIR / "test_part1.parquet"
    t2_path = DATA_DIR / "test_part2.parquet"
    t3_path = DATA_DIR / "test_part3.parquet"
    pipe_path = DATA_DIR / "pipeline_active.parquet"

    dev.to_parquet(dev_path, index=False)
    t1.to_parquet(t1_path, index=False)
    t2.to_parquet(t2_path, index=False)
    t3.to_parquet(t3_path, index=False)
    pipe_valid.to_parquet(pipe_path, index=False)

    # Seal the test parts (hash record written by seal_parts.py)
    seals_path = BASE_DIR / "seals.json"
    if seals_path.exists():
        print(f"{seals_path} already exists; skipping seal.")
    else:
        cmd = [
            sys.executable,
            str(SEAL_SCRIPT),
            "seal",
            "--development", str(dev_path),
            "--part", str(t1_path),
            "--part", str(t2_path),
            "--part", str(t3_path),
            "--unit", "unit_id",
            "--date", "date_install_str",
            "--out", str(seals_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        print(res.stdout.strip())
        if res.stderr.strip():
            print("STDERR:", res.stderr.strip())
        if res.returncode != 0:
            return res.returncode

    # Write reconciliation JSON (strictly counts & dates only, ZERO test outcomes!)
    rec = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "raw_nonresidential_total": str(n_raw),
        "raw_complete_total": str(n_comp_raw),
        "raw_pipeline_total": str(n_pipe_raw),
        "excluded_pre2015_legacy": str(n_excl_pre2015),
        "excluded_missing_or_nonpositive_cost_or_kw": str(n_excl_cost_kw),
        "excluded_negative_duration_date_error": str(n_excl_neg_dur),
        "excluded_duplicate_project_number": str(n_dup),
        "clean_complete_analytic_total": str(len(comp)),
        "clean_pipeline_prospective_total": str(len(pipe_valid)),
        "splits": {
            "dev": {
                "n_projects": str(len(dev)),
                "n_contractors": str(int(dev["contractor"].nunique(dropna=True))),
                "n_site_days": str(int(dev["site_day_key"].nunique())),
                "date_install_min": str(dev["date_install_str"].min()),
                "date_install_max": str(dev["date_install_str"].max()),
            },
            "test_part1": {
                "n_projects": str(len(t1)),
                "n_contractors": str(int(t1["contractor"].nunique(dropna=True))),
                "n_site_days": str(int(t1["site_day_key"].nunique())),
                "n_2024": str(int((t1["inst_dt"].dt.year == 2024).sum())),
                "n_2025": str(int((t1["inst_dt"].dt.year == 2025).sum())),
                "n_app_ge_2024": str(int((t1["app_dt"] >= pd.Timestamp("2024-01-01")).sum())),
                "date_install_min": str(t1["date_install_str"].min()),
                "date_install_max": str(t1["date_install_str"].max()),
            },
            "test_part2": {
                "n_projects": str(len(t2)),
                "n_contractors": str(int(t2["contractor"].nunique(dropna=True))),
                "date_install_min": str(t2["date_install_str"].min()),
                "date_install_max": str(t2["date_install_str"].max()),
            },
            "test_part3": {
                "n_projects": str(len(t3)),
                "n_contractors": str(int(t3["contractor"].nunique(dropna=True))),
                "date_install_min": str(t3["date_install_str"].min()),
                "date_install_max": str(t3["date_install_str"].max()),
            },
            "pipeline_active": {
                "n_projects": str(len(pipe_valid)),
                "n_with_contractor": str(int(pipe_valid["contractor"].notna().sum())),
                "date_app_min": str(pipe_valid["date_app_str"].min()),
                "date_app_max": str(pipe_valid["date_app_str"].max()),
            },
        },
    }
    rec_path = RESULTS_DIR / "data_reconciliation.json"
    rec_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(json.dumps(rec, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
