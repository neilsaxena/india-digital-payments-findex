"""
05_build_html_dashboard.py
Builds a 100% self-contained, offline-ready HTML/CSS/JS analytics dashboard
(modern light theme, zero external CDN dependencies) from Project 1 outputs.

Output: dashboard/index.html
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "outputs" / "cleaned_findex_india.csv"
TABLES_DIR = BASE_DIR / "outputs" / "tables"
OUT_HTML = BASE_DIR / "dashboard" / "index.html"


TERM_LABEL_MAP = {
    "is_female (1 vs 0)": "Female (vs. Male)",
    "is_rural (1 vs 0)": "Rural (vs. Urban)",
    "in_workforce (1 vs 0)": "In Workforce",
    "age_group: 25-34 (Young Adult) vs 15-24 (Youth)": "Age 25–34 (vs. 15–24)",
    "age_group: 35-49 (Mid-Career) vs 15-24 (Youth)": "Age 35–49 (vs. 15–24)",
    "age_group: 50+ (Older Adult) vs 15-24 (Youth)": "Age 50+ (vs. 15–24)",
    "educ_label: Secondary vs Primary or less": "Secondary Educ. (vs. Primary)",
    "educ_label: Tertiary or more vs Primary or less": "Tertiary+ Educ. (vs. Primary)",
    "inc_q: 2 vs 1": "Income Q2 (vs. Q1)",
    "inc_q: 3 vs 1": "Income Q3 (vs. Q1)",
    "inc_q: 4 vs 1": "Income Q4 (vs. Q1)",
    "inc_q: 5 vs 1": "Income Q5 Richest (vs. Q1)",
    "owns_mobile (1 vs 0)": "Owns Mobile Phone",
    "has_internet (1 vs 0)": "Internet Access",
    "has_debit_card (1 vs 0)": "Owns Debit/ATM Card",
    "saved_formal (1 vs 0)": "Formal Saving (12m)",
    "received_wages_account (1 vs 0)": "Digital Wage Receipt",
    "received_transfers_account (1 vs 0)": "Digital Govt Transfer",
}

PATSY_TO_AME_TERM = {
    "is_female": "is_female (1 vs 0)",
    "is_rural": "is_rural (1 vs 0)",
    "in_workforce": "in_workforce (1 vs 0)",
    "C(age_group, Treatment('15-24 (Youth)'))[T.25-34 (Young Adult)]": "age_group: 25-34 (Young Adult) vs 15-24 (Youth)",
    "C(age_group, Treatment('15-24 (Youth)'))[T.35-49 (Mid-Career)]": "age_group: 35-49 (Mid-Career) vs 15-24 (Youth)",
    "C(age_group, Treatment('15-24 (Youth)'))[T.50+ (Older Adult)]": "age_group: 50+ (Older Adult) vs 15-24 (Youth)",
    "C(educ_label, Treatment('Primary or less'))[T.Secondary]": "educ_label: Secondary vs Primary or less",
    "C(educ_label, Treatment('Primary or less'))[T.Tertiary or more]": "educ_label: Tertiary or more vs Primary or less",
    "C(inc_q, Treatment(1))[T.2]": "inc_q: 2 vs 1",
    "C(inc_q, Treatment(1))[T.3]": "inc_q: 3 vs 1",
    "C(inc_q, Treatment(1))[T.4]": "inc_q: 4 vs 1",
    "C(inc_q, Treatment(1))[T.5]": "inc_q: 5 vs 1",
    "owns_mobile": "owns_mobile (1 vs 0)",
    "has_internet": "has_internet (1 vs 0)",
    "has_debit_card": "has_debit_card (1 vs 0)",
    "saved_formal": "saved_formal (1 vs 0)",
    "received_wages_account": "received_wages_account (1 vs 0)",
    "received_transfers_account": "received_transfers_account (1 vs 0)",
}


def build_payload() -> dict:
    df = pd.read_csv(DATA_PATH)

    # Compact categorical dictionaries
    cat_specs = {
        "gender": ["Female", "Male"],
        "area": ["Rural", "Urban"],
        "age_group": ["15-24 (Youth)", "25-34 (Young Adult)", "35-49 (Mid-Career)", "50+ (Older Adult)"],
        "educ_label": ["Primary or less", "Secondary", "Tertiary or more", "DK/Refused"],
        "inc_label": ["Q1 (Poorest 20%)", "Q2 (Second 20%)", "Q3 (Middle 20%)", "Q4 (Fourth 20%)", "Q5 (Richest 20%)"],
        "inc_tier": ["Poorest 40%", "Middle 20%", "Richest 40%"],
        "workforce_status": ["In Workforce", "Out of Workforce"],
        "digital_access_tier": ["No Mobile Phone", "Mobile Only (No Internet)", "Mobile + Internet", "DK/Refused"],
        "inclusion_stage": [
            "1. Unbanked",
            "2a. Account Holder (Dormant)",
            "2b. Account Holder (Cash/Traditional Active)",
            "3. Non-Merchant Digital User",
            "4. Digital Merchant Payer",
        ],
    }

    idx_maps = {k: {v: i for i, v in enumerate(vals)} for k, vals in cat_specs.items()}

    # Compact row tuple:
    # [wgt, g, a, ag, ed, iq, it, wf, da, st, acc, fi, mob, dorm, dig, mer, inst, onl, deb, sav, trf, pen, wag, utl]
    rows = []
    for r in df.itertuples(index=False):
        dorm_val = None if pd.isna(r.is_dormant_fi_account) else int(r.is_dormant_fi_account)
        rows.append([
            round(float(r.wgt), 4),
            idx_maps["gender"][r.gender],
            idx_maps["area"][r.area],
            idx_maps["age_group"][r.age_group],
            idx_maps["educ_label"][r.educ_label],
            idx_maps["inc_label"][r.inc_label],
            idx_maps["inc_tier"][r.inc_tier],
            idx_maps["workforce_status"][r.workforce_status],
            idx_maps["digital_access_tier"][r.digital_access_tier],
            idx_maps["inclusion_stage"][r.inclusion_stage],
            int(r.has_account),
            int(r.has_fi_account),
            int(r.has_mob_account),
            dorm_val,
            int(r.used_any_digpay),
            int(r.used_merchant_digpay),
            int(r.paid_instore_mob),
            int(r.bought_online),
            int(r.has_debit_card),
            int(r.saved_formal),
            int(r.received_transfers_account),
            int(r.received_pension_account),
            int(r.received_wages_account),
            int(r.paid_utilities_account),
        ])

    # Load statistical tables
    chi = pd.read_csv(TABLES_DIR / "04_chi_square_tests.csv").to_dict(orient="records")
    barriers = pd.read_csv(TABLES_DIR / "05_barriers_and_dormancy.csv").to_dict(orient="records")
    rails = pd.read_csv(TABLES_DIR / "06_payment_rails.csv").to_dict(orient="records")
    covid = pd.read_csv(TABLES_DIR / "07_covid_and_resilience.csv").to_dict(orient="records")
    inter_adj = pd.read_csv(TABLES_DIR / "12_adjusted_interaction_margins.csv").to_dict(orient="records")
    inter_tests = pd.read_csv(TABLES_DIR / "11_interaction_tests.csv").to_dict(orient="records")
    cv = pd.read_csv(TABLES_DIR / "13_model_cv_benchmark.csv").to_dict(orient="records")
    fairlie_sum = pd.read_csv(TABLES_DIR / "15_fairlie_decomposition.csv").to_dict(orient="records")
    fairlie_fac = pd.read_csv(TABLES_DIR / "16_fairlie_factor_contributions.csv").to_dict(orient="records")
    hurdle = pd.read_csv(TABLES_DIR / "17_hurdle_funnel_models.csv").to_dict(orient="records")
    cv_curves = json.loads((TABLES_DIR / "18_cv_curves.json").read_text(encoding="utf-8"))
    persona_coefs = json.loads((TABLES_DIR / "19_predictor_coefs.json").read_text(encoding="utf-8"))

    # Merge Odds Ratios + Marginal Effects cleanly
    or_df = pd.read_csv(TABLES_DIR / "09_logit_odds_ratios.csv")
    ame_df = pd.read_csv(TABLES_DIR / "10_logit_marginal_effects.csv")

    or_df = or_df[or_df["term"] != "Intercept"].copy()
    or_df["ame_term"] = or_df["term"].map(PATSY_TO_AME_TERM)
    merged = ame_df.merge(
        or_df[["outcome", "model", "ame_term", "odds_ratio", "or_ci_low", "or_ci_high", "aic", "n", "p_value"]].rename(
            columns={"p_value": "or_p_value"}
        ),
        left_on=["outcome", "model", "term"],
        right_on=["outcome", "model", "ame_term"],
        how="left",
    )
    models_nested = {}
    for (outcome, model_name), grp in merged.groupby(["outcome", "model"]):
        key = f"{outcome}__{model_name}"
        items = []
        for row in grp.itertuples(index=False):
            items.append({
                "term": row.term,
                "label": TERM_LABEL_MAP.get(row.term, row.term),
                "ame_pp": round(float(row.ame_pp), 2),
                "se_pp": round(float(row.se_pp), 2),
                "ci_low_pp": round(float(row.ci_low_pp), 2),
                "ci_high_pp": round(float(row.ci_high_pp), 2),
                "z": round(float(row.z), 2),
                "p_value": float(row.p_value),
                "odds_ratio": round(float(row.odds_ratio), 3),
                "or_ci_low": round(float(row.or_ci_low), 3),
                "or_ci_high": round(float(row.or_ci_high), 3),
                "or_p_value": float(row.or_p_value),
            })
        models_nested[key] = {
            "outcome": outcome,
            "model": model_name,
            "pseudo_r2": round(float(grp["pseudo_r2"].iloc[0]), 4),
            "aic": round(float(grp["aic"].iloc[0]), 1),
            "n": int(grp["n"].iloc[0]),
            "terms": items,
        }

    return {
        "cats": cat_specs,
        "rows": rows,
        "chi": chi,
        "barriers": barriers,
        "rails": rails,
        "covid": covid,
        "inter_adj": inter_adj,
        "inter_tests": inter_tests,
        "models": models_nested,
        "cv": cv,
        "fairlie_sum": fairlie_sum,
        "fairlie_fac": fairlie_fac,
        "hurdle": hurdle,
        "cv_curves": cv_curves,
        "persona_coefs": persona_coefs,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Financial Inclusion & Digital Payment Adoption in India · Global Findex 2021</title>
<style>
  :root {
    --bg: #f5f7fb;
    --surface: #ffffff;
    --surface-subtle: #f8fafc;
    --border: #e2e8f0;
    --border-strong: #cbd5e1;
    --text: #0f172a;
    --text-secondary: #334155;
    --muted: #64748b;
    --navy: #1b365d;
    --navy-light: #eff4fb;
    --teal: #0f766e;
    --teal-light: #f0fdfa;
    --coral: #c2410c;
    --coral-light: #fff7ed;
    --amber: #d97706;
    --slate: #94a3b8;
    --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.04);
    --shadow-md: 0 4px 16px rgba(15, 23, 42, 0.06);
    --radius: 14px;
    --radius-sm: 10px;
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }

  body {
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
  }

  /* Header */
  .topbar {
    background: rgba(255, 255, 255, 0.92);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--border);
    position: sticky;
    top: 0;
    z-index: 40;
  }
  .topbar-inner {
    max-width: 1440px;
    margin: 0 auto;
    padding: 16px 24px 0 24px;
  }
  .header-row {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
    padding-bottom: 14px;
  }
  .title-block h1 {
    font-size: 1.32rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--navy);
  }
  .title-block p {
    font-size: 0.84rem;
    color: var(--muted);
    margin-top: 2px;
  }
  .badges {
    display: flex;
    gap: 8px;
    align-items: center;
    flex-wrap: wrap;
  }
  .badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 11px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    background: var(--navy-light);
    color: var(--navy);
    border: 1px solid #d4e0f0;
  }
  .badge.teal {
    background: var(--teal-light);
    color: var(--teal);
    border-color: #99f6e4;
  }

  /* Segmented Tab Bar */
  .tab-bar {
    display: flex;
    gap: 4px;
    overflow-x: auto;
    scrollbar-width: none;
  }
  .tab-btn {
    border: none;
    background: transparent;
    padding: 10px 16px 12px 16px;
    font-size: 0.86rem;
    font-weight: 600;
    color: var(--muted);
    cursor: pointer;
    border-bottom: 2.5px solid transparent;
    white-space: nowrap;
    transition: color 0.15s ease, border-color 0.15s ease;
  }
  .tab-btn:hover { color: var(--navy); }
  .tab-btn.active {
    color: var(--navy);
    border-bottom-color: var(--navy);
  }

  /* App Shell */
  .shell {
    max-width: 1440px;
    margin: 0 auto;
    padding: 20px 24px 48px 24px;
    display: grid;
    grid-template-columns: 270px minmax(0, 1fr);
    gap: 20px;
    align-items: start;
  }

  @media (max-width: 1024px) {
    .shell { grid-template-columns: 1fr; }
    .sidebar { position: static !important; }
  }

  /* Sidebar Filters */
  .sidebar {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 18px;
    box-shadow: var(--shadow-sm);
    position: sticky;
    top: 122px;
  }
  .sidebar-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 14px;
    padding-bottom: 10px;
    border-bottom: 1px solid var(--border);
  }
  .sidebar-head h2 {
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--text-secondary);
    font-weight: 700;
    white-space: nowrap;
  }
  .reset-btn {
    border: 1px solid var(--border-strong);
    background: var(--surface-subtle);
    color: var(--muted);
    font-size: 0.72rem;
    font-weight: 600;
    padding: 4px 10px;
    border-radius: 6px;
    cursor: not-allowed;
    white-space: nowrap;
    transition: all 0.15s ease;
    opacity: 0.65;
  }
  .reset-btn.has-filters {
    background: var(--coral-light);
    color: var(--coral);
    border-color: #fdba74;
    cursor: pointer;
    opacity: 1;
  }
  .reset-btn.has-filters:hover {
    background: var(--coral);
    color: #fff;
    border-color: var(--coral);
  }

  .filter-group { margin-bottom: 14px; }
  .filter-label-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 6px;
  }
  .filter-label {
    font-size: 0.75rem;
    font-weight: 650;
    color: var(--text-secondary);
  }
  .filter-status {
    font-size: 0.67rem;
    font-weight: 600;
    color: var(--muted);
  }
  .filter-status.filtered {
    color: var(--teal);
  }
  .chip-row {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
  }
  .chip {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    border: 1px solid var(--border-strong);
    background: #fff;
    color: var(--text-secondary);
    font-size: 0.72rem;
    font-weight: 500;
    padding: 4px 9px;
    border-radius: 8px;
    cursor: pointer;
    transition: all 0.12s ease;
    user-select: none;
  }
  .chip:hover { border-color: var(--navy); color: var(--navy); background: var(--navy-light); }
  .chip.all-pill {
    background: #f1f5f9;
    color: var(--muted);
    border-color: #cbd5e1;
    font-weight: 600;
  }
  .chip.all-pill.active {
    background: #e2e8f0;
    color: var(--text);
    border-color: #94a3b8;
  }
  .chip.active-filter {
    background: var(--navy);
    color: #fff;
    border-color: var(--navy);
    font-weight: 600;
    box-shadow: 0 1px 2px rgba(27, 54, 93, 0.2);
  }
  .chip.active-filter:hover { background: #142a4a; color: #fff; }
  .chip .check { font-size: 0.68rem; font-weight: 700; }

  /* Active Filter Summary Bar */
  .active-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 9px 14px;
    margin-bottom: 14px;
    font-size: 0.78rem;
    color: var(--muted);
    box-shadow: var(--shadow-sm);
  }
  .active-bar.filtered {
    background: var(--navy-light);
    border-color: #bfdbfe;
    color: var(--navy);
  }
  .active-tags {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
  }
  .active-tag {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    background: #fff;
    border: 1px solid #93c5fd;
    color: var(--navy);
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
  }
  .active-tag button {
    border: none;
    background: transparent;
    color: var(--muted);
    font-size: 0.85rem;
    line-height: 1;
    cursor: pointer;
    padding: 0 1px;
  }
  .active-tag button:hover { color: var(--coral); }
  .clear-inline {
    border: none;
    background: transparent;
    color: var(--coral);
    font-size: 0.74rem;
    font-weight: 650;
    cursor: pointer;
    text-decoration: underline;
    padding: 2px 4px;
  }

  .sample-meta {
    margin-top: 14px;
    padding-top: 12px;
    border-top: 1px solid var(--border);
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }
  .meta-box {
    background: var(--surface-subtle);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 9px 10px;
  }
  .meta-box .k { font-size: 0.68rem; color: var(--muted); font-weight: 600; text-transform: uppercase; }
  .meta-box .v { font-size: 0.98rem; font-weight: 700; color: var(--navy); margin-top: 2px; }
  .meta-note {
    margin-top: 10px;
    font-size: 0.71rem;
    color: var(--muted);
    line-height: 1.4;
  }

  /* Main Content */
  .main { min-width: 0; }

  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px;
    margin-bottom: 18px;
  }
  @media (max-width: 820px) {
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
  .kpi-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 16px 18px;
    box-shadow: var(--shadow-sm);
    position: relative;
    overflow: hidden;
  }
  .kpi-card::before {
    content: "";
    position: absolute;
    left: 0; top: 0; bottom: 0;
    width: 4px;
    background: var(--navy);
  }
  .kpi-card.teal::before { background: var(--teal); }
  .kpi-card.coral::before { background: var(--coral); }
  .kpi-card.amber::before { background: var(--amber); }

  .kpi-label {
    font-size: 0.74rem;
    font-weight: 600;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }
  .kpi-val {
    font-size: 1.85rem;
    font-weight: 750;
    letter-spacing: -0.03em;
    color: var(--text);
    margin: 4px 0 3px 0;
    font-variant-numeric: tabular-nums;
  }
  .kpi-sub {
    font-size: 0.74rem;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }

  /* Tab Panels */
  .tab-panel { display: none; animation: fadeIn 0.18s ease; }
  .tab-panel.active { display: block; }
  @keyframes fadeIn { from { opacity: 0; transform: translateY(3px); } to { opacity: 1; transform: translateY(0); } }

  .grid-2 {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 16px;
    margin-bottom: 16px;
  }
  .grid-asym {
    display: grid;
    grid-template-columns: 1.25fr 1fr;
    gap: 16px;
    margin-bottom: 16px;
  }
  @media (max-width: 900px) {
    .grid-2, .grid-asym { grid-template-columns: 1fr; }
  }

  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 18px 20px;
    box-shadow: var(--shadow-sm);
    margin-bottom: 16px;
  }
  .grid-2 .card, .grid-asym .card { margin-bottom: 0; }

  .card-head {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 14px;
    flex-wrap: wrap;
  }
  .card-title {
    font-size: 0.98rem;
    font-weight: 700;
    color: var(--text);
    letter-spacing: -0.01em;
  }
  .card-subtitle {
    font-size: 0.78rem;
    color: var(--muted);
    margin-top: 2px;
  }

  /* Controls */
  .controls-row {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: flex-end;
    margin-bottom: 16px;
  }
  .ctrl {
    display: flex;
    flex-direction: column;
    gap: 5px;
    min-width: 190px;
  }
  .ctrl label {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
  }
  select, input[type="number"] {
    padding: 8px 11px;
    border-radius: 8px;
    border: 1px solid var(--border-strong);
    background: #fff;
    color: var(--text);
    font-size: 0.84rem;
    font-weight: 500;
    outline: none;
    transition: border-color 0.15s;
  }
  select:focus, input[type="number"]:focus { border-color: var(--navy); }
  input[type="range"] { accent-color: var(--navy); width: 100%; cursor: pointer; }

  .seg-group {
    display: inline-flex;
    background: var(--bg);
    border: 1px solid var(--border);
    padding: 3px;
    border-radius: 9px;
    gap: 2px;
    flex-wrap: wrap;
  }
  .seg-btn {
    border: none;
    background: transparent;
    padding: 6px 12px;
    border-radius: 7px;
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--muted);
    cursor: pointer;
    transition: all 0.14s ease;
  }
  .seg-btn.active {
    background: #fff;
    color: var(--navy);
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08);
  }

  /* Callout */
  .callout {
    background: var(--navy-light);
    border: 1px solid #d4e0f0;
    border-left: 4px solid var(--navy);
    border-radius: var(--radius-sm);
    padding: 12px 14px;
    font-size: 0.82rem;
    color: var(--text-secondary);
    margin-bottom: 14px;
  }
  .callout.teal {
    background: var(--teal-light);
    border-color: #99f6e4;
    border-left-color: var(--teal);
  }
  .callout strong { color: var(--text); }

  /* Tables */
  .table-wrap { overflow-x: auto; }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.82rem;
    font-variant-numeric: tabular-nums;
  }
  th {
    text-align: left;
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
    padding: 9px 10px;
    border-bottom: 1.5px solid var(--border);
    white-space: nowrap;
  }
  th.num, td.num { text-align: right; }
  td {
    padding: 9px 10px;
    border-bottom: 1px solid var(--border);
    color: var(--text-secondary);
  }
  tr:last-child td { border-bottom: none; }
  tr.highlight td { background: var(--teal-light); font-weight: 600; color: var(--text); }
  .pill {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.7rem;
    font-weight: 600;
  }
  .pill.pos { background: var(--navy-light); color: var(--navy); }
  .pill.neg { background: var(--coral-light); color: var(--coral); }
  .pill.sig { background: var(--teal-light); color: var(--teal); }
  .pill.ns { background: #f1f5f9; color: var(--muted); }

  /* Inline progress bar in table */
  .mini-bar-wrap {
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .mini-bar {
    flex: 1;
    height: 7px;
    background: #e2e8f0;
    border-radius: 999px;
    overflow: hidden;
    min-width: 70px;
  }
  .mini-bar > span {
    display: block;
    height: 100%;
    border-radius: 999px;
  }

  /* Chart SVG Containers */
  .chart-box { width: 100%; overflow: visible; }
  .chart-box svg { width: 100%; height: auto; display: block; overflow: visible; }
  .legend {
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    font-size: 0.76rem;
    color: var(--text-secondary);
    margin-bottom: 10px;
  }
  .legend-item {
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  .legend-dot {
    width: 10px;
    height: 10px;
    border-radius: 3px;
    display: inline-block;
  }

  /* Tooltip */
  #tooltip {
    position: fixed;
    pointer-events: none;
    background: rgba(15, 23, 42, 0.94);
    color: #fff;
    padding: 9px 12px;
    border-radius: 8px;
    font-size: 0.76rem;
    line-height: 1.45;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.22);
    z-index: 100;
    opacity: 0;
    transition: opacity 0.1s ease;
    max-width: 280px;
  }
  #tooltip strong { color: #f8fafc; }

  /* A/B Designer Result Strip */
  .ab-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
    margin: 14px 0 16px 0;
  }
  @media (max-width: 720px) { .ab-grid { grid-template-columns: 1fr; } }
  .ab-kpi {
    background: var(--surface-subtle);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 13px 15px;
  }
  .ab-kpi .lbl { font-size: 0.71rem; font-weight: 700; text-transform: uppercase; color: var(--muted); }
  .ab-kpi .val { font-size: 1.45rem; font-weight: 750; color: var(--navy); margin-top: 2px; font-variant-numeric: tabular-nums; }
  .ab-kpi.teal .val { color: var(--teal); }
  .ab-kpi .sub { font-size: 0.73rem; color: var(--muted); }

  .slider-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px;
    margin-top: 12px;
  }
  @media (max-width: 820px) { .slider-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  .slider-box {
    background: var(--surface-subtle);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 11px 13px;
  }
  .slider-box .top {
    display: flex;
    justify-content: space-between;
    font-size: 0.75rem;
    font-weight: 600;
    color: var(--text-secondary);
    margin-bottom: 6px;
  }
  .slider-box .top span.num { color: var(--navy); font-weight: 700; }

  .warn-banner {
    display: none;
    background: var(--coral-light);
    border: 1px solid #fdba74;
    color: #9a3412;
    padding: 14px 16px;
    border-radius: var(--radius-sm);
    font-size: 0.86rem;
    margin-bottom: 16px;
  }

  footer {
    max-width: 1440px;
    margin: 0 auto;
    padding: 0 24px 36px 24px;
    font-size: 0.76rem;
    color: var(--muted);
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
  }
</style>
</head>
<body>

<div id="tooltip"></div>

<header class="topbar">
  <div class="topbar-inner">
    <div class="header-row">
      <div class="title-block">
        <h1>Financial Inclusion &amp; Digital Payment Adoption in India</h1>
        <p>World Bank Global Findex 2021 Microdata · Survey-Weighted Empirical Analysis &amp; Field Experiment Design</p>
      </div>
      <div class="badges">
        <span class="badge">N = 3,000 Adults (15+)</span>
      </div>
    </div>
    <nav class="tab-bar" role="tablist">
      <button class="tab-btn active" data-tab="funnel">1. Inclusion Funnel</button>
      <button class="tab-btn" data-tab="gaps">2. Demographic &amp; Digital Gaps</button>
      <button class="tab-btn" data-tab="barriers">3. Barriers, Rails &amp; COVID-19</button>
      <button class="tab-btn" data-tab="models">4. Econometric Models &amp; A/B Designer</button>
    </nav>
  </div>
</header>

<div class="shell">
  <!-- Filter Sidebar -->
  <aside class="sidebar">
    <div class="sidebar-head">
      <h2>Filters</h2>
      <button class="reset-btn" id="resetFilters" disabled>No Filters Active</button>
    </div>
    <p class="meta-note" style="margin:0 0 12px 0;">Click any option below to filter. Leave on <strong>All</strong> to view the full sample.</p>
    <div id="filterContainer"></div>
    <div class="sample-meta">
      <div class="meta-box">
        <div class="k">Filtered n</div>
        <div class="v" id="metaN">3,000</div>
      </div>
      <div class="meta-box">
        <div class="k">Kish Eff. n</div>
        <div class="v" id="metaNeff">2,231</div>
      </div>
    </div>
    <p class="meta-note" id="metaShareNote">Showing 100.0% of India's survey-weighted adult population. All live metrics apply post-stratification weights (<code>wgt</code>) and Taylor-linearized 95% CIs.</p>
  </aside>

  <!-- Main Workspace -->
  <main class="main">
    <div class="warn-banner" id="emptyWarn">
      Fewer than 10 respondents match the current filter selection. Please broaden your filters or click <strong>Reset All</strong>.
    </div>

    <!-- Active Filter Status Bar -->
    <div class="active-bar" id="activeFilterBar"></div>

    <!-- Live KPI Strip -->
    <section class="kpi-grid" id="kpiGrid">
      <div class="kpi-card">
        <div class="kpi-label">Account Ownership</div>
        <div class="kpi-val" id="kpiAcc">--</div>
        <div class="kpi-sub" id="kpiAccCi">--</div>
      </div>
      <div class="kpi-card coral">
        <div class="kpi-label">FI Account Dormancy*</div>
        <div class="kpi-val" id="kpiDorm">--</div>
        <div class="kpi-sub" id="kpiDormCi">--</div>
      </div>
      <div class="kpi-card teal">
        <div class="kpi-label">Any Digital Payment</div>
        <div class="kpi-val" id="kpiDig">--</div>
        <div class="kpi-sub" id="kpiDigCi">--</div>
      </div>
      <div class="kpi-card amber">
        <div class="kpi-label">Digital Merchant Pay</div>
        <div class="kpi-val" id="kpiMer">--</div>
        <div class="kpi-sub" id="kpiMerCi">--</div>
      </div>
    </section>

    <!-- TAB 1: Inclusion Funnel -->
    <section class="tab-panel active" id="tab-funnel">
      <div class="grid-2">
        <div class="card">
          <div class="card-head">
            <div>
              <div class="card-title">Access-to-Active-Merchant Funnel</div>
              <div class="card-subtitle">Survey-weighted share (%) of filtered cohort with 95% CI whiskers</div>
            </div>
          </div>
          <div class="chart-box" id="chartFunnel"></div>
        </div>
        <div class="card">
          <div class="card-head">
            <div>
              <div class="card-title">Mutually Exclusive Inclusion Segments</div>
              <div class="card-subtitle">Decomposes 100% of filtered adults into 5 sequential stages</div>
            </div>
          </div>
          <div class="chart-box" id="chartStages"></div>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <div>
            <div class="card-title">Push vs. Pull Digitalization Across Age Groups</div>
            <div class="card-subtitle">Why adults 50+ show higher “any digital payment” (pensions/DBT push) despite lower retail merchant payments</div>
          </div>
        </div>
        <div class="legend" id="legendAgePush"></div>
        <div class="chart-box" id="chartAgePush"></div>
      </div>
    </section>

    <!-- TAB 2: Demographic & Digital Gaps -->
    <section class="tab-panel" id="tab-gaps">
      <div class="card">
        <div class="controls-row">
          <div class="ctrl">
            <label for="gapDim">Group Dimension</label>
            <select id="gapDim">
              <option value="gender">Gender</option>
              <option value="area">Geography (Rural / Urban)</option>
              <option value="educ_label">Education Level</option>
              <option value="inc_label">Income Quintile</option>
              <option value="workforce_status">Workforce Status</option>
              <option value="digital_access_tier">Digital Access Tier</option>
            </select>
          </div>
          <div class="ctrl">
            <label for="gapOut">Outcome Metric</label>
            <select id="gapOut">
              <option value="mer">Digital Merchant Payment</option>
              <option value="dig">Any Digital Payment (12m)</option>
              <option value="dorm">FI Account Dormancy (Conditional)</option>
              <option value="acc">Any Account Ownership</option>
            </select>
          </div>
        </div>

        <!-- Interactive Persona Adoption Probability Simulator -->
      <div class="card">
        <div class="card-head">
          <div>
            <div class="card-title">Interactive Persona Adoption Probability Predictor</div>
            <div class="card-subtitle">Live predictions computed directly from the exact fitted survey-weighted GLM Binomial coefficients (M2/M3)</div>
          </div>
          <span class="badge teal">Real-time In-Browser Model Inference</span>
        </div>
        <div class="slider-grid" style="grid-template-columns:repeat(5, minmax(0, 1fr));margin-top:0;">
          <div class="ctrl" style="min-width:0;"><label for="pGender">Gender</label><select id="pGender"><option value="1">Female</option><option value="0">Male</option></select></div>
          <div class="ctrl" style="min-width:0;"><label for="pArea">Geography</label><select id="pArea"><option value="1">Rural</option><option value="0">Urban</option></select></div>
          <div class="ctrl" style="min-width:0;"><label for="pAge">Age Group</label><select id="pAge"><option value="15-24 (Youth)">15–24</option><option value="25-34 (Young Adult)" selected>25–34</option><option value="35-49 (Mid-Career)">35–49</option><option value="50+ (Older Adult)">50+</option></select></div>
          <div class="ctrl" style="min-width:0;"><label for="pEduc">Education</label><select id="pEduc"><option value="Primary or less">Primary ≤</option><option value="Secondary" selected>Secondary</option><option value="Tertiary or more">Tertiary+</option></select></div>
          <div class="ctrl" style="min-width:0;"><label for="pInc">Income Quintile</label><select id="pInc"><option value="1">Q1 Poorest</option><option value="2" selected>Q2 Second</option><option value="3">Q3 Middle</option><option value="4">Q4 Fourth</option><option value="5">Q5 Richest</option></select></div>
        </div>
        <div class="chip-row" style="margin-top:12px;" id="personaToggles">
          <button type="button" class="chip active-filter" data-pkey="in_workforce"><span class="check">✓</span>In Workforce</button>
          <button type="button" class="chip active-filter" data-pkey="owns_mobile"><span class="check">✓</span>Owns Mobile</button>
          <button type="button" class="chip active-filter" data-pkey="has_internet"><span class="check">✓</span>Has Internet</button>
          <button type="button" class="chip" data-pkey="has_debit_card">Debit Card</button>
          <button type="button" class="chip" data-pkey="saved_formal">Formal Saving</button>
          <button type="button" class="chip" data-pkey="received_wages_account">Digital Wage</button>
          <button type="button" class="chip" data-pkey="received_transfers_account">Digital Govt Transfer</button>
        </div>
        <div class="ab-grid" style="margin-bottom:0;">
          <div class="ab-kpi">
            <div class="lbl">Predicted FI Dormancy Risk</div>
            <div class="val" id="predDorm" style="color:var(--coral);">--</div>
            <div class="sub" id="predDormNote">M2 (Digital Access)</div>
          </div>
          <div class="ab-kpi teal">
            <div class="lbl">Predicted Any Digital Pay</div>
            <div class="val" id="predDig">--</div>
            <div class="sub" id="predDigNote">M3 (Full Ecosystem)</div>
          </div>
          <div class="ab-kpi">
            <div class="lbl">Predicted Merchant Digital Pay</div>
            <div class="val" id="predMer">--</div>
            <div class="sub" id="predMerCF">--</div>
          </div>
        </div>
      </div>

      <!-- Visual Model Diagnostics (ROC & Calibration) -->
      <div class="card">
        <div class="card-head">
          <div>
            <div class="card-title">Out-of-Sample Visual Diagnostics (5-Fold Stratified CV, Weighted)</div>
            <div class="card-subtitle">Digital Merchant Payment discrimination &amp; probability calibration — Logistic Regression tracks the 45° diagonal cleanly</div>
          </div>
        </div>
        <div class="legend">
          <span class="legend-item"><span class="legend-dot" style="background:var(--navy)"></span>Logistic Regression</span>
          <span class="legend-item"><span class="legend-dot" style="background:var(--teal)"></span>Random Forest</span>
          <span class="legend-item"><span class="legend-dot" style="background:var(--coral)"></span>Gradient Boosting</span>
        </div>
        <div class="grid-2">
          <div class="chart-box" id="chartROC"></div>
          <div class="chart-box" id="chartCal"></div>
        </div>
      </div>

      <div class="grid-asym">
          <div>
            <div class="card-subtitle" id="gapChartSub" style="margin-bottom:8px;font-weight:600;color:var(--text);"></div>
            <div class="chart-box" id="chartGap"></div>
          </div>
          <div>
            <div class="callout" id="chiCallout"></div>
            <div class="table-wrap">
              <table id="gapTable">
                <thead>
                  <tr>
                    <th>Group</th>
                    <th class="num">n</th>
                    <th class="num">Weighted %</th>
                    <th class="num">95% CI</th>
                    <th class="num">Gap vs. Top</th>
                  </tr>
                </thead>
                <tbody></tbody>
              </table>
            </div>
          </div>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <div>
            <div class="card-title">Intersectional Evidence: Connectivity Alone Does Not Close the Gender Gap</div>
            <div class="card-subtitle">Covariate-adjusted predicted probabilities holding age, education, income, rurality, and workforce status at sample distribution</div>
          </div>
          <span class="badge">Female × Internet (Any Digital Pay): OR = 0.533, p = 0.0012</span>
        </div>
        <div class="legend">
          <span class="legend-item"><span class="legend-dot" style="background:var(--coral)"></span>Female</span>
          <span class="legend-item"><span class="legend-dot" style="background:var(--navy)"></span>Male</span>
        </div>
        <div class="grid-2">
          <div class="chart-box" id="chartSlopeAny"></div>
          <div class="chart-box" id="chartSlopeMer"></div>
        </div>
      </div>

      <div class="grid-2">
        <div class="card">
          <div class="card-head">
            <div>
              <div class="card-title">Nonlinear Blinder-Oaxaca / Yun Decomposition</div>
              <div class="card-subtitle">Share of merchant digital payment gap explained by endowments vs. unexplained norms/trust/agency</div>
            </div>
          </div>
          <div class="legend" id="legendDecomp"></div>
          <div class="chart-box" id="chartDecomp"></div>
        </div>
        <div class="card">
          <div class="card-head">
            <div>
              <div class="card-title">4-Stage Conditional Hurdle Funnel</div>
              <div class="card-subtitle">Where do women &amp; rural adults drop off? Conditional AMEs (pp, 95% HC1 CI)</div>
            </div>
          </div>
          <div class="legend">
            <span class="legend-item"><span class="legend-dot" style="background:var(--coral)"></span>Female vs. Male</span>
            <span class="legend-item"><span class="legend-dot" style="background:var(--navy)"></span>Rural vs. Urban</span>
          </div>
          <div class="chart-box" id="chartHurdle"></div>
        </div>
      </div>
    </section>

    <!-- TAB 3: Barriers, Rails & COVID-19 -->
    <section class="tab-panel" id="tab-barriers">
      <div class="card">
        <div class="card-head">
          <div>
            <div class="card-title">Diagnostic Survey Modules: Dormancy Drivers &amp; Unbanked Barriers</div>
            <div class="card-subtitle">Full-sample weighted shares (conditional on respective Findex survey modules)</div>
          </div>
          <div class="seg-group" id="barrierSliceSeg">
            <button class="seg-btn active" data-slice="Overall">Overall</button>
            <button class="seg-btn" data-slice="Female">Female</button>
            <button class="seg-btn" data-slice="Male">Male</button>
            <button class="seg-btn" data-slice="Rural">Rural</button>
            <button class="seg-btn" data-slice="Urban">Urban</button>
          </div>
        </div>
        <div class="grid-2">
          <div>
            <div class="card-subtitle" style="font-weight:700;color:var(--text);margin-bottom:8px;">Reasons for Dormant FI Account (n = 822)</div>
            <div class="chart-box" id="chartDormBarriers"></div>
          </div>
          <div>
            <div class="card-subtitle" style="font-weight:700;color:var(--text);margin-bottom:8px;">Unbanked Barriers &amp; Self-Efficacy (n = 672)</div>
            <div class="chart-box" id="chartUnbankedBarriers"></div>
            <p class="meta-note" style="margin-top:4px;">Note: Teal bar highlights a <strong>positive capability item</strong> (“Could use an account alone without help”); coral/navy bars denote barriers.</p>
          </div>
        </div>
      </div>

      <div class="grid-2">
        <div class="card">
          <div class="card-head">
            <div>
              <div class="card-title">Everyday Payment Rail Digitization</div>
              <div class="card-subtitle">Share conducted via account vs. cash / OTC among active transactors</div>
            </div>
          </div>
          <div class="legend">
            <span class="legend-item"><span class="legend-dot" style="background:var(--teal)"></span>Via Account</span>
            <span class="legend-item"><span class="legend-dot" style="background:#e2e8f0"></span>Cash / OTC / Other</span>
          </div>
          <div class="chart-box" id="chartRails"></div>
        </div>
        <div class="card">
          <div class="card-head">
            <div>
              <div class="card-title">Post-COVID Shift, COD Friction &amp; Financial Fragility</div>
              <div class="card-subtitle">Survey-weighted diagnostic benchmarks with 95% CIs</div>
            </div>
          </div>
          <div class="table-wrap">
            <table id="covidTable">
              <thead>
                <tr>
                  <th>Indicator</th>
                  <th class="num">n</th>
                  <th style="width:155px;">Weighted % (95% CI)</th>
                </tr>
              </thead>
              <tbody></tbody>
            </table>
          </div>
        </div>
      </div>
    </section>

    <!-- TAB 4: Econometric Models & A/B Designer -->
    <section class="tab-panel" id="tab-models">
      <div class="card">
        <div class="controls-row" style="justify-content:space-between;">
          <div style="display:flex;gap:12px;flex-wrap:wrap;">
            <div class="ctrl">
              <label for="modOutcome">Econometric Outcome</label>
              <select id="modOutcome">
                <option value="used_merchant_digpay">Digital Merchant Payment</option>
                <option value="used_any_digpay">Any Digital Payment</option>
                <option value="is_dormant_fi_account">FI Account Dormancy</option>
              </select>
            </div>
            <div class="ctrl">
              <label for="modSpec">Nested Specification</label>
              <select id="modSpec"></select>
            </div>
          </div>
          <div>
            <div class="seg-group" id="modScaleSeg">
              <button class="seg-btn active" data-scale="ame">AME (pp)</button>
              <button class="seg-btn" data-scale="or">Odds Ratio</button>
            </div>
          </div>
        </div>

        <div class="callout teal" id="modMetaBanner"></div>
        <div class="chart-box" id="chartForest"></div>
        <div class="table-wrap" style="margin-top:14px;">
          <table id="modTable">
            <thead>
              <tr>
                <th>Predictor</th>
                <th class="num">AME (pp)</th>
                <th class="num">95% CI (pp)</th>
                <th class="num">Odds Ratio</th>
                <th class="num">OR 95% CI</th>
                <th class="num">p-value</th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
      </div>

      <!-- Interactive Persona Adoption Probability Simulator -->
      <div class="card">
        <div class="card-head">
          <div>
            <div class="card-title">Interactive Persona Adoption Probability Predictor</div>
            <div class="card-subtitle">Live predictions computed directly from the exact fitted survey-weighted GLM Binomial coefficients (M2/M3)</div>
          </div>
          <span class="badge teal">Real-time In-Browser Model Inference</span>
        </div>
        <div class="slider-grid" style="grid-template-columns:repeat(5, minmax(0, 1fr));margin-top:0;">
          <div class="ctrl" style="min-width:0;"><label for="pGender">Gender</label><select id="pGender"><option value="1">Female</option><option value="0">Male</option></select></div>
          <div class="ctrl" style="min-width:0;"><label for="pArea">Geography</label><select id="pArea"><option value="1">Rural</option><option value="0">Urban</option></select></div>
          <div class="ctrl" style="min-width:0;"><label for="pAge">Age Group</label><select id="pAge"><option value="15-24 (Youth)">15–24</option><option value="25-34 (Young Adult)" selected>25–34</option><option value="35-49 (Mid-Career)">35–49</option><option value="50+ (Older Adult)">50+</option></select></div>
          <div class="ctrl" style="min-width:0;"><label for="pEduc">Education</label><select id="pEduc"><option value="Primary or less">Primary ≤</option><option value="Secondary" selected>Secondary</option><option value="Tertiary or more">Tertiary+</option></select></div>
          <div class="ctrl" style="min-width:0;"><label for="pInc">Income Quintile</label><select id="pInc"><option value="1">Q1 Poorest</option><option value="2" selected>Q2 Second</option><option value="3">Q3 Middle</option><option value="4">Q4 Fourth</option><option value="5">Q5 Richest</option></select></div>
        </div>
        <div class="chip-row" style="margin-top:12px;" id="personaToggles">
          <button type="button" class="chip active-filter" data-pkey="in_workforce"><span class="check">✓</span>In Workforce</button>
          <button type="button" class="chip active-filter" data-pkey="owns_mobile"><span class="check">✓</span>Owns Mobile</button>
          <button type="button" class="chip active-filter" data-pkey="has_internet"><span class="check">✓</span>Has Internet</button>
          <button type="button" class="chip" data-pkey="has_debit_card">Debit Card</button>
          <button type="button" class="chip" data-pkey="saved_formal">Formal Saving</button>
          <button type="button" class="chip" data-pkey="received_wages_account">Digital Wage</button>
          <button type="button" class="chip" data-pkey="received_transfers_account">Digital Govt Transfer</button>
        </div>
        <div class="ab-grid" style="margin-bottom:0;">
          <div class="ab-kpi">
            <div class="lbl">Predicted FI Dormancy Risk</div>
            <div class="val" id="predDorm" style="color:var(--coral);">--</div>
            <div class="sub" id="predDormNote">M2 (Digital Access)</div>
          </div>
          <div class="ab-kpi teal">
            <div class="lbl">Predicted Any Digital Pay</div>
            <div class="val" id="predDig">--</div>
            <div class="sub" id="predDigNote">M3 (Full Ecosystem)</div>
          </div>
          <div class="ab-kpi">
            <div class="lbl">Predicted Merchant Digital Pay</div>
            <div class="val" id="predMer">--</div>
            <div class="sub" id="predMerCF">--</div>
          </div>
        </div>
      </div>

      <!-- Visual Model Diagnostics (ROC & Calibration) -->
      <div class="card">
        <div class="card-head">
          <div>
            <div class="card-title">Out-of-Sample Visual Diagnostics (5-Fold Stratified CV, Weighted)</div>
            <div class="card-subtitle">Digital Merchant Payment discrimination &amp; probability calibration — Logistic Regression tracks the 45° diagonal cleanly</div>
          </div>
        </div>
        <div class="legend">
          <span class="legend-item"><span class="legend-dot" style="background:var(--navy)"></span>Logistic Regression</span>
          <span class="legend-item"><span class="legend-dot" style="background:var(--teal)"></span>Random Forest</span>
          <span class="legend-item"><span class="legend-dot" style="background:var(--coral)"></span>Gradient Boosting</span>
        </div>
        <div class="grid-2">
          <div class="chart-box" id="chartROC"></div>
          <div class="chart-box" id="chartCal"></div>
        </div>
      </div>

      <div class="grid-asym">
        <div class="card">
          <div class="card-head">
            <div>
              <div class="card-title">Field Experiment Power &amp; Sample Size Designer (A/B RCT)</div>
              <div class="card-subtitle">Two-sided α test powered directly from Findex India empirical baselines</div>
            </div>
          </div>
          <div class="ctrl" style="max-width:100%;margin-bottom:10px;">
            <label for="abPreset">Empirical Baseline Scenario</label>
            <select id="abPreset">
              <option value="3.11">Rural Women — Digital Merchant Payment (Baseline 3.11%)</option>
              <option value="23.25">Connected Women (Mobile+Internet) — Merchant Pay (Baseline 23.25%)</option>
              <option value="57.60">Female FI Holders — Active Account Share (Baseline 57.60%)</option>
              <option value="30.39">Rural Adults — Any Digital Payment (Baseline 30.39%)</option>
            </select>
          </div>
          <div class="slider-grid">
            <div class="slider-box">
              <div class="top"><span>Baseline %</span><span class="num" id="lblBase">3.1%</span></div>
              <input type="range" id="abBase" min="1" max="80" step="0.5" value="3.1">
            </div>
            <div class="slider-box">
              <div class="top"><span>Target Lift (MDE)</span><span class="num" id="lblLift">+4.0 pp</span></div>
              <input type="range" id="abLift" min="1" max="15" step="0.5" value="4.0">
            </div>
            <div class="slider-box">
              <div class="top"><span>Cluster DEFF</span><span class="num" id="lblDeff">1.0×</span></div>
              <input type="range" id="abDeff" min="1" max="3" step="0.2" value="1.0">
            </div>
            <div class="slider-box">
              <div class="top"><span>Alpha / Power</span><span class="num" id="lblAP">5% / 80%</span></div>
              <select id="abAlphaPower" style="width:100%;padding:5px 8px;font-size:0.78rem;">
                <option value="0.05|0.80">α=0.05, 80% power</option>
                <option value="0.05|0.90">α=0.05, 90% power</option>
                <option value="0.01|0.80">α=0.01, 80% power</option>
              </select>
            </div>
          </div>

          <div class="ab-grid">
            <div class="ab-kpi">
              <div class="lbl">Required n / Arm</div>
              <div class="val" id="abPerArm">--</div>
              <div class="sub" id="abIndivNote">Individual RCT equivalent</div>
            </div>
            <div class="ab-kpi teal">
              <div class="lbl">Total 2-Arm Sample</div>
              <div class="val" id="abTotal">--</div>
              <div class="sub">Treatment + Control</div>
            </div>
            <div class="ab-kpi">
              <div class="lbl">Endline Target</div>
              <div class="val" id="abEndline">--</div>
              <div class="sub" id="abRelLift">--</div>
            </div>
          </div>

          <div class="card-subtitle" style="margin-bottom:6px;font-weight:600;color:var(--text);">Sensitivity Curve: Required Sample per Arm vs. Target Lift (MDE)</div>
          <div class="chart-box" id="chartPowerCurve"></div>
        </div>

        <div class="card">
          <div class="card-head">
            <div>
              <div class="card-title">5-Fold CV Model Benchmark</div>
              <div class="card-subtitle">Out-of-sample survey-weighted metrics comparing parametric logit vs. tree ensembles</div>
            </div>
          </div>
          <div class="table-wrap">
            <table id="cvTable">
              <thead>
                <tr>
                  <th>Outcome</th>
                  <th>Model</th>
                  <th class="num">ROC-AUC</th>
                  <th class="num">PR-AUC</th>
                  <th class="num">Brier</th>
                </tr>
              </thead>
              <tbody></tbody>
            </table>
          </div>
          <div class="callout" style="margin-top:14px;margin-bottom:0;">
            <strong>Key takeaway:</strong> Survey-weighted Logistic Regression achieves the highest out-of-sample ROC-AUC on both <strong>digital merchant payments (0.8650)</strong> and <strong>any digital payment (0.7278)</strong> while delivering lower Brier scores and interpretable marginal effects.
          </div>
        </div>
      </div>
    </section>
  </main>
</div>

<footer>
  <span>Source: World Bank Global Findex 2021 India Microdata (N = 3,000, post-stratification weighted).</span>
  <span>*FI Account Dormancy is conditional on formal financial institution account holders (n = 2,328).</span>
</footer>

<script>
const DATA = __PAYLOAD_JSON__;

// Column index map for DATA.rows tuples
const C = {
  wgt: 0, gender: 1, area: 2, age_group: 3, educ_label: 4,
  inc_label: 5, inc_tier: 6, workforce_status: 7, digital_access_tier: 8,
  inclusion_stage: 9, acc: 10, fi: 11, mob: 12, dorm: 13,
  dig: 14, mer: 15, inst: 16, onl: 17, deb: 18, sav: 19,
  trf: 20, pen: 21, wag: 22, utl: 23
};

const PAL = {
  navy: "#1b365d",
  teal: "#0f766e",
  coral: "#c2410c",
  amber: "#d97706",
  slate: "#94a3b8",
  muted: "#64748b",
  grid: "#e2e8f0",
  ink: "#0f172a"
};

// Filter state (sets of selected category indices)
const FILTER_DEFS = [
  { key: "gender", label: "Gender", short: null },
  { key: "area", label: "Geography", short: null },
  { key: "age_group", label: "Age Group", short: ["15–24", "25–34", "35–49", "50+"] },
  { key: "educ_label", label: "Education", short: ["Primary ≤", "Secondary", "Tertiary+", "DK/Ref"] },
  { key: "inc_tier", label: "Income Tier", short: ["Poorest 40%", "Middle 20%", "Richest 40%"] },
  { key: "digital_access_tier", label: "Digital Access", short: ["No Mobile", "Mobile Only", "Mobile+Net", "DK/Ref"] }
];

const state = {
  filters: {},
  barrierSlice: "Overall",
  modScale: "ame"
};

// Empty Set means "All (no filter applied)" for that dimension — unmistakable UX!
function initFilters() {
  FILTER_DEFS.forEach(def => {
    state.filters[def.key] = new Set();
  });
}

function getActiveFilterCount() {
  let count = 0;
  FILTER_DEFS.forEach(def => { count += state.filters[def.key].size; });
  return count;
}

function renderFilterChips() {
  const container = document.getElementById("filterContainer");
  container.innerHTML = "";

  const activeCount = getActiveFilterCount();
  const resetBtn = document.getElementById("resetFilters");
  if (activeCount > 0) {
    resetBtn.disabled = false;
    resetBtn.classList.add("has-filters");
    resetBtn.textContent = `Clear (${activeCount})`;
  } else {
    resetBtn.disabled = true;
    resetBtn.classList.remove("has-filters");
    resetBtn.textContent = "All Shown";
  }

  FILTER_DEFS.forEach(def => {
    const sel = state.filters[def.key];
    const grp = document.createElement("div");
    grp.className = "filter-group";

    const lblRow = document.createElement("div");
    lblRow.className = "filter-label-row";
    const lbl = document.createElement("span");
    lbl.className = "filter-label";
    lbl.textContent = def.label;
    const status = document.createElement("span");
    status.className = "filter-status" + (sel.size > 0 ? " filtered" : "");
    status.textContent = sel.size > 0 ? `${sel.size} selected` : "All";
    lblRow.appendChild(lbl);
    lblRow.appendChild(status);
    grp.appendChild(lblRow);

    const row = document.createElement("div");
    row.className = "chip-row";

    // Explicit "All" chip per group
    const allBtn = document.createElement("button");
    allBtn.type = "button";
    allBtn.className = "chip all-pill" + (sel.size === 0 ? " active" : "");
    allBtn.textContent = "All";
    allBtn.addEventListener("click", () => {
      if (sel.size === 0) return;
      sel.clear();
      renderFilterChips();
      updateAll();
    });
    row.appendChild(allBtn);

    DATA.cats[def.key].forEach((val, idx) => {
      const isSelected = sel.has(idx);
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip" + (isSelected ? " active-filter" : "");
      const labelText = def.short ? def.short[idx] : val;
      btn.innerHTML = isSelected ? `<span class="check">✓</span>${labelText}` : labelText;
      btn.title = isSelected ? `Remove filter: ${val}` : `Filter to: ${val}`;
      btn.addEventListener("click", () => {
        if (sel.has(idx)) sel.delete(idx);
        else sel.add(idx);
        // If user explicitly checked every option, normalize back to "All"
        if (sel.size === DATA.cats[def.key].length) sel.clear();
        renderFilterChips();
        updateAll();
      });
      row.appendChild(btn);
    });
    grp.appendChild(row);
    container.appendChild(grp);
  });
}

function renderActiveFilterBar(filteredCount, popSharePct) {
  const bar = document.getElementById("activeFilterBar");
  const activeCount = getActiveFilterCount();
  if (activeCount === 0) {
    bar.className = "active-bar";
    bar.innerHTML = `<div class="active-tags"><strong>Viewing:</strong> All Indian Adults (100.0% of survey-weighted population · n = ${filteredCount.toLocaleString()})</div><span style="font-size:0.73rem;">No filters applied</span>`;
    return;
  }

  bar.className = "active-bar filtered";
  const tagsWrap = document.createElement("div");
  tagsWrap.className = "active-tags";
  const lead = document.createElement("span");
  lead.innerHTML = `<strong>Filtered (${popSharePct.toFixed(1)}% of adults · n = ${filteredCount.toLocaleString()}):</strong>`;
  tagsWrap.appendChild(lead);

  FILTER_DEFS.forEach(def => {
    state.filters[def.key].forEach(idx => {
      const labelText = def.short ? def.short[idx] : DATA.cats[def.key][idx];
      const tag = document.createElement("span");
      tag.className = "active-tag";
      tag.innerHTML = `${def.label}: ${labelText} `;
      const xBtn = document.createElement("button");
      xBtn.type = "button";
      xBtn.title = `Remove ${labelText}`;
      xBtn.textContent = "×";
      xBtn.addEventListener("click", () => {
        state.filters[def.key].delete(idx);
        renderFilterChips();
        updateAll();
      });
      tag.appendChild(xBtn);
      tagsWrap.appendChild(tag);
    });
  });

  const clearBtn = document.createElement("button");
  clearBtn.type = "button";
  clearBtn.className = "clear-inline";
  clearBtn.textContent = "Clear all filters";
  clearBtn.addEventListener("click", () => {
    initFilters();
    renderFilterChips();
    updateAll();
  });

  bar.innerHTML = "";
  bar.appendChild(tagsWrap);
  bar.appendChild(clearBtn);
}

function getFilteredRows() {
  const f = state.filters;
  return DATA.rows.filter(r =>
    (f.gender.size === 0 || f.gender.has(r[C.gender])) &&
    (f.area.size === 0 || f.area.has(r[C.area])) &&
    (f.age_group.size === 0 || f.age_group.has(r[C.age_group])) &&
    (f.educ_label.size === 0 || f.educ_label.has(r[C.educ_label])) &&
    (f.inc_tier.size === 0 || f.inc_tier.has(r[C.inc_tier])) &&
    (f.digital_access_tier.size === 0 || f.digital_access_tier.has(r[C.digital_access_tier]))
  );
}

// Taylor-linearized weighted proportion estimator
function weightedStats(rows, getter) {
  let wSum = 0, wySum = 0, w2Sum = 0, n = 0;
  for (let i = 0; i < rows.length; i++) {
    const y = getter(rows[i]);
    if (y === null || y === undefined) continue;
    const w = rows[i][C.wgt];
    wSum += w;
    wySum += w * y;
    w2Sum += w * w;
    n++;
  }
  if (n === 0 || wSum === 0) return { p: 0, lo: 0, hi: 0, se: 0, n: 0, nEff: 0 };
  const p = wySum / wSum;
  let vNum = 0;
  for (let i = 0; i < rows.length; i++) {
    const y = getter(rows[i]);
    if (y === null || y === undefined) continue;
    const w = rows[i][C.wgt];
    const d = y - p;
    vNum += w * w * d * d;
  }
  let v = vNum / (wSum * wSum);
  if (n > 1) v *= n / (n - 1);
  const se = Math.sqrt(v);
  return {
    p: p * 100,
    lo: Math.max(0, (p - 1.96 * se) * 100),
    hi: Math.min(100, (p + 1.96 * se) * 100),
    se: se * 100,
    n,
    nEff: (wSum * wSum) / w2Sum
  };
}

// Tooltip helpers
const tooltip = document.getElementById("tooltip");
function showTip(evt, html) {
  tooltip.innerHTML = html;
  tooltip.style.opacity = "1";
  const pad = 14;
  let x = evt.clientX + pad;
  let y = evt.clientY + pad;
  const tw = tooltip.offsetWidth || 220;
  const th = tooltip.offsetHeight || 70;
  if (x + tw > window.innerWidth - 10) x = evt.clientX - tw - pad;
  if (y + th > window.innerHeight - 10) y = evt.clientY - th - pad;
  tooltip.style.left = x + "px";
  tooltip.style.top = y + "px";
}
function hideTip() { tooltip.style.opacity = "0"; }

function svgEl(tag, attrs = {}) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  return el;
}

function fmtP(p) {
  if (p < 0.0001) return "<0.0001";
  if (p < 0.001) return "<0.001";
  return p.toFixed(4);
}

// Generic Horizontal Bar Chart with optional 95% CI whiskers
function drawHBar(containerId, items, opts = {}) {
  const box = document.getElementById(containerId);
  box.innerHTML = "";
  const W = opts.width || 560;
  const margin = opts.margin || { top: 8, right: 66, bottom: 26, left: 175 };
  const barH = opts.barH || 24;
  const gap = opts.gap || 11;
  const H = margin.top + margin.bottom + items.length * (barH + gap) - gap;
  const iw = W - margin.left - margin.right;
  const maxX = opts.maxX || Math.max(20, Math.ceil(Math.max(...items.map(d => d.hi ?? d.val)) / 10) * 10 + 5);

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });

  // Grid & ticks
  const step = maxX <= 40 ? 10 : 20;
  for (let t = 0; t <= maxX; t += step) {
    const x = margin.left + (t / maxX) * iw;
    svg.appendChild(svgEl("line", { x1: x, y1: margin.top, x2: x, y2: H - margin.bottom, stroke: PAL.grid, "stroke-dasharray": t === 0 ? "none" : "3,3" }));
    const tx = svgEl("text", { x, y: H - margin.bottom + 16, "text-anchor": "middle", fill: PAL.muted, "font-size": 10.5 });
    tx.textContent = t + "%";
    svg.appendChild(tx);
  }

  items.forEach((d, idx) => {
    const y = margin.top + idx * (barH + gap);
    const bw = Math.max(0, (d.val / maxX) * iw);
    const lbl = svgEl("text", { x: margin.left - 9, y: y + barH / 2 + 3.5, "text-anchor": "end", fill: "#334155", "font-size": 11 });
    lbl.textContent = d.label;
    svg.appendChild(lbl);

    const rect = svgEl("rect", {
      x: margin.left, y, width: bw, height: barH, rx: 4,
      fill: d.color || PAL.navy, opacity: "0.92", style: "cursor:pointer;transition:opacity 0.12s"
    });
    rect.addEventListener("mousemove", e => {
      rect.setAttribute("opacity", "1");
      const ciTxt = d.lo !== undefined ? `<br>95% CI: [${d.lo.toFixed(1)}%, ${d.hi.toFixed(1)}%]` : "";
      const nTxt = d.n !== undefined ? `<br>n = ${d.n.toLocaleString()}` : "";
      showTip(e, `<strong>${d.fullLabel || d.label}</strong><br>Weighted: <strong>${d.val.toFixed(2)}%</strong>${ciTxt}${nTxt}`);
    });
    rect.addEventListener("mouseleave", () => { rect.setAttribute("opacity", "0.92"); hideTip(); });
    svg.appendChild(rect);

    let labelX = margin.left + bw + 7;
    if (d.lo !== undefined && d.hi !== undefined) {
      const x1 = margin.left + (d.lo / maxX) * iw;
      const x2 = margin.left + (d.hi / maxX) * iw;
      const cy = y + barH / 2;
      svg.appendChild(svgEl("line", { x1, y1: cy, x2, y2: cy, stroke: PAL.ink, "stroke-width": 1.3 }));
      svg.appendChild(svgEl("line", { x1, y1: cy - 4, x2: x1, y2: cy + 4, stroke: PAL.ink, "stroke-width": 1.3 }));
      svg.appendChild(svgEl("line", { x1: x2, y1: cy - 4, x2: x2, y2: cy + 4, stroke: PAL.ink, "stroke-width": 1.3 }));
      labelX = x2 + 7;
    }

    const vt = svgEl("text", { x: labelX, y: y + barH / 2 + 3.5, fill: PAL.ink, "font-size": 10.5, "font-weight": 700 });
    vt.textContent = d.val.toFixed(1) + "%";
    svg.appendChild(vt);
  });

  box.appendChild(svg);
}

// Generic Vertical Bar Chart with 95% CI whiskers
function drawVBar(containerId, items, opts = {}) {
  const box = document.getElementById(containerId);
  box.innerHTML = "";
  const W = opts.width || 560;
  const H = opts.height || 295;
  const margin = opts.margin || { top: 28, right: 16, bottom: 48, left: 44 };
  const iw = W - margin.left - margin.right;
  const ih = H - margin.top - margin.bottom;
  const rawMax = Math.max(20, ...items.map(d => d.hi ?? d.val));
  const maxY = opts.maxY || Math.min(110, Math.ceil(rawMax / 10) * 10 + 10);

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
  const step = maxY <= 50 ? 10 : 20;
  for (let t = 0; t <= maxY; t += step) {
    const y = margin.top + ih - (t / maxY) * ih;
    svg.appendChild(svgEl("line", { x1: margin.left, y1: y, x2: W - margin.right, y2: y, stroke: PAL.grid, "stroke-dasharray": t === 0 ? "none" : "3,3" }));
    const tx = svgEl("text", { x: margin.left - 7, y: y + 3.5, "text-anchor": "end", fill: PAL.muted, "font-size": 10.5 });
    tx.textContent = t + "%";
    svg.appendChild(tx);
  }

  const slot = iw / items.length;
  const barW = Math.min(62, slot * 0.62);

  items.forEach((d, idx) => {
    const cx = margin.left + slot * idx + slot / 2;
    const bh = Math.max(0, (d.val / maxY) * ih);
    const y = margin.top + ih - bh;
    const rect = svgEl("rect", {
      x: cx - barW / 2, y, width: barW, height: bh, rx: 5,
      fill: d.color || PAL.navy, opacity: "0.92", style: "cursor:pointer"
    });
    rect.addEventListener("mousemove", e => {
      rect.setAttribute("opacity", "1");
      const ciTxt = d.lo !== undefined ? `<br>95% CI: [${d.lo.toFixed(1)}%, ${d.hi.toFixed(1)}%]` : "";
      const nTxt = d.n !== undefined ? `<br>n = ${d.n.toLocaleString()}` : "";
      showTip(e, `<strong>${d.fullLabel || d.label}</strong><br>Weighted: <strong>${d.val.toFixed(2)}%</strong>${ciTxt}${nTxt}`);
    });
    rect.addEventListener("mouseleave", () => { rect.setAttribute("opacity", "0.92"); hideTip(); });
    svg.appendChild(rect);

    let lblY = y - 7;
    if (d.lo !== undefined && d.hi !== undefined) {
      const y1 = margin.top + ih - (d.lo / maxY) * ih;
      const y2 = margin.top + ih - (d.hi / maxY) * ih;
      svg.appendChild(svgEl("line", { x1: cx, y1, x2: cx, y2, stroke: PAL.ink, "stroke-width": 1.3 }));
      svg.appendChild(svgEl("line", { x1: cx - 4, y1, x2: cx + 4, y2: y1, stroke: PAL.ink, "stroke-width": 1.3 }));
      svg.appendChild(svgEl("line", { x1: cx - 4, y1: y2, x2: cx + 4, y2, stroke: PAL.ink, "stroke-width": 1.3 }));
      lblY = y2 - 7;
    }

    const vt = svgEl("text", { x: cx, y: lblY, "text-anchor": "middle", fill: PAL.ink, "font-size": 10.5, "font-weight": 700 });
    vt.textContent = d.val.toFixed(1) + "%";
    svg.appendChild(vt);

    // Support 2-line x labels
    const lines = String(d.label).split("\n");
    lines.forEach((ln, li) => {
      const xl = svgEl("text", { x: cx, y: H - margin.bottom + 16 + li * 13, "text-anchor": "middle", fill: "#334155", "font-size": 10.2 });
      xl.textContent = ln;
      svg.appendChild(xl);
    });
  });
  box.appendChild(svg);
}

// Grouped Bar Chart for Age Push vs Pull
function drawGroupedBars(containerId, groups, seriesDefs) {
  const box = document.getElementById(containerId);
  box.innerHTML = "";
  const W = 980, H = 290;
  const margin = { top: 20, right: 20, bottom: 38, left: 46 };
  const iw = W - margin.left - margin.right;
  const ih = H - margin.top - margin.bottom;
  const maxVal = Math.max(25, ...groups.flatMap(g => g.vals));
  const maxY = Math.ceil(maxVal / 10) * 10 + 5;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
  for (let t = 0; t <= maxY; t += 10) {
    const y = margin.top + ih - (t / maxY) * ih;
    svg.appendChild(svgEl("line", { x1: margin.left, y1: y, x2: W - margin.right, y2: y, stroke: PAL.grid, "stroke-dasharray": t === 0 ? "none" : "3,3" }));
    const tx = svgEl("text", { x: margin.left - 8, y: y + 3.5, "text-anchor": "end", fill: PAL.muted, "font-size": 10.5 });
    tx.textContent = t + "%";
    svg.appendChild(tx);
  }

  const slot = iw / groups.length;
  const innerSlot = slot * 0.72;
  const bw = innerSlot / seriesDefs.length - 4;

  groups.forEach((g, gi) => {
    const gStart = margin.left + gi * slot + (slot - innerSlot) / 2;
    seriesDefs.forEach((sd, si) => {
      const val = g.vals[si];
      const bh = (val / maxY) * ih;
      const x = gStart + si * (bw + 4);
      const y = margin.top + ih - bh;
      const rect = svgEl("rect", { x, y, width: bw, height: bh, rx: 3.5, fill: sd.color, opacity: "0.92", style: "cursor:pointer" });
      rect.addEventListener("mousemove", e => {
        rect.setAttribute("opacity", "1");
        showTip(e, `<strong>${g.label}</strong><br>${sd.name}: <strong>${val.toFixed(1)}%</strong>`);
      });
      rect.addEventListener("mouseleave", () => { rect.setAttribute("opacity", "0.92"); hideTip(); });
      svg.appendChild(rect);

      const vt = svgEl("text", { x: x + bw / 2, y: y - 5, "text-anchor": "middle", fill: "#334155", "font-size": 9.8, "font-weight": 700 });
      vt.textContent = val.toFixed(1);
      svg.appendChild(vt);
    });
    const xl = svgEl("text", { x: margin.left + gi * slot + slot / 2, y: H - 12, "text-anchor": "middle", fill: "#334155", "font-size": 11.2, "font-weight": 600 });
    xl.textContent = g.label;
    svg.appendChild(xl);
  });
  box.appendChild(svg);
}

// Slope chart for Adjusted Gender x Internet Interaction
function drawSlope(containerId, outcomeKey, title) {
  const box = document.getElementById(containerId);
  box.innerHTML = "";
  const W = 490, H = 265;
  const margin = { top: 36, right: 74, bottom: 40, left: 74 };
  const iw = W - margin.left - margin.right;
  const ih = H - margin.top - margin.bottom;

  const rows = DATA.inter_adj.filter(r => r.outcome === outcomeKey && r.panel.includes("Internet"));
  const getV = (g, c) => rows.find(r => r.gender === g && r.condition === c)?.adj_pred_pct ?? 0;

  const f0 = getV("Female", "Mobile Only (No Internet)");
  const f1 = getV("Female", "Mobile + Internet");
  const m0 = getV("Male", "Mobile Only (No Internet)");
  const m1 = getV("Male", "Mobile + Internet");

  const maxY = Math.ceil(Math.max(f0, f1, m0, m1) / 10) * 10 + 10;
  const minY = Math.max(0, Math.floor(Math.min(f0, f1, m0, m1) / 10) * 10 - 5);
  const yScale = v => margin.top + ih - ((v - minY) / (maxY - minY)) * ih;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
  const tEl = svgEl("text", { x: W / 2, y: 18, "text-anchor": "middle", fill: PAL.ink, "font-size": 12.2, "font-weight": 700 });
  tEl.textContent = title;
  svg.appendChild(tEl);

  [minY, (minY + maxY) / 2, maxY].forEach(t => {
    const y = yScale(t);
    svg.appendChild(svgEl("line", { x1: margin.left, y1: y, x2: W - margin.right, y2: y, stroke: PAL.grid, "stroke-dasharray": "3,3" }));
  });

  const x0 = margin.left + 20;
  const x1 = W - margin.right - 20;

  const drawSeries = (v0, v1, color, name) => {
    svg.appendChild(svgEl("line", { x1: x0, y1: yScale(v0), x2: x1, y2: yScale(v1), stroke: color, "stroke-width": 3.2 }));
    [[x0, v0, "Mobile Only"], [x1, v1, "Mobile + Internet"]].forEach(([x, v, cLbl], idx) => {
      const c = svgEl("circle", { cx: x, cy: yScale(v), r: 6.5, fill: color, stroke: "#fff", "stroke-width": 2, style: "cursor:pointer" });
      c.addEventListener("mousemove", e => showTip(e, `<strong>${name} · ${cLbl}</strong><br>Adjusted Probability: <strong>${v.toFixed(1)}%</strong><br>Internet Lift: <strong>+${(v1 - v0).toFixed(1)} pp</strong>`));
      c.addEventListener("mouseleave", hideTip);
      svg.appendChild(c);

      const txt = svgEl("text", {
        x: idx === 0 ? x - 12 : x + 12,
        y: yScale(v) + 4,
        "text-anchor": idx === 0 ? "end" : "start",
        fill: color, "font-size": 11, "font-weight": 700
      });
      txt.textContent = `${v.toFixed(1)}%`;
      svg.appendChild(txt);
    });
  };

  drawSeries(f0, f1, PAL.coral, "Female");
  drawSeries(m0, m1, PAL.navy, "Male");

  [[x0, "Mobile Only"], [x1, "Mobile + Internet"]].forEach(([x, lbl]) => {
    const xl = svgEl("text", { x, y: H - 14, "text-anchor": "middle", fill: "#334155", "font-size": 11, "font-weight": 600 });
    xl.textContent = lbl;
    svg.appendChild(xl);
  });

  // Gap annotation
  const gapTxt = svgEl("text", { x: (x0 + x1) / 2, y: H - 2, "text-anchor": "middle", fill: PAL.muted, "font-size": 9.8 });
  gapTxt.textContent = `Lift: Men +${(m1 - m0).toFixed(1)} pp vs Women +${(f1 - f0).toFixed(1)} pp (gap at Internet: −${(m1 - f1).toFixed(1)} pp)`;
  svg.appendChild(gapTxt);

  box.appendChild(svg);
}

// Forest Plot for Econometric Models
function drawForest(containerId, terms, scale) {
  const box = document.getElementById(containerId);
  box.innerHTML = "";
  const sorted = [...terms].sort((a, b) => (scale === "ame" ? a.ame_pp - b.ame_pp : a.odds_ratio - b.odds_ratio));

  const W = 940;
  const margin = { top: 14, right: 64, bottom: 28, left: 225 };
  const rowH = 26;
  const H = margin.top + margin.bottom + sorted.length * rowH;
  const iw = W - margin.left - margin.right;

  let minX, maxX, refVal, xScale, tickVals, fmtTick;
  if (scale === "ame") {
    minX = Math.min(-10, Math.floor(Math.min(...sorted.map(t => t.ci_low_pp)) / 5) * 5 - 2);
    maxX = Math.max(10, Math.ceil(Math.max(...sorted.map(t => t.ci_high_pp)) / 5) * 5 + 2);
    refVal = 0;
    xScale = v => margin.left + ((v - minX) / (maxX - minX)) * iw;
    tickVals = [];
    const step = (maxX - minX) > 45 ? 10 : 5;
    for (let v = Math.ceil(minX / step) * step; v <= maxX; v += step) tickVals.push(v);
    fmtTick = v => (v > 0 ? "+" : "") + v + " pp";
  } else {
    const lows = sorted.map(t => Math.max(0.1, t.or_ci_low));
    const highs = sorted.map(t => Math.min(40, t.or_ci_high));
    minX = Math.log10(Math.min(0.25, Math.min(...lows)));
    maxX = Math.log10(Math.max(4, Math.max(...highs)));
    refVal = 1;
    xScale = v => margin.left + ((Math.log10(Math.max(0.08, Math.min(50, v))) - minX) / (maxX - minX)) * iw;
    tickVals = [0.25, 0.5, 1, 2, 4, 8, 16].filter(v => Math.log10(v) >= minX - 0.05 && Math.log10(v) <= maxX + 0.05);
    fmtTick = v => v + "×";
  }

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
  tickVals.forEach(t => {
    const x = xScale(t);
    const isRef = t === refVal;
    svg.appendChild(svgEl("line", {
      x1: x, y1: margin.top, x2: x, y2: H - margin.bottom,
      stroke: isRef ? PAL.ink : PAL.grid, "stroke-width": isRef ? 1.4 : 1,
      "stroke-dasharray": isRef ? "4,3" : "2,3"
    }));
    const tx = svgEl("text", { x, y: H - margin.bottom + 16, "text-anchor": "middle", fill: isRef ? PAL.ink : PAL.muted, "font-size": 10.5, "font-weight": isRef ? 700 : 400 });
    tx.textContent = fmtTick(t);
    svg.appendChild(tx);
  });

  sorted.forEach((t, i) => {
    const cy = margin.top + i * rowH + rowH / 2;
    if (i % 2 === 0) {
      svg.appendChild(svgEl("rect", { x: margin.left, y: cy - rowH / 2, width: iw, height: rowH, fill: "#f8fafc" }));
    }
    const val = scale === "ame" ? t.ame_pp : t.odds_ratio;
    const lo = scale === "ame" ? t.ci_low_pp : t.or_ci_low;
    const hi = scale === "ame" ? t.ci_high_pp : t.or_ci_high;
    const isSig = (scale === "ame" ? t.p_value : t.or_p_value) < 0.05;
    const isPos = scale === "ame" ? val >= 0 : val >= 1;
    const col = !isSig ? PAL.slate : (isPos ? PAL.navy : PAL.coral);

    const lbl = svgEl("text", { x: margin.left - 10, y: cy + 3.5, "text-anchor": "end", fill: "#334155", "font-size": 11 });
    lbl.textContent = t.label;
    svg.appendChild(lbl);

    const x1 = xScale(lo), x2 = xScale(hi), xm = xScale(val);
    svg.appendChild(svgEl("line", { x1, y1: cy, x2, y2: cy, stroke: col, "stroke-width": 2.2 }));
    svg.appendChild(svgEl("line", { x1, y1: cy - 4, x2: x1, y2: cy + 4, stroke: col, "stroke-width": 1.6 }));
    svg.appendChild(svgEl("line", { x1: x2, y1: cy - 4, x2: x2, y2: cy + 4, stroke: col, "stroke-width": 1.6 }));

    const dot = svgEl("circle", { cx: xm, cy, r: 5.5, fill: col, stroke: "#fff", "stroke-width": 1.5, style: "cursor:pointer" });
    dot.addEventListener("mousemove", e => {
      showTip(e, `<strong>${t.label}</strong><br>AME: <strong>${t.ame_pp >= 0 ? "+" : ""}${t.ame_pp.toFixed(2)} pp</strong> [${t.ci_low_pp.toFixed(2)}, ${t.ci_high_pp.toFixed(2)}]<br>OR: <strong>${t.odds_ratio.toFixed(3)}</strong> [${t.or_ci_low.toFixed(3)}, ${t.or_ci_high.toFixed(3)}]<br>z = ${t.z.toFixed(2)}, p = ${fmtP(t.p_value)}`);
    });
    dot.addEventListener("mouseleave", hideTip);
    svg.appendChild(dot);

    const txtVal = scale === "ame" ? `${val >= 0 ? "+" : ""}${val.toFixed(1)}` : `${val.toFixed(2)}×`;
    const vt = svgEl("text", { x: W - margin.right + 8, y: cy + 3.5, fill: isSig ? PAL.ink : PAL.muted, "font-size": 10.5, "font-weight": 700 });
    vt.textContent = txtVal;
    svg.appendChild(vt);
  });

  box.appendChild(svg);
}

// Stacked Payment Rails Chart
function drawRailsChart() {
  const box = document.getElementById("chartRails");
  box.innerHTML = "";
  const rails = [...DATA.rails].sort((a, b) => a.share_via_account_among_active_pct - b.share_via_account_among_active_pct);
  const W = 540, margin = { top: 6, right: 20, bottom: 26, left: 175 };
  const barH = 26, gap = 14;
  const H = margin.top + margin.bottom + rails.length * (barH + gap) - gap;
  const iw = W - margin.left - margin.right;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
  [0, 25, 50, 75, 100].forEach(t => {
    const x = margin.left + (t / 100) * iw;
    svg.appendChild(svgEl("line", { x1: x, y1: margin.top, x2: x, y2: H - margin.bottom, stroke: PAL.grid, "stroke-dasharray": t === 0 ? "none" : "3,3" }));
    const tx = svgEl("text", { x, y: H - 8, "text-anchor": "middle", fill: PAL.muted, "font-size": 10.5 });
    tx.textContent = t + "%";
    svg.appendChild(tx);
  });

  rails.forEach((r, idx) => {
    const y = margin.top + idx * (barH + gap);
    const accW = (r.share_via_account_among_active_pct / 100) * iw;
    const lbl = svgEl("text", { x: margin.left - 9, y: y + barH / 2 + 3.5, "text-anchor": "end", fill: "#334155", "font-size": 11 });
    lbl.textContent = r.rail;
    svg.appendChild(lbl);

    svg.appendChild(svgEl("rect", { x: margin.left, y, width: iw, height: barH, rx: 4, fill: "#e2e8f0" }));
    const bar = svgEl("rect", { x: margin.left, y, width: accW, height: barH, rx: 4, fill: PAL.teal, style: "cursor:pointer" });
    bar.addEventListener("mousemove", e => showTip(e, `<strong>${r.rail}</strong><br>Via Account: <strong>${r.share_via_account_among_active_pct.toFixed(1)}%</strong><br>95% CI: [${r.ci_low.toFixed(1)}%, ${r.ci_high.toFixed(1)}%]<br>Active n = ${r.active_n.toLocaleString()}`));
    bar.addEventListener("mouseleave", hideTip);
    svg.appendChild(bar);

    const vt = svgEl("text", { x: margin.left + Math.max(accW / 2, 26), y: y + barH / 2 + 3.5, "text-anchor": "middle", fill: "#fff", "font-size": 10.5, "font-weight": 700 });
    vt.textContent = r.share_via_account_among_active_pct.toFixed(1) + "%";
    svg.appendChild(vt);
  });
  box.appendChild(svg);
}

// Normal inverse CDF (Acklam's rational approximation) for exact JS power calculations
function normInv(p) {
  const a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00];
  const b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01];
  const c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00];
  const d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00];
  const plow = 0.02425, phigh = 1 - plow;
  let q, r;
  if (p < plow) {
    q = Math.sqrt(-2 * Math.log(p));
    return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1);
  }
  if (p <= phigh) {
    q = p - 0.5; r = q * q;
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1);
  }
  q = Math.sqrt(-2 * Math.log(1 - p));
  return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1);
}

function calcArmN(p0Pct, liftPp, alpha, power, deff) {
  const p1 = p0Pct / 100;
  const p2 = Math.min(0.995, p1 + liftPp / 100);
  if (p2 <= p1) return { nIndiv: 0, nAdj: 0, p2 };
  const pBar = 0.5 * (p1 + p2);
  const za = normInv(1 - alpha / 2);
  const zb = normInv(power);
  const num = Math.pow(za * Math.sqrt(2 * pBar * (1 - pBar)) + zb * Math.sqrt(p1 * (1 - p1) + p2 * (1 - p2)), 2);
  const nIndiv = Math.ceil(num / Math.pow(p2 - p1, 2));
  return { nIndiv, nAdj: Math.ceil(nIndiv * deff), p2 };
}

function updateABDesigner() {
  const base = parseFloat(document.getElementById("abBase").value);
  const lift = parseFloat(document.getElementById("abLift").value);
  const deff = parseFloat(document.getElementById("abDeff").value);
  const [alpha, power] = document.getElementById("abAlphaPower").value.split("|").map(Number);

  document.getElementById("lblBase").textContent = base.toFixed(1) + "%";
  document.getElementById("lblLift").textContent = "+" + lift.toFixed(1) + " pp";
  document.getElementById("lblDeff").textContent = deff.toFixed(1) + "×";
  document.getElementById("lblAP").textContent = `${Math.round(alpha * 100)}% / ${Math.round(power * 100)}%`;

  const res = calcArmN(base, lift, alpha, power, deff);
  document.getElementById("abPerArm").textContent = res.nAdj.toLocaleString();
  document.getElementById("abIndivNote").textContent = deff > 1 ? `Individual RCT: ${res.nIndiv.toLocaleString()}/arm` : "Individual randomization";
  document.getElementById("abTotal").textContent = (res.nAdj * 2).toLocaleString();
  document.getElementById("abEndline").textContent = (res.p2 * 100).toFixed(1) + "%";
  document.getElementById("abRelLift").textContent = `+${((lift / base) * 100).toFixed(0)}% relative lift`;

  // Draw power sensitivity curve (lift from 1.5 to 12 pp)
  const box = document.getElementById("chartPowerCurve");
  box.innerHTML = "";
  const pts = [];
  for (let d = 2; d <= 12; d += 0.5) {
    pts.push({ d, n: calcArmN(base, d, alpha, power, deff).nAdj });
  }
  const W = 580, H = 195;
  const margin = { top: 14, right: 20, bottom: 32, left: 56 };
  const iw = W - margin.left - margin.right;
  const ih = H - margin.top - margin.bottom;
  const maxN = Math.max(...pts.map(p => p.n));
  const xScale = d => margin.left + ((d - 2) / 10) * iw;
  const yScale = n => margin.top + ih - (n / maxN) * ih;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
  [0, 0.25, 0.5, 0.75, 1].forEach(frac => {
    const nVal = Math.round(maxN * frac);
    const y = yScale(nVal);
    svg.appendChild(svgEl("line", { x1: margin.left, y1: y, x2: W - margin.right, y2: y, stroke: PAL.grid, "stroke-dasharray": frac === 0 ? "none" : "3,3" }));
    const tx = svgEl("text", { x: margin.left - 8, y: y + 3.5, "text-anchor": "end", fill: PAL.muted, "font-size": 10 });
    tx.textContent = nVal >= 1000 ? (nVal / 1000).toFixed(1) + "k" : nVal;
    svg.appendChild(tx);
  });
  [2, 4, 6, 8, 10, 12].forEach(d => {
    const tx = svgEl("text", { x: xScale(d), y: H - 10, "text-anchor": "middle", fill: PAL.muted, "font-size": 10 });
    tx.textContent = "+" + d + " pp";
    svg.appendChild(tx);
  });

  const pathD = pts.map((p, i) => `${i === 0 ? "M" : "L"}${xScale(p.d)},${yScale(p.n)}`).join(" ");
  svg.appendChild(svgEl("path", { d: pathD, fill: "none", stroke: PAL.teal, "stroke-width": 2.6 }));

  if (lift >= 2 && lift <= 12) {
    const cx = xScale(lift), cy = yScale(res.nAdj);
    svg.appendChild(svgEl("line", { x1: cx, y1: margin.top, x2: cx, y2: H - margin.bottom, stroke: PAL.coral, "stroke-dasharray": "3,3" }));
    const dot = svgEl("circle", { cx, cy, r: 6, fill: PAL.coral, stroke: "#fff", "stroke-width": 2 });
    dot.addEventListener("mousemove", e => showTip(e, `<strong>Current Target: +${lift.toFixed(1)} pp</strong><br>Required: <strong>${res.nAdj.toLocaleString()} / arm</strong>`));
    dot.addEventListener("mouseleave", hideTip);
    svg.appendChild(dot);
  }
  box.appendChild(svg);
}

// Render functions per tab
function updateAll() {
  const rows = getFilteredRows();
  const totalW = DATA.rows.reduce((s, r) => s + r[C.wgt], 0);
  const fW = rows.reduce((s, r) => s + r[C.wgt], 0);
  const fW2 = rows.reduce((s, r) => s + r[C.wgt] * r[C.wgt], 0);
  const nEff = fW2 > 0 ? (fW * fW) / fW2 : 0;

  const popSharePct = (fW / totalW) * 100;
  document.getElementById("metaN").textContent = rows.length.toLocaleString();
  document.getElementById("metaNeff").textContent = Math.round(nEff).toLocaleString();
  document.getElementById("metaShareNote").innerHTML =
    `Showing <strong>${popSharePct.toFixed(1)}%</strong> of India's survey-weighted adult population. All live metrics apply post-stratification weights (<code>wgt</code>) and Taylor-linearized 95% CIs.`;
  renderActiveFilterBar(rows.length, popSharePct);

  const warn = document.getElementById("emptyWarn");
  if (rows.length < 10) { warn.style.display = "block"; return; }
  warn.style.display = "none";

  // KPI strip
  const sAcc = weightedStats(rows, r => r[C.acc]);
  const sDorm = weightedStats(rows, r => r[C.dorm]);
  const sDig = weightedStats(rows, r => r[C.dig]);
  const sMer = weightedStats(rows, r => r[C.mer]);

  document.getElementById("kpiAcc").textContent = sAcc.p.toFixed(1) + "%";
  document.getElementById("kpiAccCi").textContent = `95% CI: [${sAcc.lo.toFixed(1)}%, ${sAcc.hi.toFixed(1)}%]`;
  document.getElementById("kpiDorm").textContent = sDorm.p.toFixed(1) + "%";
  document.getElementById("kpiDormCi").textContent = `n = ${sDorm.n.toLocaleString()} FI holders · [${sDorm.lo.toFixed(1)}%, ${sDorm.hi.toFixed(1)}%]`;
  document.getElementById("kpiDig").textContent = sDig.p.toFixed(1) + "%";
  document.getElementById("kpiDigCi").textContent = `95% CI: [${sDig.lo.toFixed(1)}%, ${sDig.hi.toFixed(1)}%]`;
  document.getElementById("kpiMer").textContent = sMer.p.toFixed(1) + "%";
  document.getElementById("kpiMerCi").textContent = `95% CI: [${sMer.lo.toFixed(1)}%, ${sMer.hi.toFixed(1)}%]`;

  // TAB 1: Funnel
  const funnelItems = [
    ["Any Account", r => r[C.acc], PAL.navy],
    ["Formal FI Account", r => r[C.fi], PAL.navy],
    ["Any Digital Payment (12m)", r => r[C.dig], PAL.teal],
    ["Owns Debit/ATM Card", r => r[C.deb], PAL.navy],
    ["Saved Formally (12m)", r => r[C.sav], PAL.navy],
    ["Digital Merchant Payment", r => r[C.mer], PAL.coral],
    ["In-Store Mobile Pay", r => r[C.inst], PAL.coral],
    ["Bought Goods Online", r => r[C.onl], PAL.coral]
  ].map(([label, fn, color]) => {
    const st = weightedStats(rows, fn);
    return { label, val: st.p, lo: st.lo, hi: st.hi, n: st.n, color };
  });
  drawHBar("chartFunnel", funnelItems, { maxX: 100 });

  const stageLabels = ["Unbanked\n(No Acct)", "Dormant FI\nHolder", "Cash/Trad.\nActive Only", "Non-Merch.\nDigital User", "Digital\nMerch. Payer"];
  const stageCols = [PAL.slate, "#ef4444", PAL.amber, PAL.teal, PAL.navy];
  const stageItems = DATA.cats.inclusion_stage.map((sName, si) => {
    const st = weightedStats(rows, r => (r[C.inclusion_stage] === si ? 1 : 0));
    return { label: stageLabels[si], fullLabel: sName, val: st.p, lo: st.lo, hi: st.hi, n: rows.filter(r => r[C.inclusion_stage] === si).length, color: stageCols[si] };
  });
  drawVBar("chartStages", stageItems, { maxY: 45 });

  // Age push vs pull
  const ageSeries = [
    { name: "Any Digital Payment", key: C.dig, color: PAL.teal },
    { name: "Digital Merchant Payment", key: C.mer, color: PAL.navy },
    { name: "Govt Transfers to Account", key: C.trf, color: PAL.amber },
    { name: "Pension to Account", key: C.pen, color: PAL.coral }
  ];
  document.getElementById("legendAgePush").innerHTML = ageSeries.map(s => `<span class="legend-item"><span class="legend-dot" style="background:${s.color}"></span>${s.name}</span>`).join("");
  const ageGroups = DATA.cats.age_group.map((agName, ai) => {
    const sub = rows.filter(r => r[C.age_group] === ai);
    return { label: agName, vals: ageSeries.map(s => weightedStats(sub, r => r[s.key]).p) };
  });
  drawGroupedBars("chartAgePush", ageGroups, ageSeries);

  // TAB 2: Demographic Gaps
  updateGapView(rows);
}

function updateGapView(rowsArg) {
  const rows = rowsArg || getFilteredRows();
  const dim = document.getElementById("gapDim").value;
  const outKey = document.getElementById("gapOut").value;
  const outMap = {
    mer: { lbl: "Digital Merchant Payment", fullKey: "used_merchant_digpay" },
    dig: { lbl: "Any Digital Payment", fullKey: "used_any_digpay" },
    dorm: { lbl: "FI Account Dormancy (Conditional)", fullKey: "is_dormant_fi_account" },
    acc: { lbl: "Any Account Ownership", fullKey: "has_account" }
  };
  const outInfo = outMap[outKey];
  const dimVals = DATA.cats[dim];
  const barCols = [PAL.coral, PAL.navy, PAL.teal, PAL.amber, "#475569"];
  const items = [];
  dimVals.forEach((v, i) => {
    if (v === "DK/Refused") return;
    const sub = rows.filter(r => r[C[dim]] === i);
    if (sub.length === 0) return;
    const st = weightedStats(sub, r => r[C[outKey]]);
    items.push({ label: v.replace(" (No Internet)", "").replace(" (Second 20%)", "").replace(" (Fourth 20%)", "").replace(" (Middle 20%)", ""), fullLabel: v, val: st.p, lo: st.lo, hi: st.hi, n: st.n, color: barCols[items.length % barCols.length] });
  });

  document.getElementById("gapChartSub").textContent = `${outInfo.lbl} across ${document.getElementById("gapDim").selectedOptions[0].text} (Filtered Cohort)`;
  drawVBar("chartGap", items, { height: 285, width: 540 });

  const maxP = items.length ? Math.max(...items.map(d => d.val)) : 0;
  const tbody = document.querySelector("#gapTable tbody");
  tbody.innerHTML = items.map(d => {
    const gap = d.val - maxP;
    return `<tr>
      <td><strong>${d.fullLabel}</strong></td>
      <td class="num">${d.n.toLocaleString()}</td>
      <td class="num"><strong>${d.val.toFixed(1)}%</strong></td>
      <td class="num">[${d.lo.toFixed(1)}%, ${d.hi.toFixed(1)}%]</td>
      <td class="num">${gap === 0 ? `<span class="pill sig">Top</span>` : `<span class="pill neg">${gap.toFixed(1)} pp</span>`}</td>
    </tr>`;
  }).join("");

  const chiHit = DATA.chi.find(c => c.group_var === dim && c.outcome === outInfo.fullKey);
  const call = document.getElementById("chiCallout");
  if (chiHit) {
    call.innerHTML = `<strong>Full-Sample Rao-Scott Design-Adjusted χ² Test</strong><br>
      χ² = <strong>${chiHit.chi2_rao_scott.toFixed(2)}</strong> (df = ${chiHit.df}), p = <strong>${chiHit.p_rao_scott < 0.0001 ? chiHit.p_rao_scott.toExponential(2) : chiHit.p_rao_scott.toFixed(4)}</strong>,
      Weighted Cramér's V = <strong>${chiHit.cramers_v_weighted.toFixed(3)}</strong>`;
  } else {
    call.innerHTML = "";
  }
}

function updateBarriersView() {
  const sl = state.barrierSlice;
  const dormItems = DATA.barriers
    .filter(b => b.module === "Dormant Account Reasons" && b.slice === sl)
    .sort((a, b) => b.weighted_pct - a.weighted_pct)
    .map(b => ({ label: b.reason, val: b.weighted_pct, lo: b.ci_low, hi: b.ci_high, n: b.n, color: PAL.coral }));
  drawHBar("chartDormBarriers", dormItems, { maxX: 72, margin: { top: 6, right: 56, bottom: 26, left: 210 } });

  const unbItems = DATA.barriers
    .filter(b => b.module === "Unbanked Barriers" && b.slice === sl)
    .sort((a, b) => b.weighted_pct - a.weighted_pct)
    .map(b => ({
      label: b.reason,
      val: b.weighted_pct,
      lo: b.ci_low,
      hi: b.ci_high,
      n: b.n,
      color: b.variable === "unbanked_can_use_alone" ? PAL.teal : PAL.navy
    }));
  drawHBar("chartUnbankedBarriers", unbItems, { maxX: 70, margin: { top: 6, right: 56, bottom: 26, left: 225 } });
}

function renderStaticTables() {
  // COVID & Resilience table
  const cTbody = document.querySelector("#covidTable tbody");
  cTbody.innerHTML = DATA.covid.map(r => {
    const col = r.metric.includes("covid") ? PAL.navy : (r.metric.includes("Cash on Delivery") ? PAL.amber : PAL.coral);
    return `<tr>
      <td>${r.label}</td>
      <td class="num">${r.n.toLocaleString()}</td>
      <td>
        <div class="mini-bar-wrap">
          <div class="mini-bar"><span style="width:${r.weighted_pct}%;background:${col}"></span></div>
          <span style="min-width:44px;text-align:right;font-weight:700;color:var(--text);">${r.weighted_pct.toFixed(1)}%</span>
        </div>
      </td>
    </tr>`;
  }).join("");

  // CV table
  const cvBody = document.querySelector("#cvTable tbody");
  const outNice = { used_any_digpay: "Any Digital", used_merchant_digpay: "Merchant Pay" };
  cvBody.innerHTML = DATA.cv.map(r => {
    const best = r.model.includes("Logistic");
    return `<tr class="${best ? "highlight" : ""}">
      <td>${outNice[r.outcome] || r.outcome}</td>
      <td>${r.model.replace(" (Weighted)", "")}</td>
      <td class="num">${r.roc_auc_weighted.toFixed(4)}</td>
      <td class="num">${r.pr_auc_weighted.toFixed(4)}</td>
      <td class="num">${r.brier_weighted.toFixed(4)}</td>
    </tr>`;
  }).join("");

  // Static slope & rails charts
  drawSlope("chartSlopeAny", "used_any_digpay", "Any Digital Payment (Adjusted %)");
  drawSlope("chartSlopeMer", "used_merchant_digpay", "Digital Merchant Payment (Adjusted %)");
  drawRailsChart();
  drawDecompChart();
  drawHurdleChart();
  drawROCAndCalCharts();
}

// Nonlinear Blinder-Oaxaca / Yun Decomposition Chart
function drawDecompChart() {
  const blocks = [
    { key: "Financial Ecosystem (Debit, Savings, Rails)", label: "Financial Ecosystem", color: PAL.navy },
    { key: "Digital Access (Mobile & Internet)", label: "Mobile & Internet", color: PAL.teal },
    { key: "Income & Workforce", label: "Income & Workforce", color: "#3b82f6" },
    { key: "Education", label: "Education", color: PAL.amber },
    { key: "Age & Other", label: "Age & Other", color: PAL.slate },
    { key: "Unexplained", label: "Unexplained (Norms/Trust)", color: PAL.coral }
  ];
  document.getElementById("legendDecomp").innerHTML = blocks.map(b => `<span class="legend-item"><span class="legend-dot" style="background:${b.color}"></span>${b.label}</span>`).join("");

  const box = document.getElementById("chartDecomp");
  box.innerHTML = "";
  const W = 540, H = 205;
  const margin = { top: 20, right: 98, bottom: 30, left: 118 };
  const iw = W - margin.left - margin.right;
  const maxX = 14;
  const xS = v => margin.left + (v / maxX) * iw;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
  [0, 3, 6, 9, 12].forEach(t => {
    const x = xS(t);
    svg.appendChild(svgEl("line", { x1: x, y1: margin.top, x2: x, y2: H - margin.bottom, stroke: PAL.grid, "stroke-dasharray": t === 0 ? "none" : "3,3" }));
    const tx = svgEl("text", { x, y: H - 10, "text-anchor": "middle", fill: PAL.muted, "font-size": 10 });
    tx.textContent = t + " pp";
    svg.appendChild(tx);
  });

  const rowsMeta = [
    { key: "Gender Gap (Male − Female)", lbl: "Gender Gap\n(M − F)", y: 42 },
    { key: "Rural-Urban Gap (Urban − Rural)", lbl: "Rural-Urban\n(U − R)", y: 112 }
  ];
  const barH = 38;
  const merFac = DATA.fairlie_fac.filter(f => f.outcome === "used_merchant_digpay");
  const merSum = DATA.fairlie_sum.filter(f => f.outcome === "used_merchant_digpay");

  rowsMeta.forEach(rm => {
    const sumRow = merSum.find(s => s.gap_label === rm.key);
    rm.lbl.split("\n").forEach((ln, li) => {
      const tx = svgEl("text", { x: margin.left - 10, y: rm.y + 15 + li * 13, "text-anchor": "end", fill: "#334155", "font-size": 10.5, "font-weight": 650 });
      tx.textContent = ln;
      svg.appendChild(tx);
    });
    let acc = 0;
    blocks.forEach(b => {
      let val = 0;
      if (b.key === "Unexplained") val = sumRow.unexplained_pp;
      else if (b.key === "Age & Other") val = merFac.filter(f => f.gap_label === rm.key && (f.block === "Age & Rurality" || f.block === "Age & Gender")).reduce((s, r) => s + r.contribution_pp, 0);
      else val = merFac.find(f => f.gap_label === rm.key && f.block === b.key)?.contribution_pp ?? 0;

      if (val > 0.05) {
        const rect = svgEl("rect", { x: xS(acc), y: rm.y, width: (val / maxX) * iw, height: barH, fill: b.color, stroke: "#fff", "stroke-width": 1, style: "cursor:pointer" });
        rect.addEventListener("mousemove", e => showTip(e, `<strong>${rm.key}</strong><br>${b.label}: <strong>${val.toFixed(2)} pp</strong> (${((val / sumRow.total_gap_pp) * 100).toFixed(1)}% of gap)`));
        rect.addEventListener("mouseleave", hideTip);
        svg.appendChild(rect);
        if (val >= 1.2) {
          const vt = svgEl("text", { x: xS(acc + val / 2), y: rm.y + barH / 2 + 3.5, "text-anchor": "middle", fill: "#fff", "font-size": 9.8, "font-weight": 700 });
          vt.textContent = val.toFixed(1);
          svg.appendChild(vt);
        }
        acc += val;
      }
    });
    const endTxt = svgEl("text", { x: xS(acc) + 7, y: rm.y + 15, fill: PAL.ink, "font-size": 10.2, "font-weight": 700 });
    endTxt.textContent = `${sumRow.total_gap_pp.toFixed(1)} pp`;
    svg.appendChild(endTxt);
    const subTxt = svgEl("text", { x: xS(acc) + 7, y: rm.y + 29, fill: sumRow.unexplained_share_pct > 10 ? PAL.coral : PAL.muted, "font-size": 9.3, "font-weight": 600 });
    subTxt.textContent = `${sumRow.unexplained_share_pct.toFixed(1)}% unexp.`;
    svg.appendChild(subTxt);
  });
  box.appendChild(svg);
}

// 4-Stage Conditional Hurdle Funnel Chart
function drawHurdleChart() {
  const box = document.getElementById("chartHurdle");
  box.innerHTML = "";
  const stages = [
    "Stage 1: Has Any Account (All Adults)",
    "Stage 2: Active FI Account | FI Holder",
    "Stage 3: Any Digital Pay | Active FI Holder",
    "Stage 4: Merchant Digital Pay | Digital User"
  ];
  const shortLbls = ["Has Account\n(77.7%)", "Active FI\n(| FI, 63.9%)", "Digital Pay\n(| Act., 69.1%)", "Merchant Pay\n(| Dig., 34.2%)"];
  const W = 540, H = 225;
  const margin = { top: 20, right: 20, bottom: 42, left: 46 };
  const iw = W - margin.left - margin.right;
  const ih = H - margin.top - margin.bottom;
  const minY = -15, maxY = 12;
  const xS = i => margin.left + (i + 0.5) * (iw / stages.length);
  const yS = v => margin.top + ih - ((v - minY) / (maxY - minY)) * ih;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
  [-15, -10, -5, 0, 5, 10].forEach(t => {
    const y = yS(t);
    svg.appendChild(svgEl("line", { x1: margin.left, y1: y, x2: W - margin.right, y2: y, stroke: t === 0 ? PAL.ink : PAL.grid, "stroke-dasharray": t === 0 ? "4,3" : "2,3" }));
    const tx = svgEl("text", { x: margin.left - 7, y: y + 3.5, "text-anchor": "end", fill: PAL.muted, "font-size": 10 });
    tx.textContent = (t > 0 ? "+" : "") + t;
    svg.appendChild(tx);
  });

  [["is_female (1 vs 0)", PAL.coral, "Female vs. Male", -10], ["is_rural (1 vs 0)", PAL.navy, "Rural vs. Urban", 10]].forEach(([term, col, lbl, off]) => {
    const pts = stages.map((st, i) => ({ x: xS(i) + off, r: DATA.hurdle.find(h => h.stage === st && h.term === term) }));
    const pathD = pts.map((p, i) => `${i === 0 ? "M" : "L"}${p.x},${yS(p.r.ame_pp)}`).join(" ");
    svg.appendChild(svgEl("path", { d: pathD, fill: "none", stroke: col, "stroke-width": 2.4 }));
    pts.forEach(p => {
      const y1 = yS(p.r.ci_low_pp), y2 = yS(p.r.ci_high_pp), ym = yS(p.r.ame_pp);
      svg.appendChild(svgEl("line", { x1: p.x, y1, x2: p.x, y2, stroke: col, "stroke-width": 1.4 }));
      svg.appendChild(svgEl("line", { x1: p.x - 4, y1, x2: p.x + 4, y2: y1, stroke: col, "stroke-width": 1.4 }));
      svg.appendChild(svgEl("line", { x1: p.x - 4, y1: y2, x2: p.x + 4, y2: y2, stroke: col, "stroke-width": 1.4 }));
      const dot = svgEl("circle", { cx: p.x, cy: ym, r: 5.5, fill: col, stroke: "#fff", "stroke-width": 1.5, style: "cursor:pointer" });
      dot.addEventListener("mousemove", e => showTip(e, `<strong>${lbl} · ${p.r.stage}</strong><br>AME: <strong>${p.r.ame_pp >= 0 ? "+" : ""}${p.r.ame_pp.toFixed(2)} pp</strong> [${p.r.ci_low_pp.toFixed(1)}, ${p.r.ci_high_pp.toFixed(1)}]<br>p = ${fmtP(p.r.p_value)} · n = ${p.r.n.toLocaleString()}`));
      dot.addEventListener("mouseleave", hideTip);
      svg.appendChild(dot);
    });
  });

  shortLbls.forEach((lbl, i) => {
    lbl.split("\n").forEach((ln, li) => {
      const tx = svgEl("text", { x: xS(i), y: H - 24 + li * 12, "text-anchor": "middle", fill: "#334155", "font-size": 9.8 });
      tx.textContent = ln;
      svg.appendChild(tx);
    });
  });
  box.appendChild(svg);
}

// ROC & Calibration SVG curves
function drawROCAndCalCharts() {
  const mer = DATA.cv_curves.used_merchant_digpay.models;
  const styles = [
    ["Logistic Regression", PAL.navy, "none", 2.5],
    ["Random Forest", PAL.teal, "5,3", 1.9],
    ["Gradient Boosting", PAL.coral, "2,3", 2.0]
  ];

  // ROC
  const rBox = document.getElementById("chartROC");
  rBox.innerHTML = "";
  const W = 490, H = 265, m = { top: 26, right: 18, bottom: 38, left: 46 };
  const iw = W - m.left - m.right, ih = H - m.top - m.bottom;
  const xR = v => m.left + v * iw, yR = v => m.top + ih - v * ih;
  const rSvg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
  const rt = svgEl("text", { x: W / 2, y: 15, "text-anchor": "middle", fill: PAL.ink, "font-size": 11.8, "font-weight": 700 });
  rt.textContent = "ROC Curve (Logit AUC = 0.865 vs. RF 0.856, GBM 0.841)";
  rSvg.appendChild(rt);
  [0, 0.25, 0.5, 0.75, 1].forEach(t => {
    rSvg.appendChild(svgEl("line", { x1: xR(0), y1: yR(t), x2: xR(1), y2: yR(t), stroke: PAL.grid, "stroke-dasharray": "2,3" }));
    rSvg.appendChild(svgEl("line", { x1: xR(t), y1: yR(0), x2: xR(t), y2: yR(1), stroke: PAL.grid, "stroke-dasharray": "2,3" }));
    const yl = svgEl("text", { x: m.left - 7, y: yR(t) + 3.5, "text-anchor": "end", fill: PAL.muted, "font-size": 9.8 }); yl.textContent = t.toFixed(2); rSvg.appendChild(yl);
    const xl = svgEl("text", { x: xR(t), y: H - 18, "text-anchor": "middle", fill: PAL.muted, "font-size": 9.8 }); xl.textContent = t.toFixed(2); rSvg.appendChild(xl);
  });
  rSvg.appendChild(svgEl("line", { x1: xR(0), y1: yR(0), x2: xR(1), y2: yR(1), stroke: "#cbd5e1", "stroke-dasharray": "4,3", "stroke-width": 1.3 }));
  styles.forEach(([name, col, dash, sw]) => {
    const d = mer[name].roc.map((pt, i) => `${i === 0 ? "M" : "L"}${xR(pt[0])},${yR(pt[1])}`).join(" ");
    rSvg.appendChild(svgEl("path", { d, fill: "none", stroke: col, "stroke-width": sw, "stroke-dasharray": dash }));
  });
  const rxLbl = svgEl("text", { x: m.left + iw / 2, y: H - 3, "text-anchor": "middle", fill: "#334155", "font-size": 10 }); rxLbl.textContent = "False Positive Rate"; rSvg.appendChild(rxLbl);
  rBox.appendChild(rSvg);

  // Calibration
  const cBox = document.getElementById("chartCal");
  cBox.innerHTML = "";
  const cSvg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
  const maxC = 0.65;
  const xC = v => m.left + (v / maxC) * iw, yC = v => m.top + ih - (v / maxC) * ih;
  const ct = svgEl("text", { x: W / 2, y: 15, "text-anchor": "middle", fill: PAL.ink, "font-size": 11.8, "font-weight": 700 });
  ct.textContent = "Calibration Curve (Logit Brier = 0.0758 — Best)";
  cSvg.appendChild(ct);
  [0, 0.2, 0.4, 0.6].forEach(t => {
    cSvg.appendChild(svgEl("line", { x1: xC(0), y1: yC(t), x2: xC(maxC), y2: yC(t), stroke: PAL.grid, "stroke-dasharray": "2,3" }));
    cSvg.appendChild(svgEl("line", { x1: xC(t), y1: yC(0), x2: xC(t), y2: yC(maxC), stroke: PAL.grid, "stroke-dasharray": "2,3" }));
    const yl = svgEl("text", { x: m.left - 7, y: yC(t) + 3.5, "text-anchor": "end", fill: PAL.muted, "font-size": 9.8 }); yl.textContent = Math.round(t * 100) + "%"; cSvg.appendChild(yl);
    const xl = svgEl("text", { x: xC(t), y: H - 18, "text-anchor": "middle", fill: PAL.muted, "font-size": 9.8 }); xl.textContent = Math.round(t * 100) + "%"; cSvg.appendChild(xl);
  });
  cSvg.appendChild(svgEl("line", { x1: xC(0), y1: yC(0), x2: xC(maxC), y2: yC(maxC), stroke: "#cbd5e1", "stroke-dasharray": "4,3", "stroke-width": 1.3 }));
  styles.forEach(([name, col, dash, sw]) => {
    const bins = mer[name].calibration;
    const d = bins.map((b, i) => `${i === 0 ? "M" : "L"}${xC(b.mean_pred)},${yC(b.obs_rate)}`).join(" ");
    cSvg.appendChild(svgEl("path", { d, fill: "none", stroke: col, "stroke-width": sw, "stroke-dasharray": dash }));
    bins.forEach(b => {
      const dot = svgEl("circle", { cx: xC(b.mean_pred), cy: yC(b.obs_rate), r: 4.5, fill: col, stroke: "#fff", "stroke-width": 1.2, style: "cursor:pointer" });
      dot.addEventListener("mousemove", e => showTip(e, `<strong>${name}</strong><br>Predicted: <strong>${(b.mean_pred * 100).toFixed(1)}%</strong><br>Observed: <strong>${(b.obs_rate * 100).toFixed(1)}%</strong> (n = ${b.n})`));
      dot.addEventListener("mouseleave", hideTip);
      cSvg.appendChild(dot);
    });
  });
  const cxLbl = svgEl("text", { x: m.left + iw / 2, y: H - 3, "text-anchor": "middle", fill: "#334155", "font-size": 10 }); cxLbl.textContent = "Mean Predicted Probability (8 Bins)"; cSvg.appendChild(cxLbl);
  cBox.appendChild(cSvg);
}

// Live Persona Adoption Probability Predictor (uses exact fitted GLM params)
const personaFlags = {
  in_workforce: 1, owns_mobile: 1, has_internet: 1,
  has_debit_card: 0, saved_formal: 0, received_wages_account: 0, received_transfers_account: 0
};
function evalLogit(modelKey, x) {
  const p = DATA.persona_coefs[modelKey].params;
  let eta = p["Intercept"] || 0;
  eta += (p["is_female"] || 0) * x.is_female;
  eta += (p["is_rural"] || 0) * x.is_rural;
  eta += (p["in_workforce"] || 0) * x.in_workforce;
  eta += (p["owns_mobile"] || 0) * x.owns_mobile;
  eta += (p["has_internet"] || 0) * x.has_internet;
  eta += (p["has_debit_card"] || 0) * x.has_debit_card;
  eta += (p["saved_formal"] || 0) * x.saved_formal;
  eta += (p["received_wages_account"] || 0) * x.received_wages_account;
  eta += (p["received_transfers_account"] || 0) * x.received_transfers_account;
  const ageKey = `C(age_group, Treatment('15-24 (Youth)'))[T.${x.age}]`;
  const eduKey = `C(educ_label, Treatment('Primary or less'))[T.${x.educ}]`;
  const incKey = `C(inc_q, Treatment(1))[T.${x.inc}]`;
  if (p[ageKey]) eta += p[ageKey];
  if (p[eduKey]) eta += p[eduKey];
  if (p[incKey]) eta += p[incKey];
  return 100 / (1 + Math.exp(-Math.max(-30, Math.min(30, eta))));
}
function updatePersonaPredictor() {
  const x = {
    is_female: Number(document.getElementById("pGender").value),
    is_rural: Number(document.getElementById("pArea").value),
    age: document.getElementById("pAge").value,
    educ: document.getElementById("pEduc").value,
    inc: Number(document.getElementById("pInc").value),
    ...personaFlags
  };
  const pDorm = evalLogit("is_dormant_fi_account", x);
  const pDig = evalLogit("used_any_digpay", x);
  const pMer = evalLogit("used_merchant_digpay", x);
  const pMerAltGender = evalLogit("used_merchant_digpay", { ...x, is_female: x.is_female === 1 ? 0 : 1 });

  document.getElementById("predDorm").textContent = pDorm.toFixed(1) + "%";
  document.getElementById("predDig").textContent = pDig.toFixed(1) + "%";
  document.getElementById("predMer").textContent = pMer.toFixed(1) + "%";
  const gDiff = pMerAltGender - pMer;
  document.getElementById("predMerCF").textContent =
    x.is_female === 1
      ? `Same profile if Male: ${pMerAltGender.toFixed(1)}% (+${gDiff.toFixed(1)} pp)`
      : `Same profile if Female: ${pMerAltGender.toFixed(1)}% (${gDiff.toFixed(1)} pp)`;
}

function populateModSpecs() {
  const out = document.getElementById("modOutcome").value;
  const sel = document.getElementById("modSpec");
  const labels = {
    M1_Demographics: "M1: Demographics Only",
    M2_Plus_Digital_Access: "M2: + Mobile & Internet",
    M3_Full_Ecosystem: "M3: + Debit Cards, Rails & Savings"
  };
  const keys = Object.keys(DATA.models).filter(k => DATA.models[k].outcome === out).sort();
  sel.innerHTML = keys.map(k => `<option value="${k}">${labels[DATA.models[k].model] || DATA.models[k].model}</option>`).join("");
  sel.selectedIndex = keys.length - 1;
}

function updateModelView() {
  const key = document.getElementById("modSpec").value;
  const mod = DATA.models[key];
  if (!mod) return;

  document.getElementById("modMetaBanner").innerHTML =
    `<strong>Survey-Weighted GLM Binomial (HC1 Robust Sandwich Covariance)</strong> · n = <strong>${mod.n.toLocaleString()}</strong> · McFadden Pseudo-R² = <strong>${mod.pseudo_r2.toFixed(4)}</strong> · AIC = <strong>${mod.aic.toLocaleString()}</strong>`;

  drawForest("chartForest", mod.terms, state.modScale);

  const tbody = document.querySelector("#modTable tbody");
  const sorted = [...mod.terms].sort((a, b) => Math.abs(b.ame_pp) - Math.abs(a.ame_pp));
  tbody.innerHTML = sorted.map(t => {
    const pTxt = t.p_value < 0.001 ? `<span class="pill sig">&lt;0.001</span>` : (t.p_value < 0.05 ? `<span class="pill sig">${t.p_value.toFixed(3)}</span>` : `<span class="pill ns">${t.p_value.toFixed(3)}</span>`);
    return `<tr>
      <td><strong>${t.label}</strong></td>
      <td class="num"><span class="pill ${t.ame_pp >= 0 ? "pos" : "neg"}">${t.ame_pp >= 0 ? "+" : ""}${t.ame_pp.toFixed(2)}</span></td>
      <td class="num">[${t.ci_low_pp.toFixed(2)}, ${t.ci_high_pp.toFixed(2)}]</td>
      <td class="num">${t.odds_ratio.toFixed(3)}</td>
      <td class="num">[${t.or_ci_low.toFixed(3)}, ${t.or_ci_high.toFixed(3)}]</td>
      <td class="num">${pTxt}</td>
    </tr>`;
  }).join("");
}

// Wire up events
document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
  });
});

document.getElementById("resetFilters").addEventListener("click", () => {
  initFilters();
  renderFilterChips();
  updateAll();
});

document.getElementById("gapDim").addEventListener("change", () => updateGapView());
document.getElementById("gapOut").addEventListener("change", () => updateGapView());

document.querySelectorAll("#barrierSliceSeg .seg-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#barrierSliceSeg .seg-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    state.barrierSlice = btn.dataset.slice;
    updateBarriersView();
  });
});

document.getElementById("modOutcome").addEventListener("change", () => { populateModSpecs(); updateModelView(); });
document.getElementById("modSpec").addEventListener("change", updateModelView);
document.querySelectorAll("#modScaleSeg .seg-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#modScaleSeg .seg-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    state.modScale = btn.dataset.scale;
    updateModelView();
  });
});

document.getElementById("abPreset").addEventListener("change", e => {
  document.getElementById("abBase").value = parseFloat(e.target.value);
  updateABDesigner();
});
["abBase", "abLift", "abDeff", "abAlphaPower"].forEach(id => {
  document.getElementById(id).addEventListener("input", updateABDesigner);
  document.getElementById(id).addEventListener("change", updateABDesigner);
});

["pGender", "pArea", "pAge", "pEduc", "pInc"].forEach(id => {
  document.getElementById(id).addEventListener("change", updatePersonaPredictor);
});
document.querySelectorAll("#personaToggles .chip").forEach(btn => {
  btn.addEventListener("click", () => {
    const k = btn.dataset.pkey;
    personaFlags[k] = personaFlags[k] === 1 ? 0 : 1;
    btn.classList.toggle("active-filter", personaFlags[k] === 1);
    const baseTxt = btn.textContent.replace("✓", "");
    btn.innerHTML = personaFlags[k] === 1 ? `<span class="check">✓</span>${baseTxt}` : baseTxt;
    updatePersonaPredictor();
  });
});

// Boot
initFilters();
renderFilterChips();
renderStaticTables();
updateBarriersView();
populateModSpecs();
updateModelView();
updatePersonaPredictor();
updateABDesigner();
updateAll();
</script>
</body>
</html>
"""


def main() -> None:
    payload = build_payload()
    payload_json = json.dumps(payload, separators=(",", ":"))
    html = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", payload_json)
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")
    size_kb = OUT_HTML.stat().st_size / 1024
    print(f"Built self-contained HTML dashboard: {OUT_HTML} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
