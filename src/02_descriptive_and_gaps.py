"""
02_descriptive_and_gaps.py
Survey-weighted funnel statistics, demographic gap analysis, Rao-Scott adjusted
chi-square tests, barrier profiling, and gender x digital access intersections.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "outputs" / "cleaned_findex_india.csv"
TABLES_DIR = BASE_DIR / "outputs" / "tables"


def weighted_prop_stats(y: pd.Series, w: pd.Series) -> dict:
    """Compute survey-weighted proportion, Taylor-linearized SE, 95% CI, and Kish n_eff."""
    mask = y.notna() & w.notna()
    yv = y.loc[mask].astype(float).to_numpy()
    wv = w.loc[mask].astype(float).to_numpy()
    n = len(yv)
    if n == 0 or wv.sum() == 0:
        return {"n": 0, "n_eff": 0.0, "unweighted_pct": np.nan, "weighted_pct": np.nan, "se_pct": np.nan, "ci_low": np.nan, "ci_high": np.nan}

    w_sum = wv.sum()
    p_hat = float(np.sum(wv * yv) / w_sum)
    # Taylor-linearized variance of ratio estimator (p_hat = sum(w*y)/sum(w))
    var_p = float(np.sum((wv ** 2) * ((yv - p_hat) ** 2)) / (w_sum ** 2))
    if n > 1:
        var_p *= n / (n - 1)
    se = float(np.sqrt(var_p))
    n_eff = float((w_sum ** 2) / np.sum(wv ** 2))

    return {
        "n": int(n),
        "n_eff": round(n_eff, 1),
        "unweighted_pct": round(float(yv.mean() * 100), 2),
        "weighted_pct": round(p_hat * 100, 2),
        "se_pct": round(se * 100, 2),
        "ci_low": round(max(0.0, (p_hat - 1.96 * se) * 100), 2),
        "ci_high": round(min(100.0, (p_hat + 1.96 * se) * 100), 2),
    }


def rao_scott_chisq(df: pd.DataFrame, group_col: str, outcome_col: str, weight_col: str = "wgt") -> dict:
    """
    Compute unweighted Pearson chi-square, Cramer's V, and Kish design-effect adjusted
    weighted chi-square (first-order Rao-Scott approximation).
    """
    sub = df[[group_col, outcome_col, weight_col]].dropna()
    sub = sub[sub[group_col] != "DK/Refused"]
    if sub.empty:
        return {}

    # Unweighted contingency
    ct_unw = pd.crosstab(sub[group_col], sub[outcome_col])
    chi2_unw, p_unw, dof, _ = stats.chi2_contingency(ct_unw, correction=False)
    n_obs = len(sub)
    k = min(ct_unw.shape) - 1
    cramers_v_unw = float(np.sqrt(chi2_unw / (n_obs * k))) if k > 0 else np.nan

    # Weighted contingency scaled to Kish effective sample size
    w = sub[weight_col].to_numpy(dtype=float)
    n_eff = (w.sum() ** 2) / np.sum(w ** 2)
    scale = n_eff / w.sum()

    ct_w = pd.pivot_table(
        sub.assign(_w=w * scale),
        index=group_col,
        columns=outcome_col,
        values="_w",
        aggfunc="sum",
        fill_value=0.0,
    )
    chi2_rs, p_rs, _, _ = stats.chi2_contingency(ct_w, correction=False)
    cramers_v_w = float(np.sqrt(chi2_rs / (n_eff * k))) if k > 0 else np.nan

    return {
        "group_var": group_col,
        "outcome": outcome_col,
        "n": int(n_obs),
        "n_eff": round(float(n_eff), 1),
        "df": int(dof),
        "chi2_unweighted": round(float(chi2_unw), 2),
        "p_unweighted": float(p_unw),
        "chi2_rao_scott": round(float(chi2_rs), 2),
        "p_rao_scott": float(p_rs),
        "cramers_v_weighted": round(cramers_v_w, 4),
        "cramers_v_unweighted": round(cramers_v_unw, 4),
    }


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)

    # 1. Headline Funnel Table
    funnel_vars = [
        ("has_account", "Any Financial/Mobile Account", df),
        ("has_fi_account", "Formal Financial Institution Account", df),
        ("has_mob_account", "Mobile Money Account", df),
        ("is_dormant_fi_account", "Dormant FI Account (Conditional on FI Holders)", df[df["is_dormant_fi_account"].notna()]),
        ("used_any_digpay", "Any Digital Payment (Past 12m)", df),
        ("used_merchant_digpay", "Digital Merchant Payment (Past 12m)", df),
        ("paid_instore_mob", "In-Store Mobile Payment (Past 12m)", df),
        ("paid_bills_online", "Paid Bills Online (Past 12m)", df),
        ("sent_p2p_online", "Sent P2P Transfer Online (Past 12m)", df),
        ("bought_online", "Bought Goods Online (Past 12m)", df),
        ("has_debit_card", "Owns Debit/ATM Card", df),
        ("used_debit_card", "Used Debit Card (Past 12m)", df),
        ("saved_any", "Saved Money (Any Method)", df),
        ("saved_formal", "Saved at Financial Institution", df),
        ("borrowed_any", "Borrowed Money (Any Method)", df),
        ("borrowed_formal", "Borrowed from Financial Institution", df),
    ]
    funnel_rows = []
    for col, label, sub in funnel_vars:
        st = weighted_prop_stats(sub[col], sub["wgt"])
        st["indicator"] = col
        st["label"] = label
        funnel_rows.append(st)
    funnel_df = pd.DataFrame(funnel_rows)[
        ["indicator", "label", "n", "n_eff", "unweighted_pct", "weighted_pct", "se_pct", "ci_low", "ci_high"]
    ]
    funnel_df.to_csv(TABLES_DIR / "01_headline_funnel.csv", index=False)

    # 2. Inclusion Stage Distribution (mutually exclusive)
    stage_rows = []
    for stage in sorted(df["inclusion_stage"].unique()):
        s_bin = (df["inclusion_stage"] == stage).astype(int)
        st = weighted_prop_stats(s_bin, df["wgt"])
        st["inclusion_stage"] = stage
        st["count"] = int(s_bin.sum())
        stage_rows.append(st)
    pd.DataFrame(stage_rows)[
        ["inclusion_stage", "count", "unweighted_pct", "weighted_pct", "se_pct", "ci_low", "ci_high"]
    ].to_csv(TABLES_DIR / "02_inclusion_stages.csv", index=False)

    # 3. Subgroup Breakdown & Rao-Scott Chi-Square Tests
    subgroups = [
        ("gender", ["Female", "Male"]),
        ("area", ["Rural", "Urban"]),
        ("age_group", ["15-24 (Youth)", "25-34 (Young Adult)", "35-49 (Mid-Career)", "50+ (Older Adult)"]),
        ("educ_label", ["Primary or less", "Secondary", "Tertiary or more"]),
        ("inc_label", ["Q1 (Poorest 20%)", "Q2 (Second 20%)", "Q3 (Middle 20%)", "Q4 (Fourth 20%)", "Q5 (Richest 20%)"]),
        ("workforce_status", ["In Workforce", "Out of Workforce"]),
        ("digital_access_tier", ["No Mobile Phone", "Mobile Only (No Internet)", "Mobile + Internet"]),
    ]
    outcomes = ["has_account", "is_dormant_fi_account", "used_any_digpay", "used_merchant_digpay"]

    subgroup_rows = []
    chi_rows = []
    for grp_col, ordered_vals in subgroups:
        for out_col in outcomes:
            chi_res = rao_scott_chisq(df, grp_col, out_col)
            if chi_res:
                chi_rows.append(chi_res)
            for val in ordered_vals:
                sub = df[(df[grp_col] == val) & (df[out_col].notna())]
                st = weighted_prop_stats(sub[out_col], sub["wgt"])
                st["group_var"] = grp_col
                st["group_val"] = val
                st["outcome"] = out_col
                subgroup_rows.append(st)

    subgroup_df = pd.DataFrame(subgroup_rows)[
        ["group_var", "group_val", "outcome", "n", "n_eff", "unweighted_pct", "weighted_pct", "se_pct", "ci_low", "ci_high"]
    ]
    subgroup_df.to_csv(TABLES_DIR / "03_subgroup_adoption.csv", index=False)
    pd.DataFrame(chi_rows).to_csv(TABLES_DIR / "04_chi_square_tests.csv", index=False)

    # 4. Unbanked Barriers & Dormant Account Reasons (Overall + Gender + Area)
    unbanked_cols = [
        ("unbanked_family_has", "Family member already has an account"),
        ("unbanked_too_far", "Financial institution is too far away"),
        ("unbanked_too_expensive", "Financial services are too expensive"),
        ("unbanked_lack_money", "Not enough money to use an account"),
        ("unbanked_lack_trust", "Lack of trust in financial institutions"),
        ("unbanked_no_need", "No need for financial services"),
        ("unbanked_no_docs", "Lack necessary documentation"),
        ("unbanked_religious", "Religious reasons"),
        ("unbanked_can_use_alone", "Could use an account alone without help"),
    ]
    dormant_cols = [
        ("dormant_too_far", "Bank/FI is too far away"),
        ("dormant_lack_trust", "Lack of trust in financial institutions"),
        ("dormant_no_need", "No need for an account"),
        ("dormant_lack_money", "Not enough money to use it"),
        ("dormant_uncomfortable", "Not comfortable using it alone"),
    ]

    barrier_rows = []
    for module_name, cols in [("Unbanked Barriers", unbanked_cols), ("Dormant Account Reasons", dormant_cols)]:
        for col, desc in cols:
            for slice_label, sub in [
                ("Overall", df[df[col].notna()]),
                ("Female", df[(df[col].notna()) & (df["gender"] == "Female")]),
                ("Male", df[(df[col].notna()) & (df["gender"] == "Male")]),
                ("Rural", df[(df[col].notna()) & (df["area"] == "Rural")]),
                ("Urban", df[(df[col].notna()) & (df["area"] == "Urban")]),
            ]:
                st = weighted_prop_stats(sub[col], sub["wgt"])
                st["module"] = module_name
                st["variable"] = col
                st["reason"] = desc
                st["slice"] = slice_label
                barrier_rows.append(st)
    pd.DataFrame(barrier_rows)[
        ["module", "variable", "reason", "slice", "n", "unweighted_pct", "weighted_pct", "se_pct", "ci_low", "ci_high"]
    ].to_csv(TABLES_DIR / "05_barriers_and_dormancy.csv", index=False)

    # 5. Payment Rails Digitization (among active recipients/payers)
    rail_specs = [
        ("Wages Received", "received_wages_any", "received_wages_account"),
        ("Government Transfers", "received_transfers_any", "received_transfers_account"),
        ("Government/Employer Pensions", "received_pension_any", "received_pension_account"),
        ("Utility Bill Payments", "paid_utilities_any", "paid_utilities_account"),
        ("Domestic Remittances", "remittances_any", "remittances_account"),
    ]
    rail_rows = []
    for label, any_col, acc_col in rail_specs:
        sub_all = df
        st_pop_any = weighted_prop_stats(sub_all[any_col], sub_all["wgt"])
        st_pop_acc = weighted_prop_stats(sub_all[acc_col], sub_all["wgt"])
        sub_active = df[df[any_col] == 1]
        st_cond = weighted_prop_stats(sub_active[acc_col], sub_active["wgt"])
        rail_rows.append({
            "rail": label,
            "pop_any_pct": st_pop_any["weighted_pct"],
            "pop_account_pct": st_pop_acc["weighted_pct"],
            "active_n": st_cond["n"],
            "share_via_account_among_active_pct": st_cond["weighted_pct"],
            "ci_low": st_cond["ci_low"],
            "ci_high": st_cond["ci_high"],
        })
    pd.DataFrame(rail_rows).to_csv(TABLES_DIR / "06_payment_rails.csv", index=False)

    # 6. COVID-19 Shift & Cash-on-Delivery Friction + Financial Resilience
    covid_rows = []
    for col, label in [
        ("post_covid_instore_dig", "First Paid Digitally In-Store After COVID-19 (among in-store mobile payers)"),
        ("post_covid_online_pay", "First Paid Online After COVID-19 (among online buyers)"),
        ("emerg_cannot_raise", "Could Not Raise Emergency Funds in 30 Days (All Adults)"),
        ("emerg_very_difficult", "Emergency Funds Very Difficult in 30 Days (Among Those Able/Asked)"),
        ("cash_buffer_lt_2wks", "Cash Buffer < 2 Weeks if Income Lost (Among Asked)"),
    ]:
        sub = df[df[col].notna()]
        st = weighted_prop_stats(sub[col], sub["wgt"])
        st["metric"] = col
        st["label"] = label
        covid_rows.append(st)
    for pref in ["Pay Online", "Cash on Delivery", "Both Online & Cash"]:
        sub = df[df["online_pay_pref"].notna()]
        s_bin = (sub["online_pay_pref"] == pref).astype(int)
        st = weighted_prop_stats(s_bin, sub["wgt"])
        st["metric"] = f"online_pref_{pref}"
        st["label"] = f"Online Purchase Payment Preference: {pref}"
        covid_rows.append(st)
    pd.DataFrame(covid_rows)[
        ["metric", "label", "n", "unweighted_pct", "weighted_pct", "se_pct", "ci_low", "ci_high"]
    ].to_csv(TABLES_DIR / "07_covid_and_resilience.csv", index=False)

    # 7. Intersectional Matrix: Gender x Area & Gender x Digital Access Tier
    inter_rows = []
    for dim2_name, dim2_vals in [
        ("area", ["Rural", "Urban"]),
        ("digital_access_tier", ["No Mobile Phone", "Mobile Only (No Internet)", "Mobile + Internet"]),
    ]:
        for g in ["Female", "Male"]:
            for v in dim2_vals:
                for out_col in ["has_account", "is_dormant_fi_account", "used_any_digpay", "used_merchant_digpay"]:
                    sub = df[(df["gender"] == g) & (df[dim2_name] == v) & (df[out_col].notna())]
                    st = weighted_prop_stats(sub[out_col], sub["wgt"])
                    st["gender"] = g
                    st["dimension"] = dim2_name
                    st["dimension_val"] = v
                    st["outcome"] = out_col
                    inter_rows.append(st)
    pd.DataFrame(inter_rows)[
        ["dimension", "dimension_val", "gender", "outcome", "n", "weighted_pct", "se_pct", "ci_low", "ci_high"]
    ].to_csv(TABLES_DIR / "08_intersectional_gaps.csv", index=False)

    print("=== HEADLINE WEIGHTED FUNNEL ===")
    print(funnel_df[["label", "n", "weighted_pct", "ci_low", "ci_high"]].to_string(index=False))
    print("\n=== INTERSECTION: GENDER x DIGITAL ACCESS (Any Digital Payment & Merchant Digital Payment) ===")
    inter_df = pd.read_csv(TABLES_DIR / "08_intersectional_gaps.csv")
    print(
        inter_df[inter_df["outcome"].isin(["used_any_digpay", "used_merchant_digpay"])]
        .pivot_table(index=["dimension", "dimension_val", "outcome"], columns="gender", values="weighted_pct")
        .to_string()
    )


if __name__ == "__main__":
    main()
