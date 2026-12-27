"""
01_data_prep.py
Data cleaning, codebook mapping, and feature construction for World Bank Global Findex 2021 (India).
"""

from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = BASE_DIR / "data" / "micro_ind.csv"
OUT_DIR = BASE_DIR / "outputs"
OUT_CSV = OUT_DIR / "cleaned_findex_india.csv"


def _yes_no_to_binary(series: pd.Series) -> pd.Series:
    """Convert standard Findex coding (1=Yes, 2=No, 3/4=DK/Refused) to 1/0/NaN."""
    return series.map({1: 1.0, 2: 0.0, 1.0: 1.0, 2.0: 0.0})


def build_clean_dataset(raw_path: Path = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(raw_path)

    # Validate expected India sample and weights
    assert len(df) == 3000, f"Expected 3000 rows, got {len(df)}"
    assert df["wgt"].isna().sum() == 0, "Missing survey weights found"

    out = pd.DataFrame(index=df.index)
    out["wpid_random"] = df["wpid_random"]
    out["wgt"] = df["wgt"].astype(float)
    out["wgt_norm"] = out["wgt"] / out["wgt"].mean()

    # Demographics
    out["is_female"] = (df["female"] == 1).astype(int)
    out["gender"] = np.where(out["is_female"] == 1, "Female", "Male")

    out["is_rural"] = (df["urbanicity_f2f"] == 1).astype(int)
    out["area"] = np.where(out["is_rural"] == 1, "Rural", "Urban")

    out["age"] = df["age"].astype(int)
    out["age_group"] = pd.cut(
        out["age"],
        bins=[14, 24, 34, 49, 120],
        labels=["15-24 (Youth)", "25-34 (Young Adult)", "35-49 (Mid-Career)", "50+ (Older Adult)"],
    ).astype(str)

    educ_map = {1: "Primary or less", 2: "Secondary", 3: "Tertiary or more", 4: "DK/Refused", 5: "DK/Refused"}
    out["educ_code"] = df["educ"].where(df["educ"].isin([1, 2, 3]), np.nan)
    out["educ_label"] = df["educ"].map(educ_map).fillna("DK/Refused")

    inc_map = {
        1: "Q1 (Poorest 20%)",
        2: "Q2 (Second 20%)",
        3: "Q3 (Middle 20%)",
        4: "Q4 (Fourth 20%)",
        5: "Q5 (Richest 20%)",
    }
    out["inc_q"] = df["inc_q"].astype(int)
    out["inc_label"] = df["inc_q"].map(inc_map)
    out["inc_tier"] = np.where(
        out["inc_q"] <= 2,
        "Poorest 40%",
        np.where(out["inc_q"] == 3, "Middle 20%", "Richest 40%"),
    )

    out["in_workforce"] = (df["emp_in"] == 1).astype(int)
    out["workforce_status"] = np.where(out["in_workforce"] == 1, "In Workforce", "Out of Workforce")

    # Digital Infrastructure & Readiness
    out["owns_mobile"] = _yes_no_to_binary(df["mobileowner"])
    out["has_internet"] = _yes_no_to_binary(df["internetaccess"])

    def _digital_tier(row) -> str:
        if pd.isna(row["owns_mobile"]) or pd.isna(row["has_internet"]):
            return "DK/Refused"
        if row["owns_mobile"] == 0:
            return "No Mobile Phone"
        if row["has_internet"] == 0:
            return "Mobile Only (No Internet)"
        return "Mobile + Internet"

    out["digital_access_tier"] = out.apply(_digital_tier, axis=1)

    # Financial Inclusion & Digital Payment Funnel
    out["has_account"] = df["account"].astype(int)
    out["has_fi_account"] = df["account_fin"].astype(int)
    out["has_mob_account"] = df["account_mob"].astype(int)
    out["used_any_digpay"] = df["anydigpayment"].astype(int)
    out["used_merchant_digpay"] = df["merchantpay_dig"].astype(int)

    # Specific digital use cases (full sample binary: 1 if Yes, 0 otherwise when DK/Ref treated as 0 or explicit NaN)
    out["paid_instore_mob"] = _yes_no_to_binary(df["fin14_1"]).fillna(0).astype(int)
    out["paid_bills_online"] = _yes_no_to_binary(df["fin14a"]).fillna(0).astype(int)
    out["sent_p2p_online"] = _yes_no_to_binary(df["fin14a1"]).fillna(0).astype(int)
    out["bought_online"] = _yes_no_to_binary(df["fin14b"]).fillna(0).astype(int)
    out["has_debit_card"] = _yes_no_to_binary(df["fin2"]).fillna(0).astype(int)
    out["used_debit_card_cond"] = _yes_no_to_binary(df["fin4"])  # conditional on fin2==1
    out["used_debit_card"] = out["used_debit_card_cond"].fillna(0).astype(int)
    out["has_credit_card"] = _yes_no_to_binary(df["fin7"]).fillna(0).astype(int)

    # FI account activity & dormancy (asked of FI account holders fin10 notna, n=2328)
    out["fi_withdrew_12m"] = _yes_no_to_binary(df["fin10"])
    out["fi_deposited_12m"] = _yes_no_to_binary(df["fin9"])
    out["fi_stored_money"] = _yes_no_to_binary(df["fin10b"])
    out["fi_mobile_access"] = _yes_no_to_binary(df["fin5"])
    out["fi_checked_bal"] = _yes_no_to_binary(df["fin6"])

    # Findex official inactive FI account module (fin10_1a is populated iff respondent falls into inactive module)
    out["is_dormant_fi_account"] = np.where(
        df["fin10"].isna(),
        np.nan,
        np.where(df["fin10_1a"].notna(), 1.0, 0.0),
    )

    # Account stage classification across all 3000 adults
    def _inclusion_stage(row) -> str:
        if row["has_account"] == 0:
            return "1. Unbanked"
        if row["used_merchant_digpay"] == 1:
            return "4. Digital Merchant Payer"
        if row["used_any_digpay"] == 1:
            return "3. Non-Merchant Digital User"
        if row["is_dormant_fi_account"] == 1.0:
            return "2a. Account Holder (Dormant)"
        return "2b. Account Holder (Cash/Traditional Active)"

    out["inclusion_stage"] = out.apply(_inclusion_stage, axis=1)

    # Account opening motivation (among asked FI holders, n=2298)
    out["opened_for_wages"] = _yes_no_to_binary(df["fin1_1a"])
    out["opened_for_govt"] = _yes_no_to_binary(df["fin1_1b"])

    # Dormant FI account reasons (conditional on is_dormant_fi_account == 1, n=822)
    out["dormant_too_far"] = _yes_no_to_binary(df["fin10_1a"])
    out["dormant_no_need"] = _yes_no_to_binary(df["fin10_1b"])
    out["dormant_lack_money"] = _yes_no_to_binary(df["fin10_1c"])
    out["dormant_uncomfortable"] = _yes_no_to_binary(df["fin10_1d"])
    out["dormant_lack_trust"] = _yes_no_to_binary(df["fin10_1e"])

    # Unbanked barriers (asked of fin11a notna, n=672)
    out["unbanked_too_far"] = _yes_no_to_binary(df["fin11a"])
    out["unbanked_too_expensive"] = _yes_no_to_binary(df["fin11b"])
    out["unbanked_no_docs"] = _yes_no_to_binary(df["fin11c"])
    out["unbanked_lack_trust"] = _yes_no_to_binary(df["fin11d"])
    out["unbanked_religious"] = _yes_no_to_binary(df["fin11e"])
    out["unbanked_lack_money"] = _yes_no_to_binary(df["fin11f"])
    out["unbanked_family_has"] = _yes_no_to_binary(df["fin11g"])
    out["unbanked_no_need"] = _yes_no_to_binary(df["fin11h"])
    out["unbanked_can_use_alone"] = _yes_no_to_binary(df["fin11_1"])

    # COVID-19 shift in digital merchant payments
    out["post_covid_instore_dig"] = _yes_no_to_binary(df["fin14_2"])
    out["post_covid_online_pay"] = _yes_no_to_binary(df["fin14c_2"])
    cod_map = {1: "Pay Online", 2: "Cash on Delivery", 3: "Both Online & Cash"}
    out["online_pay_pref"] = df["fin14c"].map(cod_map)

    # Payment Rails (digital into/from account vs cash)
    out["received_wages_any"] = df["receive_wages"].isin([1, 2, 3]).astype(int)
    out["received_wages_account"] = (df["receive_wages"] == 1).astype(int)
    out["received_transfers_any"] = df["receive_transfers"].isin([1, 2, 3]).astype(int)
    out["received_transfers_account"] = (df["receive_transfers"] == 1).astype(int)
    out["received_pension_any"] = df["receive_pension"].isin([1, 2, 3]).astype(int)
    out["received_pension_account"] = (df["receive_pension"] == 1).astype(int)
    out["paid_utilities_any"] = df["pay_utilities"].isin([1, 2, 3]).astype(int)
    out["paid_utilities_account"] = (df["pay_utilities"] == 1).astype(int)
    out["remittances_any"] = df["remittances"].isin([1, 2, 3, 4]).astype(int)
    out["remittances_account"] = (df["remittances"] == 1).astype(int)

    # Savings, Borrowing & Financial Resilience
    out["saved_any"] = df["saved"].astype(int)
    out["saved_formal"] = _yes_no_to_binary(df["fin17a"]).fillna(0).astype(int)
    out["borrowed_any"] = df["borrowed"].astype(int)
    out["borrowed_formal"] = _yes_no_to_binary(df["fin22a"]).fillna(0).astype(int)
    out["borrowed_family_friends"] = _yes_no_to_binary(df["fin22b"]).fillna(0).astype(int)

    emerg_src_map = {
        1: "Savings",
        2: "Family or Friends",
        3: "Working",
        4: "Borrowing",
        5: "Selling Assets",
        6: "Other",
        7: "Could Not Raise Money",
    }
    out["emerg_source"] = df["fin24"].map(emerg_src_map).fillna("DK/Refused")
    out["emerg_cannot_raise"] = (df["fin24"] == 7).astype(int)
    out["emerg_very_difficult"] = np.where(df["fin24a"].isna(), np.nan, (df["fin24a"] == 1).astype(float))
    out["cash_buffer_lt_2wks"] = np.where(df["fin24b"].isna(), np.nan, (df["fin24b"] == 1).astype(float))

    # Financial Worries
    out["worried_old_age_very"] = (df["fin44a"] == 1).astype(int)
    out["worried_medical_very"] = (df["fin44b"] == 1).astype(int)
    out["worried_bills_very"] = (df["fin44c"] == 1).astype(int)
    out["worried_educ_very"] = (df["fin44d"] == 1).astype(int)
    out["worried_covid_very"] = (df["fin45_1"] == 1).astype(int)

    most_worried_map = {
        1: "Old Age",
        2: "Medical Costs",
        3: "Monthly Bills",
        4: "Education Fees",
        5: "DK/Refused",
        6: "DK/Refused",
    }
    out["most_worried"] = df["fin45"].map(most_worried_map)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False)
    print(f"Saved cleaned dataset to {OUT_CSV} ({out.shape[0]} rows x {out.shape[1]} cols)")
    return out


if __name__ == "__main__":
    build_clean_dataset()
