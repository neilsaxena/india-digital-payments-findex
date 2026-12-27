"""
03_econometric_models.py
Survey-weighted logistic regression (GLM Binomial with normalized survey weights
and HC1 robust sandwich SEs), Average Marginal Effects (AMEs), sequential mediation
specs for Gender & Rural gaps, interaction margins, 5-fold CV validation, and
field-experiment MDE power calculations.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy import stats
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "outputs" / "cleaned_findex_india.csv"
TABLES_DIR = BASE_DIR / "outputs" / "tables"


def prepare_model_df(df: pd.DataFrame) -> pd.DataFrame:
    """Restrict to valid non-missing covariates (drops tiny DK/Refused cells <1.2%)."""
    mdf = df.copy()
    mdf = mdf[mdf["educ_label"] != "DK/Refused"].copy()
    mdf = mdf.dropna(subset=["owns_mobile", "has_internet", "educ_code"]).copy()
    mdf["owns_mobile"] = mdf["owns_mobile"].astype(int)
    mdf["has_internet"] = mdf["has_internet"].astype(int)
    # Re-normalize weights on the complete-case sample
    mdf["wgt_norm"] = mdf["wgt"] / mdf["wgt"].mean()
    return mdf


def fit_weighted_logit(mdf: pd.DataFrame, formula: str):
    """Fit GLM Binomial weighted by wgt_norm with HC1 robust sandwich covariance."""
    y_df, X_df = patsy.dmatrices(formula, mdf, return_type="dataframe")
    design_info = X_df.design_info
    model = sm.GLM(
        y_df.iloc[:, 0],
        X_df,
        family=sm.families.Binomial(),
        freq_weights=mdf["wgt_norm"],
    )
    res = model.fit(cov_type="HC1")
    res._patsy_design_info = design_info
    # Compute weighted null deviance / McFadden pseudo-R2
    y = model.endog
    w = mdf["wgt_norm"].to_numpy()
    p_bar = np.average(y, weights=w)
    ll_null = np.sum(w * (y * np.log(p_bar) + (1 - y) * np.log(1 - p_bar)))
    ll_full = res.llf
    pseudo_r2 = 1.0 - (ll_full / ll_null)
    return res, pseudo_r2


def compute_weighted_ames(res, mdf: pd.DataFrame, var_specs: list) -> pd.DataFrame:
    """
    Compute survey-weighted Average Marginal Effects (in percentage points) and
    Delta-method robust standard errors for binary and categorical predictors.
    var_specs: list of dicts with {'name', 'type': 'binary'|'categorical', 'levels': [...] (for categorical)}
    """
    beta = res.params.to_numpy()
    cov = res.cov_params().to_numpy()
    w = mdf["wgt_norm"].to_numpy()
    w_sum = w.sum()
    design_info = res._patsy_design_info

    def _predict_prob(df_in: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        X_mat = np.asarray(patsy.build_design_matrices([design_info], df_in)[0])
        eta = X_mat @ beta
        p = 1.0 / (1.0 + np.exp(-np.clip(eta, -30, 30)))
        return p, X_mat

    rows = []
    for spec in var_specs:
        col = spec["name"]
        if spec["type"] == "binary":
            d0 = mdf.copy()
            d0[col] = 0
            d1 = mdf.copy()
            d1[col] = 1
            p0, X0 = _predict_prob(d0)
            p1, X1 = _predict_prob(d1)
            diff = p1 - p0
            ame = float(np.sum(w * diff) / w_sum)
            # Jacobian d(AME)/d(beta) = sum_i w_i * [p1_i(1-p1_i) X1_i - p0_i(1-p0_i) X0_i] / sum(w)
            jac = (
                (w[:, None] * (p1 * (1 - p1))[:, None] * X1).sum(axis=0)
                - (w[:, None] * (p0 * (1 - p0))[:, None] * X0).sum(axis=0)
            ) / w_sum
            se = float(np.sqrt(jac @ cov @ jac))
            z = ame / se if se > 0 else np.nan
            pval = float(2 * (1 - stats.norm.cdf(abs(z)))) if not np.isnan(z) else np.nan
            rows.append({
                "term": f"{col} (1 vs 0)",
                "ame_pp": round(ame * 100, 2),
                "se_pp": round(se * 100, 2),
                "ci_low_pp": round((ame - 1.96 * se) * 100, 2),
                "ci_high_pp": round((ame + 1.96 * se) * 100, 2),
                "z": round(z, 2),
                "p_value": pval,
            })
        elif spec["type"] == "categorical":
            ref = spec["ref"]
            d_ref = mdf.copy()
            d_ref[col] = ref
            p0, X0 = _predict_prob(d_ref)
            for lvl in spec["levels"]:
                if lvl == ref:
                    continue
                d_lvl = mdf.copy()
                d_lvl[col] = lvl
                p1, X1 = _predict_prob(d_lvl)
                diff = p1 - p0
                ame = float(np.sum(w * diff) / w_sum)
                jac = (
                    (w[:, None] * (p1 * (1 - p1))[:, None] * X1).sum(axis=0)
                    - (w[:, None] * (p0 * (1 - p0))[:, None] * X0).sum(axis=0)
                ) / w_sum
                se = float(np.sqrt(jac @ cov @ jac))
                z = ame / se if se > 0 else np.nan
                pval = float(2 * (1 - stats.norm.cdf(abs(z)))) if not np.isnan(z) else np.nan
                rows.append({
                    "term": f"{col}: {lvl} vs {ref}",
                    "ame_pp": round(ame * 100, 2),
                    "se_pp": round(se * 100, 2),
                    "ci_low_pp": round((ame - 1.96 * se) * 100, 2),
                    "ci_high_pp": round((ame + 1.96 * se) * 100, 2),
                    "z": round(z, 2),
                    "p_value": pval,
                })
    return pd.DataFrame(rows)


def extract_or_table(res, model_name: str, outcome: str, pseudo_r2: float) -> pd.DataFrame:
    ci = res.conf_int()
    or_df = pd.DataFrame({
        "outcome": outcome,
        "model": model_name,
        "term": res.params.index,
        "coef": res.params.values,
        "se_hc1": res.bse.values,
        "odds_ratio": np.exp(res.params.values),
        "or_ci_low": np.exp(ci[0].values),
        "or_ci_high": np.exp(ci[1].values),
        "z": res.tvalues.values,
        "p_value": res.pvalues.values,
        "n": int(res.nobs),
        "pseudo_r2": round(float(pseudo_r2), 4),
        "aic": round(float(res.aic), 2),
    })
    return or_df


def run_cv_benchmark(mdf: pd.DataFrame) -> pd.DataFrame:
    """5-fold stratified CV comparing Logit vs Random Forest vs HistGradientBoosting."""
    features_num = ["is_female", "is_rural", "in_workforce", "owns_mobile", "has_internet", "inc_q"]
    features_cat = ["age_group", "educ_label"]

    pre = ColumnTransformer([
        ("num", "passthrough", features_num),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), features_cat),
    ])

    models = {
        "Logistic Regression (Weighted)": LogisticRegression(max_iter=1000),
        "Random Forest (Weighted)": RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=20, random_state=42),
        "Gradient Boosting (Weighted)": HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=150, random_state=42),
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    X = mdf[features_num + features_cat]
    w_all = mdf["wgt"].to_numpy()

    cv_rows = []
    for outcome in ["used_any_digpay", "used_merchant_digpay"]:
        y = mdf[outcome].to_numpy()
        for name, clf in models.items():
            oof_probs = np.zeros(len(mdf))
            for tr_idx, va_idx in skf.split(X, y):
                pipe = Pipeline([("pre", pre), ("clf", clf)])
                pipe.fit(X.iloc[tr_idx], y[tr_idx], clf__sample_weight=w_all[tr_idx])
                oof_probs[va_idx] = pipe.predict_proba(X.iloc[va_idx])[:, 1]
            cv_rows.append({
                "outcome": outcome,
                "model": name,
                "roc_auc_weighted": round(float(roc_auc_score(y, oof_probs, sample_weight=w_all)), 4),
                "pr_auc_weighted": round(float(average_precision_score(y, oof_probs, sample_weight=w_all)), 4),
                "brier_weighted": round(float(brier_score_loss(y, oof_probs, sample_weight=w_all)), 4),
                "log_loss_weighted": round(float(log_loss(y, oof_probs, sample_weight=w_all)), 4),
            })
    return pd.DataFrame(cv_rows)


def compute_mde_and_power(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate required per-arm sample size and MDEs for field experiments grounded in
    observed Findex India baseline rates (alpha=0.05, two-sided, power=0.80).
    """
    z_alpha = stats.norm.ppf(1 - 0.025)
    z_beta = stats.norm.ppf(0.80)

    def _n_per_arm(p1: float, delta: float) -> int:
        p2 = min(0.99, p1 + delta)
        p_bar = 0.5 * (p1 + p2)
        num = (z_alpha * np.sqrt(2 * p_bar * (1 - p_bar)) + z_beta * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
        return int(np.ceil(num / ((p2 - p1) ** 2)))

    # Empirical baselines from cleaned data
    w = df["wgt"]
    rural_f = df[(df["gender"] == "Female") & (df["area"] == "Rural")]
    p_rf_merch = float(np.average(rural_f["used_merchant_digpay"], weights=rural_f["wgt"]))
    f_fi = df[(df["gender"] == "Female") & (df["is_dormant_fi_account"].notna())]
    p_f_active = 1.0 - float(np.average(f_fi["is_dormant_fi_account"], weights=f_fi["wgt"]))
    mob_f = df[(df["gender"] == "Female") & (df["digital_access_tier"] == "Mobile + Internet")]
    p_mobf_merch = float(np.average(mob_f["used_merchant_digpay"], weights=mob_f["wgt"]))
    p_rural_dig = float(np.average(df[df["area"] == "Rural"]["used_any_digpay"], weights=df[df["area"] == "Rural"]["wgt"]))

    experiments = [
        ("Exp 1: Assisted UPI Merchant Onboarding (Rural Women)", p_rf_merch, 0.03),
        ("Exp 1b: Assisted UPI Merchant Onboarding (Rural Women, larger lift)", p_rf_merch, 0.05),
        ("Exp 2: Behavioral Nudges + Female Agent Activation (Dormant Female FI Accounts)", p_f_active, 0.06),
        ("Exp 3: Trust/Cashback Micro-Incentive for Connected Women (Mobile+Internet -> Merchant Pay)", p_mobf_merch, 0.06),
        ("Exp 4: Utility/Wage Rail Digitization in Rural Towns (Any Digital Payment)", p_rural_dig, 0.06),
    ]
    rows = []
    for title, p0, lift_pp in experiments:
        n_arm = _n_per_arm(p0, lift_pp)
        rows.append({
            "experiment": title,
            "baseline_rate_pct": round(p0 * 100, 2),
            "target_lift_pp": round(lift_pp * 100, 1),
            "target_endline_pct": round((p0 + lift_pp) * 100, 2),
            "n_per_arm_80pct_power": n_arm,
            "total_n_2arm": n_arm * 2,
        })
    return pd.DataFrame(rows)


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    mdf = prepare_model_df(df)
    print(f"Complete-case modeling sample: {len(mdf)} / {len(df)} ({len(mdf)/len(df)*100:.1f}%)")

    # Predictor formulas (categorical reference levels specified explicitly)
    f_m1 = (
        "is_female + is_rural + C(age_group, Treatment('15-24 (Youth)')) + "
        "C(educ_label, Treatment('Primary or less')) + C(inc_q, Treatment(1)) + in_workforce"
    )
    f_m2 = f_m1 + " + owns_mobile + has_internet"
    # For anydigpayment, exclude received_wages_account & received_transfers_account (mechanical components of anydigpayment)
    f_m3_any = f_m2 + " + has_debit_card + saved_formal"
    # For merchantpay_dig, test full financial ecosystem + wage/DBT rail spillovers (non-tautological)
    f_m3_merch = f_m2 + " + has_debit_card + received_wages_account + received_transfers_account + saved_formal"

    base_specs = [
        {"name": "is_female", "type": "binary"},
        {"name": "is_rural", "type": "binary"},
        {"name": "in_workforce", "type": "binary"},
        {"name": "age_group", "type": "categorical", "ref": "15-24 (Youth)", "levels": ["25-34 (Young Adult)", "35-49 (Mid-Career)", "50+ (Older Adult)"]},
        {"name": "educ_label", "type": "categorical", "ref": "Primary or less", "levels": ["Secondary", "Tertiary or more"]},
        {"name": "inc_q", "type": "categorical", "ref": 1, "levels": [2, 3, 4, 5]},
    ]
    m2_specs = base_specs + [
        {"name": "owns_mobile", "type": "binary"},
        {"name": "has_internet", "type": "binary"},
    ]
    m3_any_specs = m2_specs + [
        {"name": "has_debit_card", "type": "binary"},
        {"name": "saved_formal", "type": "binary"},
    ]
    m3_merch_specs = m2_specs + [
        {"name": "has_debit_card", "type": "binary"},
        {"name": "received_wages_account", "type": "binary"},
        {"name": "received_transfers_account", "type": "binary"},
        {"name": "saved_formal", "type": "binary"},
    ]

    or_frames = []
    ame_frames = []

    model_grid = {
        "used_any_digpay": [
            ("M1_Demographics", f"used_any_digpay ~ {f_m1}", base_specs),
            ("M2_Plus_Digital_Access", f"used_any_digpay ~ {f_m2}", m2_specs),
            ("M3_Full_Ecosystem", f"used_any_digpay ~ {f_m3_any}", m3_any_specs),
        ],
        "used_merchant_digpay": [
            ("M1_Demographics", f"used_merchant_digpay ~ {f_m1}", base_specs),
            ("M2_Plus_Digital_Access", f"used_merchant_digpay ~ {f_m2}", m2_specs),
            ("M3_Full_Ecosystem", f"used_merchant_digpay ~ {f_m3_merch}", m3_merch_specs),
        ],
    }

    for outcome, specs_list in model_grid.items():
        for mname, formula, specs in specs_list:
            res, pr2 = fit_weighted_logit(mdf, formula)
            or_frames.append(extract_or_table(res, mname, outcome, pr2))
            ame_df = compute_weighted_ames(res, mdf, specs)
            ame_df["outcome"] = outcome
            ame_df["model"] = mname
            ame_df["pseudo_r2"] = round(float(pr2), 4)
            ame_frames.append(ame_df)

    # Dormancy models on FI account holders
    mdf_fi = mdf[mdf["is_dormant_fi_account"].notna()].copy()
    mdf_fi["wgt_norm"] = mdf_fi["wgt"] / mdf_fi["wgt"].mean()
    for mname, formula, specs in [
        ("M1_Demographics", f"is_dormant_fi_account ~ {f_m1}", base_specs),
        ("M2_Plus_Digital_Access", f"is_dormant_fi_account ~ {f_m2}", m2_specs),
    ]:
        res, pr2 = fit_weighted_logit(mdf_fi, formula)
        or_frames.append(extract_or_table(res, mname, "is_dormant_fi_account", pr2))
        ame_df = compute_weighted_ames(res, mdf_fi, specs)
        ame_df["outcome"] = "is_dormant_fi_account"
        ame_df["model"] = mname
        ame_df["pseudo_r2"] = round(float(pr2), 4)
        ame_frames.append(ame_df)

    all_or = pd.concat(or_frames, ignore_index=True)
    all_ame = pd.concat(ame_frames, ignore_index=True)
    all_or.to_csv(TABLES_DIR / "09_logit_odds_ratios.csv", index=False)
    all_ame.to_csv(TABLES_DIR / "10_logit_marginal_effects.csv", index=False)

    # Interaction model: Gender x Internet & Gender x Rural on Digital Merchant Payment & Any Digital Payment
    inter_margin_rows = []
    inter_test_rows = []
    for outcome in ["used_any_digpay", "used_merchant_digpay"]:
        f_inter = (
            f"{outcome} ~ is_female * is_rural + is_female * has_internet + "
            "owns_mobile + C(age_group, Treatment('15-24 (Youth)')) + "
            "C(educ_label, Treatment('Primary or less')) + C(inc_q, Treatment(1)) + in_workforce"
        )
        res_int, pr2_int = fit_weighted_logit(mdf, f_inter)
        for term in ["is_female:is_rural", "is_female:has_internet"]:
            inter_test_rows.append({
                "outcome": outcome,
                "interaction_term": term,
                "coef": round(float(res_int.params[term]), 4),
                "se_hc1": round(float(res_int.bse[term]), 4),
                "odds_ratio": round(float(np.exp(res_int.params[term])), 3),
                "p_value": round(float(res_int.pvalues[term]), 4),
            })
        # Compute adjusted predicted probabilities across (Gender x Area) and (Gender x Internet | Mobile=1)
        w = mdf["wgt_norm"].to_numpy()
        dinfo_int = res_int._patsy_design_info
        for fem_val, g_lbl in [(1, "Female"), (0, "Male")]:
            for rur_val, a_lbl in [(1, "Rural"), (0, "Urban")]:
                d_cf = mdf.copy()
                d_cf["is_female"] = fem_val
                d_cf["is_rural"] = rur_val
                X_cf = np.asarray(patsy.build_design_matrices([dinfo_int], d_cf)[0])
                p_cf = res_int.predict(X_cf)
                inter_margin_rows.append({
                    "outcome": outcome,
                    "panel": "Gender x Area (Adjusted)",
                    "gender": g_lbl,
                    "condition": a_lbl,
                    "adj_pred_pct": round(float(np.average(p_cf, weights=w) * 100), 2),
                })
            for inet_val, i_lbl in [(0, "Mobile Only (No Internet)"), (1, "Mobile + Internet")]:
                d_cf = mdf.copy()
                d_cf["is_female"] = fem_val
                d_cf["owns_mobile"] = 1
                d_cf["has_internet"] = inet_val
                X_cf = np.asarray(patsy.build_design_matrices([dinfo_int], d_cf)[0])
                p_cf = res_int.predict(X_cf)
                inter_margin_rows.append({
                    "outcome": outcome,
                    "panel": "Gender x Internet (Among Mobile Owners, Adjusted)",
                    "gender": g_lbl,
                    "condition": i_lbl,
                    "adj_pred_pct": round(float(np.average(p_cf, weights=w) * 100), 2),
                })

    pd.DataFrame(inter_test_rows).to_csv(TABLES_DIR / "11_interaction_tests.csv", index=False)
    pd.DataFrame(inter_margin_rows).to_csv(TABLES_DIR / "12_adjusted_interaction_margins.csv", index=False)

    # 5-fold CV Model Benchmark
    cv_df = run_cv_benchmark(mdf)
    cv_df.to_csv(TABLES_DIR / "13_model_cv_benchmark.csv", index=False)

    # Experiment Power & MDE table
    mde_df = compute_mde_and_power(df)
    mde_df.to_csv(TABLES_DIR / "14_experiment_power_mde.csv", index=False)

    # Print crisp summaries for verification
    print("\n=== SEQUENTIAL AMEs FOR DIGITAL MERCHANT PAYMENT (used_merchant_digpay) ===")
    print(
        all_ame[all_ame["outcome"] == "used_merchant_digpay"]
        .pivot_table(index="term", columns="model", values="ame_pp")
        [["M1_Demographics", "M2_Plus_Digital_Access", "M3_Full_Ecosystem"]]
        .to_string()
    )
    print("\n=== SEQUENTIAL AMEs FOR ANY DIGITAL PAYMENT (used_any_digpay) ===")
    print(
        all_ame[all_ame["outcome"] == "used_any_digpay"]
        .pivot_table(index="term", columns="model", values="ame_pp")
        [["M1_Demographics", "M2_Plus_Digital_Access", "M3_Full_Ecosystem"]]
        .to_string()
    )
    print("\n=== ADJUSTED INTERACTION MARGINS ===")
    print(pd.DataFrame(inter_margin_rows).to_string(index=False))
    print("\n=== 5-FOLD CV BENCHMARK ===")
    print(cv_df.to_string(index=False))
    print("\n=== FIELD EXPERIMENT SAMPLE SIZE / POWER ===")
    print(mde_df.to_string(index=False))


if __name__ == "__main__":
    main()
