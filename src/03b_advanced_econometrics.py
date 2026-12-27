"""
03b_advanced_econometrics.py
Advanced econometric & diagnostic extensions for Project 1 (Global Findex 2021 India):
  1. Nonlinear Blinder-Oaxaca / Fairlie (2005) decomposition (Gender & Rural gaps)
  2. Stage-by-stage conditional funnel (hurdle) logit models (4 stages)
  3. 5-fold stratified CV ROC, Precision-Recall, and Calibration curves + RF feature importance
  4. Exact fitted coefficient bundle for the in-browser Persona Adoption Probability Simulator
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "outputs" / "cleaned_findex_india.csv"
TABLES_DIR = BASE_DIR / "outputs" / "tables"


def prepare_model_df(df: pd.DataFrame) -> pd.DataFrame:
    mdf = df[df["educ_label"] != "DK/Refused"].copy()
    mdf = mdf.dropna(subset=["owns_mobile", "has_internet", "educ_code"]).copy()
    mdf["owns_mobile"] = mdf["owns_mobile"].astype(int)
    mdf["has_internet"] = mdf["has_internet"].astype(int)
    mdf["wgt_norm"] = mdf["wgt"] / mdf["wgt"].mean()
    return mdf


def fit_weighted_logit(mdf: pd.DataFrame, formula: str):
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
    y = model.endog
    w = mdf["wgt_norm"].to_numpy()
    p_bar = np.average(y, weights=w)
    ll_null = np.sum(w * (y * np.log(np.clip(p_bar, 1e-12, 1 - 1e-12)) + (1 - y) * np.log(np.clip(1 - p_bar, 1e-12, 1 - 1e-12))))
    pseudo_r2 = float(1.0 - (res.llf / ll_null))
    return res, pseudo_r2


def compute_weighted_ames(res, mdf: pd.DataFrame, specs: list) -> pd.DataFrame:
    beta = res.params.to_numpy()
    cov = res.cov_params().to_numpy()
    w = mdf["wgt_norm"].to_numpy()
    w_sum = w.sum()
    dinfo = res._patsy_design_info

    def _pred(df_in):
        X = np.asarray(patsy.build_design_matrices([dinfo], df_in)[0])
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ beta, -30, 30)))
        return p, X

    rows = []
    for spec in specs:
        col = spec["name"]
        if spec["type"] == "binary":
            d0, d1 = mdf.copy(), mdf.copy()
            d0[col] = 0
            d1[col] = 1
            p0, X0 = _pred(d0)
            p1, X1 = _pred(d1)
            ame = float(np.sum(w * (p1 - p0)) / w_sum)
            jac = (
                (w[:, None] * (p1 * (1 - p1))[:, None] * X1).sum(axis=0)
                - (w[:, None] * (p0 * (1 - p0))[:, None] * X0).sum(axis=0)
            ) / w_sum
            se = float(np.sqrt(max(0.0, jac @ cov @ jac)))
            z = ame / se if se > 0 else np.nan
            pval = float(2 * (1 - stats.norm.cdf(abs(z)))) if not np.isnan(z) else np.nan
            rows.append({
                "term": f"{col} (1 vs 0)",
                "ame_pp": round(ame * 100, 2),
                "se_pp": round(se * 100, 2),
                "ci_low_pp": round((ame - 1.96 * se) * 100, 2),
                "ci_high_pp": round((ame + 1.96 * se) * 100, 2),
                "p_value": pval,
            })
        else:
            ref = spec["ref"]
            d0 = mdf.copy()
            d0[col] = ref
            p0, X0 = _pred(d0)
            for lvl in spec["levels"]:
                if lvl == ref:
                    continue
                d1 = mdf.copy()
                d1[col] = lvl
                p1, X1 = _pred(d1)
                ame = float(np.sum(w * (p1 - p0)) / w_sum)
                jac = (
                    (w[:, None] * (p1 * (1 - p1))[:, None] * X1).sum(axis=0)
                    - (w[:, None] * (p0 * (1 - p0))[:, None] * X0).sum(axis=0)
                ) / w_sum
                se = float(np.sqrt(max(0.0, jac @ cov @ jac)))
                z = ame / se if se > 0 else np.nan
                pval = float(2 * (1 - stats.norm.cdf(abs(z)))) if not np.isnan(z) else np.nan
                rows.append({
                    "term": f"{col}: {lvl} vs {ref}",
                    "ame_pp": round(ame * 100, 2),
                    "se_pp": round(se * 100, 2),
                    "ci_low_pp": round((ame - 1.96 * se) * 100, 2),
                    "ci_high_pp": round((ame + 1.96 * se) * 100, 2),
                    "p_value": pval,
                })
    return pd.DataFrame(rows)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def run_fairlie_decomposition(mdf: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Nonlinear Blinder-Oaxaca (Yun / Fairlie) decomposition using pooled survey-weighted
    logit coefficients as the reference structure (Neumark 1988).
    Uses exact analytical Yun (2004) nonlinear weighting to attribute the total explained
    component cleanly across covariate blocks so contributions sum exactly to Explained.
    """
    configs = [
        {
            "name": "Gender Gap (Male − Female)",
            "outcome": "used_merchant_digpay",
            "group_col": "is_female",
            "grp_a": 0,  # Male (advantaged)
            "grp_b": 1,  # Female (disadvantaged)
            "include_rails": True,
            "blocks": {
                "Digital Access (Mobile & Internet)": ["owns_mobile", "has_internet"],
                "Education": ["C(educ_label, Treatment('Primary or less'))"],
                "Income & Workforce": ["C(inc_q, Treatment(1))", "in_workforce"],
                "Financial Ecosystem (Debit, Savings, Rails)": ["has_debit_card", "saved_formal", "received_wages_account", "received_transfers_account"],
                "Age & Rurality": ["C(age_group, Treatment('15-24 (Youth)'))", "is_rural"],
            },
        },
        {
            "name": "Gender Gap (Male − Female)",
            "outcome": "used_any_digpay",
            "group_col": "is_female",
            "grp_a": 0,
            "grp_b": 1,
            "include_rails": False,
            "blocks": {
                "Digital Access (Mobile & Internet)": ["owns_mobile", "has_internet"],
                "Education": ["C(educ_label, Treatment('Primary or less'))"],
                "Income & Workforce": ["C(inc_q, Treatment(1))", "in_workforce"],
                "Financial Ecosystem (Debit & Savings)": ["has_debit_card", "saved_formal"],
                "Age & Rurality": ["C(age_group, Treatment('15-24 (Youth)'))", "is_rural"],
            },
        },
        {
            "name": "Rural-Urban Gap (Urban − Rural)",
            "outcome": "used_merchant_digpay",
            "group_col": "is_rural",
            "grp_a": 0,  # Urban
            "grp_b": 1,  # Rural
            "include_rails": True,
            "blocks": {
                "Digital Access (Mobile & Internet)": ["owns_mobile", "has_internet"],
                "Education": ["C(educ_label, Treatment('Primary or less'))"],
                "Income & Workforce": ["C(inc_q, Treatment(1))", "in_workforce"],
                "Financial Ecosystem (Debit, Savings, Rails)": ["has_debit_card", "saved_formal", "received_wages_account", "received_transfers_account"],
                "Age & Gender": ["C(age_group, Treatment('15-24 (Youth)'))", "is_female"],
            },
        },
        {
            "name": "Rural-Urban Gap (Urban − Rural)",
            "outcome": "used_any_digpay",
            "group_col": "is_rural",
            "grp_a": 0,
            "grp_b": 1,
            "include_rails": False,
            "blocks": {
                "Digital Access (Mobile & Internet)": ["owns_mobile", "has_internet"],
                "Education": ["C(educ_label, Treatment('Primary or less'))"],
                "Income & Workforce": ["C(inc_q, Treatment(1))", "in_workforce"],
                "Financial Ecosystem (Debit & Savings)": ["has_debit_card", "saved_formal"],
                "Age & Gender": ["C(age_group, Treatment('15-24 (Youth)'))", "is_female"],
            },
        },
    ]

    summary_rows = []
    factor_rows = []

    for cfg in configs:
        other_grp = "is_rural" if cfg["group_col"] == "is_female" else "is_female"
        rhs_parts = [
            other_grp,
            "C(age_group, Treatment('15-24 (Youth)'))",
            "C(educ_label, Treatment('Primary or less'))",
            "C(inc_q, Treatment(1))",
            "in_workforce",
            "owns_mobile",
            "has_internet",
            "has_debit_card",
            "saved_formal",
        ]
        if cfg["include_rails"]:
            rhs_parts += ["received_wages_account", "received_transfers_account"]

        # Pooled reference logit (with group indicator excluded from endowment diff — Neumark pooled beta)
        formula = f"{cfg['outcome']} ~ " + " + ".join(rhs_parts)
        y_df, X_df = patsy.dmatrices(formula, mdf, return_type="dataframe")
        cols = list(X_df.columns)
        model_pool = sm.GLM(
            y_df.iloc[:, 0], X_df, family=sm.families.Binomial(), freq_weights=mdf["wgt_norm"]
        ).fit()
        beta = model_pool.params.to_numpy()

        mask_a = (mdf[cfg["group_col"]] == cfg["grp_a"]).to_numpy()
        mask_b = (mdf[cfg["group_col"]] == cfg["grp_b"]).to_numpy()
        Xa, Xb = X_df.to_numpy()[mask_a], X_df.to_numpy()[mask_b]
        ya, yb = y_df.iloc[:, 0].to_numpy()[mask_a], y_df.iloc[:, 0].to_numpy()[mask_b]
        wa, wb = mdf["wgt"].to_numpy()[mask_a], mdf["wgt"].to_numpy()[mask_b]

        mean_ya = float(np.average(ya, weights=wa))
        mean_yb = float(np.average(yb, weights=wb))
        total_gap = mean_ya - mean_yb

        # Exact nonlinear endowment gap evaluated via pooled reference logit
        pred_a = float(np.average(_sigmoid(Xa @ beta), weights=wa))
        pred_b = float(np.average(_sigmoid(Xb @ beta), weights=wb))
        explained = pred_a - pred_b
        unexplained = total_gap - explained

        # Yun (2004) exact detailed decomposition weights:
        # W_Delta^k = ((xbar_a_k - xbar_b_k) * beta_k) / ((xbar_a - xbar_b) @ beta)
        xbar_a = np.average(Xa, axis=0, weights=wa)
        xbar_b = np.average(Xb, axis=0, weights=wb)
        lin_diffs = (xbar_a - xbar_b) * beta
        total_lin_diff = float(np.sum(lin_diffs))

        # Group coefficient columns into blocks
        block_map = {}
        for block_name, prefixes in cfg["blocks"].items():
            idx_list = []
            for ci, cname in enumerate(cols):
                if cname == "Intercept":
                    continue
                if any(cname == p or cname.startswith(p + "[") for p in prefixes):
                    idx_list.append(ci)
            block_map[block_name] = idx_list

        # Verify every non-intercept column is mapped exactly once
        all_mapped = [i for ids in block_map.values() for i in ids]
        assert len(all_mapped) == len(cols) - 1 and len(set(all_mapped)) == len(cols) - 1, (
            f"Column mapping mismatch in {cfg['name']}: {cols}"
        )

        # Fairlie / Yun block attribution (pp and % of total gap)
        for block_name, idxs in block_map.items():
            b_lin = float(np.sum(lin_diffs[idxs]))
            share_of_explained = b_lin / total_lin_diff if abs(total_lin_diff) > 1e-12 else 0.0
            contrib_pp = share_of_explained * explained * 100.0
            factor_rows.append({
                "gap_label": cfg["name"],
                "outcome": cfg["outcome"],
                "block": block_name,
                "contribution_pp": round(contrib_pp, 2),
                "share_of_total_gap_pct": round((contrib_pp / (total_gap * 100.0)) * 100.0, 1),
                "share_of_explained_pct": round(share_of_explained * 100.0, 1),
            })

        summary_rows.append({
            "gap_label": cfg["name"],
            "outcome": cfg["outcome"],
            "group_a_pct": round(mean_ya * 100, 2),
            "group_b_pct": round(mean_yb * 100, 2),
            "total_gap_pp": round(total_gap * 100, 2),
            "explained_pp": round(explained * 100, 2),
            "unexplained_pp": round(unexplained * 100, 2),
            "explained_share_pct": round((explained / total_gap) * 100, 1),
            "unexplained_share_pct": round((unexplained / total_gap) * 100, 1),
            "n_a": int(mask_a.sum()),
            "n_b": int(mask_b.sum()),
        })

    return pd.DataFrame(summary_rows), pd.DataFrame(factor_rows)


def run_hurdle_funnel_models(mdf: pd.DataFrame) -> pd.DataFrame:
    """
    Stage-by-stage conditional logit (sequential hurdle) models showing where
    demographic drop-offs occur along India's financial inclusion funnel.
    """
    mdf = mdf.copy()
    mdf["is_active_fi"] = np.where(mdf["is_dormant_fi_account"].isna(), np.nan, 1.0 - mdf["is_dormant_fi_account"])

    stages = [
        ("Stage 1: Has Any Account (All Adults)", "has_account", mdf),
        ("Stage 2: Active FI Account | FI Holder", "is_active_fi", mdf[mdf["is_active_fi"].notna()]),
        ("Stage 3: Any Digital Pay | Active FI Holder", "used_any_digpay", mdf[mdf["is_active_fi"] == 1.0]),
        ("Stage 4: Merchant Digital Pay | Digital User", "used_merchant_digpay", mdf[mdf["used_any_digpay"] == 1]),
    ]

    rhs = (
        "is_female + is_rural + C(age_group, Treatment('15-24 (Youth)')) + "
        "C(educ_label, Treatment('Primary or less')) + C(inc_q, Treatment(1)) + "
        "in_workforce + owns_mobile + has_internet"
    )
    specs = [
        {"name": "is_female", "type": "binary"},
        {"name": "is_rural", "type": "binary"},
        {"name": "owns_mobile", "type": "binary"},
        {"name": "has_internet", "type": "binary"},
        {"name": "in_workforce", "type": "binary"},
        {"name": "educ_label", "type": "categorical", "ref": "Primary or less", "levels": ["Secondary", "Tertiary or more"]},
        {"name": "inc_q", "type": "categorical", "ref": 1, "levels": [5]},
    ]

    out_rows = []
    for stage_lbl, outcome_col, sub_df in stages:
        sub = sub_df.copy()
        sub["wgt_norm"] = sub["wgt"] / sub["wgt"].mean()
        base_rate = float(np.average(sub[outcome_col], weights=sub["wgt"]) * 100)
        res, pr2 = fit_weighted_logit(sub, f"{outcome_col} ~ {rhs}")
        ames = compute_weighted_ames(res, sub, specs)
        for r in ames.itertuples(index=False):
            out_rows.append({
                "stage": stage_lbl,
                "outcome": outcome_col,
                "n": int(len(sub)),
                "stage_rate_pct": round(base_rate, 2),
                "pseudo_r2": round(pr2, 4),
                "term": r.term,
                "ame_pp": r.ame_pp,
                "se_pp": r.se_pp,
                "ci_low_pp": r.ci_low_pp,
                "ci_high_pp": r.ci_high_pp,
                "p_value": r.p_value,
            })
    return pd.DataFrame(out_rows)


def run_cv_curves_and_importance(mdf: pd.DataFrame) -> dict:
    """Compute weighted 5-fold CV ROC, Precision-Recall, Calibration curves + RF importances."""
    features_num = ["is_female", "is_rural", "in_workforce", "owns_mobile", "has_internet", "inc_q"]
    features_cat = ["age_group", "educ_label"]

    pre = ColumnTransformer([
        ("num", "passthrough", features_num),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), features_cat),
    ])

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=20, random_state=42),
        "Gradient Boosting": HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=150, random_state=42),
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    X = mdf[features_num + features_cat]
    w_all = mdf["wgt"].to_numpy()
    result = {}

    for outcome in ["used_merchant_digpay", "used_any_digpay"]:
        y = mdf[outcome].to_numpy()
        out_entry = {"models": {}, "rf_importance": []}

        for mname, clf in models.items():
            oof = np.zeros(len(mdf))
            for tr, va in skf.split(X, y):
                pipe = Pipeline([("pre", pre), ("clf", clf)])
                pipe.fit(X.iloc[tr], y[tr], clf__sample_weight=w_all[tr])
                oof[va] = pipe.predict_proba(X.iloc[va])[:, 1]

            fpr, tpr, _ = roc_curve(y, oof, sample_weight=w_all)
            prec, rec, _ = precision_recall_curve(y, oof, sample_weight=w_all)

            # Downsample curves cleanly (~60 points) for lightweight SVG/JSON embedding
            roc_idx = np.unique(np.linspace(0, len(fpr) - 1, min(65, len(fpr)), dtype=int))
            pr_idx = np.unique(np.linspace(0, len(rec) - 1, min(65, len(rec)), dtype=int))

            # Quantile-binned weighted calibration curve (8 bins)
            edges = np.quantile(oof, np.linspace(0, 1, 9))
            edges[0] -= 1e-6
            edges[-1] += 1e-6
            cal_bins = []
            for bi in range(8):
                mask = (oof > edges[bi]) & (oof <= edges[bi + 1])
                if mask.sum() >= 15:
                    cal_bins.append({
                        "mean_pred": round(float(np.average(oof[mask], weights=w_all[mask])), 4),
                        "obs_rate": round(float(np.average(y[mask], weights=w_all[mask])), 4),
                        "n": int(mask.sum()),
                    })

            out_entry["models"][mname] = {
                "roc_auc": round(float(roc_auc_score(y, oof, sample_weight=w_all)), 4),
                "pr_auc": round(float(average_precision_score(y, oof, sample_weight=w_all)), 4),
                "brier": round(float(brier_score_loss(y, oof, sample_weight=w_all)), 4),
                "roc": [[round(float(fpr[i]), 4), round(float(tpr[i]), 4)] for i in roc_idx],
                "pr": [[round(float(rec[i]), 4), round(float(prec[i]), 4)] for i in pr_idx],
                "calibration": cal_bins,
            }

        # Fit Random Forest on full weighted data for readable feature importance
        rf_pipe = Pipeline([
            ("pre", pre),
            ("clf", RandomForestClassifier(n_estimators=400, max_depth=6, min_samples_leaf=20, random_state=42)),
        ])
        rf_pipe.fit(X, y, clf__sample_weight=w_all)
        feat_names = list(rf_pipe.named_steps["pre"].get_feature_names_out())
        imps = rf_pipe.named_steps["clf"].feature_importances_
        out_entry["rf_importance"] = sorted(
            [{"feature": n.replace("num__", "").replace("cat__", ""), "importance": round(float(v), 4)} for n, v in zip(feat_names, imps)],
            key=lambda d: d["importance"],
            reverse=True,
        )
        result[outcome] = out_entry

    return result


def export_persona_coefficients(mdf: pd.DataFrame) -> dict:
    """Export exact fitted GLM Binomial coefficients for live JS persona predictions."""
    f_m2 = (
        "is_female + is_rural + C(age_group, Treatment('15-24 (Youth)')) + "
        "C(educ_label, Treatment('Primary or less')) + C(inc_q, Treatment(1)) + "
        "in_workforce + owns_mobile + has_internet"
    )
    f_m3_any = f_m2 + " + has_debit_card + saved_formal"
    f_m3_merch = f_m2 + " + has_debit_card + saved_formal + received_wages_account + received_transfers_account"

    mdf_fi = mdf[mdf["is_dormant_fi_account"].notna()].copy()
    mdf_fi["wgt_norm"] = mdf_fi["wgt"] / mdf_fi["wgt"].mean()

    res_dorm, r2_dorm = fit_weighted_logit(mdf_fi, f"is_dormant_fi_account ~ {f_m2}")
    res_any, r2_any = fit_weighted_logit(mdf, f"used_any_digpay ~ {f_m3_any}")
    res_mer, r2_mer = fit_weighted_logit(mdf, f"used_merchant_digpay ~ {f_m3_merch}")

    def _pack(res, pr2):
        return {
            "pseudo_r2": round(pr2, 4),
            "n": int(res.nobs),
            "params": {k: round(float(v), 6) for k, v in res.params.items()},
        }

    return {
        "is_dormant_fi_account": _pack(res_dorm, r2_dorm),
        "used_any_digpay": _pack(res_any, r2_any),
        "used_merchant_digpay": _pack(res_mer, r2_mer),
    }


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    mdf = prepare_model_df(df)

    # 1. Fairlie / Nonlinear Oaxaca Decomposition
    fairlie_sum, fairlie_fac = run_fairlie_decomposition(mdf)
    fairlie_sum.to_csv(TABLES_DIR / "15_fairlie_decomposition.csv", index=False)
    fairlie_fac.to_csv(TABLES_DIR / "16_fairlie_factor_contributions.csv", index=False)

    # 2. Conditional Funnel (Hurdle) Models
    hurdle_df = run_hurdle_funnel_models(mdf)
    hurdle_df.to_csv(TABLES_DIR / "17_hurdle_funnel_models.csv", index=False)

    # 3. CV ROC, PR, Calibration curves + RF feature importance
    cv_curves = run_cv_curves_and_importance(mdf)
    (TABLES_DIR / "18_cv_curves.json").write_text(json.dumps(cv_curves, indent=2), encoding="utf-8")

    # 4. Exact fitted coefficients for HTML Persona Simulator
    persona_coefs = export_persona_coefficients(mdf)
    (TABLES_DIR / "19_predictor_coefs.json").write_text(json.dumps(persona_coefs, indent=2), encoding="utf-8")

    print("=== FAIRLIE / NONLINEAR OAXACA DECOMPOSITION SUMMARY ===")
    print(fairlie_sum.to_string(index=False))
    print("\n=== FACTOR BLOCK CONTRIBUTIONS (DIGITAL MERCHANT PAYMENT) ===")
    print(fairlie_fac[fairlie_fac["outcome"] == "used_merchant_digpay"].to_string(index=False))
    print("\n=== CONDITIONAL HURDLE FUNNEL MODEL (Female & Rural AMEs) ===")
    print(
        hurdle_df[hurdle_df["term"].isin(["is_female (1 vs 0)", "is_rural (1 vs 0)", "has_internet (1 vs 0)", "owns_mobile (1 vs 0)"])]
        [["stage", "n", "stage_rate_pct", "term", "ame_pp", "p_value"]]
        .to_string(index=False)
    )
    print("\nSaved tables 15-19 cleanly!")


if __name__ == "__main__":
    main()
