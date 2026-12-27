"""
04b_advanced_visualizations.py
Generates two additional 300-DPI publication-grade figures:
  - fig7_decomposition_and_hurdle.png: Nonlinear Blinder-Oaxaca/Yun Decomposition + 4-Stage Conditional Hurdle Funnel
  - fig8_model_diagnostics.png: 5-Fold Weighted CV ROC, Precision-Recall, and Calibration Curves
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

BASE_DIR = Path(__file__).resolve().parent.parent
TABLES_DIR = BASE_DIR / "outputs" / "tables"
FIG_DIR = BASE_DIR / "outputs" / "figures"

NAVY = "#1B365D"
TEAL = "#0F766E"
AMBER = "#D97706"
CORAL = "#C2410C"
SLATE = "#64748B"

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.facecolor": "white",
    "figure.facecolor": "white",
})


def fig7_decomposition_and_hurdle(tables_dir: Path, fig_dir: Path) -> None:
    f_sum = pd.read_csv(tables_dir / "15_fairlie_decomposition.csv")
    f_fac = pd.read_csv(tables_dir / "16_fairlie_factor_contributions.csv")
    hurdle = pd.read_csv(tables_dir / "17_hurdle_funnel_models.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.7), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Nonlinear Oaxaca/Yun Decomposition for Digital Merchant Payment (Gender vs Rural-Urban)
    mer_fac = f_fac[f_fac["outcome"] == "used_merchant_digpay"].copy()
    mer_sum = f_sum[f_sum["outcome"] == "used_merchant_digpay"].copy().set_index("gap_label")

    blocks = [
        ("Financial Ecosystem (Debit, Savings, Rails)", "Financial Ecosystem\n(Debit, Savings, Rails)", NAVY),
        ("Digital Access (Mobile & Internet)", "Digital Access\n(Mobile & Internet)", TEAL),
        ("Income & Workforce", "Income &\nWorkforce", "#3B82F6"),
        ("Education", "Education", AMBER),
        ("Age & Other", "Age & Other\nDemographics", "#94A3B8"),
    ]
    labels_y = ["Gender Gap\n(Male − Female: 12.4 pp)", "Rural-Urban Gap\n(Urban − Rural: 9.1 pp)"]
    gap_keys = ["Gender Gap (Male − Female)", "Rural-Urban Gap (Urban − Rural)"]

    y_pos = np.array([1, 0])
    left = np.zeros(2)

    for b_key, b_lbl, b_col in blocks:
        vals = []
        for gk in gap_keys:
            sub = mer_fac[mer_fac["gap_label"] == gk]
            if b_key == "Age & Other":
                hit = sub[sub["block"].isin(["Age & Rurality", "Age & Gender"])]
            else:
                hit = sub[sub["block"] == b_key]
            vals.append(float(hit["contribution_pp"].sum()))
        vals = np.array(vals)
        bars = ax1.barh(y_pos, vals, left=left, height=0.48, color=b_col, label=b_lbl.replace("\n", " "), edgecolor="white", linewidth=0.8)
        for yi, v, l0 in zip(y_pos, vals, left):
            if v >= 1.1:
                ax1.text(l0 + v / 2, yi, f"{v:.1f}", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        left += vals

    # Unexplained component
    unexp_vals = np.array([float(mer_sum.loc[gk, "unexplained_pp"]) for gk in gap_keys])
    ax1.barh(y_pos, unexp_vals, left=left, height=0.48, color=CORAL, hatch="///", edgecolor="white", linewidth=0.8, label="Unexplained (Norms / Trust / Agency)")
    for yi, v, l0, gk in zip(y_pos, unexp_vals, left, gap_keys):
        tot = float(mer_sum.loc[gk, "total_gap_pp"])
        unexp_pct = float(mer_sum.loc[gk, "unexplained_share_pct"])
        if v >= 1.3:
            ax1.text(l0 + v / 2, yi, f"{v:.1f}", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold", bbox=dict(boxstyle="round,pad=0.16", fc=CORAL, ec="none", alpha=0.95))
        ax1.text(l0 + max(v, 0) + 0.35, yi, f"Total: {tot:.1f} pp\n({unexp_pct:.1f}% unexp.)", va="center", fontsize=8.5, fontweight="bold", color=CORAL if unexp_pct > 10 else "#334155")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels_y, fontsize=9.8, fontweight="bold")
    ax1.set_xlim(0, 15.8)
    ax1.set_xlabel("Gap Contribution in Digital Merchant Payments (Percentage Points)", fontsize=9.5)
    ax1.set_title("A. Nonlinear Blinder-Oaxaca / Yun Decomposition", fontsize=11.3, fontweight="bold", loc="left", pad=10)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.18), ncol=2, frameon=False, fontsize=8.3)

    # Panel B: 4-Stage Conditional Hurdle Model — Female & Rural AMEs flipping sign across the funnel!
    stage_order = [
        "Stage 1: Has Any Account (All Adults)",
        "Stage 2: Active FI Account | FI Holder",
        "Stage 3: Any Digital Pay | Active FI Holder",
        "Stage 4: Merchant Digital Pay | Digital User",
    ]
    stage_short = [
        "Stage 1:\nHas Account\n(All, 77.7%)",
        "Stage 2:\nActive FI\n(| FI, 63.9%)",
        "Stage 3:\nDigital Pay\n(| Active, 69.1%)",
        "Stage 4:\nMerchant Pay\n(| Dig., 34.2%)",
    ]
    x = np.arange(len(stage_order))

    for term_key, lbl, col_hex, marker, off in [
        ("is_female (1 vs 0)", "Female vs. Male (Adjusted AME)", CORAL, "o", -0.11),
        ("is_rural (1 vs 0)", "Rural vs. Urban (Adjusted AME)", NAVY, "s", 0.11),
    ]:
        sub_h = hurdle[hurdle["term"] == term_key].set_index("stage").loc[stage_order]
        ax2.plot(x + off, sub_h["ame_pp"], color=col_hex, linewidth=2.4, marker=marker, markersize=8, label=lbl, zorder=4)
        ax2.errorbar(
            x + off,
            sub_h["ame_pp"],
            yerr=[sub_h["ame_pp"] - sub_h["ci_low_pp"], sub_h["ci_high_pp"] - sub_h["ame_pp"]],
            fmt="none",
            ecolor=col_hex,
            elinewidth=1.4,
            capsize=4,
            zorder=3,
        )
        for idx_s, (xi, (_, row)) in enumerate(zip(x + off, sub_h.iterrows())):
            val = row["ame_pp"]
            is_f = "Female" in lbl
            if is_f and val >= 0:
                tx, ty, ha, va = xi, row["ci_high_pp"] + 0.9, "center", "bottom"
            elif is_f:
                tx, ty, ha, va = xi, row["ci_low_pp"] - 0.9, "center", "top"
            elif idx_s == 0:
                tx, ty, ha, va = xi + 0.10, row["ci_high_pp"] + 0.6, "left", "bottom"
            else:
                tx, ty, ha, va = xi, row["ci_high_pp"] + 0.9, "center", "bottom"
            ax2.text(
                tx, ty,
                f"{val:+.1f} pp" + ("**" if row["p_value"] < 0.01 else ("*" if row["p_value"] < 0.05 else "")),
                ha=ha, va=va,
                fontsize=7.9, fontweight="bold", color=col_hex,
            )

    ax2.axhline(0, color="#0F172A", linestyle="--", linewidth=1.1)
    ax2.set_xticks(x)
    ax2.set_xticklabels(stage_short, fontsize=8.8)
    ax2.set_xlim(-0.48, 3.48)
    ax2.set_ylim(-15.5, 13.0)
    ax2.set_ylabel("Conditional Average Marginal Effect (pp, 95% HC1 CI)", fontsize=9.5)
    ax2.set_title("B. Where Do Women Drop Off? (4-Stage Hurdle Model)", fontsize=11.3, fontweight="bold", loc="left", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, frameon=False, fontsize=8.3)

    fig.suptitle("Decomposing India's Digital Payment Divides: Endowments vs. Conditional Funnel Drop-Offs", fontsize=13.4, fontweight="bold", y=1.01)
    fig.text(0.5, -0.04, "Notes: Panel A uses Neumark/Yun nonlinear Oaxaca decomposition with pooled weighted logit reference coefficients. Panel B conditions on prior stage; ** p<0.01, * p<0.05.", ha="center", fontsize=8.2, color=SLATE)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig7_decomposition_and_hurdle.png", bbox_inches="tight")
    plt.close(fig)


def fig8_model_diagnostics(tables_dir: Path, fig_dir: Path) -> None:
    data = json.loads((tables_dir / "18_cv_curves.json").read_text(encoding="utf-8"))
    mer = data["used_merchant_digpay"]["models"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.9))
    styles = [
        ("Logistic Regression", NAVY, "-", 2.5),
        ("Random Forest", TEAL, "--", 1.9),
        ("Gradient Boosting", CORAL, ":", 2.0),
    ]

    # ROC Curve
    ax1.plot([0, 1], [0, 1], color="#CBD5E1", linestyle="--", linewidth=1.2, label="Random (AUC = 0.50)")
    for m_name, col, ls, lw in styles:
        pts = np.array(mer[m_name]["roc"])
        ax1.plot(pts[:, 0], pts[:, 1], color=col, linestyle=ls, linewidth=lw, label=f"{m_name} (AUC = {mer[m_name]['roc_auc']:.3f})")
    ax1.set_title("A. Weighted ROC Curve", fontsize=11, fontweight="bold", loc="left", pad=8)
    ax1.set_xlabel("False Positive Rate", fontsize=9.5)
    ax1.set_ylabel("True Positive Rate", fontsize=9.5)
    ax1.legend(frameon=False, fontsize=8.2, loc="lower right")
    ax1.grid(linestyle="--", alpha=0.3)

    # Precision-Recall Curve
    base_rate = 0.119
    ax2.axhline(base_rate, color="#CBD5E1", linestyle="--", linewidth=1.2, label=f"Baseline ({base_rate:.3f})")
    for m_name, col, ls, lw in styles:
        pts = np.array(mer[m_name]["pr"])
        ax2.plot(pts[:, 0], pts[:, 1], color=col, linestyle=ls, linewidth=lw, label=f"{m_name} (AP = {mer[m_name]['pr_auc']:.3f})")
    ax2.set_title("B. Weighted Precision-Recall Curve", fontsize=11, fontweight="bold", loc="left", pad=8)
    ax2.set_xlabel("Recall", fontsize=9.5)
    ax2.set_ylabel("Precision", fontsize=9.5)
    ax2.set_ylim(0, 1.02)
    ax2.legend(frameon=False, fontsize=8.2, loc="upper right")
    ax2.grid(linestyle="--", alpha=0.3)

    # Calibration Curve
    ax3.plot([0, 0.7], [0, 0.7], color="#CBD5E1", linestyle="--", linewidth=1.2, label="Perfect Calibration")
    for m_name, col, ls, lw in styles:
        cb = mer[m_name]["calibration"]
        xs = [b["mean_pred"] for b in cb]
        ys = [b["obs_rate"] for b in cb]
        ax3.plot(xs, ys, color=col, linestyle=ls, linewidth=lw, marker="o", markersize=5, label=f"{m_name} (Brier = {mer[m_name]['brier']:.4f})")
    ax3.set_title("C. Weighted Calibration Curve", fontsize=11, fontweight="bold", loc="left", pad=8)
    ax3.set_xlabel("Mean Predicted Probability (8 Bins)", fontsize=9.5)
    ax3.set_ylabel("Observed Weighted Rate", fontsize=9.5)
    ax3.set_xlim(-0.02, 0.65)
    ax3.set_ylim(-0.02, 0.65)
    ax3.legend(frameon=False, fontsize=8.2, loc="upper left")
    ax3.grid(linestyle="--", alpha=0.3)

    fig.suptitle("Out-of-Sample Predictive Validation: Digital Merchant Payment (5-Fold Stratified CV, Weighted)", fontsize=13.2, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig8_model_diagnostics.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig7_decomposition_and_hurdle(TABLES_DIR, FIG_DIR)
    fig8_model_diagnostics(TABLES_DIR, FIG_DIR)
    print("Generated fig7_decomposition_and_hurdle.png and fig8_model_diagnostics.png")


if __name__ == "__main__":
    main()
