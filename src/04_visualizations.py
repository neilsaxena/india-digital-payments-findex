"""
04_visualizations.py
Generate publication-grade 300-DPI Matplotlib/Seaborn figures and interactive
Plotly HTML charts for the Global Findex 2021 India research report.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "outputs" / "cleaned_findex_india.csv"
TABLES_DIR = BASE_DIR / "outputs" / "tables"
FIG_DIR = BASE_DIR / "outputs" / "figures"

# Consistent editorial palette (deep navy, terracotta, teal, slate)
NAVY = "#1B365D"
TEAL = "#0F766E"
AMBER = "#D97706"
CORAL = "#C2410C"
SLATE = "#64748B"
LIGHT_BG = "#F8FAFC"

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


def fig1_inclusion_funnel(tables_dir: Path, fig_dir: Path) -> None:
    funnel = pd.read_csv(tables_dir / "01_headline_funnel.csv")
    stages = pd.read_csv(tables_dir / "02_inclusion_stages.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left panel: Key inclusion funnel indicators
    keys = [
        ("has_account", "Any Account Ownership"),
        ("has_fi_account", "Formal FI Account"),
        ("used_any_digpay", "Any Digital Payment (12m)"),
        ("has_debit_card", "Owns Debit/ATM Card"),
        ("saved_formal", "Saved at Financial Inst."),
        ("used_merchant_digpay", "Digital Merchant Payment"),
        ("paid_instore_mob", "In-Store Mobile Payment"),
        ("bought_online", "Bought Goods Online"),
    ]
    sub = funnel.set_index("indicator").loc[[k[0] for k in keys]].copy()
    sub["short_label"] = [k[1] for k in keys]
    sub = sub.iloc[::-1]

    colors = [CORAL if "Merchant" in lbl or "In-Store" in lbl or "Online" in lbl else (TEAL if "Digital Payment" in lbl else NAVY) for lbl in sub["short_label"]]
    y_pos = np.arange(len(sub))
    bars = ax1.barh(y_pos, sub["weighted_pct"], color=colors, height=0.62, alpha=0.92)
    ax1.errorbar(
        sub["weighted_pct"],
        y_pos,
        xerr=[sub["weighted_pct"] - sub["ci_low"], sub["ci_high"] - sub["weighted_pct"]],
        fmt="none",
        ecolor="#1E293B",
        elinewidth=1.2,
        capsize=3,
    )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(sub["short_label"], fontsize=10)
    ax1.set_xlim(0, 92)
    ax1.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax1.set_xlabel("Survey-Weighted Share of Adults Aged 15+ (%)", fontsize=10)
    ax1.set_title("A. The Access-to-Active-Merchant Funnel", fontsize=11.5, fontweight="bold", loc="left", pad=10)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    for bar, val, hi in zip(bars, sub["weighted_pct"], sub["ci_high"]):
        ax1.text(hi + 1.6, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=9.5, fontweight="bold", color="#0F172A")

    # Right panel: Mutually exclusive population breakdown
    stage_order = [
        "1. Unbanked",
        "2a. Account Holder (Dormant)",
        "2b. Account Holder (Cash/Traditional Active)",
        "3. Non-Merchant Digital User",
        "4. Digital Merchant Payer",
    ]
    stage_labels = [
        "Unbanked\n(No Account)",
        "Dormant FI\nAccount Holder",
        "Traditional/Cash\nActive Only",
        "Non-Merchant\nDigital User",
        "Digital Merchant\nPayer",
    ]
    st_sub = stages.set_index("inclusion_stage").loc[stage_order]
    stage_colors = ["#94A3B8", "#EF4444", AMBER, TEAL, NAVY]
    x_pos = np.arange(len(stage_order))
    bars2 = ax2.bar(x_pos, st_sub["weighted_pct"], color=stage_colors, width=0.62, alpha=0.92)
    ax2.errorbar(
        x_pos,
        st_sub["weighted_pct"],
        yerr=[st_sub["weighted_pct"] - st_sub["ci_low"], st_sub["ci_high"] - st_sub["weighted_pct"]],
        fmt="none",
        ecolor="#1E293B",
        elinewidth=1.2,
        capsize=3,
    )
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(stage_labels, fontsize=9)
    ax2.set_ylim(0, 36)
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax2.set_ylabel("Share of Total Adult Population (%)", fontsize=10)
    ax2.set_title("B. Mutually Exclusive Inclusion Segments (Sum = 100%)", fontsize=11.5, fontweight="bold", loc="left", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    for bar, val, hi in zip(bars2, st_sub["weighted_pct"], st_sub["ci_high"]):
        ax2.text(bar.get_x() + bar.get_width() / 2, hi + 1.0, f"{val:.1f}%", ha="center", fontsize=9.5, fontweight="bold", color="#0F172A")

    fig.suptitle("India's Financial Inclusion Paradox: Near-Universal Accounts, Shallow Digital Merchant Usage", fontsize=13.5, fontweight="bold", y=1.01)
    fig.text(0.5, -0.02, "Source: Author's calculations from World Bank Global Findex 2021 India Microdata (N = 3,000; survey-weighted with 95% Taylor-linearized CIs).", ha="center", fontsize=8.5, color=SLATE)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig1_inclusion_funnel.png", bbox_inches="tight")
    plt.close(fig)


def fig2_demographic_gaps(tables_dir: Path, fig_dir: Path) -> None:
    sub = pd.read_csv(tables_dir / "03_subgroup_adoption.csv")
    chi = pd.read_csv(tables_dir / "04_chi_square_tests.csv")

    panels = [
        ("gender", "Gender", ["Female", "Male"]),
        ("area", "Geography", ["Rural", "Urban"]),
        ("educ_label", "Education", ["Primary or less", "Secondary", "Tertiary or more"]),
        ("inc_label", "Income Quintile", ["Q1 (Poorest 20%)", "Q2 (Second 20%)", "Q3 (Middle 20%)", "Q4 (Fourth 20%)", "Q5 (Richest 20%)"]),
    ]
    short_inc = {
        "Q1 (Poorest 20%)": "Q1\nPoorest",
        "Q2 (Second 20%)": "Q2",
        "Q3 (Middle 20%)": "Q3",
        "Q4 (Fourth 20%)": "Q4",
        "Q5 (Richest 20%)": "Q5\nRichest",
        "Primary or less": "Primary\nor less",
        "Tertiary or more": "Tertiary\nor more",
    }

    outcomes = [
        ("has_account", "Any Account", "#94A3B8"),
        ("is_dormant_fi_account", "FI Dormancy Rate*", CORAL),
        ("used_any_digpay", "Any Digital Pay", TEAL),
        ("used_merchant_digpay", "Merchant Digital Pay", NAVY),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.2))
    axes = axes.flatten()

    for ax, (grp_var, title, order) in zip(axes, panels):
        df_g = sub[sub["group_var"] == grp_var].copy()
        x = np.arange(len(order))
        w = 0.19
        offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]

        for (out_col, out_lbl, col_hex), off in zip(outcomes, offsets):
            d_o = df_g[df_g["outcome"] == out_col].set_index("group_val").loc[order]
            bars = ax.bar(x + off, d_o["weighted_pct"], width=w, label=out_lbl, color=col_hex, alpha=0.92)
            ax.errorbar(
                x + off,
                d_o["weighted_pct"],
                yerr=[d_o["weighted_pct"] - d_o["ci_low"], d_o["ci_high"] - d_o["weighted_pct"]],
                fmt="none",
                ecolor="#1E293B",
                elinewidth=0.9,
                capsize=2,
            )
            for bar, val, hi in zip(bars, d_o["weighted_pct"], d_o["ci_high"]):
                ax.text(bar.get_x() + bar.get_width() / 2, hi + 1.4, f"{val:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1E293B")

        # Annotate Cramer's V for merchant digital payment
        c_row = chi[(chi["group_var"] == grp_var) & (chi["outcome"] == "used_merchant_digpay")].iloc[0]
        p_txt = "<0.001" if c_row["p_rao_scott"] < 0.001 else f"{c_row['p_rao_scott']:.3f}"
        ax.set_title(f"{title}  (Merchant Pay Rao-Scott p {p_txt}, V = {c_row['cramers_v_weighted']:.2f})", fontsize=10.8, fontweight="bold", loc="left", pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels([short_inc.get(v, v) for v in order], fontsize=9.2)
        ax.set_ylim(0, 102)
        ax.yaxis.set_major_formatter(mtick.PercentFormatter())
        ax.grid(axis="y", linestyle="--", alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=4, frameon=False, fontsize=10)
    fig.suptitle("Demographic Stratification Across Account Ownership, Dormancy, and Digital Adoption in India", fontsize=13.5, fontweight="bold", y=1.01)
    fig.text(0.5, -0.01, "*FI Dormancy Rate is conditional on Formal Financial Institution account holders (n = 2,328). All estimates survey-weighted with 95% CIs.", ha="center", fontsize=8.5, color=SLATE)
    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    plt.savefig(fig_dir / "fig2_demographic_gaps.png", bbox_inches="tight")
    plt.close(fig)


def fig3_gender_digital_interaction(tables_dir: Path, fig_dir: Path) -> None:
    inter_obs = pd.read_csv(tables_dir / "08_intersectional_gaps.csv")
    inter_adj = pd.read_csv(tables_dir / "12_adjusted_interaction_margins.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))

    # Left: Observed weighted Merchant Digital Payment across Gender x Digital Access Tier
    obs_m = inter_obs[(inter_obs["dimension"] == "digital_access_tier") & (inter_obs["outcome"] == "used_merchant_digpay")].copy()
    tiers = ["No Mobile Phone", "Mobile Only (No Internet)", "Mobile + Internet"]
    tier_lbls = ["No Mobile\nPhone", "Mobile Only\n(No Internet)", "Mobile +\nInternet"]
    x = np.arange(len(tiers))
    w = 0.34

    for idx, (g, col_hex) in enumerate([("Female", CORAL), ("Male", NAVY)]):
        sub_g = obs_m[obs_m["gender"] == g].set_index("dimension_val").loc[tiers]
        off = -w / 2 if idx == 0 else w / 2
        bars = axes[0].bar(x + off, sub_g["weighted_pct"], width=w, label=g, color=col_hex, alpha=0.92)
        axes[0].errorbar(
            x + off,
            sub_g["weighted_pct"],
            yerr=[sub_g["weighted_pct"] - sub_g["ci_low"], sub_g["ci_high"] - sub_g["weighted_pct"]],
            fmt="none",
            ecolor="#1E293B",
            elinewidth=1.1,
            capsize=3,
        )
        for bar, val, hi in zip(bars, sub_g["weighted_pct"], sub_g["ci_high"]):
            axes[0].text(bar.get_x() + bar.get_width() / 2, hi + 1.2, f"{val:.1f}%", ha="center", fontsize=9, fontweight="bold")

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(tier_lbls, fontsize=9.5)
    axes[0].set_ylim(0, 48)
    axes[0].yaxis.set_major_formatter(mtick.PercentFormatter())
    axes[0].set_ylabel("Digital Merchant Payment Rate (%)", fontsize=10)
    axes[0].set_title("A. Observed Merchant Pay by Phone & Internet Access", fontsize=11.2, fontweight="bold", loc="left", pad=10)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(frameon=False, fontsize=9.5)
    axes[0].annotate(
        "Even with Mobile + Internet,\nwomen lag men by -16.1 pp\n(23.3% vs 39.3%)",
        xy=(2 - w / 2, 23.3),
        xytext=(0.75, 34),
        arrowprops=dict(arrowstyle="->", color="#334155", lw=1.1),
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.35", fc="#FFF7ED", ec=CORAL, alpha=0.9),
    )

    # Right: Regression-adjusted Gender x Internet dividend on Any Digital Payment (interaction p = 0.0012)
    adj_any = inter_adj[(inter_adj["outcome"] == "used_any_digpay") & (inter_adj["panel"].str.contains("Internet"))].copy()
    conds = ["Mobile Only (No Internet)", "Mobile + Internet"]
    for g, col_hex, marker in [("Female", CORAL, "o"), ("Male", NAVY, "s")]:
        sg = adj_any[adj_any["gender"] == g].set_index("condition").loc[conds]
        axes[1].plot([0, 1], sg["adj_pred_pct"], marker=marker, markersize=9, linewidth=2.8, color=col_hex, label=g)
        for xi, val in enumerate(sg["adj_pred_pct"]):
            dy = -3.6 if (g == "Female" and xi == 1) else (2.4 if xi == 1 else (2.3 if g == "Female" else -3.8))
            axes[1].text(xi, val + dy, f"{g}: {val:.1f}%", ha="center", fontsize=9.2, fontweight="bold", color=col_hex)

    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["Mobile Only\n(No Internet)", "Mobile +\nInternet"], fontsize=9.5)
    axes[1].set_xlim(-0.35, 1.35)
    axes[1].set_ylim(18, 72)
    axes[1].yaxis.set_major_formatter(mtick.PercentFormatter())
    axes[1].set_ylabel("Adjusted Predicted Probability (%)", fontsize=10)
    axes[1].set_title("B. Unequal Digital Dividend (Gender x Internet, p = 0.0012)", fontsize=11.2, fontweight="bold", loc="left", pad=10)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].annotate(
        "Internet dividend:\nMen +32.6 pp vs Women +18.7 pp\n(Net gap widens to -12.7 pp)",
        xy=(1, 55),
        xytext=(0.12, 57),
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.35", fc="#F0FDFA", ec=TEAL, alpha=0.9),
    )

    fig.suptitle("Connectivity Alone Does Not Close the Gender Digital Payment Divide", fontsize=13.5, fontweight="bold", y=1.01)
    fig.text(0.5, -0.02, "Note: Panel B shows covariate-adjusted predictive margins holding age, education, income, rurality, and workforce participation at sample distribution.", ha="center", fontsize=8.5, color=SLATE)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig3_gender_digital_interaction.png", bbox_inches="tight")
    plt.close(fig)


def fig4_barriers_and_dormancy(tables_dir: Path, fig_dir: Path) -> None:
    bar_df = pd.read_csv(tables_dir / "05_barriers_and_dormancy.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.6))

    # Left: Dormant FI account reasons (Rural vs Urban)
    d_sub = bar_df[(bar_df["module"] == "Dormant Account Reasons") & (bar_df["slice"].isin(["Rural", "Urban"]))].copy()
    order_d = (
        bar_df[(bar_df["module"] == "Dormant Account Reasons") & (bar_df["slice"] == "Overall")]
        .sort_values("weighted_pct")["reason"]
        .tolist()
    )
    y = np.arange(len(order_d))
    h = 0.35
    for idx, (sl, col_hex) in enumerate([("Rural", AMBER), ("Urban", NAVY)]):
        ss = d_sub[d_sub["slice"] == sl].set_index("reason").loc[order_d]
        off = -h / 2 if idx == 0 else h / 2
        bars = ax1.barh(y + off, ss["weighted_pct"], height=h, label=sl, color=col_hex, alpha=0.9)
        for bar, val in zip(bars, ss["weighted_pct"]):
            ax1.text(val + 1.1, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8.5, fontweight="bold")
    ax1.set_yticks(y)
    ax1.set_yticklabels(order_d, fontsize=9.2)
    ax1.set_xlim(0, 70)
    ax1.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax1.set_xlabel("Share of Dormant FI Account Holders Citing Reason (%)", fontsize=9.5)
    ax1.set_title("A. Why Bank Accounts Sit Dormant (n = 822)", fontsize=11, fontweight="bold", loc="left", pad=8)
    ax1.legend(frameon=False, loc="lower right")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    # Right: Unbanked barriers (Female vs Male)
    u_sub = bar_df[(bar_df["module"] == "Unbanked Barriers") & (bar_df["slice"].isin(["Female", "Male"]))].copy()
    order_u = (
        bar_df[(bar_df["module"] == "Unbanked Barriers") & (bar_df["slice"] == "Overall")]
        .sort_values("weighted_pct")["reason"]
        .tolist()
    )
    y2 = np.arange(len(order_u))
    for idx, (sl, col_hex) in enumerate([("Female", CORAL), ("Male", TEAL)]):
        ss = u_sub[u_sub["slice"] == sl].set_index("reason").loc[order_u]
        off = -h / 2 if idx == 0 else h / 2
        bars = ax2.barh(y2 + off, ss["weighted_pct"], height=h, label=sl, color=col_hex, alpha=0.9)
        for bar, val in zip(bars, ss["weighted_pct"]):
            ax2.text(val + 1.0, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8.2, fontweight="bold")
    ax2.set_yticks(y2)
    ax2.set_yticklabels(order_u, fontsize=8.8)
    ax2.set_xlim(0, 66)
    ax2.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax2.set_xlabel("Share of Unbanked Adults Reporting (%) ", fontsize=9.5)
    ax2.set_title("B. Unbanked Barriers & Self-Efficacy Gap (n = 672)", fontsize=11, fontweight="bold", loc="left", pad=8)
    ax2.legend(frameon=False, loc="lower right")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    fig.suptitle("Supply-Side Distance, Trust Deficits, and Digital Self-Efficacy Drive Dormancy and Exclusion", fontsize=13.2, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig4_barriers_and_dormancy.png", bbox_inches="tight")
    plt.close(fig)


def fig5_payment_rails_and_covid(tables_dir: Path, fig_dir: Path) -> None:
    rails = pd.read_csv(tables_dir / "06_payment_rails.csv").sort_values("share_via_account_among_active_pct")
    cov = pd.read_csv(tables_dir / "07_covid_and_resilience.csv").set_index("metric")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Left: Payment rail digitization among active payers/recipients
    y = np.arange(len(rails))
    bars = ax1.barh(y, rails["share_via_account_among_active_pct"], color=TEAL, height=0.55, alpha=0.9)
    ax1.barh(y, 100 - rails["share_via_account_among_active_pct"], left=rails["share_via_account_among_active_pct"], color="#E2E8F0", height=0.55)
    ax1.set_yticks(y)
    ax1.set_yticklabels(rails["rail"], fontsize=9.5)
    ax1.set_xlim(0, 105)
    ax1.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax1.set_xlabel("Share Conducted via Account vs. Cash/OTC (%)", fontsize=9.5)
    ax1.set_title("A. Digitization of Everyday Payment Rails (Active Users)", fontsize=11, fontweight="bold", loc="left", pad=8)
    for bar, val in zip(bars, rails["share_via_account_among_active_pct"]):
        ax1.text(val / 2, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%\nAccount", ha="center", va="center", fontsize=8.5, fontweight="bold", color="white")

    # Right: COVID-19 shift + Cash on Delivery preference + Financial fragility
    metrics = [
        ("post_covid_instore_dig", "First Paid In-Store\nDigitally Post-COVID", NAVY),
        ("post_covid_online_pay", "First Paid Online\nPost-COVID", NAVY),
        ("online_pref_Cash on Delivery", "Online Buyers Preferring\nCash on Delivery", AMBER),
        ("emerg_very_difficult", "Emergency Funds 'Very\nDifficult' in 30 Days", CORAL),
        ("cash_buffer_lt_2wks", "Household Cash Buffer\n< 2 Weeks", CORAL),
    ]
    y2 = np.arange(len(metrics))
    vals = [cov.loc[m[0], "weighted_pct"] for m in metrics]
    ci_l = [cov.loc[m[0], "weighted_pct"] - cov.loc[m[0], "ci_low"] for m in metrics]
    ci_h = [cov.loc[m[0], "ci_high"] - cov.loc[m[0], "weighted_pct"] for m in metrics]
    cols = [m[2] for m in metrics]

    bars2 = ax2.barh(y2, vals, color=cols, height=0.58, alpha=0.92)
    ax2.errorbar(vals, y2, xerr=[ci_l, ci_h], fmt="none", ecolor="#1E293B", elinewidth=1.1, capsize=3)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([m[1] for m in metrics], fontsize=9.2)
    ax2.set_xlim(0, 84)
    ax2.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax2.set_xlabel("Survey-Weighted Percentage (%)", fontsize=9.5)
    ax2.set_title("B. Post-COVID Adoption Surge vs. Cash & Fragility Frictions", fontsize=11, fontweight="bold", loc="left", pad=8)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    for bar, val, hi in zip(bars2, vals, [cov.loc[m[0], "ci_high"] for m in metrics]):
        ax2.text(hi + 1.6, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=9, fontweight="bold")
    ax2.set_xlim(0, 88)

    fig.suptitle("Payment Rail Modernization and Behavioral Cash Stickiness in Post-COVID India", fontsize=13.2, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig5_payment_rails_and_covid.png", bbox_inches="tight")
    plt.close(fig)


def fig6_logit_mediation_ame(tables_dir: Path, fig_dir: Path) -> None:
    ame = pd.read_csv(tables_dir / "10_logit_marginal_effects.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.2))

    # Panel A: Sequential mediation for Gender & Rural gaps across outcomes
    seq_rows = [
        ("used_merchant_digpay", "is_female (1 vs 0)", "Merchant Pay: Female Gap"),
        ("used_merchant_digpay", "is_rural (1 vs 0)", "Merchant Pay: Rural Gap"),
        ("used_any_digpay", "is_female (1 vs 0)", "Any Digital Pay: Female Gap"),
        ("used_any_digpay", "is_rural (1 vs 0)", "Any Digital Pay: Rural Gap"),
        ("is_dormant_fi_account", "is_female (1 vs 0)", "FI Dormancy: Female Gap"),
        ("is_dormant_fi_account", "is_rural (1 vs 0)", "FI Dormancy: Rural Gap"),
    ]
    models_plot = [
        ("M1_Demographics", "M1: Demographics Only", "#94A3B8", "o"),
        ("M2_Plus_Digital_Access", "M2: + Mobile & Internet", TEAL, "s"),
        ("M3_Full_Ecosystem", "M3: + Debit/Rails/Savings", NAVY, "D"),
    ]
    y_base = np.arange(len(seq_rows))[::-1]
    offsets = [0.22, 0.0, -0.22]

    for (m_key, m_lbl, m_col, m_mark), off in zip(models_plot, offsets):
        xs, xerr_l, xerr_h, ys = [], [], [], []
        for idx, (out_c, term_c, _) in enumerate(seq_rows):
            hit = ame[(ame["outcome"] == out_c) & (ame["term"] == term_c) & (ame["model"] == m_key)]
            if hit.empty:
                continue
            r = hit.iloc[0]
            xs.append(r["ame_pp"])
            xerr_l.append(r["ame_pp"] - r["ci_low_pp"])
            xerr_h.append(r["ci_high_pp"] - r["ame_pp"])
            ys.append(y_base[idx] + off)
        ax1.errorbar(xs, ys, xerr=[xerr_l, xerr_h], fmt=m_mark, color=m_col, markersize=7, capsize=3, elinewidth=1.4, label=m_lbl)

    ax1.axvline(0, color="#0F172A", linestyle="--", linewidth=1)
    ax1.set_yticks(y_base)
    ax1.set_yticklabels([r[2] for r in seq_rows], fontsize=9.2)
    ax1.set_xlabel("Average Marginal Effect (Percentage Points, 95% HC1 CI)", fontsize=9.5)
    ax1.set_title("A. Mediation of Gender & Rural Gaps Across Model Specs", fontsize=11, fontweight="bold", loc="left", pad=8)
    ax1.legend(frameon=False, fontsize=8.5, loc="lower left")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel B: Full M3 predictors of Digital Merchant Payment
    m3_m = ame[(ame["outcome"] == "used_merchant_digpay") & (ame["model"] == "M3_Full_Ecosystem")].copy()
    keep_terms = [
        ("has_debit_card (1 vs 0)", "Owns Debit Card"),
        ("educ_label: Tertiary or more vs Primary or less", "Tertiary Education (vs Primary)"),
        ("has_internet (1 vs 0)", "Internet Access"),
        ("educ_label: Secondary vs Primary or less", "Secondary Education (vs Primary)"),
        ("saved_formal (1 vs 0)", "Formal Saving (12m)"),
        ("received_wages_account (1 vs 0)", "Digital Wage Receipt"),
        ("inc_q: 5 vs 1", "Richest Quintile Q5 (vs Q1)"),
        ("received_transfers_account (1 vs 0)", "Digital Govt Transfer"),
        ("in_workforce (1 vs 0)", "In Workforce"),
        ("owns_mobile (1 vs 0)", "Mobile Phone Owner"),
        ("is_rural (1 vs 0)", "Rural Residence"),
        ("is_female (1 vs 0)", "Female Respondent"),
    ]
    m3_sub = m3_m.set_index("term").loc[[k[0] for k in keep_terms]].iloc[::-1]
    lbls_b = [k[1] for k in keep_terms][::-1]
    y2 = np.arange(len(m3_sub))
    cols_b = [CORAL if v < 0 else NAVY for v in m3_sub["ame_pp"]]
    ax2.barh(y2, m3_sub["ame_pp"], color=cols_b, height=0.6, alpha=0.88)
    ax2.errorbar(
        m3_sub["ame_pp"],
        y2,
        xerr=[m3_sub["ame_pp"] - m3_sub["ci_low_pp"], m3_sub["ci_high_pp"] - m3_sub["ame_pp"]],
        fmt="none",
        ecolor="#0F172A",
        elinewidth=1.1,
        capsize=3,
    )
    ax2.axvline(0, color="#0F172A", linestyle="--", linewidth=1)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(lbls_b, fontsize=9)
    ax2.set_xlabel("Average Marginal Effect on Merchant Payment (pp, 95% CI)", fontsize=9.5)
    ax2.set_title("B. Drivers of Digital Merchant Payment (Full Model M3)", fontsize=11, fontweight="bold", loc="left", pad=8)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    for yi, (_, row) in enumerate(m3_sub.iterrows()):
        val = row["ame_pp"]
        pos = row["ci_high_pp"] + 0.7 if val >= 0 else row["ci_low_pp"] - 0.7
        ha = "left" if val >= 0 else "right"
        ax2.text(pos, yi, f"{val:+.1f} pp", va="center", ha=ha, fontsize=8.2, fontweight="bold")
    ax2.set_xlim(-11, 29.5)

    fig.suptitle("Econometric Findings: Digital Merchant Payment Drivers and Persistent Gender Friction", fontsize=13.2, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig6_logit_mediation_ame.png", bbox_inches="tight")
    plt.close(fig)


def export_interactive_html(tables_dir: Path, fig_dir: Path) -> None:
    """Export standalone interactive Plotly HTML charts for web/portfolio viewing."""
    stages = pd.read_csv(tables_dir / "02_inclusion_stages.csv")
    fig_stage = px.bar(
        stages,
        x="inclusion_stage",
        y="weighted_pct",
        error_y=stages["ci_high"] - stages["weighted_pct"],
        error_y_minus=stages["weighted_pct"] - stages["ci_low"],
        color="inclusion_stage",
        text=stages["weighted_pct"].map(lambda v: f"{v:.1f}%"),
        title="India Financial & Digital Inclusion Segments (Global Findex 2021, Survey-Weighted)",
        labels={"inclusion_stage": "Inclusion Segment", "weighted_pct": "Adult Population Share (%)"},
    )
    fig_stage.update_layout(showlegend=False, template="plotly_white")
    fig_stage.write_html(fig_dir / "interactive_inclusion_stages.html")

    sub = pd.read_csv(tables_dir / "03_subgroup_adoption.csv")
    sub_m = sub[sub["outcome"].isin(["has_account", "used_any_digpay", "used_merchant_digpay"])].copy()
    fig_sub = px.bar(
        sub_m,
        x="group_val",
        y="weighted_pct",
        color="outcome",
        barmode="group",
        facet_col="group_var",
        facet_col_wrap=2,
        title="Demographic Gaps Across Account Ownership, Digital Payments & Merchant Payments",
        labels={"weighted_pct": "Weighted Share (%)", "group_val": ""},
    )
    fig_sub.update_xaxes(matches=None)
    fig_sub.update_layout(template="plotly_white", height=850)
    fig_sub.write_html(fig_dir / "interactive_demographic_gaps.html")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig1_inclusion_funnel(TABLES_DIR, FIG_DIR)
    fig2_demographic_gaps(TABLES_DIR, FIG_DIR)
    fig3_gender_digital_interaction(TABLES_DIR, FIG_DIR)
    fig4_barriers_and_dormancy(TABLES_DIR, FIG_DIR)
    fig5_payment_rails_and_covid(TABLES_DIR, FIG_DIR)
    fig6_logit_mediation_ame(TABLES_DIR, FIG_DIR)
    export_interactive_html(TABLES_DIR, FIG_DIR)
    print(f"Generated 6 publication PNGs and 2 interactive HTML figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
