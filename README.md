# Financial Inclusion & Digital Payment Adoption in India (World Bank Global Findex 2021)

An econometric and behavioral analytics study examining India's "access-to-active-merchant" inclusion gap using nationally representative, survey-weighted microdata (**$N = 3,000$ Indian adults, 119 variables**). Features Taylor-linearized inference, Rao-Scott design-adjusted $\chi^2$ tests, sequential survey-weighted logistic regressions, Delta-method Average Marginal Effects (AMEs), 5-fold cross-validation, and RCT power calculations.

**Deliverables:** [Research Brief (PDF)](report/Global_Findex_India_2021_Brief.pdf) · [Markdown Brief](report/Global_Findex_India_2021_Brief.md) · [Interactive Dashboard (Live)](https://neilsaxena.github.io/india-digital-payments-findex/dashboard/index.html)

---

## Key Empirical Highlights

| Metric / Finding | Survey-Weighted Estimate |
| :--- | :--- |
| **Any Account Ownership** | **77.53%** (95% CI: 75.8%–79.3%) — *statistical parity by gender (77.6% F vs 77.5% M) & rurality (77.3% R vs 77.8% U)* |
| **Formal FI Account Dormancy** | **36.09%** of account holders had zero deposits, withdrawals, or digital payments in 12m (**42.4% Female vs 30.2% Male**) |
| **Any Digital Payment (12m)** | **34.93%** overall (**28.0% Female vs 41.4% Male**; **30.4% Rural vs 40.2% Urban**) |
| **Digital Merchant Payment (12m)** | **11.90%** overall (**5.7% Female vs 17.7% Male**; **3.1% Rural Female vs 23.0% Urban Male**) |
| **Hardware Mediation vs. Persistent Gap** | Controlling for mobile/internet access shrinks the female gap on *any digital payment* by 61% ($-5.91$ pp $\rightarrow -2.30$ pp, $p=0.188$), yet a **$-2.93$ pp** female penalty ($p=0.004$) persists on *merchant payments* even in full ecosystem models |
| **Unequal Internet Dividend** | Significant `Female × Internet` interaction ($OR = 0.533, p = 0.0012$): internet access lifts men **$+32.6$ pp** vs. women **$+18.7$ pp** |
| **Post-COVID Shift vs. Cash Stickiness** | **64.1%** of in-store mobile payers started post-COVID, yet **45.8%** of online buyers still prefer Cash on Delivery |
| **Out-of-Sample Model Validation** | Weighted Logistic Regression achieves **0.8650 ROC-AUC** on merchant payments (5-fold CV), outperforming Random Forest (0.8559) & Gradient Boosting (0.8410) |

![India financial and digital inclusion funnel](outputs/figures/fig1_inclusion_funnel.png)

![Nonlinear gap decomposition and 4-stage hurdle funnel](outputs/figures/fig7_decomposition_and_hurdle.png)

---

## Methodological Notes

- **Survey Weights (`wgt`)**: All descriptive metrics, $\chi^2$ tests (Kish effective-$n$ Rao-Scott adjustment), logistic regressions (`freq_weights=wgt_norm` with `HC1` sandwich SEs), and cross-validation scores apply World Bank post-stratification weights.
- **Avoidance of Definitional Tautology**: In Global Findex, `anydigpayment` mechanically incorporates digital wage and government-transfer receipts. Those payment-rail variables are therefore excluded from the `used_any_digpay` regression RHS and validly tested as spillover predictors on `used_merchant_digpay`.

---

## Repository Structure

```text
india-digital-payments-findex/
├── data/
│   └── micro_ind.csv                     # Raw World Bank Global Findex 2021 India microdata (N=3,000)
├── requirements.txt                      # Python dependencies
├── README.md
├── src/
│   ├── 01_data_prep.py                   # Variable mapping, funnel stage classification, weight checks
│   ├── 02_descriptive_and_gaps.py        # Survey-weighted CIs, Rao-Scott chi-square tests, barriers & rails
│   ├── 03_econometric_models.py          # Weighted GLM logits (HC1), Delta-method AMEs, CV & RCT MDEs
│   ├── 03b_advanced_econometrics.py      # Fairlie/Yun decomposition, 4-stage hurdle models, CV curves & predictor coefs
│   ├── 04_visualizations.py              # Publication-grade 300-DPI PNG figures (fig1–fig6) & Plotly HTML
│   ├── 04b_advanced_visualizations.py    # Decomposition/hurdle & ROC/PR/Calibration figures (fig7–fig8)
│   ├── 05_build_html_dashboard.py        # Builds the interactive HTML/CSS/JS dashboard
│   └── 06_export_pdf.py                  # Exports publication-grade PDF research brief via headless Chrome
├── dashboard/
│   └── index.html                        # Interactive light-theme dashboard (zero server needed)
├── outputs/
│   ├── cleaned_findex_india.csv          # Cleaned dataset (3,000 x 83 cols)
│   ├── tables/                           # 19 statistical, econometric, decomposition & diagnostic outputs
│   └── figures/                          # 8 static 300-DPI PNGs + 2 interactive HTML figures
└── report/
    ├── Global_Findex_India_2021_Brief.md # Markdown research brief
    └── Global_Findex_India_2021_Brief.pdf# Publication-grade PDF research brief
```

---

## Quickstart

```bash
# 1. Create/activate virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Run the full reproducible analytics pipeline
python src/01_data_prep.py
python src/02_descriptive_and_gaps.py
python src/03_econometric_models.py
python src/03b_advanced_econometrics.py
python src/04_visualizations.py
python src/04b_advanced_visualizations.py
python src/05_build_html_dashboard.py
python src/06_export_pdf.py

# 3. Open the interactive dashboard in any browser
open dashboard/index.html
```

---

## Data source

- **Dataset:** World Bank — *The Global Findex Database 2021* (India microdata, `N = 3,000`, 119 variables)
- **Download:** https://microdata.worldbank.org/catalog/4653/
- **Variables & codebook:** https://microdata.worldbank.org/catalog/4653/data-dictionary/F1 · https://microdata.worldbank.org/catalog/4653/related-materials
