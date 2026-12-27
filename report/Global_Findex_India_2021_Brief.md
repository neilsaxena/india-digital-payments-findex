# From bank accounts to everyday digital payments: What India's Global Findex 2021 data shows

Analytical research brief using World Bank Global Findex 2021 India microdata ($N = 3,000$)

---

## Summary

Most adults in India now have a bank account. In the World Bank Global Findex 2021 survey ($N = 3,000$), 77.5% of Indian adults own a bank or mobile money account. Men and women own accounts at the same rate (77.5% vs. 77.6%, Rao-Scott $p = 0.980$), and rural and urban areas are also tied (77.3% vs. 77.8%, $p = 0.748$).

Owning an account has not led to regular digital use. More than a third of bank account holders (36.1%) did not deposit, withdraw, or pay digitally even once in the past year. Only 34.9% of all adults made or received any digital payment, and just 11.9% paid a shop or online store digitally.

Three findings stand out from the weighted data and regression models:

1. **Women and rural adults fall behind after getting an account.** Women are 12.2 percentage points (pp) more likely than men to hold an inactive bank account (42.4% vs. 30.2%, $p < 10^{-6}$). They are also less than a third as likely to pay a merchant digitally (5.7% vs. 17.7%, $p < 10^{-17}$). For rural women, the rate is 3.1%.
2. **Phones and internet help, but they do not close the gender gap.** Once phone ownership and internet access are taken into account, the gap between men and women vanishes for account inactivity ($+4.67$ pp to $+1.11$ pp, $p = 0.590$) and shrinks by 61% for general digital payments ($-5.91$ pp to $-2.30$ pp, $p = 0.188$). Yet women still lag by $-2.93$ pp in digital merchant payments ($p = 0.004$) even after adjusting for debit cards, digital wages, savings, education, and income. Internet access also helps men more than women: it raises adjusted digital payment use by $+32.6$ pp for men (29.1% to 61.8%) compared with $+18.7$ pp for women (30.4% to 49.0%).
3. **Distance, low trust, and low confidence keep people on cash.** Among rural adults with inactive accounts, 58.8% say the bank is too far away, 54.0% say they do not need an account, and 52.4% say they do not trust financial institutions. Among online shoppers, 45.8% still prefer cash on delivery. Only 20.8% of unbanked women say they could use an account alone without help, compared with 32.1% of unbanked men.

The report ends with three small, power-calculated A/B field experiments to test practical ways to boost active digital use among women and rural shoppers.

---

## 1. Data and methods

### 1.1 Why survey weights matter

This analysis uses the full India sample from the World Bank Global Findex 2021 survey ($N = 3,000$ adults aged 15 to 90, 119 variables). Each respondent carries a sampling weight ($\sum w_i = 3,000.0$, range $0.217$ to $2.417$) so the sample represents India's adult population. After accounting for unequal weights, the effective sample size (Kish $n_{\text{eff}}$) is 2,230.8.

Without sampling weights, the estimates overstate adoption slightly: unweighted counts show 79.1% account ownership, 36.5% any digital payment, and 13.7% digital merchant payments. Weighted estimates match the official World Bank figures: 77.53%, 34.93%, and 11.90%. Every percentage, confidence interval, test, and regression in this brief applies the official sampling weights.

### 1.2 Analytical approach

The empirical analysis uses four complementary methods.

1. **Group comparisons and uncertainty bounds.** Weighted percentages use Taylor-linearized standard errors to account for unequal sampling weights. Differences across demographic groups are evaluated with Rao-Scott design-adjusted $\chi^2$ tests scaled to $n_{\text{eff}}$, alongside Cramér's $V$ to measure association strength.
2. **Sequential logistic regressions.** To separate overlapping traits (for example, differences in education or internet access across genders), weighted logistic regressions with HC1 robust standard errors are estimated for three outcomes: digital merchant payments, any digital payment, and inactive formal accounts. Each model adds controls in three steps:
   - M1 (demographics): gender, rural or urban location, age group, education, income quintile, and workforce status ($n = 2,964$ complete records, 98.8% of the sample).
   - M2 (connectivity): adds personal mobile phone ownership and internet access.
   - M3 (financial tools): adds debit card ownership and formal saving. For merchant payments only, M3 also adds digital wage receipt and government transfer receipt into an account. Wage and transfer receipts are excluded from the general digital payment model because Findex defines general digital payments to include them; including them on both sides would introduce circularity.
3. **Marginal effects, interactions, and decomposition.** Rather than reporting only raw log-odds, results are presented as Average Marginal Effects (AMEs) in percentage points with Delta-method standard errors. Interaction terms (Gender $\times$ Internet and Gender $\times$ Rural) are tested directly, supplemented by a four-stage conditional hurdle model and a Blinder-Oaxaca gap decomposition to locate where disparities emerge.
4. **Out-of-sample validation.** Weighted logistic regression is benchmarked against Random Forest and Gradient Boosting classifiers using 5-fold stratified cross-validation to check whether linear additive terms capture the primary signal without overfitting.

---

## 2. Main findings

### 2.1 High account ownership, low everyday use

Table 1 and Figure 1 trace how India's financial inclusion indicators narrow between account ownership and everyday digital retail payments.

| Indicator | $n$ | Weighted % | 95% CI |
| :--- | ---: | ---: | :---: |
| Any bank or mobile money account | 3,000 | **77.53%** | [75.77%, 79.28%] |
| Formal financial institution (FI) account | 3,000 | **77.30%** | [75.54%, 79.06%] |
| Inactive FI account (among FI holders) | 2,328 | **36.09%** | [33.81%, 38.37%] |
| Any digital payment (past 12 months) | 3,000 | **34.93%** | [32.96%, 36.90%] |
| Owns debit or ATM card | 3,000 | **27.07%** | [25.25%, 28.88%] |
| Saved at a bank or formal institution (past 12m) | 3,000 | **12.75%** | [11.41%, 14.09%] |
| Digital merchant payment (in-store or online) | 3,000 | **11.90%** | [10.62%, 13.19%] |
| In-store mobile payment | 3,000 | **8.41%** | [7.34%, 9.49%] |
| Bought goods online | 3,000 | **8.28%** | [7.21%, 9.36%] |

Sorting every Indian adult into one of five mutually exclusive groups shows that 22.5% have no account at all, 27.4% hold an inactive account, 15.2% use their account only through cash or offline channels, 23.0% use digital payments for bills, transfers, or government receipts (not shopping), and just 11.9% pay merchants digitally.

![India financial and digital inclusion funnel](../outputs/figures/fig1_inclusion_funnel.png)

Age patterns differ sharply between passive receipts and active retail use. Adults aged 50 and older record a higher rate of "any digital payment" (38.85%) than young adults aged 15 to 24 (29.67%) primarily because older adults more frequently receive pensions (15.7% vs. 1.1%) and government transfers (10.2% vs. 5.1%) directly into bank accounts. For active merchant payments, the pattern reverses: young adults aged 15 to 34 are twice as likely to pay a merchant digitally (14.3% to 15.0%) as adults aged 50 and older (7.2%). Older cohorts often appear "digital" because funds arrive electronically, whereas younger cohorts actively initiate retail payments.

### 2.2 Disparities across demographic groups

Account ownership shows statistical parity by gender (77.55% women vs. 77.51% men, Rao-Scott $\chi^2 = 0.00, p = 0.980$) and by rural versus urban residence (77.26% vs. 77.83%, $p = 0.748$). Beyond account opening, however, gaps widen quickly.

Women are much more likely to leave their accounts sitting idle (42.40% vs. 30.17% for men, $p = 1.4 \times 10^{-7}$). They trail men by $-13.4$ pp in any digital payment (27.98% vs. 41.42%, $p = 2.9 \times 10^{-11}$) and by $-12.0$ pp in merchant digital payments (5.68% vs. 17.71%, $p = 1.8 \times 10^{-18}$, $V = 0.186$).

Rural adults also face higher account inactivity (40.77% vs. 30.69% in urban areas, $p = 1.5 \times 10^{-5}$) and less than half the rate of digital merchant payments (7.72% vs. 16.73%, $p = 5.6 \times 10^{-11}$). Looking at gender and geography together, only 3.11% of rural women pay merchants digitally, compared with 22.99% of urban men.

Education is the single strongest demographic predictor of merchant payments (Cramér's $V = 0.385$, $p < 10^{-70}$). Usage climbs from 4.30% among adults with primary schooling or less to 22.83% for secondary schooling and 50.56% for college or higher. Income follows a similar climb, from 3.93% in the poorest fifth (Q1) to 31.13% in the richest fifth (Q5, $V = 0.315$).

![Demographic gaps across inclusion stages](../outputs/figures/fig2_demographic_gaps.png)

### 2.3 Adjusted estimates: controlling for connectivity and financial tools

A central question is whether gender and rural disparities reflect unequal access to phones, internet, and education alone. Table 2 tracks Average Marginal Effects (in percentage points) sequentially from M1 to M3.

| Outcome and predictor (AME in pp) | M1: Basic profile | M2: + Phone & internet | M3: + Debit, rails & savings |
| :--- | :---: | :---: | :---: |
| **Digital merchant payment** | *(Pseudo-$R^2 = 0.249$)* | *(Pseudo-$R^2 = 0.316$)* | *(Pseudo-$R^2 = 0.474$)* |
| Female (vs. male) | $-5.98^{***}$ (1.13) | $-4.25^{***}$ (1.10) | $-2.93^{**}$ (1.02) |
| Rural (vs. urban) | $-2.73^{*}$ (1.12) | $-2.51^{*}$ (1.08) | $-0.40$ (0.97) |
| Owns mobile phone | — | $+4.63^{**}$ (1.75) | $+1.63$ (1.65) |
| Internet access | — | $+14.06^{***}$ (1.58) | $+7.61^{***}$ (1.34) |
| Owns debit card | — | — | $+20.60^{***}$ (1.42) |
| Digital wage receipt | — | — | $+3.18^{*}$ (1.32) |
| Formal saving (past 12m) | — | — | $+3.20^{**}$ (1.19) |
| **Any digital payment** | *(Pseudo-$R^2 = 0.088$)* | *(Pseudo-$R^2 = 0.134$)* | *(Pseudo-$R^2 = 0.222$)* |
| Female (vs. male) | $-5.91^{***}$ (1.78) | $-2.30$ (1.75) | $-1.18$ (1.64) |
| Rural (vs. urban) | $-3.53^{*}$ (1.75) | $-2.87$ (1.69) | $+0.07$ (1.57) |
| **Inactive FI account** | *(Pseudo-$R^2 = 0.064$)* | *(Pseudo-$R^2 = 0.090$)* | — |
| Female (vs. male) | $+4.67^{*}$ (2.07) | $+1.11$ (2.06) | — |
| Owns mobile / internet access | — | $-11.41^{***}$ / $-15.44^{***}$ | — |

*Notes: Survey-weighted logistic regression AMEs with HC1 robust standard errors in parentheses. $^{***}\ p<0.001,\ ^{**}\ p<0.01,\ ^{*}\ p<0.05$.*

Three key findings emerge from Figures 3 and 6:

1. **Connectivity explains account inactivity, but not the full merchant-payment gap.** Controlling for mobile ownership and internet access eliminates the gender gap for inactive accounts ($+4.67$ pp $\rightarrow +1.11$ pp, $p = 0.590$) and renders the gap statistically insignificant for general digital payments ($-5.91$ pp $\rightarrow -2.30$ pp, $p = 0.188$). For merchant payments, however, women still trail men by $-2.93$ pp ($p = 0.0042$, $OR = 0.602$) even with equivalent phone, internet, debit card, wage deposit, education, and income status. By contrast, the rural gap falls near zero in M3 ($-0.40$ pp, $p = 0.680$), indicating that rural disparities largely reflect missing financial tools while women face barriers beyond access.
2. **Internet access yields a larger return for men than for women.** Adding a Gender $\times$ Internet interaction reveals a strongly negative term for general digital payments ($OR = 0.533, p = 0.0012$). Among mobile owners without internet, predicted digital payment use is nearly identical across genders (29.1% men vs. 30.4% women). Adding internet raises men's predicted rate by $+32.6$ pp (to 61.8%) versus $+18.7$ pp for women (to 49.0%). Among respondents with both a phone and internet, raw merchant payment usage still trails by $-16.1$ pp for women (23.25% vs. 39.34%).
3. **A simple logistic regression predicts better than tree models.** In 5-fold cross-validation (weighted), Logistic Regression beats both Random Forest and Gradient Boosting on merchant payments (ROC-AUC 0.8650 vs. 0.8559 and 0.8410; Brier score 0.0758) and on any digital payment (0.7278 vs. 0.7232 and 0.7166). Its predicted probabilities also line up closely with actual observed rates across all 8 risk bins (Figure 8), so it works well both for explanation and for targeting field outreach.

![Gender by digital access interaction](../outputs/figures/fig3_gender_digital_interaction.png)

![Econometric mediation and full model drivers](../outputs/figures/fig6_logit_mediation_ame.png)

### 2.4 Breaking down the gaps and pinpointing where women drop off

Two extra checks help answer "how much of the gap is about what people have?" and "at which exact step do women stop moving forward?" (Figure 7).

A nonlinear Blinder-Oaxaca (Yun) decomposition splits each merchant payment gap into two parts: the share explained by observable differences (bank tools, phones, internet, education, income) and the share left unexplained (which often reflects trust, habits, or household decision-making). For the urban-rural gap (9.05 pp), 96.3% (+8.72 pp) is explained by observable differences, led by financial ecosystem tools (48.3%), digital access (19.1%), education (12.8%), and income or work (11.9%). Only 3.7% (+0.33 pp) is left unexplained. For the gender gap (12.36 pp), 82.5% (+10.20 pp) is explained by financial ecosystem tools (33.8%), digital access (22.6%), income or work (15.3%), and education (10.0%). The remaining 17.5% (+2.16 pp) is unexplained.

A 4-stage conditional hurdle model follows people one step at a time, comparing men and women with the same phone, internet, education, income, rural location, age, and work status. At Stage 1 (owning any account, $n = 2,964$), women are actually $+5.38$ pp more likely than similar men to have an account ($p = 0.0006$). At Stage 2 (keeping the bank account active, $n = 2,306$), there is no real gender gap ($-1.11$ pp, $p = 0.590$). The drop-off begins at Stage 3 (making any digital payment given an active account, $n = 1,492$), where women fall behind by $-6.75$ pp ($p = 0.0091$). It continues at Stage 4 (paying a merchant given digital use, $n = 1,087$), where women drop another $-7.13$ pp ($p = 0.0103$).

![Nonlinear gap decomposition and 4-stage hurdle funnel](../outputs/figures/fig7_decomposition_and_hurdle.png)

![Out-of-sample ROC, precision-recall, and calibration curves](../outputs/figures/fig8_model_diagnostics.png)

### 2.5 Why people still stick to cash

The follow-up questions in Findex point to practical, human reasons behind these numbers.

Among rural adults with inactive bank accounts ($n = 822$), 58.8% say the bank is too far away (vs. 35.5% urban), 54.0% say they have no need for an account (vs. 36.5% urban), and 52.4% say they do not trust financial institutions (vs. 42.3% urban). Overall, 29.8% say they are not comfortable using the account on their own.

Among unbanked adults ($n = 672$), the top reason is that another family member already has an account (52.1%), followed by fees (45.7%) and distance (44.1%). Confidence also splits sharply by gender: only 20.8% of unbanked women think they could use an account alone without help, compared with 32.1% of unbanked men.

Everyday payments remain mostly cash. Among active transactors, 65.6% of pensions and 51.3% of government transfers go into an account. In contrast, 61.4% of wage earners, 60.6% of domestic remittance users, and 71.7% of utility bill payers still use cash or pay over the counter.

COVID-19 clearly sped up digital adoption: 64.1% of in-store mobile payers and 55.1% of online buyers made their first digital retail payment after the pandemic began. Even so, cash feels safer to many shoppers. Among online buyers, 45.8% still prefer cash on delivery, compared with 31.6% who pay online and 22.6% who use both. Tight household finances likely play a role: 69.5% of adults say they could cover expenses for less than two weeks if they lost their main income, and 62.1% say raising emergency funds within 30 days would be very difficult.

![Dormancy and unbanked barriers](../outputs/figures/fig4_barriers_and_dormancy.png)

![Payment rails and post-COVID cash habits](../outputs/figures/fig5_payment_rails_and_covid.png)

---

## 3. Three field experiments to test next

Because Global Findex is a one-time survey, it shows strong links rather than proof of cause and effect. Table 3 turns these findings into three randomized controlled trials (A/B tests) that could be run in the field. Sample sizes are calculated for two-sided $\alpha = 0.05$ and $80\%$ power using the exact India Findex baseline rates.

| Experiment | Target group & baseline | What to test and why | Target lift (MDE) | Sample per arm |
| :--- | :--- | :--- | :---: | :---: |
| **1. Hands-on QR store demo** | Rural women shoppers (3.11% merchant pay) | A female field worker walks women through one live ₹10 QR payment at a local kirana shop with a zero-fee promise. Tests whether hands-on practice builds trust and confidence. | $+3.0$ pp ($+5.0$ pp) | 767 (332) |
| **2. Safety message vs. ₹20 cashback** | Women with phone & internet (23.25% merchant pay) | Compare a WhatsApp or SMS message explaining fraud safety against a ₹20 cashback on the first merchant scan. Tests why connected women still lag by 16.1 pp. | $+6.0$ pp | 844 |
| **3. Bill-pay nudge at DBT withdrawal** | Women with FI accounts (57.60% active) | When women withdraw government transfers at a banking correspondent, prompt a utility bill payment or small saving deposit. Gives them a clear, useful reason to keep the account active. | $+6.0$ pp | 1,040 |

*Note: If randomization occurs at the village or market level rather than individually, sample sizes should be multiplied by the cluster design effect $\text{DEFF} = 1 + (m - 1)\rho$ to preserve statistical power.*

---

## 4. Limitations

1. **Associations, not proof of cause.** The survey does not measure factors like who controls household money, how many nearby shops accept QR codes, or actual reading and digital skills. Field tests are needed to establish causal effects.
2. **No state or district names.** The public Findex 2021 India file hides location below urban vs. rural, making complementary regional data and local fieldwork valuable.
3. **2021 snapshot.** Interviews occurred right after COVID-19 accelerated early digital habits, prior to wider rollouts of UPI Lite, feature-phone UPI (UPI 123PAY), and ONDC; baseline rates should be re-verified before launching field studies.
4. **Self-reported recall.** Respondents reported past-12-month payment habits from memory rather than administrative bank records.

---

## Data source

World Bank. (2022). *The Global Findex Database 2021: Financial Inclusion, Digital Payments, and Resilience in the Age of COVID-19* (India microdata, N = 3,000). World Bank Microdata Library: https://microdata.worldbank.org/catalog/4653/
