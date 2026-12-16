# Homework 3 — Survival Analysis (Telco Churn)

Parametric survival analysis of 1,000 telecom subscribers: AFT models, model selection,
Customer Lifetime Value (CLV) and an annual retention budget.

## Contents
| File | What it is |
|---|---|
| `survival_analysis.ipynb` | Main notebook: code, outputs, plots and the report (section 6) |
| `survival_utils.py` | Helper code: data prep, Exponential AFT, model comparison, backward elimination, CLV |
| `data/telco.csv` | Dataset |
| `figures/` | Saved plots |
| `requirements.txt` | Python dependencies |

## What was done
1. Fitted AFT models with every available distribution: Weibull, Exponential, Log-Normal,
   Log-Logistic, Generalized Gamma.
2. Compared them (log-likelihood, AIC, BIC, concordance) and plotted all curves against Kaplan–Meier.
3. Chose **Log-Normal AFT** (best AIC/BIC, realistic early-peaking hazard, easy time-ratio interpretation).
4. Kept significant features by grouped backward elimination (α = 0.05): `custcat`, `internet`,
   `voice`, `marital`, `age`, `address`.
5. Computed CLV per subscriber (monthly margin 1,000, 10% annual discount, 36-month horizon) and
   explored it by segment.
6. Estimated the annual retention budget from 12-month conditional churn probabilities and CLV.

## Key results
- Basic-service, internet and voice users, unmarried, younger and recently moved subscribers churn fastest.
- ≈ 71 of 726 active subscribers are expected to churn within a year; 77 are at-risk (≥ 20% risk).
- Annual retention budget ceiling ≈ **1.74M** (expected CLV lost); targeted budget for at-risk ≈ **0.44M**.

## Run it
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook survival_analysis.ipynb
```
