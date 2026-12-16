"""Helper functions for Homework 3: Survival Analysis (AFT models + CLV)."""

import numpy as np
import pandas as pd
from autograd import numpy as anp
from lifelines import (
    GeneralizedGammaRegressionFitter,
    LogLogisticAFTFitter,
    LogNormalAFTFitter,
    WeibullAFTFitter,
)
from lifelines.fitters import ParametricRegressionFitter
from lifelines.utils import concordance_index

DURATION = "tenure"
EVENT = "churn"
CATEGORICAL = ["region", "marital", "ed", "retire", "gender",
               "voice", "internet", "forward", "custcat"]
NUMERIC = ["age", "address", "income"]
ED_ORDER = ["Did not complete high school", "High school degree",
            "Some college", "College degree", "Post-undergraduate degree"]


# ---------------------------------------------------------------- data
def load_data(path="data/telco.csv"):
    """Read the raw csv and encode the target (churn Yes -> 1)."""
    df = pd.read_csv(path)
    df[EVENT] = (df[EVENT] == "Yes").astype(int)
    # ordered education, so the baseline is the lowest level
    df["ed"] = pd.Categorical(df["ed"], ED_ORDER)
    return df


def make_design(df):
    """One-hot encode categoricals (drop first level = baseline)."""
    X = pd.get_dummies(df.drop(columns="ID"), columns=CATEGORICAL,
                       drop_first=True, dtype=float)
    X.columns = [c.replace(" ", "_").replace("-", "_") for c in X.columns]
    return X


def feature_groups(X):
    """Map each original feature to its dummy columns."""
    groups = {}
    for col in X.columns:
        if col in (DURATION, EVENT):
            continue
        base = next((c for c in CATEGORICAL if col.startswith(c + "_")), col)
        groups.setdefault(base, []).append(col)
    return groups


# ---------------------------------------------------------------- models
class ExponentialAFTFitter(ParametricRegressionFitter):
    """Exponential AFT: S(t|x) = exp(-t / exp(x'b)). lifelines has no
    built-in exponential regression, so it is defined here."""

    _fitted_parameter_names = ["lambda_"]

    def _cumulative_hazard(self, params, T, Xs):
        scale = anp.exp(anp.dot(Xs["lambda_"], params["lambda_"]))
        return T / scale


def fit_all_aft(X):
    """Fit every available AFT distribution on all covariates."""
    covs = [c for c in X.columns if c not in (DURATION, EVENT)]
    formula = " + ".join(covs)
    models = {
        "Weibull": WeibullAFTFitter().fit(X, DURATION, EVENT),
        "Exponential": ExponentialAFTFitter().fit(
            X, DURATION, EVENT, regressors={"lambda_": formula}),
        "LogNormal": LogNormalAFTFitter().fit(X, DURATION, EVENT),
        "LogLogistic": LogLogisticAFTFitter().fit(X, DURATION, EVENT),
        "GeneralizedGamma": GeneralizedGammaRegressionFitter(penalizer=1e-4).fit(
            X, DURATION, EVENT,
            regressors={"mu_": formula, "sigma_": "1", "lambda_": "1"}),
    }
    return models


def median_from_grid(model, X, max_t=3000):
    """Predicted median lifetime read from the survival curve
    (works the same way for every fitter, incl. custom ones)."""
    t = np.arange(1, max_t + 1)
    sf = model.predict_survival_function(X, times=t)
    below = sf <= 0.5
    return below.idxmax().where(below.any(), max_t).values


def compare_models(models, X):
    """Log-likelihood, AIC, BIC and concordance for each model.
    k = number of estimated coefficients; AIC = 2k - 2LL; BIC = k ln(n) - 2LL."""
    n = len(X)
    rows = []
    for name, m in models.items():
        k = len(m.params_)
        ll = m.log_likelihood_
        rows.append({
            "model": name,
            "n_params": k,
            "log_likelihood": round(ll, 2),
            "AIC": round(2 * k - 2 * ll, 2),
            "BIC": round(k * np.log(n) - 2 * ll, 2),
            "concordance": round(concordance_index(
                X[DURATION], median_from_grid(m, X), X[EVENT]), 4),
        })
    return pd.DataFrame(rows).sort_values("AIC").reset_index(drop=True)


def backward_elimination(X, fitter_cls=LogNormalAFTFitter, alpha=0.05):
    """Grouped backward elimination: a categorical feature is kept if any of
    its dummies is significant. Each step drops the feature whose best
    (smallest) p-value is the largest, until all remaining are < alpha."""
    groups = feature_groups(X)
    log = []
    while True:
        cols = [c for g in groups.values() for c in g]
        m = fitter_cls().fit(X[cols + [DURATION, EVENT]], DURATION, EVENT)
        p = m.summary.loc["mu_", "p"] if "mu_" in m.summary.index else m.summary["p"]
        best_p = {g: p[cs].min() for g, cs in groups.items()}
        worst = max(best_p, key=best_p.get)
        if best_p[worst] < alpha:
            return m, cols, pd.DataFrame(log)
        log.append({"dropped": worst, "min_p_value": round(best_p[worst], 4)})
        groups.pop(worst)


# ---------------------------------------------------------------- CLV
def clv(model, X, margin, annual_rate, horizon, conditional_after=None):
    """CLV_i = sum_{t=1..H} MM * S_i(t) / (1 + r/12)^(t-1)  (slides logic).
    If conditional_after is given, S_i(t) is the survival for the next t
    months given the customer has already stayed that long."""
    t = np.arange(1, horizon + 1)
    sf = model.predict_survival_function(X, times=t,
                                         conditional_after=conditional_after)
    discount = (1 + annual_rate / 12) ** (t - 1)
    return (sf.values.T * margin / discount).sum(axis=1)
