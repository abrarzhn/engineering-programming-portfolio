"""Shared model and linear-contrast routines."""
import numpy as np
from scipy import stats
import statsmodels.formula.api as smf

from .clean_data import CONTROLS

Y = "ln_earn"
TUITION = "ln_tuition"
CONTROLS_RHS = " + ".join(CONTROLS)
BASE = f"private + {CONTROLS_RHS} + C(state)"
MAIN = f"{TUITION} + {BASE}"
INTERACTION = f"centered * private + {CONTROLS_RHS} + C(state)"


def nonsingletons(frame, keys):
    return frame.loc[frame.groupby(keys)[Y].transform("size").gt(1)].copy()


def ols(frame, rhs, cov="HC3", weights=None):
    formula = f"{Y} ~ {rhs}"
    m = smf.ols(formula, frame, missing="raise") if weights is None else smf.wls(
        formula, frame, weights=weights, missing="raise")
    classical = m.fit()
    if classical.model.rank != len(classical.params):
        raise ValueError(f"Rank-deficient model: {formula}")
    if cov == "classical":
        return classical
    if cov == "cluster":
        return m.fit(cov_type="cluster", cov_kwds={"groups": frame.state,
                                                  "use_correction": True, "df_correction": True},
                     use_t=True)
    return m.fit(cov_type=cov, use_t=False)


def contrast(model, terms):
    names = list(model.params.index)
    vector = np.zeros(len(names))
    for term, multiplier in terms.items():
        vector[names.index(term)] = multiplier
    test = model.t_test(vector)
    est, se = float(test.effect.item()), float(test.sd.item())
    lo, hi = test.conf_int().ravel()
    return dict(estimate=est, se=se, ci_low=float(lo), ci_high=float(hi),
                p=float(test.pvalue.item()), n=int(model.nobs))


def slope(model, term=TUITION):
    return contrast(model, {term: 1})


def independent_difference(public, private):
    diff = private["estimate"] - public["estimate"]
    se = np.hypot(public["se"], private["se"])
    lo, hi = stats.norm.interval(0.95, loc=diff, scale=se)
    return dict(estimate=diff, se=float(se), ci_low=float(lo), ci_high=float(hi),
                p=float(2 * stats.norm.sf(abs(diff / se))), n=public["n"]+private["n"])
