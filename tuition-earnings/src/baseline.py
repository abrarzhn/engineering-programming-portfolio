"""Rerun the original specifications and retain each published benchmark."""
import numpy as np
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan

from .clean_data import CONTROLS
from .estimation import (BASE, CONTROLS_RHS, INTERACTION, MAIN, TUITION, ols,
                         contrast, independent_difference, nonsingletons, slope)


def compare(estimate, reported, digits):
    return abs(estimate - reported) <= (0.5 * 10 ** -digits + 1e-12)


def run_baseline(dataset, flow):
    main = dataset.loc[dataset.in_main_sample.eq(1)].copy()
    main["centered"] = main.ln_tuition - main.ln_tuition.mean()
    path = [ols(main, rhs) for rhs in [TUITION, f"{TUITION} + private",
            f"{TUITION} + private + {CONTROLS_RHS}", MAIN]]
    raw, adj = path[0], path[-1]
    interaction = ols(main, INTERACTION)
    separate = {}
    raw_by_sector = {}
    for sec, z in main.groupby("private"):
        raw_by_sector[int(sec)] = slope(ols(z, TUITION))
        sample = nonsingletons(z, "state")
        separate[int(sec)] = slope(ols(sample, f"{TUITION} + {CONTROLS_RHS} + C(state)"))
    desc = {}
    for sec, z in main.groupby("private"):
        desc[int(sec)] = {"n": len(z), "tuition": z.tuition.median(), "earn": z.earn.median(),
                         "mean_earn": z.earn.mean(), "netprice": z.netprice.median(),
                         "admit": z.admit.mean(), "pell": z.pell.mean(),
                         "enrollment": z.ugds_entry.median(), "stem": z.stem_share.mean()}
    target = [
        ("Raw tuition slope", slope(raw)["estimate"], .161, 3),
        ("Sector-only added to tuition", slope(path[1])["estimate"], .409, 3),
        ("Composition added to tuition", slope(path[2])["estimate"], .117, 3),
        ("Fully adjusted tuition slope", slope(adj)["estimate"], .032, 3),
        ("Adjusted HC3 SE", slope(adj)["se"], .0225, 4),
        ("Adjusted HC3 p", slope(adj)["p"], .154, 3),
        ("Raw R²", raw.rsquared, .191, 3),
        ("Adjusted R²", adj.rsquared, .761, 3),
        ("Restricted-interaction difference", slope(interaction, "centered:private")["estimate"], .037, 3),
        ("Restricted-interaction p", slope(interaction, "centered:private")["p"], .058, 3),
        ("Separate public slope", separate[0]["estimate"], .051, 3),
        ("Separate private slope", separate[1]["estimate"], .004, 3),
        ("Separate independent p", independent_difference(separate[0],separate[1])["p"], .28, 2),
    ]
    for sec, (t, e, r) in enumerate([(9820, 59098, .396), (37045, 60360, .412)]):
        target.extend([(f"Sector {sec}: median tuition", desc[sec]["tuition"], t, 0),
                       (f"Sector {sec}: median earnings", desc[sec]["earn"], e, 0),
                       (f"Sector {sec}: raw slope", raw_by_sector[sec]["estimate"], r, 3)])
    expected_flow = [(6272,2047,1900),(3947,2047,1900),(1802,595,1207),(1792,595,1197),
                     (1666,593,1073),(1653,588,1065),(1579,539,1040),(1520,532,988),
                     (1461,501,960),(1362,474,888),(1360,472,888)]
    for row, counts in zip(flow.to_dict("records"), expected_flow, strict=True):
        for k,n in zip(["n","public","private"], counts, strict=True):
            target.append((f"{row['step']} ({k})", row[k], n, 0))
    audit = [dict(metric=k, reproduced=float(a), reported=b, digits=n, pass_rounding=bool(compare(a,b,n)))
             for k,a,b,n in target]
    return main, {"path": path, "m3": interaction, "sector": separate, "sector_raw": raw_by_sector,
                  "descriptive": desc, "benchmark": audit}


def diagnostics(main, adjusted):
    classical = ols(main, MAIN, cov="classical")
    bp_lm, bp_p, bp_f, bp_fp = het_breuschpagan(classical.resid, classical.model.exog)
    infl = classical.get_influence()
    quad = ols(main.assign(ln_tuition_sq=main.ln_tuition ** 2), MAIN+" + ln_tuition_sq")
    cooked = infl.cooks_distance[0]
    corr = np.corrcoef(classical.model.exog[:,1:], rowvar=False)
    vifs = dict(zip(classical.model.exog_names[1:], np.diag(np.linalg.inv(corr))))
    tests = {}
    for name, terms in [("controls", CONTROLS),
                        ("state", [n for n in adjusted.params.index if n.startswith("C(state)")])]:
        indices = [adjusted.params.index.get_loc(n) for n in terms]
        result = adjusted.wald_test(np.eye(len(adjusted.params))[indices], scalar=True)
        tests[name] = dict(statistic=float(result.statistic), df=len(indices), p=float(result.pvalue))
    return dict(bp_lm=bp_lm, bp_p=bp_p, bp_f=bp_f, bp_f_p=bp_fp,
                conventional_se=classical.bse[TUITION], conventional_p=classical.pvalues[TUITION],
                quadratic=slope(quad, "ln_tuition_sq"), max_leverage=infl.hat_matrix_diag.max(),
                cooks_excluded=int((cooked>4/len(main)).sum()),
                vif={k: float(vifs[k]) for k in [TUITION,"private",*CONTROLS]},
                wald=tests, residuals=classical.resid, fitted=classical.fittedvalues, cooks=cooked)


def robustness(dataset, main, diagnostic):
    lo, hi = main[["tuition","earn"]].quantile([.01,.99]).to_numpy()
    trimmed = main.loc[main.tuition.between(lo[0],hi[0]) & main.earn.between(lo[1],hi[1])]
    out = []
    for key, label, sample, price, rhs, cov, weights in [
        ("R1","Historical net price",main.dropna(subset=["ln_netprice"]),"ln_netprice",BASE,"HC3",None),
        ("R2","Trim 1% tails of tuition and earnings",trimmed,TUITION,BASE,"HC3",None),
        ("R3","Add average SAT",main.dropna(subset=["sat"]),TUITION,BASE+" + sat","HC3",None),
        ("R4","Current-year sticker tuition",main.dropna(subset=["ln_current"]),"ln_current",BASE,"HC3",None),
        ("R5","Public out-of-state tuition",main.dropna(subset=["ln_out"]),"ln_out",BASE,"HC3",None),
        ("R6","State clustered (CR1, t)",main,TUITION,BASE,"cluster",None),
        ("R7","Cohort-weighted WLS",main.loc[main.cohort_n.gt(0)],TUITION,BASE,"HC3","cohort_n"),
        ("R8","Omit admission rate",dataset.dropna(subset=["ln_earn",TUITION,"state","pell","stem_share","ln_ugds"]),
         TUITION,"private + pell + stem_share + ln_ugds + C(state)","HC3",None),
        ("R9","Exclude Cook's D > 4/N",main.loc[diagnostic["cooks"] <= 4/len(main)],
         TUITION,BASE,"HC3",None),
    ]:
        sample = nonsingletons(sample,"state")
        estimate = slope(ols(sample, f"{price} + {rhs}", cov=cov,
                             weights=sample[weights] if weights else None), price)
        ref = nonsingletons(sample.dropna(subset=CONTROLS), "state")
        ref_result = slope(ols(ref, MAIN))
        comparison = {}
        if key == "R6":
            comparison["original_asymptotic_p"] = float(
                2 * stats.norm.sf(abs(estimate["estimate"]/estimate["se"])))
        if key == "R8":
            comparison["same_sample_omit_admission"] = slope(ols(ref, f"{TUITION} + {rhs}"))
        out.append(dict(id=key,label=label,regressor=price,**estimate,
                        baseline_same_sample=len(ref)==len(sample),baseline_ref_n=len(ref),
                        baseline_slope=ref_result["estimate"],baseline_p=ref_result["p"],
                        **comparison))
    return out
