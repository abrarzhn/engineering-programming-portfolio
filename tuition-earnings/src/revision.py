"""Estimate the comparisons specified in the revision handoff."""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from .clean_data import CONTROLS, mean_available
from .estimation import (BASE, CONTROLS_RHS, INTERACTION, MAIN, TUITION, Y, contrast,
                         independent_difference, nonsingletons, ols, slope)

CV_SEED = 301
K = 5
PRICE_MODELS = {"controls": BASE, "sticker": MAIN, "net": f"ln_netprice + {BASE}"}
FIELD_GROUPS = {
    "engineering_computing": ["PCIP11", "PCIP14", "PCIP15"],
    "health": ["PCIP51"],
    "business": ["PCIP52"],
    "arts_humanities": ["PCIP05", "PCIP16", "PCIP23", "PCIP24", "PCIP38", "PCIP39", "PCIP50", "PCIP54"],
}


def measures(fit, restricted):
    increment = fit.rsquared - restricted.rsquared
    return {"n": int(fit.nobs), "r2": fit.rsquared, "adj_r2": fit.rsquared_adj,
            "incremental_r2": increment, "partial_r2": increment / (1-restricted.rsquared)}


def prediction(main):
    common = main.dropna(subset=["ln_netprice"]).sort_index()
    counts = common.groupby("state")[Y].transform("size")
    singleton_states = sorted(common.loc[counts.eq(1), "state"].unique())
    # A singleton state cannot be evaluated under the observed-state prediction target.
    # Use the same eligible rows for all fits and disclose any removal.
    d = common.loc[counts.gt(1)].copy()
    models = {name: ols(d, formula) for name, formula in PRICE_MODELS.items()}
    rows = {name: measures(fit, models["controls"]) for name, fit in models.items()}
    for name, col in [("sticker", TUITION), ("net", "ln_netprice")]:
        rows[name]["slope_hc3"] = slope(models[name], col)
    rng = np.random.default_rng(CV_SEED)
    fold = pd.Series(-1, index=d.index, name="fold", dtype=int)
    # Cycle each state's permuted institutions across folds with a running offset.
    offset = 0
    for _, group in d.groupby("state", sort=True):
        indices = rng.permutation(group.index.to_numpy())
        fold.loc[indices] = (offset + np.arange(len(group))) % K
        offset = (offset + len(group)) % K
    predictions = d[["state", Y]].join(fold)
    fold_rows = []
    for i in range(K):
        train, test = d.loc[fold.ne(i)], d.loc[fold.eq(i)]
        if not set(test.state).issubset(train.state) or set(train.index) & set(test.index):
            raise ValueError("Held-out fold must contain only new institutions in observed states")
        row = dict(fold=i+1,n_train=len(train),n_test=len(test),
                   train_states=int(train.state.nunique()),test_states=int(test.state.nunique()))
        for name, rhs in PRICE_MODELS.items():
            # Patsy learns state encoding on training data. Logs are row-wise fixed transforms.
            pred = ols(train, rhs, cov="classical").predict(test)
            predictions.loc[test.index, name] = pred
            row[name] = float(np.sqrt(np.mean((test[Y]-pred)**2)))
        row.update(sticker_minus_controls=row["sticker"]-row["controls"],
                   net_minus_controls=row["net"]-row["controls"],net_minus_sticker=row["net"]-row["sticker"])
        fold_rows.append(row)
    for name in PRICE_MODELS:
        rows[name]["cv_rmse"] = float(np.sqrt(np.mean((predictions[Y]-predictions[name])**2)))
    all_small = ols(main, BASE)
    all_full = ols(main, MAIN)
    return dict(common={**rows}, positive_before_state_exclusion=len(common), singleton_states=singleton_states,
                folds=fold_rows, seed=CV_SEED, original={**measures(all_full, all_small),
                "restricted_r2": all_small.rsquared, "restricted_adj_r2": all_small.rsquared_adj},
                states=int(d.state.nunique())), predictions


def grouped_design(frame):
    """Separate intercepts, slopes, controls and state contrasts in one design."""
    blocks = []
    for sector, group in frame.groupby("private", sort=True):
        indicators = pd.get_dummies(group.state, prefix="state", drop_first=True, dtype=float)
        design = pd.concat([pd.Series(1.0,index=group.index,name="intercept"),
                            group[[TUITION,*CONTROLS]],indicators],axis=1)
        blocks.append(design.add_prefix(f"s{sector}_").reindex(frame.index,fill_value=0.0))
    return pd.concat(blocks,axis=1)


def sector_inference(main, prior):
    eligible = nonsingletons(main, ["private","state"])
    removed = main.loc[~main.index.isin(eligible.index)]
    x = grouped_design(eligible)
    m = sm.OLS(eligible[Y], x)
    hc3 = m.fit(cov_type="HC3",use_t=False)
    cluster = m.fit(cov_type="cluster",cov_kwds=dict(groups=eligible.state,
                    use_correction=True,df_correction=True),use_t=True)
    if m.rank != x.shape[1] or hc3.get_influence().hat_matrix_diag.max() >= 1-1e-10:
        raise ValueError("Fully interacted eligible design must be full rank and leverage below one")
    diff = {f"s1_{TUITION}":1,f"s0_{TUITION}":-1}
    result = dict(n=len(eligible),rank=int(m.rank),clusters=int(eligible.state.nunique()),
                  cluster_df=int(cluster.df_resid_inference),
                  cr1_factor=eligible.state.nunique()/(eligible.state.nunique()-1)*(len(eligible)-1)/(len(eligible)-m.rank),
                  state_sector_singletons=removed.reset_index()[["UNITID","private","state"]].to_dict("records"),
                  by_sector={int(sec):len(z) for sec,z in eligible.groupby("private")},
                  states_by_sector={int(sec):int(z.state.nunique()) for sec,z in eligible.groupby("private")},
                  cross_sector_states=int(eligible.groupby("state").private.nunique().eq(2).sum()),
                  public=slope(hc3,f"s0_{TUITION}"),private=slope(hc3,f"s1_{TUITION}"),
                  hc3=contrast(hc3,diff),cluster=contrast(cluster,diff),
                  difference_independent=independent_difference(prior[0],prior[1]),
                  cluster_cross_cov=float(cluster.cov_params().loc[f"s0_{TUITION}",f"s1_{TUITION}"]))
    for label,s in [("public",0),("private",1)]:
        for metric in ("estimate","se"):
            if not np.isclose(result[label][metric], prior[s][metric], atol=1e-11):
                raise ValueError("Joint sector design must reproduce separate slopes and HC3 SEs")
    return result


def overlap(main):
    quantiles = main.groupby("private").tuition.quantile([.05,.95]).unstack()
    low, high = float(quantiles[.05].max()), float(quantiles[.95].min())
    support = main.loc[main.tuition.between(low,high)].copy()
    eligible = nonsingletons(support,"state")
    result = dict(bounds=[low,high], rule="Inclusive intersection of within-sector 5th–95th tuition percentiles",
                  quantiles={int(s):list(row) for s,row in quantiles.iterrows()},
                  n_in_range=len(support),n=len(eligible),lost=len(main)-len(eligible),
                  in_range_by_sector={s:int(support.private.eq(s).sum()) for s in (0,1)},
                  by_sector={s:int(eligible.private.eq(s).sum()) for s in (0,1)},
                  states=int(eligible.state.nunique()),states_by_sector={s:int(eligible.loc[eligible.private.eq(s),"state"].nunique()) for s in (0,1)},
                  states_in_range=int(support.state.nunique()),
                  both_sector_states=int(eligible.groupby("state").private.nunique().eq(2).sum()),
                  dropped_singletons=support.loc[~support.index.isin(eligible.index)].reset_index()[["UNITID","state","private"]].to_dict("records"))
    if eligible.private.nunique()<2 or eligible.state.nunique()<2:
        return {**result,"status":"Insufficient sector or cluster support"}
    eligible["centered"] = eligible.ln_tuition-eligible.ln_tuition.mean()
    try:
        fit = ols(eligible,INTERACTION)
        if fit.get_influence().hat_matrix_diag.max()>=1-1e-10:
            return {**result,"status":"Leverage reaches one under the predeclared overlap rule"}
        cluster = ols(eligible,INTERACTION,cov="cluster")
    except ValueError as exc:
        return {**result,"status":str(exc)}
    diff = {"centered:private":1}
    return {**result,"status":"Estimated", "rank":int(fit.model.rank),
            "max_leverage":float(fit.get_influence().hat_matrix_diag.max()),
            "cluster_df":int(cluster.df_resid_inference),"hc3":contrast(fit,diff),"cluster":contrast(cluster,diff),
            "public":slope(fit,"centered"),"private":contrast(fit,{"centered":1,"centered:private":1})}


def richer_fields(main, history):
    years = []
    cip = sorted(set(c for c in history[2012] if c.startswith("PCIP")))
    assert cip == sorted(c for c in history[2013] if c.startswith("PCIP"))
    other = sorted(set(cip) - {c for group in FIELD_GROUPS.values() for c in group})
    groups = {**FIELD_GROUPS, "other":other}
    assert sorted(c for group in groups.values() for c in group) == cip
    verification = []
    # For 37 four-decimal shares, the maximum sum deviation from rounding alone is 0.00185.
    tolerance = len(cip)*0.00005+1e-9
    for year in (2012,2013):
        pcip=history[year][cip].reindex(main.index)
        total=pcip.sum(axis=1,min_count=len(cip))
        valid=pcip.ge(0).all(axis=1) & pcip.le(1).all(axis=1) & total.sub(1).abs().le(tolerance)
        verification.append(dict(file=f"MERGED{year}_{(year+1)%100:02d}",n_valid=int(valid.sum()),
                                 min_sum=float(total[valid].min()),max_sum=float(total[valid].max())))
        years.append(pd.DataFrame({label:pcip[cols].sum(axis=1,min_count=len(cols)).div(total)
                                  for label,cols in groups.items()}).loc[valid])
    shares = pd.DataFrame({label:mean_available(*(z[label].reindex(main.index) for z in years))
                           for label in groups})
    complete = shares.dropna().sum(axis=1)
    if not np.allclose(complete,1,atol=1e-12):
        raise ValueError("Field shares must sum to one")
    cols = list(FIELD_GROUPS)
    shared = nonsingletons(main.join(shares).dropna(subset=cols),"state")
    baseline = ols(shared,MAIN)
    alternative = ols(shared, f"{TUITION} + private + pell + admit + ln_ugds + C(state) + " + " + ".join(cols))
    return dict(n=len(shared),n_both_years=len(years[0].index.intersection(years[1].index).intersection(shared.index)),
                omitted="other",groups=groups,annual_checks=verification,tolerance=tolerance,
                baseline={**slope(baseline),"r2":baseline.rsquared},
                exploratory={**slope(alternative),"r2":alternative.rsquared},
                field_slopes={col:slope(alternative,col) for col in cols}), shares
