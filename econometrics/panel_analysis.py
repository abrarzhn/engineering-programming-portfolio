"""Reproduce BTM301 Problem Set 3 from the original teaching CSV.

Install: python -m pip install pandas numpy scipy statsmodels matplotlib
Run: python panel_analysis.py path/to/BTM301_CPS_panel_2025_2026.csv --output-dir results
The output directory receives the cleaned CSV, figure PNGs and numerical results.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import linalg, stats
import statsmodels.api as sm


GROUPS = ["HS", "SC", "AA", "BA", "GR"]
DUMMIES = GROUPS[1:]
SCHOOL_YEARS = dict(zip(GROUPS, [12, 13, 14, 16, 18]))
CODE_GROUP = dict(zip(range(39, 47), ["HS", "SC", "AA", "AA", "BA", "GR", "GR", "GR"]))
FLAGS = ["education_allocated", "wage_allocated", "work_inputs_allocated", "wage_topcoded"]
KEY = ["person_id", "survey_year"]
CLEAN_FILE = "BTM301_CPS_panel_2025_2026_cleaned.csv"


def count_rows_people(data, mask):
    return {"rows": int(mask.sum()), "people": int(data.loc[mask, "person_id"].nunique())}


def quality_checks(data):
    expected_hours = data.weeks * data.hours
    expected_wage = data.annual_wage / expected_hours
    expected_log = np.log(expected_wage)
    valid = {
        "person_id": data.person_id.str.fullmatch(r"P\d{5}"),
        "survey_year": data.survey_year.isin([2025, 2026]),
        "income_year": data.income_year.eq(data.survey_year - 1),
        "age": data.age.isin(range(25, 51)),
        "weeks": data.weeks.isin(range(1, 53)),
        "hours": data.hours.isin(range(1, 99)),
        "annual_wage": np.isfinite(data.annual_wage) & data.annual_wage.gt(0),
        "education": data.education.eq(data.education_code.map(CODE_GROUP)),
        "female": data.female.isin([0, 1]),
        **{flag: data[flag].isin([0, 1]) for flag in FLAGS},
        "annual_hours_formula": data.annual_hours.eq(expected_hours),
        "wage_formula": np.isclose(data.wage, expected_wage, rtol=1e-10, atol=1e-10),
        "log_wage_formula": np.isclose(data.log_wage, expected_log, rtol=0, atol=1e-10),
    }
    invalid = {field: int((~np.asarray(check, dtype=bool)).sum()) for field, check in valid.items()}
    assert not any(invalid.values()), invalid
    assert data.notna().all().all() and not data.duplicated(KEY).any()
    panel = data.pivot(index="person_id", columns="survey_year")
    assert panel.notna().all().all()
    age_change = panel.age[2026] - panel.age[2025]
    bad_age = age_change.index[~age_change.between(0, 2)]
    education_change = panel.education[2025].ne(panel.education[2026])
    code_drop = panel.education_code[2026].lt(panel.education_code[2025])
    group_drop = panel.education[2026].map(SCHOOL_YEARS).lt(panel.education[2025].map(SCHOOL_YEARS))
    mask = data.person_id.isin(bad_age)
    low = data.wage.lt(1)
    high = data.wage.gt(1000)
    any_flag = data[FLAGS].any(axis=1)
    diagnostics = {
        "n": len(data),
        "people": data.person_id.nunique(),
        "by_year": data.survey_year.value_counts().sort_index().to_dict(),
        "missing_by_field": data.isna().sum().to_dict(),
        "duplicate_keys": int(data.duplicated(KEY).sum()),
        "duplicate_rows": int(data.duplicated().sum()),
        "invalid_by_check": invalid,
        "hours_max_abs_diff": float(np.max(abs(data.annual_hours - expected_hours))),
        "wage_max_abs_diff": float(np.max(abs(data.wage - expected_wage))),
        "log_max_abs_diff": float(np.max(abs(data.log_wage - expected_log))),
        "age_changes": age_change.value_counts().sort_index().to_dict(),
        "female_changes": int(panel.female[2025].ne(panel.female[2026]).sum()),
        "education_code_changes": int(panel.education_code[2025].ne(panel.education_code[2026]).sum()),
        "education_group_changes": int(education_change.sum()),
        "education_group_up": int((education_change & ~group_drop).sum()),
        "education_group_down": int(group_drop.sum()),
        "education_code_down": int(code_drop.sum()),
        "education_changers_with_education_allocation": int(
            (education_change & panel.education_allocated.any(axis=1)).sum()
        ),
        "education_transitions": pd.crosstab(panel.education[2025], panel.education[2026]).to_dict(),
        "flags": {f: count_rows_people(data, data[f].eq(1)) for f in FLAGS},
        "any_flag": count_rows_people(data, any_flag),
        "low_wage": count_rows_people(data, low),
        "high_wage": count_rows_people(data, high),
        "tail_wage": count_rows_people(data, low | high),
        "tail_wage_removed": count_rows_people(data, mask & (low | high)),
        "flags_removed": count_rows_people(data, mask & any_flag),
        "min_wage_example": data.loc[data.wage.idxmin()].to_dict(),
        "max_wage_example": data.loc[data.wage.idxmax()].to_dict(),
        "removed": count_rows_people(data, mask),
        "removed_keys": data.loc[mask, KEY].to_dict(orient="records"),
    }
    return diagnostics, bad_age


def clean_csv(original, target, excluded):
    # Copy original string values, column order and row order for surviving rows.
    with original.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        with target.open("w", newline="", encoding="utf-8") as destination:
            writer = csv.DictWriter(destination, fieldnames=reader.fieldnames, lineterminator="\n")
            writer.writeheader()
            for row in reader:
                if row["person_id"] not in excluded:
                    writer.writerow(row)


def design(data):
    education = pd.DataFrame({group: data.education.eq(group).astype(float) for group in DUMMIES})
    centered_age = data.age - 37
    return education.assign(
        schooling=data.education.map(SCHOOL_YEARS) - 12,
        age_c=centered_age, age_c2=centered_age**2, female=data.female,
        year26=data.survey_year.eq(2026).astype(float),
    ).astype(float)


def fit_cross(y, x):
    fit = sm.OLS(y, sm.add_constant(x), missing="raise").fit()
    return fit, fit.get_robustcov_results(cov_type="HC3", use_t=True)


def fit_cluster(y, x, groups):
    return sm.OLS(y, sm.add_constant(x), missing="raise").fit(
        cov_type="cluster", cov_kwds={"groups": groups, "use_correction": True}, use_t=True
    )


def contrast(fit, weights):
    vector = np.array([weights.get(name, 0.0) for name in fit.model.exog_names])
    estimate = float(vector @ fit.params)
    se = float(np.sqrt(vector @ fit.cov_params() @ vector))
    t = estimate / se
    df = getattr(fit, "df_resid_inference", fit.df_resid)
    return {"estimate": estimate, "se": se, "t": t, "p": float(2 * stats.t.sf(abs(t), df)),
            "df": float(df), "percent": float(100 * np.expm1(estimate))}


def summarize(fit):
    return {
        "n": int(fit.nobs), "r2": float(fit.rsquared),
        "terms": {term: contrast(fit, {term: 1}) for term in fit.model.exog_names},
    }


def white_lm(fit):
    x = fit.model.exog
    left, right = np.triu_indices(x.shape[1])
    products = x[:, left] * x[:, right]
    nonzero = np.linalg.norm(products, axis=0) > 0
    scaled = products[:, nonzero] / np.linalg.norm(products[:, nonzero], axis=0)
    # Pivoted QR keeps a basis of the auxiliary design, including the intercept span.
    _, r, pivots = linalg.qr(scaled, mode="economic", pivoting=True)
    diag = abs(np.diag(r))
    rank = int(np.sum(diag > max(scaled.shape) * np.finfo(float).eps * diag.max()))
    aux = sm.OLS(fit.resid**2, scaled[:, pivots[:rank]], hasconst=True).fit()
    lm = float(fit.nobs * aux.rsquared)
    return {"lm": lm, "df": rank - 1, "p": float(stats.chi2.sf(lm, rank - 1)),
            "aux_r2": float(aux.rsquared), "rank": rank, "candidate_terms": products.shape[1]}


def panel_models(data, x):
    pooled = fit_cluster(data.log_wage, x[DUMMIES + ["year26"]], data.person_id)
    panel = x[DUMMIES].assign(log_wage=data.log_wage, **{k: data[k] for k in KEY})
    early, late = (panel.loc[panel.survey_year.eq(y)].set_index("person_id").sort_index()
                   for y in [2025, 2026])
    assert early.index.equals(late.index)
    delta = late.drop(columns="survey_year") - early.drop(columns="survey_year")
    # First differencing exactly removes individual effects with two waves.
    # Its intercept is the 2026 effect. Each row is one independent person-cluster.
    fe = fit_cluster(delta.log_wage, delta[DUMMIES], delta.index)
    residual_pair = data.assign(residual=pooled.resid).pivot(
        index="person_id", columns="survey_year", values="residual"
    )
    return {
        "pooled": summarize(pooled),
        "fe_difference": summarize(fe),
        "fe_person_years": len(data),
        "clusters": len(delta),
        "residual_correlation": float(residual_pair[2025].corr(residual_pair[2026])),
    }, residual_pair


def figures(data, fitted, resid, residual_pair, output):
    plt.rcParams.update({
        "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 11,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.grid": True, "axes.grid.axis": "y", "grid.alpha": 0.19,
        "font.family": "DejaVu Sans", "axes.labelcolor": "#172d41", "text.color": "#172d41",
        "xtick.labelsize": 9, "ytick.labelsize": 9,
    })
    blue, orange = "#245f83", "#ae501e"
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.05), layout="constrained")
    axes[0].hist(data.loc[data.wage.le(150), "wage"], bins=np.arange(0, 151, 10), color=blue)
    axes[0].set(xlabel="Wage (US$/hour)", ylabel="Workers", title="A   Hourly wage", xlim=(0, 150),
                xticks=[0, 50, 100, 150])
    axes[1].hist(data.log_wage, bins=np.arange(-6, 10.01, 0.5), color=blue)
    axes[1].set(xlabel="ln(US$/hour)", title="B   Log hourly wage", xlim=(-6, 10),
                xticks=[-5, 0, 5, 10])
    axes[2].bar(GROUPS, data.education.value_counts().reindex(GROUPS), color=blue, width=.74)
    axes[2].set(xlabel="Education group", title="C   Attainment")
    fig.savefig(output / "figure1_distributions.png", dpi=300)
    plt.close(fig)

    residual_data = pd.DataFrame({"fit": fitted, "resid": resid})
    binned = residual_data.groupby(pd.qcut(fitted, 10, duplicates="drop"), observed=True)
    centers = binned["fit"].mean()
    fig, ax = plt.subplots(figsize=(7.0, 2.6), layout="constrained")
    ax.scatter(fitted, resid, s=5, alpha=.15, linewidths=0, color=blue, label="Worker")
    ax.axhline(0, color="#536578", lw=.7)
    for q in [0.1, 0.9]:
        ax.plot(centers, binned["resid"].quantile(q), color=orange, lw=1.8,
                marker=".", label="Decile 10th/90th percentiles" if q == .1 else None)
    ax.set(xlabel="Model 2 fitted log hourly wage", ylabel="OLS residual (log points)")
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    fig.savefig(output / "figure2_residuals.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.0, 2.8), layout="constrained")
    lo = np.floor(residual_pair.to_numpy().min())
    hi = np.ceil(residual_pair.to_numpy().max())
    ax.scatter(residual_pair[2025], residual_pair[2026], s=8, alpha=.24,
               linewidths=0, color=blue, label="Matched person")
    ax.plot([lo, hi], [lo, hi], color=orange, lw=1, linestyle="--", label="Equal residuals")
    ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="2025 pooled residual (log points)",
           ylabel="2026 pooled residual (log points)")
    ax.legend(loc="upper left", fontsize=9)
    fig.savefig(output / "figure3_panel_residuals.png", dpi=300)
    plt.close(fig)
    return [
        {"fit": float(centers.iloc[i]), "p10": float(part.resid.quantile(.1)),
         "p90": float(part.resid.quantile(.9)), "sd": float(part.resid.std())}
        for i, (_, part) in enumerate(binned)
    ]


def run(original, output):
    output.mkdir(parents=True, exist_ok=True)
    clean_path = output / CLEAN_FILE
    if original.resolve() == clean_path.resolve():
        raise ValueError("The output CSV must be a different file from the input CSV.")
    original_digest = hashlib.sha256(original.read_bytes()).hexdigest()
    data = pd.read_csv(original)
    quality, bad_age = quality_checks(data)
    clean_csv(original, clean_path, set(bad_age))
    clean = pd.read_csv(clean_path)
    pd.testing.assert_frame_equal(
        clean, data.loc[~data.person_id.isin(bad_age)].reset_index(drop=True)
    )
    quality["clean_n"] = len(clean)
    quality["clean_people"] = clean.person_id.nunique()

    current = data.loc[data.survey_year.eq(2026)].copy()
    x_all = design(data)
    x = x_all.loc[current.index]
    y = current.log_wage
    controls = ["age_c", "age_c2", "female"]
    model2_cols = DUMMIES + controls
    _, m1 = fit_cross(y, x[DUMMIES])
    conventional, m2 = fit_cross(y, x[model2_cols])
    _, alt = fit_cross(y, x[["schooling"] + controls])
    clean_current = clean.loc[clean.survey_year.eq(2026)]
    _, clean2 = fit_cross(clean_current.log_wage, design(clean_current)[model2_cols])

    interacted = x[model2_cols].assign(**{f"{g}_female": x[g] * x.female for g in DUMMIES})
    _, sex = fit_cross(y, interacted)
    panel, pair = panel_models(data, x_all)
    binned = figures(current, conventional.fittedvalues, conventional.resid, pair, output)
    results = {
        "source_sha256": original_digest,
        "quality": quality,
        "distribution": {
            "n": len(current), "wage_mean": current.wage.mean(), "wage_median": current.wage.median(),
            "wage_p99": current.wage.quantile(.99), "wage_min": current.wage.min(),
            "wage_max": current.wage.max(), "wage_over_150": int(current.wage.gt(150).sum()),
            "wage_skew": current.wage.skew(), "log_skew": current.log_wage.skew(),
            "log_min": current.log_wage.min(), "log_max": current.log_wage.max(),
            "log_median": current.log_wage.median(), "log_mean": current.log_wage.mean(),
            "groups": current.education.value_counts().reindex(GROUPS).to_dict(),
        },
        "m1": summarize(m1), "m2": summarize(m2), "alt": summarize(alt),
        "alt_ba_hs": contrast(alt, {"schooling": 4}),
        "white": white_lm(conventional), "residual_bins": binned,
        "conventional_ba_hs": contrast(conventional, {"BA": 1}),
        "panel": panel,
        "clean2": summarize(clean2),
        "sex": {
            "model": summarize(sex),
            "counts": pd.crosstab(current.female, current.education).to_dict(),
            "men": contrast(sex, {"BA": 1}),
            "women": contrast(sex, {"BA": 1, "BA_female": 1}),
            "women_minus_men": contrast(sex, {"BA_female": 1}),
        },
    }
    assert hashlib.sha256(original.read_bytes()).hexdigest() == original_digest
    with (output / "results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, allow_nan=False)
        f.write("\n")
    print(f"Analyzed {len(data):,} original rows and {len(current):,} original 2026 rows.")
    print(f"Saved {len(clean):,} cleaned rows, numerical results and 3 figures in {output}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path, help="Path to the original teaching CSV")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    run(args.original, args.output_dir)


if __name__ == "__main__":
    main()
