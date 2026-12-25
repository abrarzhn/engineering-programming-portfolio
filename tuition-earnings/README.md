# Tuition, earnings and predictive value in US higher education

KAIST BTM301 · Econometrics team study · December 2026

Does higher tuition tell us much about earnings ten years after university entry? Our team studied 1,360 US bachelor-granting public and private nonprofit institutions using the November 2, 2026 College Scorecard release. This public edition includes the real processed institutional data, original analysis code and independently runnable numerical checks.

![Coefficient path and matched held-out prediction comparison](../assets/tuition-earnings.svg)

## What we found

| Analysis | Result |
|---|---|
| Raw log-log tuition–earnings elasticity | 0.161 (95% CI 0.142 to 0.181) |
| Add sector, composition and state fixed effects | 0.032 (95% CI −0.012 to 0.076; p = 0.154) |
| Exploratory richer field-of-study specification | 0.081 (95% CI 0.037 to 0.125; p < 0.001) |
| Matched five-fold RMSE (controls / + sticker / + net price) | 0.131737 / 0.131838 / 0.132367 log earnings |

The association attenuates with observed controls and is sensitive to specification. Neither price measure improves held-out prediction meaningfully; sector interactions are inconclusive. These are institutional associations, not individual causal returns. Earnings cover federally aided former students who work and are out of school, including non-graduates.

## Engineering and statistical implementation

- [Data cleaning](src/clean_data.py): align tuition with 2011–13 entry rather than current tuition, deflate prices to 2024 dollars, deduplicate campuses, retain suppressed/missing statuses and construct the common sample.
- [Estimation](src/estimation.py): log-log regression, rank checks, HC3 heteroskedasticity-robust inference, clustered inference and linear contrasts.
- [Baseline](src/baseline.py) and [revised models](src/revision.py): matched-cohort robustness checks, within-state stratification, fully interacted sector effects, overlap, field composition and controlled cross-validation.
- [Independent numerical audit](verify_processed.py): QR-based OLS, HC3 and CR1 covariance calculations, prediction of each held-out row, robustness and sample checks without importing statsmodels.
- [Full precision results](outputs/tables/final_results.json) · [sample flow](outputs/tables/sample_flow.csv) · [robustness](outputs/tables/robustness.csv) · [folds](outputs/tables/cv_folds.csv)

## Run the real-data audit

```bash
python -m pip install numpy pandas scipy
python verify_processed.py
```

The archive's 155 processed-data checks passed again during portfolio preparation, using the original 1,579-row deduplicated public dataset (1,360 observations flagged for the main sample). All 1,355 common-sample institutions have published out-of-fold predictions. The separate original full numerical audit passed 161 checks using the raw official files and dictionary, including historical tuition joins and PCIP shares.

### Full raw-source reproduction

For the original pipeline, install `numpy pandas scipy statsmodels matplotlib openpyxl`, then place the unchanged official CSVs in `data/raw/` and the official dictionary in `data/raw/docs/`:

- [November 2, 2026 institution archive](https://ed-public-download.scorecard.network/downloads/Most-Recent-Cohorts-Institution_11022026.zip) → `Most-Recent-Cohorts-Institution.csv`.
- [November 2, 2026 historical archive](https://ed-public-download.scorecard.network/downloads/College_Scorecard_Raw_Data_11022026.zip) → `MERGED2011_12_PP.csv`, `MERGED2012_13_PP.csv`, `MERGED2013_14_PP.csv`.
- [College Scorecard data documentation](https://collegescorecard.ed.gov/data/data-documentation/) → October 15, 2026 `CollegeScorecardDataDictionary.xlsx`.

```bash
python run_analysis.py
python verify_numerics.py
```

The raw archives are not duplicated here. Their SHA-256 values recorded when downloaded were `4c31be45bb6defc17a972a8084a88d3d7ba4a4044884ea9529c03c7570a7305d` and `ec66842e4c788a77818b81f23f2262020127d0524cc7132cf96e3207da463ec7` respectively.

Team attribution: Teodor Penchev, Nakshatra Didel and Mohammad Abrar Zahin. The original checkout was unavailable in December; the team report's analytical results were reconstructed from the same releases and independently numerically verified. This edition preserves the December 6 reconstruction and the new processed-data audit entrypoint. The datasets contain public institutional aggregates, not student-level records.
