# Education and Wage Panel Analysis

KAIST BTM301, Fall 2026. The source is the original Python analysis script from the submitted econometrics project.

The input CPS ASEC teaching dataset contained 15,788 person-year observations. The quality checks identified age inconsistencies for 11 individuals, and the paired-record cleaning rule retained 15,766 observations from 7,883 individuals without editing surviving values. The workflow estimates cross-sectional models, calculates robust and person-clustered standard errors, compares pooled and within-person estimates, and checks residuals and model sensitivity.

[Source](panel_analysis.py)

Dependencies: pandas, NumPy, SciPy, statsmodels and Matplotlib. The original dataset is not redistributed, so the script requires a separately authorized input with the expected schema; it is not rerun on the historical data in this portfolio edition.

## Business data modelling

See also the [credit-account model comparison](credit-models/), with actual Python source and aggregate results from 9,000 accounts.
