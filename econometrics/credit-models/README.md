# Credit-account behavioural modelling

KAIST BTM201, Fall 2026. I developed a statistical analysis of 9,000 credit-card accounts to explain account activity and compare model behaviour. The analysis validates the dataset, fits linear-probability, Logit and Probit models, calculates robust inference, odds ratios, marginal effects and elasticities, and incorporates selection and censoring approaches for profit modelling (Heckman and Tobit).

| Activity model | ROC-AUC | Accuracy | Specificity |
|---|---:|---:|---:|
| Linear probability | 0.7691 | 73.86% | 14.76% |
| Logit | 0.7700 | 75.08% | 28.06% |
| Probit | 0.7697 | 73.64% | 21.61% |

These are descriptive in-sample results on the historical teaching data, not held-out predictive performance. The majority-class accuracy was 72.6%. Unlike Logit and Probit, the linear probability model produced 501 fitted values outside the probability interval. Comparing those limits alongside classification performance is part of the model evaluation.

[Complete analysis source](credit_models.py) · [Aggregate model performance](results/credit_performance.csv) · [Fit statistics](results/credit_fit.csv)

```bash
pip install numpy pandas scipy statsmodels scikit-learn matplotlib xlrd
python credit_models.py --data path/to/authorized_credit_data.xls --out results
```

The original course dataset is not redistributed. The results are from the submitted analysis and the model fit is not claimed as freshly rerun here.
