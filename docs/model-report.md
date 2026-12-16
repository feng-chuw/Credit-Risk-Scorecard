# Model report | Two-year delinquency

[Back to the project](../README.md) · [Synthetic walkthrough](../walkthrough.ipynb)

## Sample and outcome

The labeled file contains 150,000 records, including 10,026 serious delinquencies (6.684%). The separate test file has 101,503 rows and no observed outcomes. It supports batch scoring only. The prediction unit is a consumer credit profile, not a transaction or an individual credit card.

The event is serious delinquency (90 days past due or worse) within two years. The label retains the original orientation. All measures below use class 1 as the event and raw probabilities before any display rounding.

## Input contract

CSV headers are case sensitive. The optional `Id` or unnamed index column passes through to the batch output. Extra columns are ignored. All ten predictors must be present, even if the fitted scorecard screens one out.

| Column | Meaning | Handling |
| --- | --- | --- |
| `SeriousDlqin2yrs` | Two-year event flag | Required and binary for training, ignored during inference |
| `RevolvingUtilizationOfUnsecuredLines` | Revolving balance relative to available credit | Keep values above one in the upper range |
| `age` | Age in years | Treat zero as missing |
| `NumberOfTime30-59DaysPastDueNotWorse` | 30–59 day delinquency count | Treat 96 and 98 as missing |
| `NumberOfTime60-89DaysPastDueNotWorse` | 60–89 day delinquency count | Same convention |
| `NumberOfTimes90DaysLate` | 90+ day delinquency count | Same convention |
| `DebtRatio` | Reported debt burden | Allow a long upper tail |
| `MonthlyIncome` | Monthly income | Retain missingness |
| `NumberOfOpenCreditLinesAndLoans` | Open lines and loans | Count bins |
| `NumberRealEstateLoansOrLines` | Real estate credit facilities | Count bins |
| `NumberOfDependents` | Household dependents | Retain missingness |

The training file has 29,731 missing income values and 3,924 missing dependent counts. All predictors accept blanks. Negative and infinite values trigger validation errors. The unusual counts 96 and 98 are treated as suspected special codes, an assumption to revisit with a data provider. No income imputation uses the target.

## Development protocol

1. **Group before splitting.** Hash all ten cleaned features, excluding the label, ID and row index. Keep all records, including 647 repeated profiles beyond the first occurrence. With seed 42, a random 20% of groups yields 120,018 development and 29,982 holdout records.
2. **Pre-bin.** Use training quantiles for continuous variables and predefined boundaries for counts. Bins include the right endpoint. The first and last bins extend to infinity. Missing values have a separate bin.
3. **Pool adjacent bins.** Merge a sparse bin with its closest neighbor by Pearson chi-square until each has at least 2% of nonmissing observations. Pool reversals in the empirical event rate for utilization and late counts (increasing) and age (decreasing). Merge the most similar remaining neighbors to cap nonmissing bins at six. Other variables can retain nonmonotonic shapes.
4. **Encode and screen.** Add 0.5 to each class count in every occupied bin before computing within-class shares. A missing bin unseen in training receives zero weight. Screen out IV below 0.02 and absolute WoE correlation above 0.75 against an already retained, higher-IV variable. All ten features passed on the benchmark development sample.
5. **Estimate and validate.** Fit L2-regularized logistic regression with C = 1 and no class reweighting. Refit the complete process inside each of five grouped development folds. Evaluate a final model fitted only on development data against the held-out profiles. The saved model is this exact fit.

### Evidence and points

For bin *j*, let *p* and *q* denote the smoothed fractions of all events and non-events falling into that bin. Then

```text
WoE[j] = ln(p[j] / q[j])
IV     = sum((p[j] - q[j]) * WoE[j])

z      = intercept + sum(coefficient[i] * WoE[i])
PD     = sigmoid(z)
factor = 20 / ln(2)
score  = 600 - factor * (ln(20) + z)
```

The 600-point anchor corresponds to a 4.76% event probability. The intercept contributes 588.43 points in this fit. Each populated feature contributes its fitted coefficient times WoE times the negative factor. The score is continuous, so sums based on rounded components may differ slightly.

## Where the model succeeds and fails

| Holdout segment | Records | Events | Predicted | Observed | Cumulative capture |
| --- | ---: | ---: | ---: | ---: | ---: |
| Highest risk | 3,000 | 1,057 | 33.84% | 35.23% | 54.63% |
| Second | 2,997 | 342 | 10.20% | 11.41% | 72.30% |
| Third | 2,998 | 202 | 6.34% | 6.74% | 82.74% |
| Fourth | 3,004 | 121 | 4.31% | 4.03% | 88.99% |
| Fifth | 2,993 | 78 | 3.07% | 2.61% | 93.02% |
| Sixth | 3,002 | 48 | 2.31% | 1.60% | 95.50% |
| Seventh | 2,995 | 24 | 1.86% | 0.80% | 96.74% |
| Eighth | 2,997 | 21 | 1.51% | 0.70% | 97.84% |
| Ninth | 3,005 | 15 | 1.22% | 0.50% | 98.60% |
| Lowest risk | 2,991 | 27 | 0.96% | 0.90% | 100.00% |

Bands preserve ties. Mean predicted risk was 6.56% against 6.45% observed. That small aggregate gap hides underprediction at the top and overprediction in several lower bands. The bottom two observed rates also reverse order. The model's ranking should not be interpreted as a calibrated probability guarantee for each subgroup.

Development ROC AUC was 0.8571. Fold AUCs ranged from 0.8462 to 0.8593. Holdout ROC AUC was 0.8610 and Gini was 0.7221. The score population stability index was 0.00037 using development quantile boundaries. This compares two random samples of the same source, so it provides no evidence about future drift.

### Worked example

The first two [fictional profiles](../examples/borrowers.csv) differ only in utilization and the 30–59 and 90+ day delinquency counts. The benchmark model assigns A **620.60** points and B **512.85**. The gap is explained by utilization (−32.47 points), the 30–59 day count (−34.37) and the 90+ day count (−40.91). The example illustrates model arithmetic, not causal effects. The offline demo fits a different model and produces different scores.

## Limitations

- No dates or stable person identifiers are available. Grouping identical profiles cannot prevent all potential overlap between people. Out-of-time and external validation remain open.
- Multiple late-count fields can share a special code. Their combined penalty may overstate the evidence from a single reporting issue.
- Age and household features warrant legal, fairness and subgroup reviews before any operational use. The sample cannot establish equitable performance.
- No underwriting threshold, policy cost, reject inference or production monitoring policy is assumed. Use this project for research only.

## Reproduction notes

The recorded run used Python 3.9.13, NumPy 1.24.4, pandas 1.4.2, SciPy 1.13.1, scikit-learn 1.0.2 and Matplotlib 3.9.4. Dependency versions can affect hashing, fold assignment and optimizer tolerances. See the [training commands](../README.md#reproduce-the-benchmark) for the exact run settings.
