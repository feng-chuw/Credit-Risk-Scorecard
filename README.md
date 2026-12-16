# Credit risk scorecard

Estimate the probability of serious delinquency within two years and trace each score back to the underlying borrower characteristics. This Python project builds a points-based scorecard from scratch using supervised binning, weight of evidence (WoE) and regularized logistic regression.

**Research question** — How much of the observed delinquency risk is concentrated in the highest-risk band? In a holdout of 29,982 records, the **3,000 highest-risk profiles contained 1,057 of the 1,935 events**. Their observed event rate was 35.23%, compared with 6.45% overall.

![Holdout ROC, cumulative gains and calibration plot](docs/diagnostics.png)

[Dashboard](docs/index.html) · [Model report](docs/model-report.md) · [Interactive notebook](walkthrough.ipynb) · [Example inputs](examples/borrowers.csv) · [Tests](tests/)

## Explore the dashboard

Download or clone the repository, keep the files in `docs/` together and double-click `docs/index.html`. The dashboard runs offline in your browser. To host the public version on GitHub Pages, select your branch and the `/docs` folder under **Settings → Pages**.

**Overview** and **Validation** show aggregate results from the Give Me Some Credit benchmark. The public **Score simulator** uses a separate model trained on synthetic data. The benchmark metrics apply only to the benchmark model.

| Tab | Try this | Export CSV |
| --- | --- | --- |
| Overview | Move the slider to see how many events the highest-risk bands capture. | Risk bands |
| Score simulator | Edit a fictional profile to see how each input contributes to the score. | Current point breakdown |
| Validation | Compare the model with a constant-risk baseline and inspect stability. | Cross-validation folds |

For a single file you can share, run `python scripts/standalone.py --output ../credit-scorecard-demo.html`. It includes the public snapshot, styles and offline scoring logic. To test the browser scoring logic with Node.js, run `node --test tests/scoring.test.cjs`.

## Results at a glance

The benchmark uses **150,000 labeled rows** from a local copy of [Give Me Some Credit](https://www.kaggle.com/competitions/GiveMeSomeCredit/data). The model reserves approximately 20% of distinct profiles for final evaluation. All preprocessing that learns from data runs separately within each training fold.

| Measure | Result | Interpretation |
| --- | ---: | --- |
| Holdout ROC AUC | 0.8610 | Ranking across all thresholds |
| Five-fold development AUC | 0.8557 ± 0.0054 | Mean and sample standard deviation |
| Holdout KS | 0.5691 | Largest separation between cumulative distributions |
| Average precision | 0.3800 | Event prevalence is 0.0645 |
| Brier score | 0.04836 | Constant training-rate baseline is 0.06038 |
| Highest-risk band | 5.46× lift | Captures 54.63% of holdout events |

The score ranks risk well on this split, but it **underestimates risk in the top band** (33.84% predicted vs. 35.23% observed). The holdout is random and grouped by features. It cannot establish performance in a later period.

## Run without external data

Use Python 3.9 or newer in a fresh virtual environment. From the repository root, install the package and run the offline example.

```bash
python -m pip install -e ".[test]"
python -m scorecard demo
python -m scorecard score --input examples/borrowers.csv --model artifacts/demo/model.json --out artifacts/example_scores.csv --explain
python -m pytest -q
```

The demo simulates 6,000 fictional profiles. Its metrics will differ from the benchmark. Open `artifacts/demo/diagnostics.png` to inspect the plots and `artifacts/example_scores.csv` to audit the points. Each run expects a **new output file or empty directory**. Use a different `--out` for repeated runs.

For a cell-by-cell tour, install `python -m pip install -e ".[notebook]"` and run `jupyter lab walkthrough.ipynb`.

## Reproduce the benchmark

Obtain the two CSVs through authorized access to the [competition](https://www.kaggle.com/competitions/GiveMeSomeCredit/rules). Put them in a local `data/` directory. The training file must include `SeriousDlqin2yrs`, with **1 indicating an event**. The unlabeled test file is used only for inference.

```bash
python -m scorecard train --input data/cs-training.csv --out artifacts/train --seed 42 --folds 5
python -m scorecard score --input data/cs-test.csv --model artifacts/train/model.json --out artifacts/scores.csv
```

Both commands also accept the **same ZIP** as `--input` if it contains exactly one copy of the requested CSV, even in nested folders. The reader streams the matching CSV without unpacking files or executing any archive code. See the [input contract](docs/model-report.md#input-contract).

### Use the benchmark model in a private simulator

After training, export a benchmark snapshot and bundle it outside the repository. Run both commands from the repository root.

```bash
python -m scorecard.dashboard --reports artifacts/train --simulator artifacts/train --source benchmark --output ../credit-scorecard-private/benchmark.js
python scripts/standalone.py --snapshot ../credit-scorecard-private/benchmark.js --output ../credit-scorecard-private/credit-scorecard.html
```

Open `../credit-scorecard-private/credit-scorecard.html`. Keep both files private because they contain the fitted benchmark scoring rules. To refresh the public snapshot after running both the demo and benchmark, use the synthetic model for the simulator.

```bash
python -m scorecard.dashboard --reports artifacts/train --simulator artifacts/demo --source synthetic --output docs/snapshot.js
```

## Inspect an individual score

```python
import pandas as pd
from scorecard import CreditScorecard

card = CreditScorecard.load("artifacts/demo/model.json")
profiles = pd.read_csv("examples/borrowers.csv").set_index("Id")
print(card.score(profiles))
print(card.explain(profiles).T.round(2))
```

The model returns `pd_2y` and a continuous `score`. Higher scores imply lower risk. The intercept contribution and bin contributions sum to the score before rounding. At 600 points, non-event to event odds are 20:1. Each additional 20 points doubles those odds.

## Project structure

| Component | Responsibility |
| --- | --- |
| [EvidenceBins](scorecard/binning.py) | Pre-bin values, merge adjacent groups and compute smoothed WoE and IV |
| [CreditScorecard and ScoreScale](scorecard/model.py) | Screen features, estimate coefficients, assign points and persist JSON |
| [Experiment](scorecard/experiment.py) | Separate profiles, cross-validate and generate reports |
| [ScorecardEvaluator](scorecard/evaluation.py) | Measure discrimination, probability error, lift and score stability |
| [Diagnostics](scorecard/plotting.py) | Render ROC, cumulative gains and calibration without a display |
| [Dashboard exporter](scorecard/dashboard.py) | Combine aggregate benchmark reports with a separate simulator snapshot |
| [ScoreEngine](docs/scoring.js) | Reproduce additive point scoring in the browser, including the missing-value bins |

Each training run writes a portable `model.json`, aggregate `metrics.json`, `diagnostics.png` and six CSV tables for input profiling, feature decisions, point assignments, validation folds, risk bands and score stability.

## Scope and attribution

This is an educational consumer-credit model. It has no approval threshold and has not been validated for lending decisions. Age and other sensitive or proxy features require careful review. See the [limitations](docs/model-report.md#limitations) before interpreting scores.

The workflow draws on Han Xiaoyang's credit scoring teaching materials at ChinaHadoop and Yu Xinxin's *Scorecard Model Evaluation Methodology* (2018). The implementation, tests, synthetic demo and figures were developed for this repository. The source lessons, raw competition records, fitted benchmark model and individual predictions are excluded. Keep private inputs and generated artifacts out of version control.
