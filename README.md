# Cross-dataset evaluation of machine-learning phishing URL detectors

Reproducibility package for the paper:

*Evaluating the Generalisation and Reliability of Machine Learning Algorithms for
Phishing Website Detection Across Different Datasets*

## 1. Project files

- `run_experiments.py` — main experiment script.
- `smoke_test.py` — pipeline check using synthetic URLs only.
- `requirements.txt` — Python package dependencies.
- `README.md` — setup, execution instructions, protocol and output descriptions.
- `datasets/` — place the two original CSV datasets here (download separately).
- `results/` — generated outputs (created when the experiment runs).

## 2. Obtain the datasets

Download the original datasets:

- **PhiUSIIL Phishing URL Dataset** (UCI Machine Learning Repository):
  https://archive.ics.uci.edu/dataset/967/phiusiil-phishing-url-dataset  
  Required file: `PhiUSIIL_Phishing_URL_Dataset.csv`. Required columns: `URL`,
  `label`; labels are `1 = legitimate` and `0 = phishing`.

- **Hannousse and Yahiouche phishing dataset** (Mendeley Data):
  https://data.mendeley.com/datasets/c2gw7fy2j4  
  Required file: `dataset_phishing.csv`. Required columns: `url`, `status`;
  status values must be `legitimate` or `phishing`.

The datasets are not included. Record each dataset's version/release, download
date, source citation and any preprocessing performed.

## 3. Install dependencies

Run from this project folder:

```bash
python -m pip install -r requirements.txt
```

## 4. Test the software pipeline

```bash
python smoke_test.py
```

The test generates artificial URLs and temporary CSV files to check that the
program runs and creates expected outputs. **Synthetic data and smoke-test
outputs are only a software check. They must never be reported as research
results or used as evidence in the paper.**

## 5. Run the actual experiments

Place the downloaded CSVs in `datasets/`, then run:

```bash
python run_experiments.py --phiusiil datasets/PhiUSIIL_Phishing_URL_Dataset.csv --hannousse datasets/dataset_phishing.csv --out results
```

Defaults: 5 random seeds, 5 hostname-grouped folds, training cap of 50,000 rows,
and all three models (`logreg`, `rf`, `hgb`). The training cap is a computational
limit and must be reported. Record the exact command and settings used.

## 6. Experimental protocol

Missing rows and duplicate normalised URLs are removed. URLs are lower-cased and
given an `http://` scheme if no scheme is present before URL-only lexical
features are computed. The same feature definitions are used for both datasets.

The positive class is phishing (`1`); legitimate URLs are class `0`.

- **Within-dataset evaluation:** 5-fold stratified group cross-validation by
  hostname. URLs with the same hostname are kept in the same fold.
- **Cross-dataset evaluation:** train on one dataset (subject to the training
  cap), test on the other, and evaluate both transfer directions. Exact URLs
  shared by both datasets are excluded from the destination test set.
- **Models:** Logistic Regression, Random Forest and Histogram-based Gradient
  Boosting.
- **Decision threshold:** 0.5 for threshold-based metrics.
- **Repeated runs:** seeds affect fold assignment, training subsampling and model
  randomness. Report mean and standard deviation across seeds.

`f1_oracle_threshold` selects a threshold using test labels. It is a diagnostic
only, not a deployable performance estimate. Do not present it as the main F1.

## 7. Generated outputs

- `dataset_report.json` — row counts after cleaning, duplicates removed, unique
  hostname counts, class balance, and exact-URL/hostname overlap.
- `results_raw.csv` — individual fold/run results.
- `results_summary.csv` — means and standard deviations. Within-dataset fold
  metrics are averaged within each seed before summarising across seeds.
- `feature_shift_ks.csv` — Kolmogorov-Smirnov distances for each feature,
  calculated separately for legitimate and phishing URLs.
- `f1_within_vs_cross.png` — comparison of mean F1 scores.

Retain the raw results and dataset report as the reproducibility record.

## 8. Limitations and interpretation cautions

- URL-only lexical features exclude page content, visual similarity, hosting
  reputation, DNS, certificate and external-service information.
- Dataset differences may reflect collection time, source, labelling, sampling,
  class balance and feature distributions.
- Exact-URL overlap is removed from the destination test set; hostname overlap
  is reported but not removed. Discuss this as a limitation.
- Grouped validation reduces leakage from shared hostnames, but does not
  guarantee independence between related websites or phishing campaigns.
- The training cap may mean not every source-dataset row is used for fitting.
- The smoke test uses synthetic data and is not evidence about real phishing
  detection performance.
- Do not report findings until experiments have been run on the original
  datasets and outputs have been checked.
