# Predicting Customer Age from Banking Data (Supervised Regression)

This project trains machine-learning models to predict a bank customer's **age** (a numeric
target, so this is regression) from their job, marital status, education, loans, balance and
marketing-contact history. The analysis was developed and run in **Google Colab**.

## Dataset
- **Name:** Bank Marketing (`bank.csv`, the 10% random sample of `bank-full.csv`)
- **Rows / columns:** 4,521 rows × 17 columns, semicolon-separated (`;`). No missing values and no duplicate rows.
- **Source:** Moro, S., Rita, P. and Cortez, P. (2014) *Bank Marketing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306
- **Page:** https://archive.ics.uci.edu/dataset/222/bank+marketing
- **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- A copy of the raw file is in `data/bank.csv`. To get it from the source instead, download
  `bank+marketing.zip` from the UCI page, unzip the `bank.zip` inside it, and use `bank.csv`
  (not `bank-full.csv`).

## Project structure
```
data/bank.csv                        raw dataset
bank_age_regression_colab.ipynb      Google Colab notebook (main deliverable)
bank_age_regression.ipynb            the same notebook for local Jupyter
bank_age_regression.py               the same code as a plain Python script
requirements.txt                     Python packages (for local runs)
outputs/                             figures (fig*.png) and tables (table_*.csv) created by the code
```

## How to run — Google Colab (recommended)
1. **Put the dataset in Google Drive** at:
   ```
   My Drive/cmp6202/Database/bank.csv
   ```
   If you store it somewhere else, edit `DRIVE_CSV_PATH` in the first code cell, for example
   `/content/drive/MyDrive/<your folder>/bank.csv`.
2. Open https://colab.research.google.com and choose **File → Upload notebook**. Select
   `bank_age_regression_colab.ipynb`.
3. Click **Runtime → Run all**.
4. When prompted, allow Colab to access your Google Drive. The notebook mounts Drive at
   `/content/drive` and copies `bank.csv` into the session as `data/bank.csv`. It checks that the
   file has 17 columns and prints its shape, which should be `(4521, 17)`.
5. The full run takes about 3–4 minutes, mostly for the grid search. All charts show inline.
6. The final cell zips the `outputs/` folder and downloads `outputs.zip` (all figures and tables).

No packages need installing: Colab already includes pandas, numpy, scikit-learn, matplotlib
and seaborn.

### Troubleshooting
| Problem | Fix |
|---|---|
| `bank.csv was not found` / `Not found at ...` | Check the file is at `My Drive/cmp6202/Database/bank.csv`, or update `DRIVE_CSV_PATH`. If the cell can't find a bank CSV anywhere, it searches your Drive for one and then asks you to upload it from your computer. |
| File uploaded but still not found | Click **Runtime → Disconnect and delete runtime**, then run again. The notebook also remounts Drive with `force_remount=True`. |
| File is in "Shared with me" | Right-click it in Drive → **Organise → Add shortcut** → choose My Drive, or use the upload box. |
| `This does not look like the UCI bank.csv file` | You loaded a different file (e.g. `bank-full.csv` or `bank-additional.csv`). Use `bank.csv`. |

## How to run — locally (optional)
```bash
pip install -r requirements.txt
jupyter notebook bank_age_regression.ipynb      # then Run All
# or
python bank_age_regression.py
```
Run from inside this folder so the relative path `data/bank.csv` resolves.

## Reproducibility
- All randomness is seeded (`RANDOM_STATE = 42`), so repeated runs give identical results.
- The train/test split (80/20, stratified on age quintiles) happens before EDA and preprocessing.
- Scaling and one-hot encoding sit inside a scikit-learn `Pipeline`, so they are fitted on
  training folds only. This prevents data leakage.

## Method
1. Load the data and check quality: missing values, duplicates, `unknown` placeholders, IQR outliers.
2. Make an 80/20 train/test split. The test set stays untouched until the final evaluation.
3. Run EDA on the training set only: histograms, box plots, correlation heatmap.
4. Preprocess with `StandardScaler` (numeric) and `OneHotEncoder` (categorical).
5. Train four models: Dummy mean baseline, Ridge regression, Random Forest, Histogram Gradient Boosting.
6. Run 5-fold cross-validation, then tune hyper-parameters with `GridSearchCV` on MAE.
7. Evaluate once on the test set with MAE, RMSE and R². Then produce predicted-vs-actual plots, a residual analysis, error by age group, permutation importance and Ridge coefficients.

## Results (test set, tuned models)
| Model | MAE (years) | RMSE | R² |
|---|---|---|---|
| Dummy (mean) | 8.64 | 10.51 | 0.00 |
| Ridge (α=10) | 6.80 | 8.25 | 0.38 |
| Random Forest | 6.62 | 8.12 | 0.40 |
| Gradient Boosting | **6.60** | **8.04** | **0.42** |

The strongest predictors are job (e.g. retired, student) and marital status. Errors are largest
for customers over 50, who are under-represented in the data.

## Licence
Code is licensed under the MIT License (see `LICENSE`). The dataset in `data/` is © Moro, Rita &
Cortez (2014), UCI Machine Learning Repository, licensed under CC BY 4.0 and not covered by the
MIT licence.
