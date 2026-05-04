# AutoML CTR Prediction Notebook

This repository contains a Google Colab notebook for **CTR (Click-Through Rate) prediction** on the Kaggle competition:

**The Ad Ecosystem and CTR Prediction**  
https://www.kaggle.com/competitions/the-ad-ecosystem-and-ctr-prediction

The notebook uses **AutoGluon Tabular AutoML** to train multiple candidate pipelines, evaluates them with **Cross Entropy (LogLoss)** and **Normalized Cross Entropy (NCE)**, and keeps iterating through a search plan until it either:

- reaches **Validation NCE < 0.85**, or
- exhausts the configured attempts.

---

## Objective

Predict the probability of `clicked` for each row in `test.csv` using `train.csv` as supervised training data.

This notebook is designed for **competition-style validation**, where:

- the target is **binary classification**
- the output must be a **probability**
- the evaluation emphasizes **probability quality**, not just class labels

---

## What the notebook does

### 1) Connects to Kaggle from Google Colab
The notebook reads these values from **Colab Secrets**:

- `KAGGLE_USERNAME`
- `KAGGLE_KEY`

It then configures the Kaggle API, downloads the competition files, and extracts:

- `train.csv`
- `test.csv`
- `sample_submission.csv`

---

### 2) Runs basic EDA
The notebook inspects:

- dataset shapes
- train/test columns
- dtypes
- missing values
- target CTR distribution
- timestamp ranges
- daily CTR trend

This helps verify:
- schema consistency
- target imbalance
- time-based nature of the problem
- whether there is likely train/test drift

---

### 3) Preprocesses the data
The preprocessing pipeline includes:

#### Time features
Derived from `timestamp`:
- `ts_hour`
- `ts_dayofweek_num`
- `ts_day`
- `ts_week`
- `ts_is_weekend`

#### Boolean handling
- `is_app` is converted to numeric

#### Semantic missing handling
For app/site fields, the notebook preserves missingness explicitly by adding flags such as:
- `site_id_is_null`
- `site_domain_is_null`
- `site_category_is_null`
- `app_id_is_null`
- `app_domain_is_null`

This is important because some missing values are structurally meaningful in this dataset.

#### Numeric missing handling
For numeric features such as:
- `historical_user_ctr`
- `ad_quality_score`
- `user_depth`

the notebook:
- creates missing flags
- fills missing values with the median

#### Categorical missing handling
Categorical columns are filled with a missing token, so AutoML can process them consistently.

#### Interaction features
The notebook adds some simple interaction features, including:
- `device_type_x_conn`
- `banner_pos_x_creative_size`
- `site_domain_x_category`

#### Frequency features
It also adds train-based count/frequency features for selected high-cardinality columns such as:
- `user_id`
- `ad_id`
- `ad_campaign_id`
- `publisher_id`
- `site_id`
- `app_id`
- `device_model`
- `user_segment`

---

## Validation strategy

The notebook uses a **time-based split**, not a random split.

Why this matters:
- the competition test set is a future time window
- random validation would usually be too optimistic

Implementation:
- sort `train.csv` by `timestamp`
- use the first 80% as training
- use the last 20% as validation

---

## Metrics used

### Cross Entropy / LogLoss
This is the main probabilistic loss for binary classification.

### Normalized Cross Entropy (NCE)
The notebook computes:

`NCE = model_logloss / baseline_logloss`

where the baseline predicts the average CTR from the training split for every validation row.

Interpretation:
- **lower is better**
- **< 1.0** means the model beats the naive CTR baseline
- the target in this notebook is **NCE < 0.85**

---

## AutoML strategy

The notebook uses **AutoGluon TabularPredictor** with:

- `problem_type="binary"`
- `eval_metric="log_loss"`

It defines a multi-attempt search plan with progressively stronger presets and longer budgets:

| Attempt | Name | Preset | Time limit | Auto stack |
|---|---|---|---:|---|
| 1 | `medium_quality_fast` | `medium_quality` | 600 sec | No |
| 2 | `good_quality_fast` | `good_quality` | 900 sec | No |
| 3 | `good_quality_stack` | `good_quality` | 1200 sec | Yes |
| 4 | `high_quality_stack` | `high_quality` | 1800 sec | Yes |
| 5 | `best_quality_stack` | `best_quality` | 2400 sec | Yes |
| 6 | `best_quality_long` | `best_quality` | 3600 sec | Yes |

For each attempt, the notebook:
1. trains AutoML on the training split
2. predicts probabilities on the validation split
3. computes:
   - validation Cross Entropy / LogLoss
   - validation NCE
4. records the result
5. stops early if `Validation NCE < 0.85`

This makes the notebook honest about performance: it **tries** to reach the target, but does **not assume** the threshold is guaranteed.

---

## Output artifacts

If training completes, the notebook produces:

- a table of AutoML attempt results
- the best validation configuration
- AutoGluon leaderboard for the best run
- a refit on full training data
- `submission_automl_target_nce.csv`

---

## Expected runtime

Runtime depends heavily on:

- whether Colab provides a GPU
- AutoGluon preset used
- stacking enabled or not
- dataset size
- overall Colab resource availability

Because the notebook can run up to 6 attempts with long time limits, a full run can take **a long time**. In practice:

- an early successful run may stop much sooner
- the full search plan may take **well over an hour**

---

## How to use in Colab

### Step 1: Open the notebook in Colab
Upload the `.ipynb` file to Colab.

### Step 2: Add Kaggle credentials to Colab Secrets
Create:
- `KAGGLE_USERNAME`
- `KAGGLE_KEY`

### Step 3: Join the Kaggle competition
Make sure your Kaggle account has accepted the competition rules.

### Step 4: Run the notebook from top to bottom
The notebook will:
- download the data
- preprocess
- split by time
- launch AutoML attempts
- stop early if NCE target is reached
- create a submission file

---

## Important notes

### 1) NCE < 0.85 is a target, not a promise
Even though the notebook loops through multiple AutoML configurations, it may still fail to reach the threshold if:
- the feature set is not strong enough
- runtime is insufficient
- the competition data requires more specialized feature engineering

### 2) LogLoss and NCE are both used
The notebook reports both:
- **Cross Entropy / LogLoss**
- **Normalized Cross Entropy**

This is useful because LogLoss is the direct probabilistic loss, while NCE gives normalized context against a CTR baseline.

### 3) Time-based validation is intentional
Do not switch to random split unless you explicitly want a faster but less realistic estimate.

---

## Suggested next improvements

If the notebook does not reach the target, the next areas to improve are:

- out-of-fold target encoding
- leakage-safe historical CTR features
- calibration of predicted probabilities
- custom feature generation for high-cardinality ad features
- multi-fold time-series validation
- blending / ensemble of AutoML with manual models such as CatBoost

---

## File overview

- `automl_ctr_target_nce_notebook.ipynb` — Colab notebook for AutoML training and submission
- `submission_automl_target_nce.csv` — output submission file generated by the notebook

---

## License / usage
Use this notebook as a competition baseline and modify it as needed for experimentation, validation, and leaderboard improvement.
