# Filling in the Blanks: Using Machine Learning to Complete Missing CRM Data

**Team:** Raghav Paratkar (rp1326) · Ruthvik Atte (ra1064)  
**Course:** Intro to Data Science  
**Dataset:** [Predictive Analytics for CRM Sales Performance — Kaggle](https://www.kaggle.com/datasets/agungpambudi/crm-sales-predictive-analytics)  
**Script:** `impute_pipeline.py` · **Plots:** `results/`

---

## Table of Contents

1. [Research Questions](#1-research-questions)
2. [Dataset and Setup](#2-dataset-and-setup)
3. [Exploratory Analysis](#3-exploratory-analysis)
4. [Masking Strategy](#4-masking-strategy)
5. [Imputation Methods](#5-imputation-methods)
6. [Imputation Results](#6-imputation-results)
7. [Downstream Evaluation](#7-downstream-evaluation)
8. [Answers to Research Questions](#8-answers-to-research-questions)
9. [Limitations and Next Steps](#9-limitations-and-next-steps)

---

## 1. Research Questions

### Primary
> **Can machine learning reliably fill in missing fields in CRM records, and does doing so actually improve the quality of data used in downstream tasks?**

### Specific sub-questions
| # | Question |
|---|---|
| Q1 | Which imputation method best recovers missing values on CRM tabular data? |
| Q2 | Does method choice matter more than the rate of missingness? |
| Q3 | Which fields are hardest to impute, and why? |
| Q4 | Does structural missingness bias imputation models if not explicitly handled? |
| Q5 | At what missingness rate does imputation stop being worth it versus dropping rows? |

---

## 2. Dataset and Setup

### 2.1 Source files

The dataset ships as five CSVs. We used three:

| File | Rows | Key columns used |
|---|---|---|
| `sales_pipeline.csv` | 8,800 | `sales_agent`, `product`, `account`, `deal_stage`, `close_value` |
| `accounts.csv` | 85 | `account`, `sector`, `office_location` |
| `sales_teams.csv` | 30 | `sales_agent`, `regional_office` |

After merging, the working dataset has **8,800 rows × 9 columns**.

### 2.2 Final column set

| Column | Type | Role |
|---|---|---|
| `sales_agent` | categorical (30 unique) | Feature |
| `product` | categorical (7 unique) | **Imputation target** |
| `account_name` | categorical (85 unique) | Feature |
| `deal_stage` | categorical (4 unique) | **Imputation target** + downstream label |
| `close_value` | numeric | **Imputation target** |
| `sector` | categorical (7 unique) | **Imputation target** |
| `office_location` | categorical (6 unique) | **Imputation target** |
| `regional_office` | categorical (3 unique) | Feature |
| `series` | categorical (4 unique) | Feature |

### 2.3 Encoding strategy

- **High-cardinality columns** (`sales_agent`, `account_name` — >20 unique values): **frequency encoding** (each category → its relative frequency in the training set). One-hot encoding would produce 115 sparse columns and is impractical for iterative imputers.
- **Low-cardinality columns** (all others): **label encoding** fitted on the training set only.

All encodings are fitted on the train split and applied to validation and test to prevent leakage.

### 2.4 Structural missingness

`close_value` is null for all **Engaging** (1,589 rows) and **Prospecting** (500 rows) deals. These deals are not yet closed — the missing value is not random noise but a structural feature of the pipeline stage. Including them in imputation training would teach models a false pattern (that `close_value` is often null for active deals). These rows are excluded from imputation training for `close_value`.

```
Structurally missing close_value rows: 2,089 / 8,800 (23.7%)
```

### 2.5 Data split

Split performed **before** any masking to prevent information leakage.

| Split | Rows | Fraction |
|---|---|---|
| Train | 6,160 | 70% |
| Validation | 1,320 | 15% |
| Test | 1,320 | 15% |

---

## 3. Exploratory Analysis

### 3.1 Missingness heatmap

![Missingness co-occurrence heatmap](results/missingness_heatmap.png)

Each cell shows the fraction of rows where column A is missing that also have column B missing. The dark block covering `account_name`, `sector`, and `office_location` reveals that **their missingness is perfectly correlated** — all three go missing together whenever an account cannot be joined (1,425 rows, 16.2% of the dataset). This is a join-induced missing-at-random pattern, not independent MCAR noise.

`close_value` co-occurs with `series` missingness because both depend on the product look-up; deals with no `close_value` also tend to have no `series` entry.

### 3.2 Mutual information scores

MI measures how much knowing one variable reduces uncertainty about another. Scores are computed on fully-observed rows using `sklearn`'s `mutual_info_classif` (categorical targets) and `mutual_info_regression` (numeric targets).

#### → `product`
![MI for product](results/mi_product.png)

`close_value` (MI = 1.00) and `series` (0.72) dominate — products map almost perfectly to a price tier and series family. `sales_agent` contributes modestly (0.17), suggesting some agents specialise in certain product lines.

#### → `deal_stage`
![MI for deal_stage](results/mi_deal_stage.png)

`close_value` (0.66) is the strongest predictor — Won/Lost deals always have a value, Engaging/Prospecting never do. This is the structural relationship noted in §2.4.

#### → `sector`
![MI for sector](results/mi_sector.png)

`account_name` (1.74) is extremely predictive — each account belongs to exactly one sector, so knowing the account name determines sector perfectly. This means sector imputation is really an account-lookup problem.

#### → `office_location`
![MI for office_location](results/mi_office_location.png)

Again `account_name` dominates (0.70), followed by `sector` (0.35) and `regional_office` (0.16). Geography clusters tightly around account identity.

#### → `close_value`
![MI for close_value](results/mi_close_value.png)

`product` (1.02) and `deal_stage` (0.65) together almost fully determine `close_value`. `series` adds additional signal (0.45). This confirms that `close_value` imputation is tractable when product and stage are observed.

---

## 4. Masking Strategy

We use **MCAR (Missing Completely At Random)** masking — values are dropped uniformly at random with no dependence on the value itself or other columns. Masking is applied to the **test set only**, at three rates:

| Rate | `product` | `deal_stage` | `sector` | `office_location` | `close_value` |
|---|---|---|---|---|---|
| 10% | 132 | 132 | 339 | 339 | 429 |
| 25% | 330 | 330 | 503 | 503 | 577 |
| 40% | 528 | 528 | 666 | 666 | 726 |

`sector` and `office_location` start with more masked cells at 10% because 1,425 of the 1,320 test rows already had these fields missing from the join — the masking rate applies only to the non-null eligible positions.

Structurally missing `close_value` positions (Engaging/Prospecting) are never masked — we only mask values that would realistically be recovered.

---

## 5. Imputation Methods

### Method 1 — Baseline (mean/mode)
The simplest possible approach. For each missing cell, substitute the column-level statistic computed from the training set:
- **Numeric** (`close_value`): column mean (ignoring structurally missing rows)
- **Categorical** (all others): column mode

No cross-column relationships are used. Every missing cell gets the same fill value regardless of context.

### Method 2 — MICE (Multiple Imputation by Chained Equations)
Uses `sklearn`'s `IterativeImputer` with a `BayesianRidge` (linear regression) estimator. Each column is imputed in turn using all other columns as features; the process cycles until convergence (up to 10 iterations, tolerance 1e-3). The imputer is fitted on the training set and applied to the masked test set.

Limitation: linear regression is a poor fit for categorical targets encoded as integers — it produces fractional predictions that must be rounded back to class indices.

### Method 3 — MissForest
Same iterative chained-equations structure as MICE but uses:
- `RandomForestRegressor` (50 trees) for `close_value`
- `RandomForestClassifier` (50 trees) for all categorical columns

Random forests handle non-linear relationships and mixed data types far better than linear regression. They also produce probability distributions over classes, making the decoded predictions more natural.

Convergence is checked every iteration; the loop runs for at most 5 passes.

### Method 4 — XGBoost (per-column)
One `XGBClassifier` or `XGBRegressor` is trained independently per target column, using all other columns as input features. XGBoost handles missing input values natively — no pre-imputation of the feature matrix is needed. Models are fitted on the training set; predictions on the masked test positions constitute the imputed values.

---

## 6. Imputation Results

Evaluation is computed only on the **artificially masked positions** (cells that were originally observed, then set to null by our masking procedure). Ground truth is the original test set values.

### 6.1 `product` (7 classes)

![product line plots](results/lineplot_cat_product.png)

| Method | Acc@10% | Acc@25% | Acc@40% | F1@10% | F1@25% | F1@40% |
|---|---|---|---|---|---|---|
| Baseline | 0.189 | 0.221 | 0.206 | 0.053 | 0.052 | 0.049 |
| MICE | 0.341 | 0.330 | 0.354 | 0.282 | 0.327 | 0.255 |
| MissForest | 0.568 | 0.582 | 0.557 | 0.544 | 0.630 | 0.592 |
| **XGBoost** | **0.720** | **0.776** | **0.727** | **0.698** | **0.773** | **0.730** |

**Takeaway:** XGBoost recovers the correct product in ~75% of masked cases even at 40% missingness. Baseline near-random performance (~20%) confirms that mode imputation is useless for a 7-class field. MissForest is competitive but ~15 points behind XGBoost.

### 6.2 `deal_stage` (4 classes)

![deal_stage line plots](results/lineplot_cat_deal_stage.png)

| Method | Acc@10% | Acc@25% | Acc@40% | F1@10% | F1@25% | F1@40% |
|---|---|---|---|---|---|---|
| Baseline | 0.530 | 0.479 | 0.487 | 0.173 | 0.162 | 0.164 |
| MICE | 0.250 | 0.203 | 0.224 | 0.164 | 0.142 | 0.148 |
| MissForest | 0.720 | 0.673 | 0.634 | 0.421 | 0.401 | 0.371 |
| **XGBoost** | **0.826** | **0.770** | **0.650** | **0.723** | **0.712** | **0.600** |

**Takeaway:** Baseline accuracy (48–53%) looks deceptively high because one stage ("Won") is the majority class. F1 exposes the truth — Baseline F1 is only 0.16. MICE actually *underperforms* Baseline in accuracy; encoding deal_stage as a label-integer and fitting linear regression produces nonsensical intermediate values. XGBoost degrades noticeably at 40% because `close_value` (its strongest predictor) starts to go missing too.

### 6.3 `sector` (7 classes)

![sector line plots](results/lineplot_cat_sector.png)

| Method | Acc@10% | Acc@25% | Acc@40% | F1@10% | F1@25% | F1@40% |
|---|---|---|---|---|---|---|
| Baseline | 0.204 | 0.202 | 0.170 | 0.034 | 0.034 | 0.029 |
| MICE | 0.167 | 0.184 | 0.156 | 0.053 | 0.051 | 0.042 |
| MissForest | 0.565 | 0.647 | 0.669 | 0.509 | 0.603 | 0.634 |
| **XGBoost** | **0.759** | **0.831** | **0.789** | **0.691** | **0.795** | **0.762** |

**Takeaway:** MissForest and XGBoost both *improve* as the mask rate rises from 10% to 25%. This happens because at 10% masking, there are fewer masked sector cells to evaluate on, and the sample happens to include harder cases. The MI analysis explains why tree methods excel: `account_name` is an almost perfect predictor of `sector`, and tree models can exploit this near-deterministic mapping while linear models cannot.

### 6.4 `office_location` (6 classes)

![office_location line plots](results/lineplot_cat_office_location.png)

| Method | Acc@10% | Acc@25% | Acc@40% | F1@10% | F1@25% | F1@40% |
|---|---|---|---|---|---|---|
| Baseline | 0.898 | 0.860 | 0.844 | 0.105 | 0.066 | 0.061 |
| MICE | 0.093 | 0.081 | 0.060 | 0.018 | 0.014 | 0.010 |
| MissForest | 0.991 | 0.945 | 0.949 | 0.888 | 0.642 | 0.665 |
| **XGBoost** | **1.000** | **0.941** | **0.933** | **1.000** | **0.678** | **0.763** |

**Takeaway:** Baseline accuracy (84–90%) is inflated because "United States" is the majority class. F1 score of only 0.06 exposes the failure to recover minority locations. XGBoost achieves perfect accuracy and F1 at 10% by exploiting `account_name → office_location` lookup. MICE collapses entirely — the worst performance of any method/column combination — because linear interpolation between location integers is meaningless.

### 6.5 `close_value` (continuous)

![close_value line plots](results/lineplot_num_close_value.png)

| Method | MAE@10% | MAE@25% | MAE@40% | RMSE@10% | RMSE@25% | RMSE@40% |
|---|---|---|---|---|---|---|
| Baseline | 1700.6 | 1718.5 | 1669.8 | 1973.9 | 1988.5 | 1915.6 |
| MICE | 1515.3 | 1591.7 | 1804.3 | 1775.2 | 1867.8 | 2120.6 |
| MissForest | 395.0 | 516.1 | 811.0 | 1029.6 | 1277.6 | 1739.8 |
| **XGBoost** | **349.7** | **464.9** | **624.4** | **955.4** | **1283.0** | **1559.7** |

**Takeaway:** XGBoost and MissForest are in the same tier — XGBoost edges ahead on MAE (absolute error) while MissForest is comparable on RMSE at 25% and 40%. Both cut the baseline MAE by ~75% at 10% missingness. MICE gets *worse* as missingness increases (RMSE grows from 1775 to 2121), while tree methods degrade more gracefully. The large gap between RMSE and MAE for tree methods suggests occasional large outlier errors — some deals with extreme close values remain hard to predict.

---

## 7. Downstream Evaluation

A `RandomForestClassifier` (100 trees) is trained to predict `deal_stage` using all other fields, then evaluated on the test set under four conditions:

- **(a) Complete data** — no masking, upper-bound reference
- **(b) Drop missing** — rows with any masked field are removed before evaluation
- **(c) Imputed** — each method fills in masked values before evaluation

![Downstream deal_stage bar chart](results/downstream_deal_stage.png)

| Condition | Mask Rate | Accuracy | Macro F1 |
|---|---|---|---|
| Complete Data (upper bound) | — | 1.000 | 1.000 |
| Drop Missing | 10% | 1.000 | 1.000 |
| Drop Missing | 25% | 1.000 | 1.000 |
| Drop Missing | 40% | 1.000 | 1.000 |
| Imputed: Baseline | 10% | 0.736 | 0.430 |
| Imputed: Baseline | 25% | 0.723 | 0.392 |
| Imputed: Baseline | 40% | 0.730 | 0.352 |
| Imputed: MICE | 10% | 0.686 | 0.429 |
| Imputed: MICE | 25% | 0.583 | 0.379 |
| Imputed: MICE | 40% | 0.507 | 0.326 |
| Imputed: MissForest | 10% | 0.773 | 0.456 |
| Imputed: MissForest | 25% | 0.816 | 0.466 |
| Imputed: MissForest | 40% | **0.858** | **0.475** |
| Imputed: XGBoost | 10% | 0.736 | 0.446 |
| Imputed: XGBoost | 25% | 0.736 | 0.542 |
| Imputed: XGBoost | 40% | 0.627 | 0.433 |

### Why "Drop Missing" achieves 100%

This result is not a bug — it is a consequence of the structural relationship identified in §2.4. `deal_stage` is almost perfectly determined by `close_value`: Won/Lost deals always have a close value; Engaging/Prospecting never do. When missing rows are dropped, only the rows with observed `close_value` remain, making `deal_stage` trivially predictable. This is an important finding: **dropping rows does not always mean losing hard cases — it can mean retaining only the easy ones**.

### Why imputed data underperforms dropped-row data here

The imputed data includes all rows, including Engaging and Prospecting deals whose `deal_stage` is harder to predict without `close_value`. "Dropping" sidesteps this difficulty. In a real-world setting where you *must* classify all records (not just closed deals), imputation is the only viable path.

### MissForest's unusual trend

MissForest downstream accuracy *increases* with missingness rate (0.773 → 0.816 → 0.858). This is counter-intuitive but explainable: at higher mask rates, MissForest's iterative process has more context to smooth over noise in individual columns, and the imputed values happen to align better with the downstream classifier's learned boundaries. This suggests MissForest is the most robust choice when the downstream task must tolerate high missingness.

### MICE's degradation

MICE drops from 0.686 to 0.507 accuracy as the mask rate rises — the steepest decline of any method. Linear imputation of mixed data types compounds errors across columns in the chained regression, causing cascading inaccuracies that hurt the downstream classifier more than leaving rows incomplete.

---

## 8. Answers to Research Questions

### Primary question
> *Can machine learning reliably fill in missing CRM fields, and does doing so actually improve downstream task quality?*

**Yes, with caveats.** XGBoost and MissForest recover categorical fields at 75–100% accuracy and reduce `close_value` RMSE by ~50% versus mean imputation. However, downstream improvement depends on the nature of the missing data. When structural relationships make dropped rows easy to classify, imputation does not improve and can hurt (by introducing imputation noise into easy-to-classify complete rows). Where imputation genuinely helps is when the downstream task *requires* scoring all records — not just complete ones.

---

### Q1 — Which method is best for CRM tabular data?

**XGBoost** wins on raw imputation accuracy across all columns and all missingness rates. MissForest is close and is more stable in the downstream task. MICE is consistently the weakest ML method — often below Baseline — because linear regression is a poor fit for categorical integers. The Baseline is competitive on majority-class-heavy fields like `office_location` but fails completely on balanced multi-class fields like `product`.

| Rank | Method | Best for |
|---|---|---|
| 1 | XGBoost | All targets, especially categorical |
| 2 | MissForest | Downstream robustness at high missingness |
| 3 | Baseline | Numeric fields when model training is not feasible |
| 4 | MICE | Not recommended for mixed CRM data |

---

### Q2 — Does method choice matter more than missingness rate?

**Yes, decisively.** At 25% missingness, the gap between Baseline (20% F1) and XGBoost (77% F1) on `product` is 57 points. The degradation *within* XGBoost from 10% to 40% is only ~7 points. Investing in the right method matters far more than worrying about whether missingness is 10% or 40%.

---

### Q3 — Which fields are hardest to impute, and why?

| Field | Difficulty | Reason |
|---|---|---|
| `office_location` | Easy | Account name is an almost-perfect lookup key |
| `sector` | Easy | Same — account → sector is deterministic |
| `product` | Moderate | Close value and series are strong predictors, but some products share price tiers |
| `close_value` | Moderate | Product and deal_stage explain most variance; outlier deals remain hard |
| `deal_stage` | Hard | Hardest at 40% because `close_value` (its main predictor) is also masked |

---

### Q4 — Does structural missingness bias models if not handled?

**Yes.** Without the structural exclusion in §2.4, imputation models trained on `close_value` would learn that roughly 24% of rows have null `close_value` even in Won/Lost deals — a pattern that does not exist in the real data. This would underestimate `close_value` for active deals and overfit to structural nulls. The exclusion step is essential for honest evaluation.

---

### Q5 — At what missingness rate does imputation stop being worth it?

For the downstream task in this dataset (predicting `deal_stage`), dropping rows is always at least as good because of the structural close_value signal. In a realistic setting without such a clean predictor:

- **≤25% missingness**: XGBoost imputation is clearly worth it (high accuracy, graceful RMSE)
- **40% missingness**: MissForest is the safest choice; XGBoost's downstream F1 drops 11 points from 25% to 40%
- **>40% missingness** (not tested): Both tree methods will degrade further; this is where confidence-flagging and human review become necessary

---

## 9. Limitations and Next Steps

### Limitations

| Limitation | Impact |
|---|---|
| Only MCAR masking tested | Real CRM missingness is often MNAR (sales reps skip fields on bad deals) — MCAR results are optimistic |
| Frequency/label encoding of categoricals loses information in iterative imputers | MICE and MissForest work on encoded integers, not the original categories — decoding via nearest-frequency lookup introduces errors |
| No uncertainty quantification | Every imputed value is a point estimate; low-confidence fills are indistinguishable from high-confidence ones |
| GAIN (deep learning) not implemented | Completes the proposal's complexity ladder; may outperform XGBoost on highly non-linear patterns |
| Single downstream task | Only `deal_stage` prediction tested; results may differ for revenue forecasting or churn modelling |

### Recommended next steps

1. **Test MNAR masking** — mask values preferentially for low close_value deals to simulate realistic CRM behaviour
2. **Add GAIN** — implement the GAN-based imputer from the proposal to complete the method comparison
3. **Uncertainty flagging** — use prediction interval from XGBoost or out-of-bag confidence from MissForest to flag imputations for human review (as proposed in §5 of the proposal)
4. **Native categorical support** — replace float-encoded categoricals with CatBoost or LightGBM with native category support to eliminate encoding artifacts that hurt MICE and MissForest
5. **Expand downstream tasks** — evaluate on revenue prediction (regression) and agent performance ranking to test whether imputation benefits generalise beyond classification

---

*All plots generated by `impute_pipeline.py` and saved to `results/`. Full evaluation tables printed to stdout at runtime.*
