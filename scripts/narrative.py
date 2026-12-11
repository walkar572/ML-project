"""Markdown narrative of the notebook (kept separate so numbers can be updated after execution)."""

NARRATIVE = {}

NARRATIVE['problem'] = r'''
## Problem formulation

**Business context.** A Portuguese retail bank runs direct-marketing phone campaigns to sell a **term deposit**. The course dataset
description states the **business goal** as *"maximize customer lifetime value through optimization of contact center/call center
costs"* and the **business objective** as *"predict the success of telemarketing calls for selling bank long-term deposits"*.
Every call costs agent time and can annoy the client; every would-be subscriber who is never called is lost revenue.
The task is therefore to **predict, before the call is made, whether a client will subscribe**, so the bank can decide whom to call
first and reach the same number of subscribers with fewer calls. The data contains no deposit amounts or client value, so the
lifetime-value part of the goal cannot be modelled directly; the project addresses the call-centre cost part (see the limitations).

| Question | Answer |
|---|---|
| **Target** | `y`: has the client subscribed to a term deposit? (`yes` -> 1, `no` -> 0) |
| **Type of ML problem** | Supervised **binary classification** on tabular data with a strongly **imbalanced** target (about 11% positives) |
| **Which errors matter** | A **false negative** (a would-be subscriber the model tells us to skip) costs more than a **false positive** (one unnecessary call): a deposit brings months of margin, a call costs a few minutes. False positives are not free, though: the call centre has limited capacity, so precision still matters. |
| **Primary metric** | **PR-AUC (average precision)** of the positive class |
| **Secondary metrics** | ROC-AUC; at the chosen decision threshold: recall, precision, F1, **F2** (recall weighted 2x precision), MCC and the confusion matrix |

**Why PR-AUC and not accuracy?** A model that always answers "no" is about 89% accurate and finds nobody, so accuracy is meaningless here.
The bank will use the model to **rank** clients and call the top of the list, so the metric should measure ranking quality of the rare
positive class without depending on a threshold. PR-AUC does exactly that and, unlike ROC-AUC, it is sensitive to false positives when
positives are rare. A random ranking scores PR-AUC = positive rate (about 0.11): this is the floor every model has to beat.

**Operating threshold.** After choosing the model, the probability threshold is chosen to maximise **F2** on out-of-fold training
predictions, because a missed subscriber is costlier than an extra call. The threshold can later be moved to match real call-centre capacity.

**Realistic setting: no `duration`.** `duration` (length of the call in seconds) is only known **after** the call, and a 0-second call
always means "no". The original UCI description of the dataset recommends discarding it if the intention is a realistic predictive model.
It is used only in EDA and in one experiment that measures how much it would inflate the scores (target leakage).

**Data source.** The data come from the *Bank Marketing* dataset of the UCI Machine Learning Repository (version
`bank-additional-full`: calls of a Portuguese bank from May 2008 to November 2010), introduced in S. Moro, P. Cortez and P. Rita,
"A Data-Driven Approach to Predict the Success of Bank Telemarketing", *Decision Support Systems* 62 (2014), 22-31,
doi:10.1016/j.dss.2014.03.001. The course file adds a `balance` column that is not part of that UCI version.
'''

NARRATIVE['quick_checks'] = r'''
**Quick-check observations**

* **41,188 rows x 22 columns**: 11 numeric features, 10 categorical features and the target `y`. This matches the course description
  (41,188 rows, 21 features, ordered by date).
* **One error in the course description:** `default` is described as "Has housing loan?", a copy of the `housing` row. In the original
  UCI description `default` means "has credit in default?", and it is interpreted that way here.
* **No `NaN` values**, but missing information is hidden behind the label **`'unknown'`** in 6 columns:
  `default` (8,597 rows = 20.9%), `education` (1,731), `housing` and `loan` (990 each), `job` (330), `marital` (80).
* **12 fully duplicated rows**: they will be removed.
* `default = 'yes'` occurs only **3 times**, so `default` is in practice a "no vs. unknown" flag.
* `pdays` is `999` for most clients: a **sentinel** for "never contacted before", not a real number of days.
* Heavy right tails: `balance` up to 33,562 (median 1,048), `campaign` up to 56 calls, `previous` up to 7, `duration` up to 4,918 s.
  `balance` is also negative for 175 clients (minimum -780): an overdraft, which is a valid value.
* Text labels are already consistent (lower case, no stray spaces). `month` has only 10 levels (no calls in January and February),
  and `education = 'illiterate'` is very rare (18 rows).
* The macro-economic features take only 10-26 distinct values each: they describe the **period** of the call, not the client.
'''

NARRATIVE['eda_target'] = r'''
**Class imbalance.** Only **11.3%** of clients subscribed (about 1 "yes" for every 8 "no"). Consequences for the whole project:
splits must be **stratified**; accuracy is not a valid metric; the minority class needs either class weights or an explicitly
tuned decision threshold (both are tested in the modeling section).
'''

NARRATIVE['eda_numeric'] = r'''
**Distributions and outliers**

* **`age`** is right-skewed (skewness 0.78). The "yes" density is clearly higher **below 25 and above 60**, lower in the middle:
  the effect is non-linear (U-shaped), which motivates an `age_group` feature. Ages up to 98 are real people (retirees) and are kept.
* **`balance`** is the most skewed feature (skewness 4.95, 6.4% IQR outliers, 99th percentile = 6,674, max = 33,562) and has
  a few negative values. The two class distributions almost coincide. Treatment: cap at the training 99th percentile, then a signed log.
* **`campaign`** is just as skewed (skewness 4.8, 5.8% IQR outliers, 99th percentile = 14, max = 56). Subscribers
  concentrate at 1-2 calls. Treatment: cap at the training 99th percentile, then `log1p`.
* **`previous`** is 0 for 86% of clients; subscribers have `previous >= 1` much more often.
* **Macro-economic features** are multi-modal because each value corresponds to a period. The "yes" mass sits at **low**
  `emp.var.rate`, `euribor3m` and `nr.employed`, i.e. in the period of low interest rates after 2008.
* **`duration`** has extreme values (max 4,918 s) but it is excluded from modelling anyway (see below).
'''

NARRATIVE['eda_categorical'] = r'''
**What the categorical features say**

* **`poutcome`** is the strongest categorical signal: clients whose previous campaign was a **success subscribe in 65.1%** of cases,
  vs. 8.8% for clients never contacted before (7x more).
* **`month`**: March, December, September and October convert at **44-51%**, but these months have few calls (182-718),
  while May has 13,769 calls and only 6.4% success. Busy months convert worse: this reflects campaign intensity and the economic
  period rather than real seasonality of the client.
* **`contact`**: cellular 14.7% vs. landline telephone 5.2%.
* **`job`**: students (31.4%) and retirees (25.2%) subscribe most, blue-collar workers least (6.9%): consistent with the U-shaped age effect.
* **`marital`**: single clients subscribe at 14.0% vs. 10.2% (married) and 10.3% (divorced). This largely repeats the age effect
  (median age of single clients is 32 vs. 41 for married), so the extra signal is small. The `'unknown'` level has only 80 rows.
* **`education`**: university degree 13.7% vs. basic.9y 7.8%; the `'unknown'` level converts at 14.5%, above average.
* **`default`**: `'no'` 12.9% vs. `'unknown'` 5.2%: here `'unknown'` is informative (possibly clients hiding a problem).
* **`day_of_week`, `housing`, `loan`**: rates differ by only 1-2 percentage points, so they carry little signal.

Weak-looking features (`marital`, `day_of_week`, `housing`, `loan`) are **not dropped by hand** at this stage: a small difference
in the raw rate does not prove that a feature is useless in combination with others. Their contribution is measured on the test set
with permutation importance (Interpretation section). `marital`, `housing` and `loan` are not among the top 10 there, while
`day_of_week` ranks 8th for the final model, probably because together with `month` and the macro features it helps to place the
call in time.
'''

NARRATIVE['eda_bivariate'] = r'''
**Numeric features vs. the target**

* **Economic context separates the classes most**: median `euribor3m` is **1.27** for subscribers vs. **4.86** for non-subscribers,
  `nr.employed` 5,099 vs. 5,196, `emp.var.rate` -1.8 vs. +1.1.
* **`campaign`**: subscribers needed fewer calls (mean 2.05 vs. 2.63); long series of calls rarely convert.
* **`previous`**: mean 0.49 for subscribers vs. 0.13: earlier contact helps.
* **`age`**: the medians are almost equal (37 vs. 38), but subscribers have a wider spread: the age effect lives in the tails, not in the centre.
* **`balance`**: medians 1,095 (yes) vs. 1,046 (no): practically no difference.
'''

NARRATIVE['eda_balance'] = r'''
**`balance` carries almost no signal on its own.**

* ROC-AUC of `balance` alone is **0.512** (0.5 = random) and its correlation with the target is 0.03. The subscription rate is
  between 9.9% and 12.9% in every balance decile and jumps up and down between neighbouring deciles, with no clear trend
  (the highest rate, 12.9%, is in the top decile).
* `balance` is mostly a function of **age and job**: correlation with age 0.23; retirees have by far the highest median balance
  (about 2,100), students and service workers the lowest (about 800). Most of what it says about a client is therefore already in
  `age` and `job`.
* 175 clients (0.4%) have a negative balance (overdraft, down to -780): a valid value, so it is kept.
* The column has only 2,123 distinct values and many exact repeats (1,288 occurs 311 times; the same 22,637 appears for several
  self-employed clients). This pattern suggests the column was added to the file by matching on other attributes rather than
  recorded per client, which would explain why it adds little information.

**Decision:** keep `balance` (it may still help in interactions), cap it at the training 99th percentile and use a signed log
transform `sign(x) * log1p(|x|)` so that the long tail and the negative values do not dominate the linear model.
'''

NARRATIVE['eda_duration'] = r'''
**`duration` is target leakage.** On its own it reaches ROC-AUC = 0.818: calls shorter than 60 s almost never end in a subscription
(0.02%), calls longer than 10 minutes do in 48.6% of cases, and all 0-second calls are "no". The problem is that the duration is only
known **after** the call, when the outcome is known too. A model that uses it cannot be used to decide whom to call, so it is
excluded from all models. Experiment 1 in the modeling section measures how much it would inflate the scores.
'''

NARRATIVE['eda_pdays'] = r'''
**`pdays = 999` is a sentinel.** 96.3% of clients have never been contacted before; for the rest, the last contact was 0-27 days ago.
Previously contacted clients subscribe in **63.8%** of cases vs. 9.3% for the others. The crosstab shows that `pdays < 999` almost
coincides with `poutcome = success`. Treating 999 as "999 days" would be meaningless for a linear model, so `pdays` is replaced by a
binary `prev_contacted` flag in feature engineering.
'''

NARRATIVE['eda_corr'] = r'''
**Correlation insights**

* **Strong multicollinearity in the macro block**: `euribor3m`-`emp.var.rate` 0.97, `euribor3m`-`nr.employed` 0.95,
  `emp.var.rate`-`nr.employed` 0.91, `emp.var.rate`-`cons.price.idx` 0.78. They describe the same economic cycle.
  Tree models are not harmed by this; Logistic Regression is regularised, but its individual coefficients for these features will
  not be interpretable on their own.
* **Linear correlation with the target**: `duration` 0.41 (leakage), `nr.employed` -0.35, `pdays` -0.32, `euribor3m` -0.31,
  `emp.var.rate` -0.30, `previous` 0.23. Client age is almost uncorrelated linearly (0.03), but this is because its effect is U-shaped.
* `previous` and `pdays` are correlated (-0.59): both describe contact history.
* `balance` is almost uncorrelated with every other feature (|r| < 0.06) except `age` (0.23), and with the target (0.03).
* Pearson correlation only captures linear effects of numeric features; the categorical effects are shown in the bar charts above.
'''

NARRATIVE['eda_time'] = r'''
**The data has a time dimension.** The file is stored in call order (May 2008 - November 2010). For the first ~24,000 calls
(Euribor around 5%) the subscription rate is only 2-8%. After Euribor collapses (around row 27,700, the 2008-2009 financial crisis)
the bank made far fewer calls, and the rate jumps to 20-50%.

Two consequences:
1. The macro-economic features work partly as a **time stamp**: they tell the model in which period (and at which call volume) the
   call was made. Their importance in the models should be read with this in mind.
2. A random stratified split mixes all periods, so the test set looks like the training set. Predicting a **future** campaign under new
   economic conditions would be harder; a time-based split is discussed as a limitation.
'''

NARRATIVE['eda_summary'] = r'''
### EDA summary

| Finding | Decision |
|---|---|
| 11.3% positives (1:8) | stratified split and CV, PR-AUC as main metric, class weights / threshold tuning |
| `duration` is only known after the call (ROC-AUC 0.82 alone) | **excluded** from all models (target leakage) |
| `pdays = 999` is a sentinel; contacted clients convert at 64% | replaced by a binary `prev_contacted` flag |
| `poutcome = success` converts at 65% | kept as one-hot categorical |
| `campaign` heavily skewed (max 56, p99 = 14) | capped at the training 99th percentile + `log1p` |
| `balance` heavily skewed (max 33,562, p99 = 6,674), some negative values, almost no signal alone (ROC-AUC 0.51) | capped at the training 99th percentile + signed log; kept as a weak feature |
| U-shaped age effect (students, retirees) | add `age_group` |
| `'unknown'` levels behave differently from known ones | keep `'unknown'` as its own category |
| Macro features: highly collinear, act as a time proxy | keep (trees + regularised LR), interpret carefully |
| 12 duplicate rows | removed |
'''

NARRATIVE['cleaning_plan'] = r'''
**Plan.** Cleaning is split into two parts, depending on whether a step learns anything from the data:

1. **Stateless, row-level cleaning** (safe before the split, because no statistic is computed from the data):
   normalise text labels, turn placeholder tokens into `NaN`, coerce numbers stored as text, replace impossible values,
   encode the target, drop exact duplicates.
2. **Steps that learn from the data** (imputation values, outlier caps, scaling, one-hot categories) are put **inside an
   sklearn/imblearn pipeline** and are therefore fitted on the training data only, separately in every CV fold.
'''

NARRATIVE['cleaning_results'] = r'''
**Cleaning results.** 12 duplicate rows were removed (41,188 -> 41,176). This version of the file contains no `NaN` values, no
placeholder tokens, no numbers stored as text and no impossible values, so these steps changed nothing; they are kept because they make
the pipeline robust to a messier export of the same data.

**Missing values (`'unknown'`).** The `'unknown'` levels are kept as a separate category instead of being imputed with the most frequent
value: the subscription rate of `'unknown'` differs from the known levels (`default`: 5.2% vs. 12.9%; `marital`: 15.0% vs. 11.3%;
`education`: 14.5% vs. 11.1%), so replacing them with the mode would destroy information. The pipelines still contain median/mode
imputers, fitted on training folds only, for any real `NaN` that may appear in new data.

**Outliers.** Extreme but plausible values are kept (age up to 98, balance up to 33,562; negative balances are overdrafts, not errors).
Only `campaign` and `balance` are capped, inside the pipeline (see below).
'''

NARRATIVE['split'] = r'''
The data is split **before** feature engineering and preprocessing are fitted: 80% train / 20% test, **stratified** by the target
so both parts keep the 11% positive rate. The test set is used **once**, at the very end. All model selection, tuning and threshold
choice happen with cross-validation inside the training set.
'''

NARRATIVE['feature_engineering'] = r'''
| Step | What | Why |
|---|---|---|
| Drop `duration` | removed from the feature list | known only after the call (target leakage) |
| `prev_contacted` | 1 if `pdays != 999`, else 0 | `999` is a sentinel ("never contacted"), not a number of days. Raw `pdays` is then dropped: it is 999 for ~96% of rows and the rest is captured by `prev_contacted`, `previous` and `poutcome`. |
| Clip `campaign` | capped at the **training** 99th percentile (`QuantileClipper`) | a handful of clients were called 30-56 times; the cap stops these points from dominating linear models |
| `campaign_log` | `log1p(campaign)` | strong right skew; the effect of each extra call fades |
| Clip `balance` + `balance_log` | capped at the **training** 99th percentile, then `sign(x) * log1p(abs(x))` | very long right tail (up to 33,562) and negative values (overdraft); the signed log compresses the tail and keeps the sign |
| `age_group` | `17-25`, `26-35`, `36-45`, `46-60`, `61+` | the subscription rate is U-shaped in age (students and retirees), which a linear model cannot learn from raw age |
| `'unknown'` levels | kept as their own category | `'unknown'` behaves differently from the known levels (e.g. `default = unknown`), so it carries information |
| Remaining `NaN` | median (numeric) / most frequent (categorical) imputation, fitted in the pipeline | robust to skew; learned on training folds only |
| Categorical encoding | **one-hot** (`handle_unknown='ignore'`) | all categoricals are nominal with few levels; target encoding is not needed and would add leakage risk |
| Scaling | `StandardScaler` on numeric features | needed for regularised Logistic Regression; harmless for tree models, so the same pipeline is used for all models |

Macro-economic features (`emp.var.rate`, `euribor3m`, `nr.employed`, ...) are strongly correlated with each other. They are kept:
tree models are not affected by collinearity, and Logistic Regression is L2-regularised (its `C` is tuned).
'''

NARRATIVE['leakage_prevention'] = r'''
**How data leakage is prevented**

* `duration` is excluded from all models (it is only known after the outcome).
* The train/test split happens before any statistic is learned; the test set is touched only in the final evaluation.
* Clipping caps, imputation values, scaler parameters and one-hot categories are learned **inside the pipeline**, so in
  cross-validation they are re-fitted on the training folds only.
* SMOTE (tested in Experiment 3) sits inside the `imblearn` pipeline, so synthetic samples are generated from training folds
  only and never appear in validation folds.
* The decision threshold is chosen on out-of-fold training predictions, not on the test set.
'''

NARRATIVE['evaluation_protocol'] = r'''
**Evaluation protocol**

* **5-fold stratified cross-validation** on the training set with one fixed `StratifiedKFold` object, so **every model is evaluated on
  exactly the same folds** with the same preprocessing pipeline: a fair comparison.
* Hyperparameter searches use a 3-fold CV to keep the runtime reasonable; the winners are then re-evaluated on the common 5 folds.
* **Model selection uses PR-AUC.** Precision, recall and F1 in the tables are computed at the default 0.5 threshold and are shown
  only for information: they change with the threshold and with class weighting, so they are not comparable across models.
* Baseline: `DummyClassifier(strategy='prior')` predicts the positive rate for everyone. It has PR-AUC = positive rate and ROC-AUC = 0.5.
'''

NARRATIVE['leakage_result'] = r'''
**Result.** Adding `duration` lifts the same Logistic Regression from PR-AUC **0.446 to 0.590** and ROC-AUC from **0.790 to 0.937**.
This gain cannot be used: the length of a call is only known after the call, when the answer is already known (a very short call
almost always means "no"). A model that needs `duration` cannot rank clients *before* calling them. All models below are therefore
trained **without** `duration`. Their scores are lower than the ones often quoted for this dataset, but they are realistic.
'''

NARRATIVE['base_results'] = r'''
**Results (untuned models, 5-fold CV, same folds and pipeline).**

| Model | PR-AUC | ROC-AUC |
|---|---|---|
| Baseline (prior) | 0.113 | 0.500 |
| Logistic Regression | **0.446 +- 0.013** | 0.790 |
| Random Forest | 0.413 +- 0.011 | 0.776 |
| XGBoost | 0.428 +- 0.012 | 0.771 |

* All three families beat the baseline by a wide margin: PR-AUC is about **4x the positive rate**, so the features carry a real
  signal even without `duration`.
* With default settings the simple **Logistic Regression is the best**. Much of the signal is monotone (lower `euribor3m` /
  `nr.employed` -> more subscriptions, previous success -> more subscriptions), which a linear model captures directly.
* The default Random Forest grows trees to full depth: leaves with one or two clients give noisy, over-confident probabilities, and
  the ranking suffers. Default XGBoost (learning rate 0.1, depth 6) also fits some noise. Both should gain from regularisation,
  which is what tuning has to provide.
* Precision and recall at 0.5 differ a lot (Random Forest: precision 0.563 / recall 0.267; Logistic Regression: 0.354 / 0.623).
  This reflects where each model's probabilities fall relative to 0.5, not how well it ranks clients, so these columns are not
  used to pick a model.
'''

NARRATIVE['imbalance_result'] = r'''
**Result.** The three strategies give practically the same PR-AUC (0.450 / 0.446 / 0.443) and ROC-AUC (0.787-0.790); the
differences are smaller than one standard deviation across folds. Re-weighting and SMOTE do **not** make the model rank clients
better. They only shift the predicted probabilities upwards, which moves the precision/recall trade-off at the fixed 0.5 threshold
(recall 0.23 without re-weighting vs. 0.62 with `class_weight='balanced'`). The same effect is obtained more simply by **choosing
the decision threshold**, which is done below. SMOTE adds runtime and synthetic points without any gain, so it is not used further.
Class weighting stays in the hyperparameter searches (`class_weight` for LR and RF, `scale_pos_weight` for XGBoost), so the data decides.
'''

NARRATIVE['fe_ablation'] = r'''
**Result: the engineered features do not improve the score.**

| Pipeline | Logistic Regression PR-AUC | XGBoost PR-AUC |
|---|---|---|
| raw columns only | 0.447 | 0.430 |
| + `prev_contacted` (replaces `pdays`) | 0.447 | 0.434 |
| + clipping and log transforms | 0.446 | 0.430 |
| + `age_group` (= final pipeline) | 0.446 | 0.428 |

All differences are far below the fold-to-fold standard deviation (0.009-0.014). The reason is that each engineered feature repeats
information that the models already get from other columns:
* **`prev_contacted`**: `poutcome = success` occurs only when `pdays < 999` (see the crosstab in the EDA), and the standardised raw
  `pdays` already splits into two clusters (999 vs. 0-27), so even the linear model effectively sees a binary flag.
* **Clipping and log of `campaign` and `balance`**: both features are weak (correlation with the target -0.07 and 0.03), so the shape
  of their distribution hardly matters; tree models are insensitive to monotone transforms anyway.
* **`age_group`**: the U-shaped age effect is already captured by the one-hot `job` levels `student` and `retired`.

**Decision.** The engineered features are kept because they make the model easier to read (`prev_contacted` is a clear yes/no feature
in SHAP instead of a distance from the code 999) and safer on new data (capped values cannot dominate the linear model), not because
they improve accuracy. In this project the gains come from hyperparameter tuning and from the choice of the decision threshold. This
agrees with the error analysis below: the missing signal is information that is not in the data at all.
'''

NARRATIVE['tuning_plan'] = r'''
All three model families are tuned, each with PR-AUC as the objective and the full pipeline inside the search
(so preprocessing is re-fitted in every fold):

* **Logistic Regression**: grid search over the regularisation strength `C` and the class weighting (10 candidates).
* **Random Forest**: random search (10 candidates) over tree depth, leaf size, number of features per split, number of trees and class weighting.
* **XGBoost**: random search (20 candidates) over the learning rate, number of trees, depth, minimum child weight, row/column
  subsampling, `gamma`, L2 regularisation and `scale_pos_weight`.
'''

NARRATIVE['tuning_params'] = r'''
**Chosen hyperparameters and why they make sense**

| Model | Best hyperparameters (3-fold CV PR-AUC) | Interpretation |
|---|---|---|
| Logistic Regression | `C = 1`, `class_weight = None` (0.448) | Moderate L2 regularisation is enough: 68 columns for 33k rows, so the linear model has little room to overfit. No re-weighting, in line with Experiment 3. |
| Random Forest | `max_depth = 12`, `min_samples_leaf = 10`, `max_features = 'sqrt'`, `n_estimators = 200`, `class_weight = 'balanced_subsample'` (0.464) | Limited depth and at least 10 clients per leaf make each tree average over groups of clients instead of memorising single ones, which gives smoother probabilities and a better ranking. `max_features = 'sqrt'` decorrelates the trees, which matters here because the strongest features (the macro indicators) are almost copies of each other. |
| XGBoost | `max_depth = 5`, `learning_rate = 0.077`, `n_estimators = 184`, `min_child_weight = 29`, `subsample = 0.87`, `colsample_bytree = 0.54`, `gamma = 1.2`, `reg_lambda = 12.4`, `scale_pos_weight = 2.8` (0.463) | Shallow trees and strong regularisation: a large minimum child weight, column subsampling, `gamma` and a large L2 penalty. With only ~3,700 positives in the training set, the model must not follow small groups of clients. |

**The XGBoost optimum is flat.** The five best candidates all score 0.463 (+-0.006-0.010), although they look different: depth 4-7,
learning rate 0.013-0.077, 184-621 trees and `scale_pos_weight` of 1, 2.8 and 7.9. What they share is **regularisation**
(`min_child_weight` of 7 or more, `gamma` > 0.5, row subsampling). `scale_pos_weight` takes all three values among the top five, which
confirms Experiment 3: class re-weighting does not change the ranking; the imbalance is handled by the threshold. The training scores of
the top candidates (0.51-0.63) are well above the validation score, so the more regularised candidates are preferable.
'''

NARRATIVE['tuned_comparison'] = r'''
**Tuned vs. untuned (5-fold CV, same folds).**

| Model | Untuned PR-AUC | Tuned PR-AUC | Gain | Tuned ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.446 | 0.450 | +0.005 | 0.789 |
| Random Forest | 0.413 | 0.467 | **+0.054** | 0.799 |
| XGBoost | 0.428 | **0.467** | +0.039 | 0.798 |

* Tuning helps the tree models a lot and Logistic Regression only a little: its defaults were already close to optimal, while the
  trees were clearly under-regularised.
* After tuning, **XGBoost (0.4670) and Random Forest (0.4667) are tied**: the difference (0.0003) is far below the fold-to-fold
  standard deviation (0.017). Both beat Logistic Regression by ~0.017: they model non-linear effects (thresholds in the macro
  indicators, the U-shaped age effect) and interactions that a linear model would need to be given explicitly.

**Model-selection rule (fixed before the test set is used).** Picking simply the highest mean would turn a 0.0003 difference into
a coin flip: when the notebook was run with a newer scikit-learn version, the forest came out ahead by 0.001 instead. The rule
used is therefore the **one-standard-error rule**: models whose CV PR-AUC is within one standard error (fold std / sqrt(5) = 0.008)
of the best one are treated as tied, and among them the model that is **cheapest to train** is chosen. Random Forest and XGBoost are
tied; Logistic Regression is 0.017 below the best, outside the band. **XGBoost** is chosen: it trains several times faster
(see the fit times printed below), because it uses 184 shallow trees (depth 5) instead of 200 trees of depth 12. The choice is made
on the CV folds only, **not on the test set**.
'''

NARRATIVE['threshold_intro'] = r'''
The model outputs a probability; the bank needs a yes/no decision. The threshold is chosen on **out-of-fold** predictions of the
training set (`cross_val_predict`), so the test set stays untouched. The criterion is **F2**, which weights recall twice as much as
precision, in line with the cost asymmetry described in the problem formulation.
'''

NARRATIVE['test_results'] = r'''
**Test-set results (tuned XGBoost, threshold 0.29; the test set is used only here).**

* **PR-AUC 0.489** and **ROC-AUC 0.809**, in line with the CV estimate (0.467): model selection did not overfit the validation folds.
* At the chosen threshold the model flags 1,484 of the 8,236 test clients (18.0%). 596 of them subscribe (**precision 0.402**,
  3.6x the 11.3% base rate), and these 596 are **64.2% of all 928 subscribers (recall)**. 332 subscribers are missed (false
  negatives) and 888 calls are made in vain (false positives).
* The threshold (0.29) is well below 0.5 because F2 values recall twice as much as precision. The out-of-fold F2 curve is almost flat
  between about 0.2 and 0.4, so the exact value is not critical.
* Accuracy (0.852) is shown only for completeness: a model that says "no" to everyone would score 0.887, which is exactly why
  accuracy is not used.
* The confusion matrix shows the intended trade-off: more false positives (cheap: one unnecessary call) in exchange for fewer false
  negatives (expensive: a lost deposit).
* On the same test set the Random Forest scores 0.483 and Logistic Regression 0.453. The test set confirms the CV ranking (both
  ensembles clearly above the linear model), while the 0.006 gap between the two ensembles is below the seed-to-seed noise
  (+-0.013, see below).
'''

NARRATIVE['gains'] = r'''
**Cumulative gains.** If the bank calls clients in the order of the model's score:

| Share of clients called | Share of all subscribers reached | Lift |
|---|---|---|
| 10% | 46.8% | 4.7x |
| 20% | 66.5% | 3.3x |
| 30% | 74.0% | 2.5x |
| 50% | 84.1% | 1.7x |

Calling only the top 20% of the list reaches two thirds of all subscribers: **80% fewer calls for 66.5% of the result**.
The curve flattens after ~30%: the remaining subscribers look like non-subscribers in all available features (see the error
analysis), so the last subscribers are very expensive to find. This view lets the business choose the calling volume from its
budget instead of a fixed threshold.
'''

NARRATIVE['learning_curve'] = r'''
**Learning curve.** The training score falls (0.61 -> 0.54) and the validation score rises (0.40 -> 0.47) as more rows are added:
the two curves converge, which is the expected behaviour of a model with some variance. The remaining gap (0.078) is moderate thanks
to the strong regularisation of the boosted trees, and the validation curve is almost flat at the right end.
More data of the same kind would help only a little; new information about the clients would matter more than more rows.
'''

NARRATIVE['seeds'] = r'''
**Stability.** Repeating the whole procedure with 5 different seeds (a new random train/test split and a new model seed each time)
gives test **PR-AUC 0.472 +- 0.013** (range 0.4609-0.4885) and ROC-AUC 0.799 +- 0.007. The result does not depend on a lucky split.
The spread also shows how far a single-split comparison can be trusted: differences between models below ~0.01-0.02 PR-AUC are noise.
With a fixed `SEED = 42` the run is fully deterministic: re-fitting gives identical predictions.
'''

NARRATIVE['shap_global'] = r'''
**Global SHAP interpretation (tuned XGBoost, 1,000 test clients).** For XGBoost, SHAP values are in **log-odds** units (+1 log-odds
multiplies the odds of subscribing by about 2.7). The base value is -1.04 log-odds (about 0.26 as a probability) rather than the
0.11 base rate, because `scale_pos_weight = 2.8` shifts the scores upwards.

* **The economic context dominates.** `nr.employed` (mean |SHAP| 0.30), `emp.var.rate` (0.25), `euribor3m` (0.17) and `cons.conf.idx`
  (0.16) are the top four. Low `nr.employed` (the period of falling employment and low interest rates after 2008) pushes the prediction
  up by +0.5 to +1.1 log-odds; high values push it down. As the EDA showed, these features largely describe *when* the call was made.
* **Channel:** `contact = cellular` raises the score and landline calls lower it (about 0.10 for each of the two columns).
* **History with the bank:** `prev_contacted = 1` (+0.5 to +0.85) and `poutcome = success` (+0.4 to +0.7) are strong positive signals;
  `poutcome = failure` is negative.
* **Campaign intensity:** a high `campaign_log` (many calls already made in this campaign) lowers the score, down to -1.0 log-odds.
* **Client attributes:** `balance_log` (0.06), `age` and `day_of_week = wed` appear lower in the list, with small effects.
* All other 57 columns together have a mean |SHAP| of 0.66, about twice the top feature: many small effects add up.

**Do the importance methods agree?** Yes on the top group: the macro indicators, the contact channel and the previous campaign come first
in Random Forest importance, XGBoost gain, permutation importance and SHAP. The differences are informative:
* **`balance` shows why one method is not enough.** The methods disagree on it: 9th by Random Forest impurity and 9th by mean |SHAP|,
  but not in the XGBoost gain top 15, and only 11th of 20 columns by permutation importance on the test set (a drop of 0.005 PR-AUC,
  a tenth of `nr.employed`). Impurity importance and SHAP describe how much the model *uses* a feature; continuous features with many
  distinct values offer many possible split points and get used for fine splits that only partly generalise. Permutation importance
  measures the real gain on unseen data, and that gain is small. This agrees with the EDA (ROC-AUC of `balance` alone 0.51).
* `pdays` ranks 5th by permutation importance because the permutation is done on the original columns: shuffling `pdays` also
  scrambles the `prev_contacted` flag that the pipeline derives from it.
* XGBoost gain concentrates on a few features (`nr.employed`, `prev_contacted`, `poutcome = success`, `month = sep`), while the forest
  spreads importance across the correlated macro indicators, because `max_features = 'sqrt'` forces different trees to use different
  copies of the same information.
* The Logistic Regression coefficients of the macro indicators have opposite signs (`emp.var.rate` -2.1, `cons.price.idx` +1.1,
  `nr.employed` +0.4) because these features are almost collinear: they can only be read together, not one by one.
'''

NARRATIVE['shap_local'] = r'''
**Two individual clients.** (base value -1.04 log-odds; each bar is the change in the model's log-odds)

* **Confident true positive (probability 0.953, log-odds +3.0):** an 83-year-old housemaid, called on a mobile phone in July,
  previous campaign successful, low Euribor (0.797) and low employment (4,991.6). The low `nr.employed` (+1.08), the earlier contact
  (`prev_contacted`, +0.66), low Euribor (+0.53), the previous success (+0.51), the negative `emp.var.rate` (+0.33) and the client's
  age (+0.22) add the most: all main factors point the same way. The balance (1,524) adds a little (+0.15).
* **Missed subscriber (false negative, probability 0.038, log-odds -3.2):** a 52-year-old services worker with a balance of 2,
  called on a landline in May during the high-rate period (Euribor 4.858, `nr.employed` 5,191), never contacted before, with 5 contacts
  in this campaign (including this call). Every main feature pushes the score down: the number of contacts (`campaign_log`, -0.35),
  high employment (-0.28), positive `emp.var.rate` (-0.28), the near-zero balance (-0.21), the landline (-0.19 and -0.17 for the two
  `contact` columns) and the consumer-confidence index of that period (-0.16). Based on what is known before the call, this client looks like a typical
  non-subscriber; the model cannot know that the conversation would go well.
'''

NARRATIVE['error_analysis'] = r'''
**Where does the model fail?** (test set, threshold 0.29)

* **Clients with history are easy, new clients are hard.** For the 308 clients contacted in a previous campaign recall is 1.00
  (98.7% of them are flagged, precision 0.62). For the 7,928 never-contacted clients recall drops to 0.55 at precision 0.35: all
  missed subscribers come from this "cold" segment, where the model has no client history.
* **Landline vs. mobile:** recall is 0.71 for mobile phones but only 0.35 for landlines; the model learned that landline calls rarely
  succeed and flags only 5.5% of them.
* **Age:** the model flags 98.8% of clients aged 61+ and 46% of those aged 17-25 (recall 1.00 and 0.90), but only 10.2% of the 36-45
  group (recall 0.54, precision 0.48). Middle-aged clients are the hardest segment.
* **Profile of the missed subscribers (332 FN vs. 596 TP):** none of them had been contacted before (0% vs. 31% of the TPs),
  fewer were called on a mobile (68% vs. 90%), and most were called in the high-rate period (median Euribor 4.86 vs. 0.88;
  `nr.employed` 5,196 vs. 5,018). They look exactly like typical non-subscribers. The clearest difference is the call itself: their
  median call lasted **about 790 s vs. 305 s** for the TPs (`duration`, shown here only for analysis and not used by the model). These
  clients were persuaded *during* a long conversation, which cannot be predicted beforehand.
* **Consequence:** the remaining errors are mainly a limit of the available data, not of the algorithm. Reducing them needs new pre-call
  information about the client rather than a more complex model.
'''

NARRATIVE['feature_importance_analysis'] = r'''
## Feature importance analysis

Summary of all interpretation methods above (XGBoost gain / Random Forest impurity importance, Logistic Regression coefficients,
permutation importance and SHAP of the final XGBoost model):

| Feature group | Importance | Effect on subscription |
|---|---|---|
| Economic context (`nr.employed`, `euribor3m`, `emp.var.rate`, `cons.price.idx`, `cons.conf.idx`) | highest in every method | low employment and low interest rates -> much higher probability |
| Contact channel (`contact`) | high (SHAP, permutation) | mobile phone > landline |
| Previous campaign (`prev_contacted`, `poutcome`, `pdays`) | high (XGBoost gain, SHAP, permutation) | previous success -> very high probability; previous failure -> lower |
| Calendar (`month`, `day_of_week`) | medium; `month` is used a lot by XGBoost (gain) but adds little in permutation importance because it overlaps with the macro features; `day_of_week` ranks 8th by permutation | May (and Mondays) are the weakest |
| Campaign intensity (`campaign_log`) | medium (8th by SHAP, 9th by permutation) | many calls in the current campaign -> lower probability |
| `age` / `age_group` | small | older clients (and students) more likely |
| `job`, `education`, `marital`, `housing`, `loan`, `default` | small | `default = unknown` negative |
| `balance` (`balance_log`) | **small**: 9th by forest impurity and SHAP, 11th by permutation (0.005), not in the XGBoost gain top 15 | weak, no clear direction |

**What this means.** The model mostly predicts *when* and *how* a call is made (economic period, channel, relationship history) and much
less *who* the client is. This is useful for prioritising calls within a campaign, but it also means that the model depends on the
economic situation of 2008-2010: if conditions change, it has to be re-validated and retrained. The `balance` case also shows why
importances should be checked with more than one method: impurity importance and SHAP rank it higher than its real gain on unseen
data, which only permutation importance measures.
'''

NARRATIVE['takeaways'] = r'''
**1. Insights from EDA, modeling and feature importance**

* Only 11.3% of clients subscribe, so accuracy is useless; PR-AUC, precision/recall and a business-driven threshold are the right tools.
* `duration` is the strongest predictor but it is target leakage: with it, PR-AUC jumps from 0.446 to 0.590. A model that is used
  *before* the call has to work without it.
* Subscription depends most on **the economic period** (low Euribor and employment -> more "yes"), **the contact channel** (mobile) and
  **the relationship history** (a previous success). Socio-demographic features matter much less.
* The client's **`balance` has only a small effect** (ROC-AUC 0.51 alone; 11th of 20 columns by permutation importance, a tenth of
  `nr.employed`); it is largely explained by age and job and looks like it was added to the file by matching rather than recorded
  per client.
* The file is ordered in time and the macro features act as a clock: this is the main caveat for generalisation (see the limitations).
* The remaining errors are clients who look like non-subscribers before the call and are persuaded during a long conversation.
* **For the business goal (lower call-centre costs):** calling clients in the order of the model's score reaches 66.5% of all
  subscribers with 20% of the calls and 84.1% with half of the calls, so the calling volume can be set from the call-centre budget.

**2. Feature engineering applied and why**

* `duration` removed (target leakage).
* `pdays` replaced by the binary `prev_contacted` (999 is a sentinel, not a number of days).
* `campaign` capped at the training 99th percentile and log-transformed (strong right skew, values up to 56).
* `balance` capped at the training 99th percentile and transformed with a signed log (long right tail, negative overdraft values).
* `age_group` bins added (U-shaped age effect that a linear model cannot learn from raw age).
* `'unknown'` kept as its own category (its subscription rate differs from the known levels).
* One-hot encoding, median/mode imputation and scaling, all fitted inside the pipeline on training folds only, to avoid leakage.
* **Effect, measured in Experiment 4:** none on the score (Logistic Regression 0.447 -> 0.446, XGBoost 0.430 -> 0.428 PR-AUC), because the
  same information is already present in other columns (`poutcome`, `job`). The features are kept for interpretability and robustness.

**3. Which model performed best, and why**

The tuned **XGBoost** was selected (CV PR-AUC 0.467, test PR-AUC 0.489, ROC-AUC 0.809). The tuned Random Forest is statistically
tied (CV 0.4667 vs. 0.4670, test 0.483): the gaps are far below the seed-to-seed noise. Both beat Logistic Regression (CV 0.450)
because they capture non-linear effects and interactions (thresholds in the macro indicators, the age U-shape) without hand-made
features, and they are not hurt by the collinear macro block. XGBoost was preferred by the rule fixed in advance (one-standard-error
rule: among the tied models, the cheapest to train). At the F2 threshold of 0.29 it finds **64.2% of the subscribers while calling
18.0% of the clients** (precision 0.40, 3.6x the base rate); calling the top 20% of the ranked list reaches 66.5% of all subscribers.

**4. Which hyperparameters outperformed the rest, and why**

* **Regularisation was the key for the tree models.** The Random Forest gained +0.054 PR-AUC from limiting depth (12) and leaf size (10),
  with `max_features = 'sqrt'` to decorrelate trees built on almost identical macro features. For XGBoost, the best candidates differ
  in depth, learning rate and number of trees, but all of them are strongly regularised (large `min_child_weight`, `gamma`, L2 penalty,
  subsampling). With ~3,700 positives, deep or unregularised trees fit the noise of small groups of clients.
* **Class re-weighting did not matter for ranking.** Logistic Regression chose `class_weight = None`, and the XGBoost top five contain
  `scale_pos_weight` = 1, 2.8 and 7.9 with the same score, consistent with Experiment 3: the imbalance is better handled by the threshold.
* **Logistic Regression** gained little from tuning (+0.005): the default `C = 1` was already the best value.

**Limitations**

* **Random, not time-based split.** The data covers May 2008 - November 2010 and the macro features act as a clock; a random split lets the
  model see the same periods in training and test. Performance on a *future* campaign is likely to be lower.
* **Dependence on the economic context.** The strongest features describe the economy, not the client. Under conditions not seen in
  2008-2010 the predictions may be unreliable.
* **No real costs or client value.** F2 is only a proxy for "a missed subscriber costs more than an extra call". The business goal
  speaks of customer lifetime value, but the data has no deposit amounts or client value; with real costs per call and value per
  deposit, the threshold should be optimised directly for profit.
* **Scores are not calibrated probabilities.** Class weighting (`scale_pos_weight = 2.8`) shifts the scores upwards (the SHAP base
  value corresponds to about 0.26 instead of the 0.11 base rate), so they rank clients well but must not be read as real
  probabilities without calibration.
* **Data quality of `balance`:** only 2,123 distinct values with many exact repeats, consistent with a column added by matching; its
  origin should be clarified before it is used in production.
* **One bank, one country, one period** (a Portuguese bank, 2008-2010): results may not transfer elsewhere.
* The hyperparameter searches were deliberately small (10-20 candidates, 3 folds) to keep the notebook runtime reasonable.

**Next steps**

* Validate with a time-based split (train on earlier months, test on later ones) and monitor drift of the macro features.
* Optimise the threshold or the calling volume on a cost/profit function with real business numbers; calibrate the scores
  (Platt or isotonic) if they are used as probabilities.
* Add real pre-call client information (account history, products held, digital activity, contact history): the error analysis shows
  that the missed subscribers cannot be separated with the current features.
* Try LightGBM / CatBoost and a larger Optuna search; average Random Forest and XGBoost (they are tied and may make different errors).
* Uplift modelling: predict who subscribes *because of* the call rather than who would subscribe anyway.
'''
