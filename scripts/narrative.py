"""Markdown narrative of the notebook (kept separate so numbers can be updated after execution)."""

NARRATIVE = {}

NARRATIVE['problem'] = r'''
## Problem formulation

**Business context.** A Portuguese retail bank runs direct-marketing phone campaigns to sell a **term deposit**.
Every call costs agent time and can annoy the client; every would-be subscriber who is never called is lost revenue.
The goal is to **predict, before the call is made, whether a client will subscribe**, so the bank can decide whom to call first.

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
always means "no". The dataset description says it should be discarded if the intention is a realistic predictive model.
It is used only in EDA and in one experiment that measures how much it would inflate the scores (target leakage).

**Data source.** The data come from the *Bank Marketing* dataset of the UCI Machine Learning Repository (version
`bank-additional-full`: calls of a Portuguese bank from May 2008 to November 2010), introduced in S. Moro, P. Cortez and P. Rita,
"A Data-Driven Approach to Predict the Success of Bank Telemarketing", *Decision Support Systems* 62 (2014), 22-31,
doi:10.1016/j.dss.2014.03.001. The course file adds a `balance` column that is not part of that UCI version.
'''

NARRATIVE['quick_checks'] = r'''
**Quick-check observations**

* **41,188 rows x 22 columns**: 11 numeric features, 10 categorical features and the target `y`.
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
`day_of_week` ranks 8th for the Random Forest, probably because together with `month` and the macro features it helps to place the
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
| Random Forest | 0.416 +- 0.011 | 0.775 |
| XGBoost | 0.428 +- 0.012 | 0.771 |

* All three families beat the baseline by a wide margin: PR-AUC is about **4x the positive rate**, so the features carry a real
  signal even without `duration`.
* With default settings the simple **Logistic Regression is the best**. Much of the signal is monotone (lower `euribor3m` /
  `nr.employed` -> more subscriptions, previous success -> more subscriptions), which a linear model captures directly.
* The default Random Forest grows trees to full depth: leaves with one or two clients give noisy, over-confident probabilities, and
  the ranking suffers. Default XGBoost (learning rate 0.1, depth 6) also fits some noise. Both should gain from regularisation,
  which is what tuning has to provide.
* Precision and recall at 0.5 differ a lot (Random Forest: precision 0.555 / recall 0.265; Logistic Regression: 0.354 / 0.623).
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
| Random Forest | `max_depth = 12`, `min_samples_leaf = 10`, `max_features = 'sqrt'`, `n_estimators = 200`, `class_weight = 'balanced_subsample'` (0.463) | Limited depth and at least 10 clients per leaf make each tree average over groups of clients instead of memorising single ones, which gives smoother probabilities and a better ranking. `max_features = 'sqrt'` decorrelates the trees, which matters here because the strongest features (the macro indicators) are almost copies of each other. |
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
| Random Forest | 0.416 | **0.468** | **+0.052** | 0.800 |
| XGBoost | 0.428 | 0.467 | +0.039 | 0.798 |

* Tuning helps the tree models a lot and Logistic Regression only a little: its defaults were already close to optimal, while the
  trees were clearly under-regularised.
* After tuning, **Random Forest (0.4679) and XGBoost (0.4670) are tied**: the difference (0.0009) is about 20x smaller than the
  fold-to-fold standard deviation (0.017). Both beat Logistic Regression by ~0.017: they model non-linear effects (thresholds in the
  macro indicators, the U-shaped age effect) and interactions that a linear model would need to be given explicitly.
* The final model is chosen by the rule fixed in advance, the highest CV PR-AUC: **Random Forest**. Given the tie, XGBoost would be
  an equally good choice; what matters is that the choice is made on the CV folds, **not on the test set**.
'''

NARRATIVE['threshold_intro'] = r'''
The model outputs a probability; the bank needs a yes/no decision. The threshold is chosen on **out-of-fold** predictions of the
training set (`cross_val_predict`), so the test set stays untouched. The criterion is **F2**, which weights recall twice as much as
precision, in line with the cost asymmetry described in the problem formulation.
'''

NARRATIVE['test_results'] = r'''
**Test-set results (tuned Random Forest, threshold 0.49; the test set is used only here).**

* **PR-AUC 0.484** and **ROC-AUC 0.814**, in line with the CV estimate (0.468): model selection did not overfit the validation folds.
* At the chosen threshold the model flags 1,407 of the 8,236 test clients (17.1%). 588 of them subscribe (**precision 0.418**,
  3.7x the 11.3% base rate), and these 588 are **63.4% of all 928 subscribers (recall)**. 340 subscribers are missed (false
  negatives) and 819 calls are made in vain (false positives).
* The threshold of 0.49 looks like the default 0.5, but this is a coincidence of the class weighting: `class_weight='balanced_subsample'`
  shifts the forest's scores upwards, and 0.49 is simply where F2 is highest on the out-of-fold predictions.
* Accuracy (0.859) is shown only for completeness: a model that says "no" to everyone would score 0.887, which is exactly why
  accuracy is not used.
* The confusion matrix shows the intended trade-off: more false positives (cheap: one unnecessary call) in exchange for fewer false
  negatives (expensive: a lost deposit).
* On the same test set XGBoost scores slightly higher (PR-AUC 0.489 vs. 0.484) and Logistic Regression lower (0.453). So in CV the
  forest is ahead by 0.001 and on the test set the boosting is ahead by 0.005: both gaps are smaller than the seed-to-seed noise
  (+-0.012, see below). The two ensembles perform equally well; switching to XGBoost because of this test number would mean
  selecting on the test set.
'''

NARRATIVE['gains'] = r'''
**Cumulative gains.** If the bank calls clients in the order of the model's score:

| Share of clients called | Share of all subscribers reached | Lift |
|---|---|---|
| 10% | 46.9% | 4.7x |
| 20% | 66.7% | 3.3x |
| 30% | 73.8% | 2.5x |
| 50% | 84.3% | 1.7x |

Calling only the top 20% of the list reaches two thirds of all subscribers: **80% fewer calls for 67% of the result**.
The curve flattens after ~30%: the remaining subscribers look like non-subscribers in all available features (see the error
analysis), so the last subscribers are very expensive to find. This view lets the business choose the calling volume from its
budget instead of a fixed threshold.
'''

NARRATIVE['learning_curve'] = r'''
**Learning curve.** The training score falls (0.64 -> 0.58) and the validation score rises (0.42 -> 0.46) as more rows are added:
the two curves converge, which is the expected behaviour of a model with some variance. The remaining gap (0.118) shows that the
forest still memorises part of the training data (trees of depth 12), but the validation curve is almost flat at the right end.
More data of the same kind would help only a little; new information about the clients would matter more than more rows.
'''

NARRATIVE['seeds'] = r'''
**Stability.** Repeating the whole procedure with 5 different seeds (a new random train/test split and a new model seed each time)
gives test **PR-AUC 0.472 +- 0.012** (range 0.462-0.486) and ROC-AUC 0.801 +- 0.008. The result does not depend on a lucky split.
The spread also shows how far a single-split comparison can be trusted: differences between models below ~0.01-0.02 PR-AUC are noise.
With a fixed `SEED = 42` the run is fully deterministic: re-fitting gives identical predictions.
'''

NARRATIVE['shap_global'] = r'''
**Global SHAP interpretation (tuned Random Forest, 1,000 test clients).** For a Random Forest, SHAP values are in **probability**
units. The base value is about 0.5 rather than 0.11 because `class_weight='balanced_subsample'` rescales the forest's scores.

* **The economic context dominates.** `nr.employed`, `euribor3m` and `emp.var.rate` have the largest mean |SHAP| (about 0.05 each).
  Low values (the period of low interest rates and falling employment after 2008) push the prediction up by up to +0.15; high values
  push it down. As the EDA showed, these features largely describe *when* the call was made.
* **Calendar and channel:** `month = may` (the busiest month with the lowest rate) lowers the score; `contact = cellular` raises it and
  landline calls lower it.
* **History with the bank:** `poutcome = success` and `prev_contacted = 1` are strong positive signals (about +0.05 to +0.1);
  `poutcome = failure` is negative.
* **Client attributes:** older clients get a positive contribution; `default = unknown` is negative. `balance_log` is not among the
  14 most important features.
* All other columns together (54 one-hot and numeric columns) add about as much as the top two features.

**Do the importance methods agree?** Yes on the top group: the macro indicators, the contact channel and the previous campaign come first
in Random Forest importance, XGBoost gain, permutation importance and SHAP. The differences are informative:
* **`balance` is the clearest case of a misleading importance.** The Random Forest impurity importance ranks `balance_log` 9th, but its
  permutation importance on the test set is zero (even slightly negative) and it does not appear in the SHAP top features.
  Impurity importance is biased towards continuous features with many distinct values, because they offer many possible split points;
  the trees use `balance` to split, but those splits do not generalise. This agrees with the EDA (ROC-AUC of `balance` alone 0.51).
* XGBoost gain concentrates on a few features (`nr.employed`, `prev_contacted`, `poutcome = success`), while the forest spreads importance
  across the correlated macro indicators, because `max_features = 'sqrt'` forces different trees to use different copies of the same
  information.
* The Logistic Regression coefficients of the macro indicators have opposite signs (`emp.var.rate` -2.1, `cons.price.idx` +1.1,
  `nr.employed` +0.4) because these features are almost collinear: they can only be read together, not one by one.
'''

NARRATIVE['shap_local'] = r'''
**Two individual clients.** (base value 0.5; each bar is the change in the forest's score)

* **Confident true positive (score 0.970):** a 31-year-old technician, called on a mobile phone in September, previous campaign
  successful, low Euribor (0.878) and low employment (4,963.6). The low `nr.employed` (+0.10), low Euribor (+0.08), the previous
  success (+0.07), the earlier contact (+0.06) and the negative `emp.var.rate` (+0.05) add the most: all main factors point the same way.
  Their balance (1,170) plays no visible role.
* **Missed subscriber (false negative, score 0.117):** a 44-year-old entrepreneur with a balance of 372, called on a landline in May
  during the high-rate period (Euribor 4.856, `nr.employed` 5,191), never contacted before. Every main feature pushes the score down:
  high Euribor (-0.06), high employment (-0.05), positive `emp.var.rate` (-0.04), the landline (-0.03 twice, for the two `contact`
  columns), May (-0.03) and `default = unknown` (-0.02). Based on what is known before the call, this client looks like a typical
  non-subscriber; the model cannot know that the conversation would go well.
'''

NARRATIVE['error_analysis'] = r'''
**Where does the model fail?** (test set, threshold 0.49)

* **Clients with history are easy, new clients are hard.** For the 308 clients contacted in a previous campaign recall is 0.995
  (94.8% of them are flagged, precision 0.64). For the 7,928 never-contacted clients recall drops to 0.54 at precision 0.36: almost all
  errors come from this "cold" segment, where the model has no client history.
* **Landline vs. mobile:** recall is 0.69 for mobile phones but only 0.36 for landlines; the model learned that landline calls rarely
  succeed and flags only 5.6% of them.
* **Age:** the model flags 99.4% of clients aged 61+ and 43% of those aged 17-25 (recall 1.00 and 0.87), but only 9.9% of the 36-45
  group (recall 0.55, precision 0.50). Middle-aged clients are the hardest segment.
* **Profile of the missed subscribers (340 FN vs. 588 TP):** almost none of them had been contacted before (0.3% vs. 32% of the TPs),
  fewer were called on a mobile (69% vs. 90%), and most were called in the high-rate period (median Euribor 4.86 vs. 0.88;
  `nr.employed` 5,196 vs. 5,018). They look exactly like typical non-subscribers. The clearest difference is the call itself: their
  median call lasted **792 s vs. 301 s** for the TPs (`duration`, shown here only for analysis and not used by the model). These clients
  were persuaded *during* a long conversation, which cannot be predicted beforehand.
* **Consequence:** the remaining errors are mainly a limit of the available data, not of the algorithm. Reducing them needs new pre-call
  information about the client rather than a more complex model.
'''

NARRATIVE['feature_importance_analysis'] = r'''
## Feature importance analysis

Summary of all interpretation methods above (Random Forest / XGBoost importance, Logistic Regression coefficients, permutation
importance and SHAP):

| Feature group | Importance | Effect on subscription |
|---|---|---|
| Economic context (`nr.employed`, `euribor3m`, `emp.var.rate`, `cons.price.idx`, `cons.conf.idx`) | highest in every method | low employment and low interest rates -> much higher probability |
| Contact channel (`contact`) | high (SHAP, permutation) | mobile phone > landline |
| Previous campaign (`prev_contacted`, `poutcome`, `pdays`) | high (XGBoost gain, SHAP, permutation) | previous success -> very high probability; previous failure -> lower |
| Calendar (`month`, `day_of_week`) | medium; `month` overlaps with the macro features | May (and Mondays) are the weakest |
| Campaign intensity (`campaign_log`) | small to medium | many calls in the current campaign -> lower probability |
| `age` / `age_group` | small | older clients (and students) more likely |
| `job`, `education`, `marital`, `housing`, `loan`, `default` | small | `default = unknown` negative |
| `balance` (`balance_log`) | **none in reality**: 9th by forest impurity, zero by permutation, not in the SHAP top features | no measurable effect |

**What this means.** The model mostly predicts *when* and *how* a call is made (economic period, channel, relationship history) and much
less *who* the client is. This is useful for prioritising calls within a campaign, but it also means that the model depends on the
economic situation of 2008-2010: if conditions change, it has to be re-validated and retrained. The `balance` case also shows why
importances should be checked with more than one method: impurity importance alone would have suggested that it matters.
'''

NARRATIVE['takeaways'] = r'''
**1. Insights from EDA, modeling and feature importance**

* Only 11.3% of clients subscribe, so accuracy is useless; PR-AUC, precision/recall and a business-driven threshold are the right tools.
* `duration` is the strongest predictor but it is target leakage: with it, PR-AUC jumps from 0.446 to 0.590. A model that is used
  *before* the call has to work without it.
* Subscription depends most on **the economic period** (low Euribor and employment -> more "yes"), **the contact channel** (mobile) and
  **the relationship history** (a previous success). Socio-demographic features matter much less.
* The client's **`balance` has no measurable effect** (ROC-AUC 0.51 alone, zero permutation importance); it is largely explained by age
  and job and looks like it was added to the file by matching rather than recorded per client.
* The file is ordered in time and the macro features act as a clock: this is the main caveat for generalisation (see the limitations).
* The remaining errors are clients who look like non-subscribers before the call and are persuaded during a long conversation.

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

The tuned **Random Forest** was selected (CV PR-AUC 0.468, test PR-AUC 0.484, ROC-AUC 0.814). The tuned XGBoost is statistically tied
(CV 0.467, test 0.489): the two ensembles swap places between CV and test, and both gaps are below the seed-to-seed noise. Both beat
Logistic Regression (CV 0.450) because they capture non-linear effects and interactions (thresholds in the macro indicators, the age
U-shape) without hand-made features, and they are not hurt by the collinear macro block. The forest was preferred by the rule fixed in
advance (highest CV score). At the F2 threshold of 0.49 it finds **63.4% of the subscribers while calling 17.1% of the clients**
(precision 0.42, 3.7x the base rate); calling the top 20% of the ranked list reaches 67% of all subscribers.

**4. Which hyperparameters outperformed the rest, and why**

* **Regularisation was the key for the tree models.** The Random Forest gained +0.052 PR-AUC from limiting depth (12) and leaf size (10),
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
* **No real costs.** F2 is only a proxy for "a missed subscriber costs more than an extra call". With real costs per call and value per
  deposit, the threshold should be optimised directly for profit.
* **Scores are not calibrated probabilities.** Class weighting shifts the forest's scores (average about 0.5 instead of 0.11), so they
  rank clients well but must not be read as real probabilities without calibration.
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
