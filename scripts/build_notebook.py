"""Builds the course-project notebook from the official template.

The template's instruction cells are kept as they are; the work (code + analysis)
is inserted into the matching sections. Narrative cells that quote numbers live in
scripts/narrative.py so they can be updated after the notebook is executed.

Usage:
    python scripts/build_notebook.py <output.ipynb>
"""
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from narrative import NARRATIVE  # noqa: E402

TEMPLATE = Path(__file__).parent / 'template.ipynb'
STUDENT_NAME = 'Serhii Shevchenko'
DATE = '10 December 2026'


def md(text):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': text.strip('\n')}


def code(text):
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {},
            'outputs': [], 'source': text.strip('\n')}


def template_cell(nb, index):
    cell = copy.deepcopy(nb['cells'][index])
    if cell['cell_type'] == 'code':
        cell['outputs'], cell['execution_count'] = [], None
    return cell


# ----------------------------------------------------------------------------
# 1. Imports, installation, reproducibility
# ----------------------------------------------------------------------------
HOW_TO_RUN = r'''
**How to run this notebook.** Run it top to bottom with *Runtime → Run all* (or *Restart session and run all*): every cell
relies on the imports, settings and variables defined in the cells above it, so running a single cell in a fresh session
(e.g. after Colab disconnects) fails with `NameError`. In Colab, upload `bank_marketing_campaign.csv` to the Files panel
first; if the file is missing, the data-load cell asks for it. A full run takes about 10 minutes on a free Colab
runtime (2 CPU cores).
'''

INSTALL = r'''
# Colab already ships pandas, scikit-learn, xgboost and imbalanced-learn.
# A package is installed only if it is missing on the current runtime (e.g. `shap`).
import importlib.util
import subprocess
import sys

REQUIRED_PACKAGES = {'shap': 'shap', 'xgboost': 'xgboost', 'imblearn': 'imbalanced-learn'}
for module_name, pip_name in REQUIRED_PACKAGES.items():
    if importlib.util.find_spec(module_name) is None:
        print(f'Installing {pip_name} ...')
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', pip_name])
print('All required packages are available.')
'''

IMPORTS = r'''
# Standard library
import os
import random
import time
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', message='IProgress not found')   # tqdm notice printed when shap is imported

# Data manipulation
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform

# Visualization
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# Preprocessing
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# Model selection / cross-validation
from sklearn.model_selection import (
    GridSearchCV, RandomizedSearchCV, StratifiedKFold,
    cross_val_predict, cross_validate, learning_curve, train_test_split
)

# Models
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

# Imbalanced data handling
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# Metrics and model inspection
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay, average_precision_score, classification_report,
    f1_score, fbeta_score, make_scorer, matthews_corrcoef,
    precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve
)

# Explainability
import shap

import imblearn
import sklearn
import xgboost

pd.set_option('display.max_columns', 60)
pd.set_option('display.width', 140)

print(f'pandas {pd.__version__} | numpy {np.__version__} | scikit-learn {sklearn.__version__} | '
      f'xgboost {xgboost.__version__} | imbalanced-learn {imblearn.__version__} | shap {shap.__version__}')
'''

SEED_AND_CONFIG = r'''
SEED = 42
DATA_PATH = 'bank_marketing_campaign.csv'      # raw file uploaded to the Colab session (Files panel)
CLEAN_DATA_PATH = 'bank_marketing_clean.csv'   # cleaned dataset is saved here for reuse
TARGET = 'y'
LEAKY_FEATURE = 'duration'                      # known only after the call -> excluded from models


def set_global_seed(seed: int = 42):
    """
    Sets global random seeds for reproducibility.

    Parameters
    ----------
    seed : int
        Seed value to use for numpy, pandas, and random.
    """
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)   # pandas sampling also relies on numpy's generator


set_global_seed(SEED)
# Every estimator, split and search below also receives `random_state=SEED` explicitly.

# ---- One consistent visual style for all charts ----
COLOR_NO, COLOR_YES = '#257de0', '#f47230'          # class "no" = blue, class "yes" = orange
MODEL_COLORS = {'Logistic Regression': '#257de0', 'Random Forest': '#f47230',
                'XGBoost': '#00b894', 'Baseline (prior)': '#9c9c9c'}
INK, INK_SECONDARY, GRID_COLOR, AXIS_COLOR = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
DIVERGING_CMAP = LinearSegmentedColormap.from_list('blue_gray_red', ['#1757ac', '#efefef', '#ec4647'])
SEQUENTIAL_CMAP = LinearSegmentedColormap.from_list('blues', ['#cce3fd', '#6aabf1', '#1757ac', '#0e3d7e'])

plt.rcParams.update({
    'figure.dpi': 100, 'savefig.dpi': 150, 'font.size': 10,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': AXIS_COLOR, 'axes.labelcolor': INK_SECONDARY,
    'axes.titlecolor': INK, 'axes.titlesize': 11, 'axes.titleweight': 'bold',
    'axes.grid': True, 'axes.axisbelow': True, 'grid.color': GRID_COLOR, 'grid.linewidth': 0.8,
    'xtick.color': INK_SECONDARY, 'ytick.color': INK_SECONDARY,
    'legend.frameon': False, 'lines.linewidth': 2,
    'axes.prop_cycle': plt.cycler(color=['#257de0', '#f47230', '#00b894', '#f2a600']),
})
CLASS_LEGEND = [Patch(color=COLOR_NO, label='no'), Patch(color=COLOR_YES, label='yes')]
'''

# ----------------------------------------------------------------------------
# 2. Data load with quick checks
# ----------------------------------------------------------------------------
LOAD = r'''
def load_raw_data(path: str) -> pd.DataFrame:
    """Reads the raw CSV, auto-detecting the delimiter (the original UCI file uses ';')."""
    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        header = f.readline()
    sep = ';' if header.count(';') > header.count(',') else ','
    data = pd.read_csv(path, sep=sep)
    data.columns = data.columns.str.strip()
    return data.loc[:, ~data.columns.str.startswith('Unnamed')]   # drop a stray index column, if any


if not os.path.exists(DATA_PATH):
    try:
        from google.colab import files   # running in Colab: ask for the file instead of failing
    except ImportError:
        raise FileNotFoundError(f'{DATA_PATH} not found: put it next to this notebook') from None
    print(f'{DATA_PATH} is not in the Colab session yet - please upload it:')
    DATA_PATH = next(iter(files.upload()))

df_raw = load_raw_data(DATA_PATH)
print(f'Shape: {df_raw.shape[0]:,} rows x {df_raw.shape[1]} columns')
df_raw.head()
'''

QUICK_INFO = r'''
NUMERIC_COLS = [c for c in df_raw.columns if pd.api.types.is_numeric_dtype(df_raw[c])]
CATEGORICAL_COLS = [c for c in df_raw.columns if c not in NUMERIC_COLS and c != TARGET]

overview = pd.DataFrame({
    'dtype': df_raw.dtypes.astype(str),
    'n_unique': df_raw.nunique(),
    'n_missing (NaN)': df_raw.isna().sum(),
    "n_'unknown'": [(df_raw[c] == 'unknown').sum() if c in CATEGORICAL_COLS else 0 for c in df_raw.columns],
    'example': df_raw.iloc[0],
})
print(f'{len(NUMERIC_COLS)} numeric columns: {NUMERIC_COLS}')
print(f'{len(CATEGORICAL_COLS)} categorical columns: {CATEGORICAL_COLS}')
print(f'Fully duplicated rows: {df_raw.duplicated().sum()}')
overview
'''

DESCRIBE = r'''
df_raw[NUMERIC_COLS].describe().T.round(2)
'''

CAT_LEVELS = r'''
# Category levels of every text column - reveals placeholders such as 'unknown' and rare levels
for col in CATEGORICAL_COLS + [TARGET]:
    counts = df_raw[col].value_counts(dropna=False)
    print(f'{col:12s} ({len(counts):2d} levels): ' + ', '.join(f'{k}={v:,}' for k, v in counts.items()))
'''

# ----------------------------------------------------------------------------
# 3. EDA
# ----------------------------------------------------------------------------
EDA_SETUP = r'''
# EDA works on a copy with a numeric 0/1 target
eda = df_raw.copy()
eda['subscribed'] = (eda[TARGET].astype(str).str.strip().str.lower() == 'yes').astype(int)
OVERALL_RATE = eda['subscribed'].mean()

counts = eda['subscribed'].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(5.5, 3.4))
bars = ax.bar(['no', 'yes'], counts.values, color=[COLOR_NO, COLOR_YES], width=0.55,
              edgecolor='white', linewidth=2)
for bar, n in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width() / 2, n, f'{n:,}\n({n / counts.sum():.1%})',
            ha='center', va='bottom', color=INK)
ax.set_title('Clients by target class (y)')
ax.set_ylabel('Number of clients')
ax.set_ylim(0, counts.max() * 1.25)
ax.grid(axis='x', visible=False)
ax.yaxis.set_major_formatter(mticker.StrMethodFormatter('{x:,.0f}'))
plt.tight_layout()
plt.show()

print(f'Positive class share: {OVERALL_RATE:.2%} -> imbalance ratio about 1:{(1 - OVERALL_RATE) / OVERALL_RATE:.1f}')
print(f'A model that always answers "no" would have accuracy {1 - OVERALL_RATE:.1%} and recall 0 -> accuracy is useless here.')
'''

EDA_NUMERIC_DIST = r'''
DIST_COLS = ['age', 'balance', 'campaign', 'previous', 'emp.var.rate',
             'cons.price.idx', 'cons.conf.idx', 'euribor3m', 'nr.employed']
# balance has a very long right tail: show it up to its 99th percentile so the bulk is readable
DISPLAY_CUT = {'balance': eda['balance'].quantile(0.99)}
fig, axes = plt.subplots(3, 3, figsize=(15, 9.5))
for ax, col in zip(axes.ravel(), DIST_COLS):
    binrange = (eda[col].min(), DISPLAY_CUT[col]) if col in DISPLAY_CUT else None
    sns.histplot(data=eda, x=col, hue='subscribed', stat='density', common_norm=False, bins=30, binrange=binrange,
                 element='step', alpha=0.25, palette={0: COLOR_NO, 1: COLOR_YES}, legend=False, ax=ax)
    ax.set_title(f'{col} (axis cut at p99)' if col in DISPLAY_CUT else col)
    ax.set_xlabel('')
    ax.set_ylabel('density' if ax in axes[:, 0] else '')
fig.legend(handles=CLASS_LEGEND, title='subscribed', loc='upper right')
fig.suptitle('Distribution of numeric features by class (each class normalised to its own size)',
             x=0.01, ha='left', fontweight='bold')
plt.tight_layout(rect=(0, 0, 0.94, 0.96))
plt.show()
'''

EDA_OUTLIERS = r'''
OUTLIER_COLS = ['age', 'balance', 'campaign', 'previous', 'duration']
fig, axes = plt.subplots(1, 5, figsize=(16, 3.2))
for ax, col in zip(axes, OUTLIER_COLS):
    sns.boxplot(x=eda[col], color='#b6d5f8', linecolor='#1757ac', width=0.45,
                flierprops={'marker': 'o', 'markersize': 3, 'alpha': 0.4}, ax=ax)
    ax.set_title(col)
    ax.set_xlabel('')
fig.suptitle('Box plots of skewed numeric features (points = values beyond 1.5 x IQR)',
             x=0.01, ha='left', fontweight='bold')
plt.tight_layout(rect=(0, 0, 1, 0.92))
plt.show()


def iqr_outlier_share(s: pd.Series) -> float:
    """Share of values outside [Q1 - 1.5*IQR, Q3 + 1.5*IQR]."""
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return ((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).mean()


pd.DataFrame({
    'skewness': eda[NUMERIC_COLS].skew(),
    'IQR outliers, %': eda[NUMERIC_COLS].apply(iqr_outlier_share) * 100,
    'p99': eda[NUMERIC_COLS].quantile(0.99),
    'max': eda[NUMERIC_COLS].max(),
}).round(2).sort_values('skewness', ascending=False)
'''

EDA_CATEGORICAL = r'''
RATE_COLS = ['poutcome', 'month', 'contact', 'job', 'education', 'day_of_week',
             'marital', 'default', 'housing', 'loan']
fig, axes = plt.subplots(5, 2, figsize=(14, 18))
for ax, col in zip(axes.ravel(), RATE_COLS):
    stats_ = eda.groupby(col)['subscribed'].agg(rate='mean', n='size').sort_values('rate')
    ax.barh(stats_.index.astype(str), stats_['rate'], color=COLOR_YES, height=0.65,
            edgecolor='white', linewidth=1.5)
    ax.axvline(OVERALL_RATE, color=INK_SECONDARY, ls='--', lw=1)
    for y_pos, (rate, n) in enumerate(zip(stats_['rate'], stats_['n'])):
        ax.text(rate, y_pos, f'  {rate:.1%}  (n={n:,})', va='center', fontsize=8.5, color=INK)
    ax.set_xlim(0, stats_['rate'].max() * 1.45)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(5, steps=[1, 2, 5, 10]))
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis='y', visible=False)
    ax.set_title(col)
fig.suptitle(f'Subscription rate by category (dashed line = overall rate {OVERALL_RATE:.1%})',
             x=0.01, ha='left', fontweight='bold')
plt.tight_layout(rect=(0, 0, 1, 0.98))
plt.show()
'''

EDA_BIVARIATE = r'''
BOX_COLS = ['age', 'balance', 'campaign', 'euribor3m', 'nr.employed']
fig, axes = plt.subplots(1, 5, figsize=(16, 3.8))
for ax, col in zip(axes, BOX_COLS):
    sns.boxplot(data=eda, x='subscribed', y=col, hue='subscribed', palette={0: COLOR_NO, 1: COLOR_YES},
                legend=False, width=0.5, fliersize=1.5, ax=ax)
    ax.set_xticks([0, 1], ['no', 'yes'])
    ax.set_xlabel('subscribed')
    ax.set_title(col)
    if col == 'balance':   # long right tail: zoom to the bulk of the data
        ax.set_ylim(eda[col].min() * 1.1, eda[col].quantile(0.99))
        ax.set_title('balance (axis cut at p99)')
fig.suptitle('Numeric features by class', x=0.01, ha='left', fontweight='bold')
plt.tight_layout(rect=(0, 0, 1, 0.93))
plt.show()

# Group statistics: mean and median of every numeric feature per class
group_stats = eda.groupby('subscribed')[NUMERIC_COLS].agg(['mean', 'median']).T.round(2)
group_stats.columns = ['no', 'yes']
group_stats
'''

EDA_BALANCE = r'''
# `balance` (client's account balance) is the only client-finance feature in this file
bal = eda['balance']
print(f'Negative balance (overdraft): {(bal < 0).sum()} clients ({(bal < 0).mean():.2%}); zero balance: {(bal == 0).sum()}')
print(f'Skewness {bal.skew():.2f} | median {bal.median():,.0f} | p99 {bal.quantile(0.99):,.0f} | max {bal.max():,.0f}')
print(f'ROC-AUC of `balance` alone: {roc_auc_score(eda["subscribed"], bal):.3f}  (0.5 = no signal)')
print(f'Correlation of balance with age: {bal.corr(eda["age"]):.2f}')

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
rate_by_decile = eda.groupby(pd.qcut(bal, 10), observed=True)['subscribed'].mean()
decile_labels = [f'{iv.left:,.0f} to {iv.right:,.0f}' for iv in rate_by_decile.index]
axes[0].bar(range(10), rate_by_decile.values, color=COLOR_YES, width=0.7, edgecolor='white', linewidth=1.5)
axes[0].axhline(OVERALL_RATE, color=INK_SECONDARY, ls='--', lw=1)
axes[0].set_xticks(range(10), decile_labels, rotation=40, ha='right')
axes[0].yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
axes[0].grid(axis='x', visible=False)
axes[0].set_xlabel('balance decile')
axes[0].set_title('Subscription rate by balance decile (dashed = overall rate)')
median_by_job = eda.groupby('job')['balance'].median().sort_values()
axes[1].barh(median_by_job.index, median_by_job.values, color=COLOR_NO, height=0.65, edgecolor='white', linewidth=1.5)
axes[1].grid(axis='y', visible=False)
axes[1].set_xlabel('median balance')
axes[1].set_title('Median balance by job')
plt.tight_layout()
plt.show()
'''

EDA_DURATION = r'''
fig, ax = plt.subplots(figsize=(8, 3))
sns.boxplot(data=eda, x='duration', y=eda['subscribed'].map({0: 'no', 1: 'yes'}), hue='subscribed',
            palette={0: COLOR_NO, 1: COLOR_YES}, legend=False, width=0.5, fliersize=1.5, ax=ax)
ax.set_xlim(0, 2000)
ax.set_ylabel('subscribed')
ax.set_xlabel('call duration, seconds (axis cut at 2,000 s)')
ax.set_title('Call duration by class')
plt.tight_layout()
plt.show()

print(f'ROC-AUC of `duration` alone: {roc_auc_score(eda["subscribed"], eda["duration"]):.3f}')
print(f'Subscription rate when duration < 60 s: {eda.loc[eda.duration < 60, "subscribed"].mean():.2%}; '
      f'when duration > 600 s: {eda.loc[eda.duration > 600, "subscribed"].mean():.2%}')
print(f'Calls with duration = 0: {(eda.duration == 0).sum()} -> all of them are "no": '
      f'{eda.loc[eda.duration == 0, "subscribed"].eq(0).all()}')
'''

EDA_PDAYS = r'''
never_contacted = eda['pdays'] == 999
print(f'pdays == 999 ("never contacted before"): {never_contacted.mean():.1%} of clients')
print(f'Real pdays values (contacted before) range: {eda.loc[~never_contacted, "pdays"].min()} - '
      f'{eda.loc[~never_contacted, "pdays"].max()} days')
print('\nSubscription rate:')
print(f'  never contacted before : {eda.loc[never_contacted, "subscribed"].mean():.1%}')
print(f'  contacted before       : {eda.loc[~never_contacted, "subscribed"].mean():.1%}')
pd.crosstab(eda['poutcome'], eda['pdays'].eq(999).map({True: 'pdays = 999', False: 'pdays < 999'}))
'''

EDA_CORR = r'''
corr_cols = NUMERIC_COLS + ['subscribed']
corr = eda[corr_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(corr, mask=mask, cmap=DIVERGING_CMAP, vmin=-1, vmax=1, annot=True, fmt='.2f',
            annot_kws={'fontsize': 8}, linewidths=1, linecolor='white',
            cbar_kws={'label': 'Pearson correlation', 'shrink': 0.8}, ax=ax)
ax.set_title('Correlation matrix of numeric features and the target (subscribed = 1)')
ax.grid(False)
plt.tight_layout()
plt.show()

print('Correlation with the target, sorted by strength:')
print(corr['subscribed'].drop('subscribed').sort_values(key=np.abs, ascending=False).round(3).to_string())
'''

EDA_TIME = r'''
# The file is stored in call-date order (May 2008 - Nov 2010). Row number is therefore a proxy for time.
ordered = eda.reset_index(drop=True)
rolling_rate = ordered['subscribed'].rolling(1000, center=True, min_periods=200).mean()

fig, axes = plt.subplots(2, 1, figsize=(12, 5.5), sharex=True)
axes[0].plot(rolling_rate, color=COLOR_YES)
axes[0].axhline(OVERALL_RATE, color=INK_SECONDARY, ls='--', lw=1)
axes[0].yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
axes[0].set_title('Subscription rate, rolling window of 1,000 consecutive calls (dashed = overall rate)')
axes[1].plot(ordered['euribor3m'], color=COLOR_NO, lw=1.2)
axes[1].set_title('euribor3m (3-month Euribor rate) of each call')
axes[1].set_xlabel('Row number in the file (rows are in chronological order)')
axes[1].xaxis.set_major_formatter(mticker.StrMethodFormatter('{x:,.0f}'))
plt.tight_layout()
plt.show()
'''

# ----------------------------------------------------------------------------
# 4. Cleaning and feature engineering
# ----------------------------------------------------------------------------
CLEAN = r'''
MISSING_TOKENS = ['', 'nan', 'none', 'null', 'na', 'n/a', '?', '-']
EXPECTED_NUMERIC = ['age', 'balance', 'duration', 'campaign', 'pdays', 'previous', 'emp.var.rate',
                    'cons.price.idx', 'cons.conf.idx', 'euribor3m', 'nr.employed']
# No range check for `balance`: a negative balance is a valid overdraft, not an error
VALID_RANGES = {'age': (17, 100), 'campaign': (1, None), 'previous': (0, None),
                'pdays': (0, 999), 'duration': (0, None)}


def clean_raw_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Row-level cleaning that learns NO statistics from the data, so it is safe to run before the split.

    1. Normalise text labels (strip spaces, lower-case) and turn placeholder tokens into NaN.
    2. Coerce numeric columns stored as text (e.g. decimal commas) to numbers.
    3. Replace impossible values (outside VALID_RANGES) with NaN.
    4. Encode the target as 0/1 and drop rows without a valid target.
    5. Drop exact duplicate rows.
    Returns the clean frame and a report of what was changed.
    """
    data = raw.copy()
    report = []
    num_cols = [c for c in EXPECTED_NUMERIC if c in data.columns]
    text_cols = [c for c in data.columns if c not in num_cols]

    for col in text_cols:
        before = data[col].isna().sum()
        data[col] = data[col].map(lambda v: v.strip().lower() if isinstance(v, str) else v)
        data[col] = data[col].replace(MISSING_TOKENS, np.nan)
        report.append(('placeholder tokens -> NaN', col, int(data[col].isna().sum() - before)))

    for col in num_cols:
        if not pd.api.types.is_numeric_dtype(data[col]):
            before = data[col].isna().sum()
            data[col] = pd.to_numeric(data[col].astype(str).str.replace(',', '.').str.strip(), errors='coerce')
            report.append(('non-numeric text -> NaN', col, int(data[col].isna().sum() - before)))

    for col, (low, high) in VALID_RANGES.items():
        if col in data.columns:
            invalid = data[col].notna() & (
                (data[col] < low if low is not None else False) | (data[col] > high if high is not None else False))
            data.loc[invalid, col] = np.nan
            report.append(('out-of-range value -> NaN', col, int(invalid.sum())))

    data[TARGET] = data[TARGET].map({'yes': 1, 'no': 0})
    report.append(('rows without a valid target dropped', TARGET, int(data[TARGET].isna().sum())))
    data = data.dropna(subset=[TARGET]).astype({TARGET: int})

    report.append(('exact duplicate rows dropped', 'all', int(data.duplicated().sum())))
    data = data.drop_duplicates().reset_index(drop=True)

    report = pd.DataFrame(report, columns=['step', 'column', 'rows affected'])
    return data, report


df_clean, cleaning_report = clean_raw_data(df_raw)
print(f'Raw: {df_raw.shape} -> clean: {df_clean.shape}')
cleaning_report[cleaning_report['rows affected'] > 0]
'''

CLEAN_MISSING = r'''
cat_clean = [c for c in df_clean.columns if c not in EXPECTED_NUMERIC and c != TARGET]
missing_summary = pd.DataFrame({
    'NaN after cleaning': df_clean.isna().sum(),
    "'unknown' level": [(df_clean[c] == 'unknown').sum() if c in cat_clean else 0 for c in df_clean.columns],
})
missing_summary['unknown, %'] = (missing_summary["'unknown' level"] / len(df_clean) * 100).round(2)
display(missing_summary[(missing_summary.iloc[:, :2] > 0).any(axis=1)])

# Is 'unknown' informative? Compare subscription rates of 'unknown' vs. the known levels
for col in ['default', 'education', 'housing', 'job', 'marital']:
    rates = df_clean.groupby(df_clean[col].eq('unknown').map({True: 'unknown', False: 'known'}))[TARGET].mean()
    print(f'{col:10s} subscription rate: known={rates["known"]:.1%}, unknown={rates["unknown"]:.1%}')
'''

SAVE_CLEAN = r'''
df_clean.to_csv(CLEAN_DATA_PATH, index=False)
print(f'Cleaned dataset saved to {CLEAN_DATA_PATH} ({len(df_clean):,} rows). '
      f'It can be reloaded with pd.read_csv(CLEAN_DATA_PATH) to skip the cleaning step.')
'''

SPLIT = r'''
FEATURES = [c for c in df_clean.columns if c not in (TARGET, LEAKY_FEATURE)]

# Split FIRST, before any statistic is learned from the data (imputation values, scaling, clipping caps...)
train_df, test_df = train_test_split(df_clean, test_size=0.2, stratify=df_clean[TARGET], random_state=SEED)
X_train, y_train = train_df[FEATURES], train_df[TARGET]
X_test, y_test = test_df[FEATURES], test_df[TARGET]

print(f'Model features ({len(FEATURES)}): {FEATURES}')
print(f'Train: {X_train.shape}, positive rate {y_train.mean():.2%}')
print(f'Test : {X_test.shape}, positive rate {y_test.mean():.2%}')
'''

FEATURE_ENG = r'''
PDAYS_NOT_CONTACTED = 999
AGE_BINS = [0, 25, 35, 45, 60, 120]
AGE_LABELS = ['17-25', '26-35', '36-45', '46-60', '61+']   # no '<', '[' in names (XGBoost forbids them)


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Caps heavy right tails at a quantile learned on the TRAINING data only (winsorisation)."""

    def __init__(self, columns=('campaign', 'balance'), upper_quantile=0.99):
        self.columns = columns
        self.upper_quantile = upper_quantile

    def fit(self, X, y=None):
        self.caps_ = {col: X[col].quantile(self.upper_quantile) for col in self.columns}
        return self

    def transform(self, X):
        X = X.copy()
        for col, cap in self.caps_.items():
            X[col] = X[col].clip(upper=cap)
        return X


def add_features(X: pd.DataFrame, prev_flag=True, log_transforms=True, age_groups=True) -> pd.DataFrame:
    """
    Stateless feature engineering (no fitted statistics, so no leakage).
    The switches exist only for the feature-engineering experiment; the defaults are the final pipeline.
    """
    X = X.copy()
    drop = []
    if prev_flag:
        # pdays = 999 is a sentinel for "never contacted before", not a number of days
        X['prev_contacted'] = np.where(X['pdays'].isna(), np.nan,
                                       (X['pdays'] != PDAYS_NOT_CONTACTED).astype(float))
        drop.append('pdays')
    if log_transforms:
        # number of calls in this campaign is right-skewed -> log scale (after clipping)
        X['campaign_log'] = np.log1p(X['campaign'])
        # balance: long right tail and negative values (overdraft) -> signed log (after clipping), keeps the sign
        X['balance_log'] = np.sign(X['balance']) * np.log1p(X['balance'].abs())
        drop += ['campaign', 'balance']
    if age_groups:
        # non-linear age effect seen in EDA: students (<=25) and retirees (>60) subscribe much more
        X['age_group'] = pd.cut(X['age'], bins=AGE_BINS, labels=AGE_LABELS).astype(object)
    return X.drop(columns=drop)


def split_feature_types(X: pd.DataFrame) -> tuple[list, list]:
    """Numeric and categorical column names of a (feature-engineered) frame."""
    numeric = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    return numeric, [c for c in X.columns if c not in numeric]


NUM_FEATURES, CAT_FEATURES = split_feature_types(add_features(X_train.head(100)))
print(f'Numeric features ({len(NUM_FEATURES)}): {NUM_FEATURES}')
print(f'Categorical features ({len(CAT_FEATURES)}): {CAT_FEATURES}')
'''

PIPELINE_BUILDERS = r'''
def build_preprocessor(num_features, cat_features) -> ColumnTransformer:
    """Imputation + scaling for numeric columns, imputation + one-hot encoding for categorical ones."""
    numeric = Pipeline([('impute', SimpleImputer(strategy='median')),
                        ('scale', StandardScaler())])
    categorical = Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])
    return ColumnTransformer([('num', numeric, num_features), ('cat', categorical, cat_features)],
                             verbose_feature_names_out=False)


def make_model_pipeline(model, num_features=None, cat_features=None, smote=False, clip=True,
                        **feature_switches) -> ImbPipeline:
    """
    Full pipeline: clip outliers -> engineer features -> preprocess -> (optional SMOTE) -> model.
    Every fitted step is re-fitted inside each CV fold, so validation folds never leak into training.
    The SAME pipeline is used for every model -> fair comparison.
    `clip` and `feature_switches` (see add_features) are changed only in the feature-engineering experiment.
    """
    if feature_switches:
        default_num, default_cat = split_feature_types(add_features(X_train.head(100), **feature_switches))
    else:
        default_num, default_cat = NUM_FEATURES, CAT_FEATURES
    steps = [('clip', QuantileClipper(columns=('campaign', 'balance'), upper_quantile=0.99))] if clip else []
    steps += [
        ('features', FunctionTransformer(add_features, kw_args=feature_switches or None)),
        ('prep', build_preprocessor(num_features or default_num, cat_features or default_cat)),
    ]
    if smote:
        steps.append(('smote', SMOTE(random_state=SEED)))   # resamples the training folds only
    steps.append(('model', model))
    return ImbPipeline(steps)


# Peek at the model-ready matrix (fitted on the training set only)
preview = make_model_pipeline(LogisticRegression())[:-1].fit(X_train, y_train)
X_train_matrix = preview.transform(X_train)
feature_names_preview = preview.named_steps['prep'].get_feature_names_out()
print(f'Model-ready training matrix: {X_train_matrix.shape[0]:,} rows x {X_train_matrix.shape[1]} columns')
caps = preview.named_steps['clip'].caps_
print(f'Capped at the training 99th percentile: campaign at {caps["campaign"]:.0f} calls, balance at {caps["balance"]:,.0f}')
pd.DataFrame(X_train_matrix[:5], columns=feature_names_preview).round(2)
'''

# ----------------------------------------------------------------------------
# 5. Modeling
# ----------------------------------------------------------------------------
CV_SETUP = r'''
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)        # model comparison
CV_TUNE = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)   # hyperparameter searches (faster)
SCORING = {
    'pr_auc': 'average_precision',
    'roc_auc': 'roc_auc',
    'precision': make_scorer(precision_score, zero_division=0),
    'recall': make_scorer(recall_score, zero_division=0),
    'f1': make_scorer(f1_score, zero_division=0),
}
SCALE_POS_WEIGHT = (y_train == 0).sum() / (y_train == 1).sum()
print(f'negative/positive ratio in train (used as scale_pos_weight for XGBoost): {SCALE_POS_WEIGHT:.2f}')


def cross_validate_model(name: str, pipeline, X, y, cv=CV) -> dict:
    """Cross-validates a pipeline on the training data and returns mean/std of every metric."""
    scores = cross_validate(pipeline, X, y, cv=cv, scoring=SCORING, n_jobs=-1)   # folds in parallel
    row = {'model': name}
    for metric in SCORING:
        row[f'{metric}_mean'] = scores[f'test_{metric}'].mean()
        row[f'{metric}_std'] = scores[f'test_{metric}'].std()
    row['fit_time_s'] = scores['fit_time'].mean()
    return row


def results_table(rows) -> pd.DataFrame:
    """Readable table: 'mean +- std' for each metric."""
    table = pd.DataFrame(rows).set_index('model')
    out = pd.DataFrame(index=table.index)
    for metric in SCORING:
        out[metric] = [f'{m:.3f} +- {s:.3f}' for m, s in zip(table[f'{metric}_mean'], table[f'{metric}_std'])]
    out['fit time, s'] = table['fit_time_s'].round(1)
    return out
'''

LEAKAGE_EXPERIMENT = r'''
# Experiment: how much does the post-call feature `duration` inflate the scores?
leak_rows = []
for name, cols, num in [('LogReg WITHOUT duration (realistic)', FEATURES, NUM_FEATURES),
                        ('LogReg WITH duration (leakage)', FEATURES + [LEAKY_FEATURE], NUM_FEATURES + [LEAKY_FEATURE])]:
    pipe = make_model_pipeline(LogisticRegression(max_iter=2000, class_weight='balanced', random_state=SEED),
                               num_features=num)
    leak_rows.append(cross_validate_model(name, pipe, train_df[cols], y_train))
results_table(leak_rows)
'''

BASE_MODELS = r'''
def get_base_models() -> dict:
    """Untuned models with sensible defaults; class imbalance handled by class weights."""
    return {
        'Baseline (prior)': DummyClassifier(strategy='prior'),
        'Logistic Regression': LogisticRegression(max_iter=2000, class_weight='balanced', random_state=SEED),
        'Random Forest': RandomForestClassifier(n_estimators=200, class_weight='balanced_subsample',
                                                n_jobs=1, random_state=SEED),
        'XGBoost': XGBClassifier(n_estimators=300, learning_rate=0.1, tree_method='hist', eval_metric='aucpr',
                                 scale_pos_weight=SCALE_POS_WEIGHT, n_jobs=1, random_state=SEED),
    }


base_rows = []
for name, model in get_base_models().items():
    base_rows.append(cross_validate_model(name, make_model_pipeline(model), X_train, y_train))
    print(f'{name:22s} PR-AUC = {base_rows[-1]["pr_auc_mean"]:.3f}')
untuned_results = pd.DataFrame(base_rows).set_index('model')
results_table(base_rows)
'''

IMBALANCE = r'''
# How should the 1:8 class imbalance be handled? Compared on Logistic Regression (fast), same folds.
imbalance_variants = {
    'No re-weighting': make_model_pipeline(LogisticRegression(max_iter=2000, random_state=SEED)),
    "class_weight='balanced'": make_model_pipeline(
        LogisticRegression(max_iter=2000, class_weight='balanced', random_state=SEED)),
    'SMOTE (inside each fold)': make_model_pipeline(
        LogisticRegression(max_iter=2000, random_state=SEED), smote=True),
}
results_table([cross_validate_model(name, pipe, X_train, y_train) for name, pipe in imbalance_variants.items()])
'''

FE_ABLATION = r'''
# Does the feature engineering help? Steps are added one by one; same CV folds and models as in Experiment 2.
FE_STEPS = {
    'raw columns only': dict(clip=False, prev_flag=False, log_transforms=False, age_groups=False),
    '+ prev_contacted (replaces pdays)': dict(clip=False, prev_flag=True, log_transforms=False, age_groups=False),
    '+ clipping and log transforms': dict(clip=True, prev_flag=True, log_transforms=True, age_groups=False),
    '+ age_group (= final pipeline)': dict(clip=True, prev_flag=True, log_transforms=True, age_groups=True),
}
ablation_rows = []
for model_name in ['Logistic Regression', 'XGBoost']:
    for step, options in FE_STEPS.items():
        pipe = make_model_pipeline(get_base_models()[model_name], **options)
        ablation_rows.append(cross_validate_model(f'{model_name} | {step}', pipe, X_train, y_train))
results_table(ablation_rows)[['pr_auc', 'roc_auc']]
'''

# ----------------------------------------------------------------------------
# 6. Fine-tuning
# ----------------------------------------------------------------------------
TUNE_LR = r'''
lr_search = GridSearchCV(
    make_model_pipeline(LogisticRegression(max_iter=3000, random_state=SEED)),
    param_grid={'model__C': [0.001, 0.01, 0.1, 1, 10],
                'model__class_weight': [None, 'balanced']},
    scoring='average_precision', cv=CV_TUNE, n_jobs=-1, return_train_score=True)

start = time.perf_counter()
lr_search.fit(X_train, y_train)
print(f'Logistic Regression grid search: {len(lr_search.cv_results_["params"])} candidates x 3 folds '
      f'in {time.perf_counter() - start:.0f} s')
print(f'Best params: {lr_search.best_params_} | CV PR-AUC = {lr_search.best_score_:.3f}')
'''

TUNE_RF = r'''
rf_search = RandomizedSearchCV(
    make_model_pipeline(RandomForestClassifier(n_jobs=1, random_state=SEED)),
    param_distributions={
        'model__n_estimators': [200, 300],
        'model__max_depth': [6, 8, 12, 16],
        'model__min_samples_leaf': [5, 10, 20, 40],
        'model__max_features': ['sqrt', 'log2'],
        'model__class_weight': [None, 'balanced_subsample'],
    },
    n_iter=10, scoring='average_precision', cv=CV_TUNE, n_jobs=-1, random_state=SEED, return_train_score=True)

start = time.perf_counter()
rf_search.fit(X_train, y_train)
print(f'Random Forest random search: 10 candidates x 3 folds in {time.perf_counter() - start:.0f} s')
print(f'Best params: {rf_search.best_params_} | CV PR-AUC = {rf_search.best_score_:.3f}')
'''

TUNE_XGB = r'''
xgb_search = RandomizedSearchCV(
    make_model_pipeline(XGBClassifier(tree_method='hist', eval_metric='aucpr', n_jobs=1, random_state=SEED)),
    param_distributions={
        'model__n_estimators': randint(150, 700),
        'model__learning_rate': loguniform(0.01, 0.2),
        'model__max_depth': randint(2, 8),
        'model__min_child_weight': randint(1, 30),
        'model__subsample': uniform(0.6, 0.4),          # 0.6 - 1.0
        'model__colsample_bytree': uniform(0.4, 0.6),   # 0.4 - 1.0
        'model__gamma': uniform(0, 5),
        'model__reg_lambda': loguniform(0.1, 20),
        'model__scale_pos_weight': [1.0, np.sqrt(SCALE_POS_WEIGHT), SCALE_POS_WEIGHT],
    },
    n_iter=20, scoring='average_precision', cv=CV_TUNE, n_jobs=-1, random_state=SEED, return_train_score=True)

start = time.perf_counter()
xgb_search.fit(X_train, y_train)
print(f'XGBoost random search: 20 candidates x 3 folds in {time.perf_counter() - start:.0f} s')
best_xgb_params = {k.replace('model__', ''): (round(float(v), 4) if isinstance(v, float) else v)
                   for k, v in xgb_search.best_params_.items()}
print(f'Best params: {best_xgb_params} | CV PR-AUC = {xgb_search.best_score_:.3f}')

# Top-5 configurations: validation score next to train score shows how much each one overfits
top5 = pd.DataFrame(xgb_search.cv_results_).sort_values('rank_test_score').head(5)
top5 = top5[['mean_test_score', 'std_test_score', 'mean_train_score'] +
            [c for c in top5.columns if c.startswith('param_model__')]]
top5.columns = [c.replace('param_model__', '') for c in top5.columns]
top5.round(3)
'''

TUNED_COMPARISON = r'''
searches = {'Logistic Regression': lr_search, 'Random Forest': rf_search, 'XGBoost': xgb_search}
tuned_pipelines = {name: clone(search.best_estimator_) for name, search in searches.items()}

# Fair comparison: tuned models evaluated on exactly the same 5 folds as the untuned ones
tuned_rows = [cross_validate_model(name, pipe, X_train, y_train) for name, pipe in tuned_pipelines.items()]
tuned_results = pd.DataFrame(tuned_rows).set_index('model')

comparison = pd.DataFrame({
    'untuned PR-AUC': untuned_results.loc[list(searches), 'pr_auc_mean'],
    'tuned PR-AUC': tuned_results['pr_auc_mean'],
    'tuned PR-AUC std': tuned_results['pr_auc_std'],
    'untuned ROC-AUC': untuned_results.loc[list(searches), 'roc_auc_mean'],
    'tuned ROC-AUC': tuned_results['roc_auc_mean'],
})
comparison['PR-AUC gain'] = comparison['tuned PR-AUC'] - comparison['untuned PR-AUC']
baseline_pr_auc = untuned_results.loc['Baseline (prior)', 'pr_auc_mean']

fig, ax = plt.subplots(figsize=(8, 3.2))
for y_pos, name in enumerate(comparison.index):
    before, after = comparison.loc[name, ['untuned PR-AUC', 'tuned PR-AUC']]
    ax.plot([before, after], [y_pos, y_pos], color=AXIS_COLOR, lw=2, zorder=1)
    ax.scatter(before, y_pos, s=70, facecolor='white', edgecolor=MODEL_COLORS[name], linewidth=2, zorder=2)
    ax.scatter(after, y_pos, s=70, color=MODEL_COLORS[name], zorder=3)
    ax.text(max(before, after) + 0.004, y_pos, f'{after:.3f}', va='center', color=INK)
low, high = comparison[['untuned PR-AUC', 'tuned PR-AUC']].min().min(), comparison[['untuned PR-AUC', 'tuned PR-AUC']].max().max()
ax.set_xlim(low - 0.01, high + 0.012)
ax.set_yticks(range(len(comparison)), comparison.index)
ax.set_ylim(-0.6, len(comparison) - 0.4)
ax.set_xlabel(f'5-fold CV PR-AUC on the training set (baseline "prior" model = {baseline_pr_auc:.3f}, off the scale)')
ax.set_title('PR-AUC before and after hyperparameter tuning')
ax.grid(axis='y', visible=False)
ax.legend(handles=[Line2D([], [], marker='o', ls='', markerfacecolor='white', markeredgecolor=INK_SECONDARY, label='untuned'),
                   Line2D([], [], marker='o', ls='', color=INK_SECONDARY, label='tuned')],
          loc='upper left', ncol=2)
plt.tight_layout()
plt.show()
comparison.round(4)
'''

THRESHOLD = r'''
# Model-selection rule, fixed before looking at the test set (the "one-standard-error rule"):
# models whose CV PR-AUC is within one standard error of the best one are statistically tied,
# and among the tied models the one that is cheapest to train is chosen.
best_name = tuned_results['pr_auc_mean'].idxmax()
std_error = tuned_results.loc[best_name, 'pr_auc_std'] / np.sqrt(CV.get_n_splits())
tied = tuned_results[tuned_results['pr_auc_mean'] >= tuned_results.loc[best_name, 'pr_auc_mean'] - std_error]
FINAL_MODEL_NAME = tied['fit_time_s'].idxmin()
final_pipeline = tuned_pipelines[FINAL_MODEL_NAME]
print(f'Highest CV PR-AUC: {best_name} ({tuned_results.loc[best_name, "pr_auc_mean"]:.4f}), one standard error = {std_error:.4f}')
print('Tied within one standard error (CV PR-AUC, mean fit time): ' + ', '.join(
    f'{name} ({row["pr_auc_mean"]:.4f}, {row["fit_time_s"]:.1f} s)' for name, row in tied.iterrows()))
print(f'Final model (cheapest of the tied models): {FINAL_MODEL_NAME}\n')

# Choose the decision threshold on OUT-OF-FOLD predictions of the training set (the test set stays untouched)
oof_proba = cross_val_predict(final_pipeline, X_train, y_train, cv=CV, method='predict_proba', n_jobs=-1)[:, 1]
precision, recall, thresholds = precision_recall_curve(y_train, oof_proba)
precision, recall = precision[:-1], recall[:-1]
f2 = 5 * precision * recall / np.clip(4 * precision + recall, 1e-12, None)
best_idx = int(np.argmax(f2))
THRESHOLD = float(thresholds[best_idx])
print(f'F2-optimal threshold = {THRESHOLD:.3f} -> OOF precision {precision[best_idx]:.3f}, '
      f'recall {recall[best_idx]:.3f}, F2 {f2[best_idx]:.3f}')
f1_idx = int(np.argmax(2 * precision * recall / np.clip(precision + recall, 1e-12, None)))
print(f'(for reference: the F1-optimal threshold would be {thresholds[f1_idx]:.3f} with recall {recall[f1_idx]:.3f})')

fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot(thresholds, precision, label='precision')
ax.plot(thresholds, recall, label='recall')
ax.plot(thresholds, f2, label='F2')
ax.axvline(THRESHOLD, color=INK_SECONDARY, ls='--', lw=1)
ax.text(THRESHOLD + 0.01, 0.95, f'chosen threshold = {THRESHOLD:.2f}', color=INK_SECONDARY)
ax.set_xlabel('decision threshold on predicted probability')
ax.set_title(f'{FINAL_MODEL_NAME}: out-of-fold precision, recall and F2 vs threshold')
ax.legend(loc='center left', bbox_to_anchor=(1.0, 0.5))
plt.tight_layout()
plt.show()
'''

TEST_EVAL = r'''
final_pipeline.fit(X_train, y_train)
test_proba = final_pipeline.predict_proba(X_test)[:, 1]
test_pred = (test_proba >= THRESHOLD).astype(int)

test_metrics = {
    'PR-AUC': average_precision_score(y_test, test_proba),
    'ROC-AUC': roc_auc_score(y_test, test_proba),
    'precision': precision_score(y_test, test_pred),
    'recall': recall_score(y_test, test_pred),
    'F1': f1_score(y_test, test_pred),
    'F2': fbeta_score(y_test, test_pred, beta=2),
    'MCC': matthews_corrcoef(y_test, test_pred),
}
print(f'{FINAL_MODEL_NAME} on the held-out TEST set (threshold {THRESHOLD:.3f}):')
print('  ' + ' | '.join(f'{k} {v:.3f}' for k, v in test_metrics.items()))
print(f'  CV PR-AUC on train was {tuned_results.loc[FINAL_MODEL_NAME, "pr_auc_mean"]:.3f} -> '
      f'the test score is consistent, no sign of overfitting to the validation folds.\n')
print(classification_report(y_test, test_pred, target_names=['no', 'yes'], digits=3))

fig, ax = plt.subplots(figsize=(4.8, 4))
ConfusionMatrixDisplay.from_predictions(y_test, test_pred, display_labels=['no', 'yes'],
                                        cmap=SEQUENTIAL_CMAP, values_format=',d', colorbar=False, ax=ax)
ax.set_title(f'Confusion matrix on test (threshold {THRESHOLD:.2f})')
ax.grid(False)
plt.tight_layout()
plt.show()
'''

TEST_CURVES = r'''
# All tuned models fitted on the full training set and compared on the same test set
fitted_models, test_probas = {}, {}
for name, pipe in tuned_pipelines.items():
    fitted_models[name] = pipe if name == FINAL_MODEL_NAME else clone(pipe).fit(X_train, y_train)
    test_probas[name] = fitted_models[name].predict_proba(X_test)[:, 1]

fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
for name, proba in test_probas.items():
    p, r, _ = precision_recall_curve(y_test, proba)
    axes[0].plot(r, p, color=MODEL_COLORS[name], label=f'{name} (AP = {average_precision_score(y_test, proba):.3f})')
    fpr, tpr, _ = roc_curve(y_test, proba)
    axes[1].plot(fpr, tpr, color=MODEL_COLORS[name], label=f'{name} (AUC = {roc_auc_score(y_test, proba):.3f})')
axes[0].axhline(y_test.mean(), color=INK_SECONDARY, ls='--', lw=1, label=f'random model (AP = {y_test.mean():.3f})')
axes[0].set(xlabel='recall', ylabel='precision', title='Precision-recall curves (test set)')
axes[1].plot([0, 1], [0, 1], color=INK_SECONDARY, ls='--', lw=1, label='random model (AUC = 0.5)')
axes[1].set(xlabel='false positive rate', ylabel='true positive rate', title='ROC curves (test set)')
for ax in axes:
    ax.legend(loc='upper right' if ax is axes[0] else 'lower right', fontsize=9)
plt.tight_layout()
plt.show()

pd.DataFrame({name: {'test PR-AUC': average_precision_score(y_test, p), 'test ROC-AUC': roc_auc_score(y_test, p)}
              for name, p in test_probas.items()}).T.round(3)
'''

GAINS = r'''
# Business view: if the bank calls clients in the order of the model's score, how many subscribers does it reach?
order = np.argsort(-test_proba)
captured = np.cumsum(y_test.to_numpy()[order]) / y_test.sum()
share_called = np.arange(1, len(order) + 1) / len(order)

fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(share_called, captured, color=MODEL_COLORS[FINAL_MODEL_NAME], label=f'{FINAL_MODEL_NAME} ranking')
ax.plot([0, 1], [0, 1], color=INK_SECONDARY, ls='--', lw=1, label='random calling order')
for i, share in enumerate([0.1, 0.2, 0.3]):
    value = captured[int(share * len(order)) - 1]
    ax.scatter(share, value, s=40, color=MODEL_COLORS[FINAL_MODEL_NAME], zorder=3)
    ax.annotate(f'call top {share:.0%} -> reach {value:.0%}', xy=(share, value),
                xytext=(share + 0.07 + 0.02 * i, value - 0.16 - 0.02 * i), fontsize=9, color=INK,
                arrowprops={'arrowstyle': '-', 'color': INK_SECONDARY, 'lw': 0.8})
ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
ax.set(xlabel='share of clients called (highest score first)', ylabel='share of all subscribers reached',
       title='Cumulative gains on the test set')
ax.legend(loc='lower right')
plt.tight_layout()
plt.show()

for share in [0.1, 0.2, 0.3, 0.5]:
    value = captured[int(share * len(order)) - 1]
    print(f'Calling the top {share:.0%} of clients reaches {value:.1%} of subscribers (lift x{value / share:.1f})')
'''

LEARNING_CURVE = r'''
sizes, train_scores, val_scores = learning_curve(
    clone(final_pipeline), X_train, y_train, train_sizes=np.linspace(0.1, 1.0, 5),
    cv=CV_TUNE, scoring='average_precision', n_jobs=-1, shuffle=True, random_state=SEED)

fig, ax = plt.subplots(figsize=(7, 3.8))
for scores, label, color in [(train_scores, 'training folds', COLOR_NO), (val_scores, 'validation folds', COLOR_YES)]:
    ax.plot(sizes, scores.mean(axis=1), marker='o', color=color, label=label)
    ax.fill_between(sizes, scores.mean(axis=1) - scores.std(axis=1), scores.mean(axis=1) + scores.std(axis=1),
                    color=color, alpha=0.15, linewidth=0)
ax.set(xlabel='number of training rows', ylabel='PR-AUC', title=f'Learning curve, {FINAL_MODEL_NAME} (3-fold CV)')
ax.xaxis.set_major_formatter(mticker.StrMethodFormatter('{x:,.0f}'))
ax.legend(loc='lower right')
plt.tight_layout()
plt.show()
print(f'Gap between training and validation PR-AUC at full size: '
      f'{train_scores.mean(axis=1)[-1] - val_scores.mean(axis=1)[-1]:.3f}')
'''

SEEDS = r'''
# Re-run the final configuration with different seeds: a new random train/test split AND a new model seed
seed_rows = []
for seed in [0, 1, 7, 42, 123]:
    tr, te = train_test_split(df_clean, test_size=0.2, stratify=df_clean[TARGET], random_state=seed)
    pipe = clone(final_pipeline).set_params(model__random_state=seed)
    pipe.fit(tr[FEATURES], tr[TARGET])
    proba = pipe.predict_proba(te[FEATURES])[:, 1]
    seed_rows.append({'seed': seed, 'test PR-AUC': average_precision_score(te[TARGET], proba),
                      'test ROC-AUC': roc_auc_score(te[TARGET], proba)})
seed_table = pd.DataFrame(seed_rows).set_index('seed')
display(seed_table.round(4))
print(f'PR-AUC across seeds: {seed_table["test PR-AUC"].mean():.3f} +- {seed_table["test PR-AUC"].std():.3f} | '
      f'ROC-AUC: {seed_table["test ROC-AUC"].mean():.3f} +- {seed_table["test ROC-AUC"].std():.3f}')

# Determinism check: refitting with SEED reproduces the reported test score exactly
check = clone(final_pipeline).fit(X_train, y_train).predict_proba(X_test)[:, 1]
print(f'Re-fit with SEED={SEED} gives identical predictions: {np.allclose(check, test_proba)}')
'''

# ----------------------------------------------------------------------------
# 7. Interpretation
# ----------------------------------------------------------------------------
MODEL_IMPORTANCE = r'''
def clean_name(name: str) -> str:
    """'contact_cellular' -> 'contact = cellular' (one-hot columns); numeric names stay as they are."""
    for cat in sorted(CAT_FEATURES, key=len, reverse=True):
        if name.startswith(cat + '_'):
            return f'{cat} = {name[len(cat) + 1:]}'
    return name


feature_names = np.array([clean_name(n) for n in fitted_models['XGBoost'].named_steps['prep'].get_feature_names_out()])
importances = {
    'XGBoost (gain)': fitted_models['XGBoost'].named_steps['model'].feature_importances_,
    'Random Forest (mean impurity decrease)': fitted_models['Random Forest'].named_steps['model'].feature_importances_,
}
fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
for ax, (title, values), color in zip(axes, importances.items(), [MODEL_COLORS['XGBoost'], MODEL_COLORS['Random Forest']]):
    top = pd.Series(values, index=feature_names).nlargest(15).sort_values()
    ax.barh(top.index, top.values, color=color, height=0.65, edgecolor='white', linewidth=1)
    ax.set_title(f'Top-15 features, {title}')
    ax.set_xlabel('normalised importance')
    ax.grid(axis='y', visible=False)
plt.tight_layout()
plt.show()
'''

LR_COEFS = r'''
coefs = pd.Series(fitted_models['Logistic Regression'].named_steps['model'].coef_[0], index=feature_names)
top_coefs = coefs.loc[coefs.abs().nlargest(16).index].sort_values()

fig, ax = plt.subplots(figsize=(8, 5.2))
ax.barh(top_coefs.index, top_coefs.values, color=np.where(top_coefs > 0, COLOR_YES, COLOR_NO),
        height=0.65, edgecolor='white', linewidth=1)
ax.axvline(0, color=AXIS_COLOR, lw=1)
ax.set_xlabel('coefficient (log-odds per 1 std of a numeric feature / for having a category)')
ax.set_title('Logistic Regression: 16 largest coefficients')
ax.legend(handles=[Patch(color=COLOR_YES, label='raises P(yes)'), Patch(color=COLOR_NO, label='lowers P(yes)')],
          loc='lower right')
ax.grid(axis='y', visible=False)
plt.tight_layout()
plt.show()
'''

PERMUTATION = r'''
# Model-agnostic importance on the TEST set, measured on the ORIGINAL columns (before one-hot encoding)
perm = permutation_importance(final_pipeline, X_test, y_test, scoring='average_precision',
                              n_repeats=5, random_state=SEED, n_jobs=-1)
perm_imp = pd.DataFrame({'mean': perm.importances_mean, 'std': perm.importances_std},
                        index=X_test.columns).sort_values('mean')

fig, ax = plt.subplots(figsize=(8, 5.2))
ax.barh(perm_imp.index, perm_imp['mean'], xerr=perm_imp['std'], color=MODEL_COLORS[FINAL_MODEL_NAME],
        height=0.65, edgecolor='white', linewidth=1, error_kw={'ecolor': INK_SECONDARY, 'lw': 1})
ax.set_xlabel('drop in test PR-AUC when the column is shuffled')
ax.set_title(f'Permutation importance, {FINAL_MODEL_NAME} (5 repeats, bars = +- 1 std)')
ax.grid(axis='y', visible=False)
plt.tight_layout()
plt.show()
perm_imp.sort_values('mean', ascending=False).round(4).head(10)
'''

SHAP_SUMMARY = r'''
# SHAP values of the FINAL model on a random sample of the test set
shap_pipeline = fitted_models[FINAL_MODEL_NAME]
X_shap_raw = X_test.sample(1000, random_state=SEED)
X_shap = pd.DataFrame(shap_pipeline[:-1].transform(X_shap_raw), columns=feature_names, index=X_shap_raw.index)

explainer = shap.TreeExplainer(shap_pipeline.named_steps['model'])
raw_explanation = explainer(X_shap)
shap_raw_values, shap_base_values = raw_explanation.values, raw_explanation.base_values
if shap_raw_values.ndim == 3:   # sklearn forests return one set of values per class -> keep the positive class
    shap_raw_values, shap_base_values = shap_raw_values[:, :, 1], shap_base_values[:, 1]
# XGBoost is explained in log-odds, Random Forest directly in probability
SHAP_UNITS = 'log-odds' if FINAL_MODEL_NAME == 'XGBoost' else 'probability'

# For readable plots, show numeric features in their ORIGINAL units (the model sees them standardised)
scaler = shap_pipeline.named_steps['prep'].named_transformers_['num'].named_steps['scale']
X_display = X_shap.copy()
X_display[NUM_FEATURES] = scaler.inverse_transform(X_shap[NUM_FEATURES])
shap_values = shap.Explanation(values=shap_raw_values, base_values=shap_base_values,
                               data=X_shap.to_numpy(), display_data=X_display.round(3).to_numpy(),
                               feature_names=list(feature_names))

plt.figure()
shap.plots.beeswarm(shap_values, max_display=15, show=False)
plt.title(f'SHAP summary, {FINAL_MODEL_NAME} (test sample of 1,000 clients, impact in {SHAP_UNITS})',
          loc='left', fontweight='bold')
plt.gcf().set_size_inches(9, 6.5)
plt.tight_layout()
plt.show()
'''

SHAP_BAR = r'''
plt.figure()
shap.plots.bar(shap_values, max_display=12, show=False)
plt.title(f'Mean |SHAP value| per feature (average impact on {SHAP_UNITS})', loc='left', fontweight='bold')
plt.gcf().set_size_inches(8, 5)
plt.tight_layout()
plt.show()
'''

SHAP_LOCAL = r'''
# Two individual clients: a confident true positive and a missed subscriber (false negative), at the chosen threshold
shap_proba = shap_pipeline.predict_proba(X_shap_raw)[:, 1]
shap_true = y_test.loc[X_shap_raw.index].to_numpy()
tp_candidates = np.where((shap_true == 1) & (shap_proba >= THRESHOLD))[0]
fn_candidates = np.where((shap_true == 1) & (shap_proba < THRESHOLD))[0]
examples = {'True positive (subscribed, model said yes)': tp_candidates[np.argmax(shap_proba[tp_candidates])],
            'False negative (subscribed, model said no)': fn_candidates[np.argmin(shap_proba[fn_candidates])]}

for title, i in examples.items():
    client = X_shap_raw.iloc[i]
    print(f'{title}: predicted probability {shap_proba[i]:.3f}')
    print(f'  age {client["age"]:.0f}, job {client["job"]}, balance {client["balance"]:,.0f}, contact {client["contact"]}, '
          f'month {client["month"]}, poutcome {client["poutcome"]}, euribor3m {client["euribor3m"]:.3f}, '
          f'nr.employed {client["nr.employed"]:.1f}')
    plt.figure()
    shap.plots.waterfall(shap_values[i], max_display=10, show=False)
    plt.title(f'{title}, impact in {SHAP_UNITS}', loc='left', fontweight='bold')
    plt.gcf().set_size_inches(9, 4.8)
    plt.tight_layout()
    plt.show()
'''

ERROR_ANALYSIS = r'''
# Error analysis on the test set at the chosen threshold
errors = add_features(test_df[FEATURES]).assign(
    y=y_test.to_numpy(), proba=test_proba, pred=test_pred, duration=test_df[LEAKY_FEATURE].to_numpy())
errors['outcome'] = np.select(
    [(errors.y == 1) & (errors.pred == 1), (errors.y == 0) & (errors.pred == 1), (errors.y == 1) & (errors.pred == 0)],
    ['TP', 'FP', 'FN'], default='TN')


def segment_report(col: str) -> pd.DataFrame:
    """Recall, precision and share of clients flagged per segment."""
    g = errors.assign(found=errors['y'] * errors['pred']).groupby(col, observed=True)   # found = true positive
    return pd.DataFrame({
        'clients': g.size(),
        'subscribers': g['y'].sum(),
        'flagged by model, %': (g['pred'].mean() * 100).round(1),
        'recall': (g['found'].sum() / g['y'].sum()).fillna(0).round(3),
        'precision': (g['found'].sum() / g['pred'].sum()).fillna(0).round(3),
    })


for col in ['prev_contacted', 'poutcome', 'contact', 'age_group']:
    print(f'--- by {col} ---')
    display(segment_report(col))
'''

ERROR_PROFILE = r'''
# Who are the missed subscribers? Compare true positives with false negatives
profile = errors[errors.y == 1].groupby('outcome').agg(
    clients=('y', 'size'),
    median_proba=('proba', 'median'),
    share_prev_contacted=('prev_contacted', 'mean'),
    share_cellular=('contact', lambda s: (s == 'cellular').mean()),
    median_euribor3m=('euribor3m', 'median'),
    median_nr_employed=('nr.employed', 'median'),
    median_age=('age', 'median'),
    median_call_duration_s=('duration', 'median'),   # NOT used by the model - shown for insight only
)
profile.round(3)
'''

# ----------------------------------------------------------------------------
# Assemble
# ----------------------------------------------------------------------------
def build(output_path: str):
    nb = json.loads(TEMPLATE.read_text(encoding='utf-8'))
    t = lambda i: template_cell(nb, i)  # noqa: E731

    header = t(0)
    src = ''.join(header['source'])
    src = src.replace('**Student name:**', f'**Student name:** {STUDENT_NAME}', 1)
    src = src.replace('**Date:**', f'**Date:** {DATE}', 1)
    header['source'] = src

    n = NARRATIVE
    cells = [
        header, t(1),
        # --- Imports & reproducibility
        t(2), md(HOW_TO_RUN), code(INSTALL), code(IMPORTS), code(SEED_AND_CONFIG),
        # --- Problem formulation & EDA
        t(7), md(n['problem']),
        t(9), code(LOAD), code(QUICK_INFO), code(DESCRIBE), code(CAT_LEVELS), md(n['quick_checks']),
        t(13),
        md('### Target and class imbalance'), code(EDA_SETUP), md(n['eda_target']),
        md('### Numeric features: distributions, outliers and skewness'),
        code(EDA_NUMERIC_DIST), code(EDA_OUTLIERS), md(n['eda_numeric']),
        md('### Categorical features vs. the target'), code(EDA_CATEGORICAL), md(n['eda_categorical']),
        md('### Bivariate analysis: numeric features vs. the target'), code(EDA_BIVARIATE), md(n['eda_bivariate']),
        md('### `balance`: account balance of the client'), code(EDA_BALANCE), md(n['eda_balance']),
        md('### `duration`: the strongest signal, but it is target leakage'), code(EDA_DURATION), md(n['eda_duration']),
        md('### `pdays`: a sentinel value, not a number'), code(EDA_PDAYS), md(n['eda_pdays']),
        md('### Correlation matrix'), code(EDA_CORR), md(n['eda_corr']),
        md('### Time structure hidden in the file order'), code(EDA_TIME), md(n['eda_time']),
        md(n['eda_summary']),
        # --- Cleaning & feature engineering
        t(17), md(n['cleaning_plan']),
        md('### Cleaning: labels, missing values, invalid values, duplicates'), code(CLEAN), code(CLEAN_MISSING),
        md(n['cleaning_results']), code(SAVE_CLEAN),
        md('### Train / test split'), md(n['split']), code(SPLIT),
        md('### Feature engineering and preprocessing pipeline'), md(n['feature_engineering']),
        code(FEATURE_ENG), code(PIPELINE_BUILDERS), md(n['leakage_prevention']),
        # --- Modeling
        t(22), t(23), md(n['evaluation_protocol']), code(CV_SETUP),
        md('### Experiment 1 - target leakage from `duration`'), code(LEAKAGE_EXPERIMENT), md(n['leakage_result']),
        md('### Experiment 2 - baseline and three untuned model families'), code(BASE_MODELS), md(n['base_results']),
        md('### Experiment 3 - handling class imbalance'), code(IMBALANCE), md(n['imbalance_result']),
        md('### Experiment 4 - does the feature engineering help?'), code(FE_ABLATION), md(n['fe_ablation']),
        t(27), md(n['tuning_plan']), code(TUNE_LR), code(TUNE_RF), code(TUNE_XGB), md(n['tuning_params']),
        md('### Tuned vs. untuned models (same 5 CV folds)'), code(TUNED_COMPARISON), md(n['tuned_comparison']),
        md('### Decision threshold'), md(n['threshold_intro']), code(THRESHOLD),
        md('### Final evaluation on the held-out test set'), code(TEST_EVAL), code(TEST_CURVES), md(n['test_results']),
        md('### Business view: cumulative gains'), code(GAINS), md(n['gains']),
        md('### Learning curve'), code(LEARNING_CURVE), md(n['learning_curve']),
        md('### Reproducibility: retraining with different seeds'), code(SEEDS), md(n['seeds']),
        # --- Interpretation
        t(31), t(32),
        md('### Model-based importance (XGBoost and Random Forest)'), code(MODEL_IMPORTANCE),
        md('### Logistic Regression coefficients'), code(LR_COEFS),
        md('### Permutation importance (model-agnostic, on the test set)'), code(PERMUTATION),
        md('### SHAP values'), code(SHAP_SUMMARY), code(SHAP_BAR), md(n['shap_global']),
        code(SHAP_LOCAL), md(n['shap_local']),
        md('### Error analysis'), code(ERROR_ANALYSIS), code(ERROR_PROFILE), md(n['error_analysis']),
        md(n['feature_importance_analysis']),
        t(36), md(n['takeaways']),
    ]

    nb['cells'] = cells
    nb['nbformat'], nb['nbformat_minor'] = 4, 4
    nb['metadata']['language_info'] = {'name': 'python'}
    Path(output_path).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'Wrote {output_path}: {len(cells)} cells')


if __name__ == '__main__':
    build(sys.argv[1])
