# Bank Marketing: who will subscribe to a term deposit?

ML course final project by Serhii Shevchenko.

A Portuguese bank sold term deposits by phone (41,188 calls, 2008-2010; only 11.3% of clients subscribed).
The goal is to rank clients **before the call** by their chance of subscribing, so the bank can call fewer people and still reach
most subscribers.

## Files

| File | What it is |
|---|---|
| `Bank_Marketing_Project_Serhii_Shevchenko.ipynb` | The project notebook, executed, with all outputs: EDA, cleaning, feature engineering, modeling, interpretation, conclusions |
| `bank_marketing_campaign.csv` | Raw dataset (41,188 rows x 22 columns) |
| `requirements.txt` | Package versions used for the executed notebook |
| `scripts/build_notebook.py` | Builds the notebook from the course template (`scripts/template.ipynb`) |
| `scripts/narrative.py` | Markdown text of the notebook (analysis and conclusions) |

## Results

| | Value |
|---|---|
| Main metric | PR-AUC (the classes are imbalanced, so accuracy is not used) |
| Models compared | baseline, Logistic Regression, Random Forest, XGBoost, all tuned with the same 5-fold CV and pipeline |
| Final model | tuned XGBoost (tied with Random Forest on CV; chosen by the one-standard-error rule as the cheaper model) |
| Test PR-AUC / ROC-AUC | 0.489 / 0.809 (baseline PR-AUC 0.113) |
| At the chosen threshold | finds 64% of subscribers while calling 18% of clients |
| Stability over 5 seeds | test PR-AUC 0.472 +- 0.013 |

The call `duration` is excluded because it is only known after the call (target leakage).

## How to run

**Google Colab:** upload the notebook and `bank_marketing_campaign.csv`, then *Runtime -> Run all* (about 10 minutes on a free
runtime). Missing packages are installed by the first code cell. The executed notebook was produced with Colab's library versions
(`requirements.txt`).

**Locally** (Python 3.13):

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows; on Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute Bank_Marketing_Project_Serhii_Shevchenko.ipynb --output executed.ipynb
```

A full run takes about 5 minutes on an 8-core laptop. All random seeds are fixed (`SEED = 42`), so the results are reproducible.
Newer library versions also run without errors; the numbers of the final XGBoost model stay the same, only the Random Forest
rows of the comparison tables change slightly.

To regenerate the notebook from the template: `python scripts/build_notebook.py Bank_Marketing_Project_Serhii_Shevchenko.ipynb`
(this writes the notebook without outputs; execute it afterwards).
