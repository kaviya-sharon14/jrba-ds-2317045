# Nesavu Handlooms – JRBA Data Scientist

End-to-end data cleaning, SQL analysis, A/B testing, weekly order forecasting, and statistical debugging for **Nesavu Handlooms** (Erode).

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows (or: source .venv/bin/activate on Mac/Linux)
pip install -r requirements.txt
```

## Commands

| Command | What it prints | What it writes |
| --- | --- | --- |
| `python analysis.py` | Raw/clean row counts, total revenue, AOV, repeat customer %, and late delivery % | `out/orders_clean.csv`, `out/monthly_revenue.png`, `out/late_by_courier.png` |
| `python abtest.py` | Group counts, SRM p-value, required sample size, conversion lift & 95% CI, Welch revenue test, and device segment table | Console output only |
| `python forecast.py` | Train/test split, R-squared, OLS coefficient table, model vs baseline MAE/MAPE, no-festival `ad_spend_k` coef, and Pongal 2026 prediction interval | `out/forecast.png` |

## Running Tests

```bash
python -m pytest -v
```

## Files

- `analysis.py` – Order cleaning (8 rules), KPIs, courier late-rate table, SQLite query runner, and charts
- `queries.sql` – 4 named SQL queries (`revenue_by_category`, `top_customers`, `monthly_summary`, `late_by_courier_zone`)
- `abtest.py` – Sample size, SRM check, two-proportion z-test, Welch t-test, and Bonferroni-adjusted segment report
- `AB_TEST_MEMO.md` – One-page plain-English decision memo for Mr. Senthil Kumar
- `forecast.py` – Chronological split, OLS regression, 8-week baseline, MAE/MAPE, what-if prediction interval, and chart
- `stats_utils.py` – Debugged statistics helper module (6 bugs fixed)
- `tests/test_ds.py` – Automated pytest suite covering all 4 modules
- `BUGS.md` – Summary table of the 6 bugs fixed in `stats_utils.py`
- `data/` – Unmodified starter CSVs (`orders.csv`, `experiment.csv`, `weekly_orders.csv`)
- `.github/workflows/tests.yml` – GitHub Actions CI workflow

## Tools & AI Used

- Python 3.12+, `pandas`, `numpy`, `scipy`, `statsmodels`, `matplotlib`, `pytest`, and `sqlite3`
- AI assistance: Antigravity (all AI-assisted code blocks are marked and verified against tests and expected outputs)
