from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

FORMULA = "orders ~ week_no + festival + ad_spend_k + discount_pct"
NO_FESTIVAL = "orders ~ week_no + ad_spend_k + discount_pct"


def load_weekly(path="data/weekly_orders.csv"):
    """Load weekly orders CSV with parsed dates and 1-based week_no trend."""
    df = pd.read_csv(path, parse_dates=["week_start"])
    df["week_no"] = np.arange(1, len(df) + 1)
    return df


def time_split(df, test_weeks=16):
    """Split time-series chronologically into train and test without shuffling."""
    return df.iloc[:-test_weeks].copy(), df.iloc[-test_weeks:].copy()


def fit_model(train, formula=FORMULA):
    """Fit an OLS regression model on train using the given formula."""
    return smf.ols(formula, data=train).fit()


# AI-assisted (Antigravity), checked by me
def coef_table(results):
    """Return coefficient table with 95% confidence intervals and p-values."""
    ci = results.conf_int()
    table = pd.DataFrame(
        {
            "coef": results.params,
            "ci_low": ci[0],
            "ci_high": ci[1],
            "p_value": results.pvalues,
        }
    )
    return table.round(3)


def baseline_forecast(train, test):
    """Predict the mean of the last 8 training weeks for every test week."""
    mean_last_8 = float(train["orders"].tail(8).mean())
    return pd.Series(mean_last_8, index=test.index, dtype=float)


def mae(actual, predicted):
    """Mean absolute error rounded to 1 decimal."""
    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    return round(float(np.mean(np.abs(a - p))), 1)


def mape(actual, predicted):
    """Mean absolute percentage error in % rounded to 1 decimal."""
    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    mask = a != 0
    return round(float(np.mean(np.abs(a[mask] - p[mask]) / np.abs(a[mask])) * 100.0), 1)


# AI-assisted (Antigravity), checked by me
def what_if(results, week_no, festival, ad_spend_k, discount_pct):
    """Forecast one future week and return (mean, low, high) 95% prediction interval as ints."""
    row = pd.DataFrame(
        [
            {
                "week_no": week_no,
                "festival": festival,
                "ad_spend_k": ad_spend_k,
                "discount_pct": discount_pct,
            }
        ]
    )
    sf = results.get_prediction(row).summary_frame(alpha=0.05)
    return (
        int(round(float(sf["mean"].iloc[0]))),
        int(round(float(sf["obs_ci_lower"].iloc[0]))),
        int(round(float(sf["obs_ci_upper"].iloc[0]))),
    )


# AI-assisted (Antigravity), checked by me
def _save_forecast_chart(df, test, model_pred, base_pred, out_dir):
    """Plot actual weekly orders plus test-period model and baseline forecasts."""
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(df["week_start"], df["orders"], label="Actual orders", color="#1a365d", linewidth=1.8)
    ax.plot(
        test["week_start"],
        model_pred,
        label="OLS forecast (test)",
        color="#2f855a",
        linestyle="--",
        linewidth=2.0,
    )
    ax.plot(
        test["week_start"],
        base_pred,
        label="8-week baseline (test)",
        color="#c53030",
        linestyle=":",
        linewidth=2.0,
    )
    ax.set_title("Nesavu Handlooms Weekly Orders & Test Forecast")
    ax.set_xlabel("Week Start")
    ax.set_ylabel("Orders")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "forecast.png", dpi=150)
    plt.close(fig)


# AI-assisted (Antigravity), checked by me
def main(argv=None):
    """Fit weekly order models, print evaluation metrics and Pongal forecast, save chart."""
    args = sys.argv[1:] if argv is None else argv
    path = args[0] if args else "data/weekly_orders.csv"

    df = load_weekly(path)
    train, test = time_split(df, test_weeks=16)

    model = fit_model(train, FORMULA)
    model_pred = model.predict(test)
    base_pred = baseline_forecast(train, test)
    no_fest = fit_model(train, NO_FESTIVAL)

    print(
        f"Train weeks: {len(train)}, Test weeks: {len(test)} "
        f"(first test week: {test['week_start'].iloc[0].strftime('%Y-%m-%d')})"
    )
    print(f"Train R-squared: {model.rsquared:.3f}")
    print(coef_table(model).to_string())
    print(f"Test MAE: model {mae(test['orders'], model_pred):.1f}, baseline {mae(test['orders'], base_pred):.1f}")
    print(f"Test MAPE: model {mape(test['orders'], model_pred):.1f}%, baseline {mape(test['orders'], base_pred):.1f}%")
    print(f"NO_FESTIVAL ad_spend_k coef: {no_fest.params['ad_spend_k']:.3f}")

    full_model = fit_model(df, FORMULA)
    pongal = what_if(full_model, 107, 1, 25, 15)
    print(f"Pongal 2026 forecast (week 107): {pongal[0]} orders (95% PI {pongal[1]} to {pongal[2]})")

    out_dir = Path("out")
    out_dir.mkdir(parents=True, exist_ok=True)
    _save_forecast_chart(df, test, model_pred, base_pred, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
