import math
from statistics import NormalDist
import sys

import pandas as pd
import scipy.stats


def load_experiment(path="data/experiment.csv"):
    """Load the A/B experiment CSV."""
    return pd.read_csv(path)


# AI-assisted (Antigravity), checked by me
def sample_size_per_group(p_base, mde, alpha=0.05, power=0.80):
    """Compute required sample size per group for a two-proportion z-test."""
    p1 = p_base
    p2 = p_base + mde
    p_bar = (p1 + p2) / 2.0
    z_a = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    z_b = NormalDist().inv_cdf(power)
    n = (
        (
            z_a * math.sqrt(2.0 * p_bar * (1.0 - p_bar))
            + z_b * math.sqrt(p1 * (1.0 - p1) + p2 * (1.0 - p2))
        )
        / mde
    ) ** 2
    return math.ceil(n)


def srm_check(n_a, n_b):
    """Check sample ratio mismatch against a 50/50 split."""
    return round(float(scipy.stats.chisquare([n_a, n_b]).pvalue), 4)


# AI-assisted (Antigravity), checked by me
def proportion_test(conv_a, n_a, conv_b, n_b):
    """Run a two-sided two-proportion z-test (pooled z, unpooled 95% CI)."""
    rate_a = conv_a / n_a
    rate_b = conv_b / n_b
    diff = rate_b - rate_a

    p_pool = (conv_a + conv_b) / (n_a + n_b)
    se_pool = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n_a + 1.0 / n_b))
    z = diff / se_pool
    p_value = 2.0 * (1.0 - NormalDist().cdf(abs(z)))

    se_unpooled = math.sqrt(
        rate_a * (1.0 - rate_a) / n_a + rate_b * (1.0 - rate_b) / n_b
    )
    ci_low = diff - 1.96 * se_unpooled
    ci_high = diff + 1.96 * se_unpooled

    return {
        "rate_a": round(rate_a, 4),
        "rate_b": round(rate_b, 4),
        "diff": round(diff, 4),
        "z": round(z, 3),
        "p_value": round(p_value, 4),
        "ci_low": round(ci_low, 4),
        "ci_high": round(ci_high, 4),
    }


def test_groups(df):
    """Run proportion_test for group B vs group A in df."""
    a = df[df["group"] == "A"]
    b = df[df["group"] == "B"]
    return proportion_test(int(a["converted"].sum()), int(len(a)), int(b["converted"].sum()), int(len(b)))


# AI-assisted (Antigravity), checked by me
def revenue_test(df):
    """Compare revenue per user between B and A using Welch's t-test."""
    a = df.loc[df["group"] == "A", "revenue"]
    b = df.loc[df["group"] == "B", "revenue"]
    res = scipy.stats.ttest_ind(b, a, equal_var=False)
    return {
        "mean_a": round(float(a.mean()), 2),
        "mean_b": round(float(b.mean()), 2),
        "t": round(float(res.statistic), 3),
        "p_value": round(float(res.pvalue), 4),
    }


# AI-assisted (Antigravity), checked by me
def segment_report(df, by="device"):
    """Compute per-segment conversion comparison with Bonferroni-adjusted p-values."""
    segments = sorted(df[by].unique())
    k = len(segments)
    rows = []
    for seg in segments:
        sub = df[df[by] == seg]
        a = sub[sub["group"] == "A"]
        b = sub[sub["group"] == "B"]
        n_a, n_b = int(len(a)), int(len(b))
        conv_a, conv_b = int(a["converted"].sum()), int(b["converted"].sum())
        res = proportion_test(conv_a, n_a, conv_b, n_b)
        p_val = res["p_value"]
        rows.append(
            {
                "users_a": n_a,
                "users_b": n_b,
                "rate_a_pct": round((conv_a / n_a) * 100.0, 2),
                "rate_b_pct": round((conv_b / n_b) * 100.0, 2),
                "diff_pts": round(((conv_b / n_b) - (conv_a / n_a)) * 100.0, 2),
                "p_value": p_val,
                "p_bonferroni": round(min(1.0, p_val * k), 4),
            }
        )
    table = pd.DataFrame(rows, index=segments)
    table.index.name = None
    return table


# AI-assisted (Antigravity), checked by me
def main(argv=None):
    """Run A/B test checks and print summary and segment breakdown."""
    args = sys.argv[1:] if argv is None else argv
    path = args[0] if args else "data/experiment.csv"
    df = load_experiment(path)

    n_a = int((df["group"] == "A").sum())
    n_b = int((df["group"] == "B").sum())
    srm = srm_check(n_a, n_b)
    needed = sample_size_per_group(0.04, 0.008)
    prop = test_groups(df)
    rev = revenue_test(df)
    table = segment_report(df, by="device")

    print(f"Users: A {n_a}, B {n_b} (SRM p-value {srm:.4f})")
    print(f"Needed per group for a 0.8-point lift from 4%: {needed}")
    print(
        f"Conversion: A {prop['rate_a'] * 100:.2f}%, B {prop['rate_b'] * 100:.2f}%, "
        f"lift {prop['diff'] * 100:+.2f} points (95% CI {prop['ci_low'] * 100:+.2f} to {prop['ci_high'] * 100:+.2f})"
    )
    print(f"z = {prop['z']:.3f}, p-value = {prop['p_value']:.4f}")
    print(
        f"Revenue per user: A Rs {rev['mean_a']:.2f}, B Rs {rev['mean_b']:.2f} "
        f"(Welch p-value {rev['p_value']:.4f})"
    )
    print(table.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
