from pathlib import Path
import sqlite3
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ORIGINAL_COLUMNS = [
    "order_id",
    "order_date",
    "customer_id",
    "state",
    "zone",
    "category",
    "quantity",
    "unit_price",
    "payment",
    "courier",
    "delivered_late",
    "returned",
]


def load_raw(path="data/orders.csv"):
    """Load raw orders CSV with every value as string."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


# AI-assisted (Antigravity), checked by me
def _clean_orders_with_counts(raw):
    """Apply R1-R8 cleaning rules and also return counts removed by R6 and R7."""
    df = raw.copy()

    # R1: strip leading and trailing spaces from every value
    for col in df.columns:
        df[col] = df[col].str.strip()

    # R2: category in Title case, payment in UPPER case
    df["category"] = df["category"].str.title()
    df["payment"] = df["payment"].str.upper()

    # R3: unit_price to integer
    df["unit_price"] = (
        df["unit_price"]
        .str.replace("Rs", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(int)
    )

    # R4: parse YYYY-MM-DD and DD-MM-YYYY explicitly without ambiguous guessing
    dt_iso = pd.to_datetime(df["order_date"], format="%Y-%m-%d", errors="coerce")
    dt_dmy = pd.to_datetime(df["order_date"], format="%d-%m-%Y", errors="coerce")
    df["order_date"] = dt_iso.fillna(dt_dmy)

    # R5: delivered_late and returned to 1/0
    df["delivered_late"] = (df["delivered_late"].str.lower() == "yes").astype(int)
    df["returned"] = (df["returned"].str.lower() == "yes").astype(int)

    # R6: drop repeated order_id rows, keeping the first
    before_r6 = len(df)
    df = df.drop_duplicates(subset=["order_id"], keep="first")
    r6_removed = before_r6 - len(df)

    # R7: quantity must be a whole number >= 1
    before_r7 = len(df)
    valid_qty = df["quantity"].str.fullmatch(r"\d+")
    df = df[valid_qty].copy()
    df["quantity"] = df["quantity"].astype(int)
    df = df[df["quantity"] >= 1].copy()
    r7_removed = before_r7 - len(df)

    # R8: revenue = quantity * unit_price (int), original columns then revenue, reset index
    df["revenue"] = (df["quantity"] * df["unit_price"]).astype(int)
    df = df[ORIGINAL_COLUMNS + ["revenue"]].reset_index(drop=True)
    return df, {"R6": r6_removed, "R7": r7_removed, "total": r6_removed + r7_removed}


def clean_orders(raw):
    """Return a new cleaned orders DataFrame without mutating raw."""
    cleaned, _ = _clean_orders_with_counts(raw)
    return cleaned


def cleaning_stats(raw):
    """Return how many rows were removed by R6 and R7."""
    _, counts = _clean_orders_with_counts(raw)
    return counts


# AI-assisted (Antigravity), checked by me
def kpis(df):
    """Compute summary KPIs from cleaned orders DataFrame."""
    orders = int(len(df))
    customers = int(df["customer_id"].nunique())
    revenue = int(df["revenue"].sum())
    aov = round(float(revenue) / orders, 2)
    orders_per_customer = df.groupby("customer_id")["order_id"].count()
    repeat_customers = int((orders_per_customer >= 2).sum())
    repeat_customer_pct = round(repeat_customers * 100.0 / customers, 1)
    late_pct = round(float(df["delivered_late"].mean()) * 100.0, 1)
    return_pct = round(float(df["returned"].mean()) * 100.0, 1)
    return {
        "orders": orders,
        "customers": customers,
        "revenue": revenue,
        "aov": aov,
        "repeat_customer_pct": repeat_customer_pct,
        "late_pct": late_pct,
        "return_pct": return_pct,
    }


# AI-assisted (Antigravity), checked by me
def late_rate_table(df):
    """Return late-delivery % (1 decimal) by courier and zone, plus overall All."""
    zones = ["Tamil Nadu", "Other South", "Rest of India"]
    pivoted = (
        df.groupby(["courier", "zone"])["delivered_late"]
        .mean()
        .mul(100.0)
        .unstack("zone")
    )
    table = pd.DataFrame(index=sorted(df["courier"].unique()))
    for zone in zones:
        table[zone] = pivoted[zone] if zone in pivoted.columns else 0.0
    table["All"] = df.groupby("courier")["delivered_late"].mean().mul(100.0)
    return table.round(1)


def run_queries(df, sql_path="queries.sql"):
    """Load df into an in-memory SQLite table called orders and run every '-- name:' query in sql_path."""
    con = sqlite3.connect(":memory:")
    table = df.copy()
    table["order_date"] = table["order_date"].dt.strftime("%Y-%m-%d")
    table.to_sql("orders", con, index=False)
    results, name, lines = {}, None, []
    for line in open(sql_path, encoding="utf-8").read().splitlines() + ["-- name: END"]:
        if line.strip().lower().startswith("-- name:"):
            if name and "".join(lines).strip():
                results[name] = pd.read_sql_query("\n".join(lines), con)
            name, lines = line.split(":", 1)[1].strip(), []
        else:
            lines.append(line)
    con.close()
    return results


# AI-assisted (Antigravity), checked by me
def _save_charts(monthly_df, late_table, out_dir):
    """Save monthly revenue and courier late-rate charts into out_dir."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(monthly_df["month"], monthly_df["revenue"], color="#2b6cb0")
    ax.set_title("Monthly Revenue (2025)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Revenue (Rs)")
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(out_dir / "monthly_revenue.png", dpi=150)
    plt.close(fig)

    ax = late_table.T.plot(kind="bar", figsize=(8.5, 4.5))
    ax.set_title("Late Delivery Rate by Zone and Courier (Simpson's Paradox)")
    ax.set_xlabel("Zone")
    ax.set_ylabel("Late Deliveries (%)")
    plt.xticks(rotation=0)
    ax.legend(title="Courier")
    plt.tight_layout()
    plt.savefig(out_dir / "late_by_courier.png", dpi=150)
    plt.close(ax.figure)


# AI-assisted (Antigravity), checked by me
def main(argv=None):
    """Run order cleaning, KPI summary, SQL queries, and chart generation."""
    args = sys.argv[1:] if argv is None else argv
    path = args[0] if args else "data/orders.csv"

    raw = load_raw(path)
    clean = clean_orders(raw)
    summary = kpis(clean)
    late_table = late_rate_table(clean)

    out_dir = Path("out")
    out_dir.mkdir(parents=True, exist_ok=True)

    clean_out = clean.copy()
    clean_out["order_date"] = clean_out["order_date"].dt.strftime("%Y-%m-%d")
    clean_out.to_csv(out_dir / "orders_clean.csv", index=False)

    sql_path = Path(__file__).resolve().parent / "queries.sql"
    query_results = run_queries(clean, str(sql_path))
    _save_charts(query_results["monthly_summary"], late_table, out_dir)

    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {summary['orders']}")
    print(f"Revenue: Rs {summary['revenue']}")
    print(f"Average order value: Rs {summary['aov']:.2f}")
    print(f"Repeat customers: {summary['repeat_customer_pct']:.1f}%")
    print(f"Late deliveries: {summary['late_pct']:.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
