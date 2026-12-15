import pandas as pd
import pytest

import abtest
import analysis
import forecast
import stats_utils


@pytest.fixture(scope="module")
def orders():
    return analysis.clean_orders(analysis.load_raw("data/orders.csv"))


def test_clean_orders_row_count(orders):
    assert len(orders) == 1196


def test_pct_change_uses_old_value():
    assert stats_utils.pct_change(200, 250) == 25.0


def test_sample_size_per_group():
    assert abtest.sample_size_per_group(0.04, 0.008) == 10317


def test_forecast_split():
    train, test = forecast.time_split(forecast.load_weekly())
    assert (len(train), len(test)) == (88, 16)


# ---- my own tests below ----


def test_pct_change_decrease():
    assert stats_utils.pct_change(250, 200) == -20.0


def test_sample_std_divides_by_n_minus_1():
    assert stats_utils.sample_std([2, 4, 4, 4, 5, 5, 7, 9]) == 2.138


def test_proportion_ci_uses_sqrt_n():
    assert stats_utils.proportion_ci(48, 1200) == (0.0289, 0.0511)


def test_two_sided_p_symmetric():
    assert stats_utils.two_sided_p(1.96) == 0.05
    assert stats_utils.two_sided_p(-2.896) == 0.0038
    assert stats_utils.two_sided_p(0) == 1.0


def test_bonferroni_multiplies_and_caps():
    assert stats_utils.bonferroni([0.0001, 0.1343, 0.0384]) == [0.0003, 0.4029, 0.1152]
    assert stats_utils.bonferroni([0.02, 0.5]) == [0.04, 1.0]
    assert stats_utils.bonferroni([0.6, 0.7]) == [1.0, 1.0]


def test_mape_skips_zero_actual():
    assert stats_utils.mape([100, 0, 200], [90, 5, 230]) == 12.5


# AI-assisted (Antigravity), checked by me
def test_load_raw_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        analysis.load_raw("data/does_not_exist.csv")


# AI-assisted (Antigravity), checked by me
def test_clean_orders_custom_csv_and_no_mutation(tmp_path):
    csv_file = tmp_path / "custom_orders.csv"
    csv_file.write_text(
        "\n".join(
            [
                "order_id,order_date,customer_id,state,zone,category,quantity,unit_price,payment,courier,delivered_late,returned",
                ' NH1 ,07-04-2025, C1 ,Tamil Nadu,Tamil Nadu, saree ,2,"Rs 1,250", card ,Vel Couriers,yes,No',
                'NH1,07-04-2025,C1,Tamil Nadu,Tamil Nadu,saree,2,"Rs 1,250",card,Vel Couriers,yes,No',
                "NH2,2025-04-08,C2,Kerala,Other South,dhoti,0,500,upi,SwiftShip,No,No",
            ]
        ),
        encoding="utf-8",
    )
    raw = analysis.load_raw(str(csv_file))
    raw_before = raw.copy(deep=True)
    clean = analysis.clean_orders(raw)

    pd.testing.assert_frame_equal(raw, raw_before)
    assert len(clean) == 1
    assert clean.loc[0, "order_id"] == "NH1"
    assert clean.loc[0, "order_date"] == pd.Timestamp("2025-04-07")
    assert clean.loc[0, "category"] == "Saree"
    assert clean.loc[0, "payment"] == "CARD"
    assert clean.loc[0, "unit_price"] == 1250
    assert clean.loc[0, "delivered_late"] == 1
    assert clean.loc[0, "returned"] == 0
    assert clean.loc[0, "revenue"] == 2500


def test_kpis_keys_and_values(orders):
    res = analysis.kpis(orders)
    assert set(res.keys()) == {
        "orders",
        "customers",
        "revenue",
        "aov",
        "repeat_customer_pct",
        "late_pct",
        "return_pct",
    }
    assert res["orders"] == 1196
    assert res["customers"] == 329
    assert res["revenue"] == 2926610
    assert res["aov"] == 2447.0
    assert res["repeat_customer_pct"] == 65.3
    assert res["late_pct"] == 13.0
    assert res["return_pct"] == 5.9


def test_late_rate_table_values(orders):
    tbl = analysis.late_rate_table(orders)
    assert list(tbl.index) == ["SwiftShip", "Vel Couriers"]
    assert list(tbl.columns) == ["Tamil Nadu", "Other South", "Rest of India", "All"]
    assert tbl.loc["SwiftShip"].to_dict() == {
        "Tamil Nadu": 4.6,
        "Other South": 10.3,
        "Rest of India": 23.0,
        "All": 15.9,
    }
    assert tbl.loc["Vel Couriers"].to_dict() == {
        "Tamil Nadu": 7.0,
        "Other South": 15.0,
        "Rest of India": 33.3,
        "All": 10.8,
    }


def test_run_queries_results(orders):
    res = analysis.run_queries(orders, "queries.sql")
    assert set(res.keys()) == {
        "revenue_by_category",
        "top_customers",
        "monthly_summary",
        "late_by_courier_zone",
    }
    assert res["revenue_by_category"].iloc[0]["category"] == "Saree"
    assert len(res["top_customers"]) == 5
    assert res["top_customers"].iloc[0]["customer_id"] == "C1469"
    assert len(res["monthly_summary"]) == 12
    assert len(res["late_by_courier_zone"]) == 6


def test_analysis_main_stdout(capsys):
    rc = analysis.main(["data/orders.csv"])
    assert rc == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines == [
        "Raw rows: 1212",
        "Clean rows: 1196",
        "Revenue: Rs 2926610",
        "Average order value: Rs 2447.00",
        "Repeat customers: 65.3%",
        "Late deliveries: 13.0%",
    ]


def test_srm_and_proportion_test_two_sided():
    assert abtest.srm_check(5000, 5300) == 0.0031
    fwd = abtest.proportion_test(200, 5000, 250, 5000)
    rev = abtest.proportion_test(250, 5000, 200, 5000)
    assert fwd == {
        "rate_a": 0.04,
        "rate_b": 0.05,
        "diff": 0.01,
        "z": 2.412,
        "p_value": 0.0159,
        "ci_low": 0.0019,
        "ci_high": 0.0181,
    }
    assert rev["diff"] == -0.01
    assert rev["z"] == -2.412
    assert rev["p_value"] == 0.0159


def test_revenue_test_and_segment_report():
    df = abtest.load_experiment("data/experiment.csv")
    rev = abtest.revenue_test(df)
    assert set(rev.keys()) == {"mean_a", "mean_b", "t", "p_value"}
    assert rev["mean_a"] == 78.45
    assert rev["mean_b"] == 81.56
    assert rev["p_value"] == 0.5886

    seg = abtest.segment_report(df, by="device")
    assert list(seg.index) == ["Android", "Desktop", "iOS"]
    assert list(seg.columns) == [
        "users_a",
        "users_b",
        "rate_a_pct",
        "rate_b_pct",
        "diff_pts",
        "p_value",
        "p_bonferroni",
    ]
    assert seg.loc["iOS", "p_bonferroni"] == 0.1152


def test_time_split_no_shuffle_and_baseline():
    df = forecast.load_weekly("data/weekly_orders.csv")
    train, test = forecast.time_split(df, test_weeks=16)
    assert train["week_start"].max() < test["week_start"].min()
    base = forecast.baseline_forecast(train, test)
    assert base.index.equals(test.index)
    assert len(base) == 16


def test_forecast_metrics_and_what_if():
    assert forecast.mae([10, 20], [12, 17]) == 2.5
    assert forecast.mape([100, 200], [110, 180]) == 10.0
    df = forecast.load_weekly("data/weekly_orders.csv")
    full_model = forecast.fit_model(df)
    assert forecast.what_if(full_model, 107, 1, 25, 15) == (721, 680, 761)
