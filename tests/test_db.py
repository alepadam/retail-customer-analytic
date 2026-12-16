import pandas as pd
import pytest

from retail_analytics.db import DATA_CHECKS, match_cancellations, prepare_macro, prepare_raw_transactions, query


def test_prepare_drops_guests_and_duplicates(sample_workbook):
    df = prepare_raw_transactions(sample_workbook, verbose=False)
    assert df["customer_id"].notna().all()
    assert "<NA>" not in set(df["customer_id"])
    assert len(df) == len(sample_workbook) - 2          # one guest row, one duplicate
    assert df["row_id"].is_unique
    assert set(df["customer_id"]) == {"1", "2", "3", "4", "5"}


def test_cancellations_full_partial_manual_unmatched(sample_workbook):
    raw = prepare_raw_transactions(sample_workbook, verbose=False)
    adj, summary = match_cancellations(raw)
    by_invoice = adj.merge(raw[["row_id", "invoice"]], on="row_id").set_index("invoice")["cancelled_qty"]
    assert by_invoice["2001"] == 74215          # cancelled in full
    assert by_invoice["3001"] == 4              # partial
    assert by_invoice["4001"] == 60             # reversed by a manual credit
    assert "4003" not in by_invoice.index       # the corrected line stays
    assert summary.loc["unmatched", "cancellation_lines"] == 1


def test_clean_view_applies_cancellations_and_exclusions(engine):
    clean = query(engine, "SELECT invoice, stock_code, quantity FROM clean_transactions")
    assert "2001" not in set(clean["invoice"])                  # fully cancelled order gone
    assert clean.loc[clean["invoice"] == "3001", "quantity"].item() == 6
    assert "POST" not in set(clean["stock_code"])
    assert not clean["invoice"].str.startswith("C").any()


def test_rfm_one_row_per_customer_with_main_country(engine):
    rfm = query(engine, "SELECT * FROM customer_rfm")
    assert rfm["customer_id"].is_unique
    c1 = rfm.set_index("customer_id").loc["1"]
    assert c1["country"] == "United Kingdom"
    assert c1["frequency"] == 3
    assert c1["monetary"] == pytest.approx(6 * 2.55 * 2 + 2 * 12.75)
    assert rfm.set_index("customer_id").loc["4", "monetary"] == pytest.approx(649.50)


def test_data_checks_pass_on_clean_sample(engine):
    for name, sql in DATA_CHECKS.items():
        assert query(engine, sql).iloc[0]["n"] == 0, name


def _fred(dates, values, name):
    return pd.DataFrame({"observation_date": dates, name: values})


def test_macro_requires_full_coverage_and_never_backfills():
    cpi = _fred(pd.date_range("2009-01-01", "2011-12-01", freq="MS"), 100.0, "CPI")
    fx_late = _fred(pd.date_range("2021-01-01", "2021-03-01", freq="D"), 1.37, "DEXUSUK")
    with pytest.raises(ValueError, match="gbp_usd_rate"):
        prepare_macro(cpi, fx_late, ["2010-01", "2010-02"])


def test_macro_daily_fx_averaged_and_dots_ignored():
    cpi = _fred(pd.date_range("2010-01-01", "2010-02-01", freq="MS"), [100.0, 101.0], "CPI")
    fx = _fred(["2010-01-04", "2010-01-05", "2010-01-06", "2010-02-01"], ["1.5", ".", "1.7", "1.6"], "DEXUSUK")
    m = prepare_macro(cpi, fx, ["2010-01", "2010-02"]).set_index("year_month")
    assert m.loc["2010-01", "gbp_usd_rate"] == pytest.approx(1.6)
    assert len(m) == 2
