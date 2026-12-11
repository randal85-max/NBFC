"""Tests use independently derived benchmarks (closed-form / hand calculation), not the engine itself."""
import math
import numpy as np
import pandas as pd
import pytest

from nbfc_ai.core.finance import build_schedule, npv, irr, dscr, periodic_payment
from nbfc_ai.core.ratios import Financials, compute_ratios
from nbfc_ai.core.projections import BaseYear, Assumptions, LoanSpec, project


def test_emi_matches_closed_form():
    # Hand benchmark: 10,00,000 @12% p.a., 12 monthly instalments -> EMI = 88,848.79
    r = build_schedule(1_000_000, 0.12, 1, "monthly")
    assert r.table["instalment"].iloc[0] == pytest.approx(88848.79, abs=0.01)
    assert r.total_interest == pytest.approx(66185.48, abs=0.5)
    assert r.reconciles


def test_quarterly_schedule_and_year_bucket():
    r = build_schedule(1_000_000, 0.10, 2, "quarterly")
    assert len(r.table) == 8
    i = 0.025
    assert r.table["instalment"].iloc[0] == pytest.approx(1_000_000 * i / (1 - (1 + i) ** -8), abs=0.01)
    assert r.table.groupby("year")["principal"].sum().sum() == pytest.approx(1_000_000, abs=0.01)


def test_halfyearly_equal_principal():
    r = build_schedule(600_000, 0.10, 3, "half-yearly", method="equal_principal")
    assert all(abs(p - 100_000) < 0.01 for p in r.table["principal"])
    assert r.table["interest"].iloc[0] == pytest.approx(30_000)  # 600000*0.05


def test_moratorium_serviced_and_capitalised():
    s = build_schedule(1_000_000, 0.12, 2, "monthly", moratorium_periods=6)
    assert (s.table["principal"].iloc[:6] == 0).all()
    assert s.table["interest"].iloc[0] == pytest.approx(10_000)
    assert s.reconciles and s.capitalised_interest == 0
    c = build_schedule(1_000_000, 0.12, 2, "monthly", moratorium_periods=6, moratorium_interest="capitalised")
    expected = 1_000_000 * (1.01 ** 6)           # independent: compound 6 months
    assert c.table["opening"].iloc[6] == pytest.approx(expected, abs=0.01)
    assert c.total_principal == pytest.approx(expected, abs=0.01)
    assert c.reconciles


def test_zero_rate_and_invalid():
    r = build_schedule(120_000, 0.0, 1, "monthly")
    assert r.table["instalment"].iloc[0] == pytest.approx(10_000)
    with pytest.raises(ValueError):
        build_schedule(100, 0.1, 1, "monthly", moratorium_periods=12)


def test_npv_irr_benchmarks():
    cf = [-1000, 300, 400, 500]
    assert npv(0.10, cf) == pytest.approx(-1000 + 300 / 1.1 + 400 / 1.21 + 500 / 1.331, abs=1e-6)
    assert irr([-100, 110]) == pytest.approx(0.10, abs=1e-6)
    assert irr([-1000, 0, 0, 1331]) == pytest.approx(0.10, abs=1e-6)
    assert irr([100, 200]) is None


def test_dscr():
    assert dscr(pat=50, depreciation=20, interest_term_loan=30, principal_repayment=70) == pytest.approx(1.0)
    assert dscr(1, 1, 0, 0) is None


def test_ratios():
    f = Financials(revenue=1000, ebitda=200, depreciation=50, interest=30, pbt=120, pat=90,
                   current_assets=400, inventory=100, current_liabilities=200, short_term_borrowings=100,
                   long_term_debt=200, total_outside_liabilities=500, tangible_net_worth=250,
                   capital_employed=600, principal_repayment=60, current_assets_excl_cash=350,
                   current_liabilities_excl_bank=100)
    r = {x["name"]: x["value"] for x in compute_ratios(f)}
    assert r["Current Ratio"] == pytest.approx(2.0)
    assert r["Quick Ratio"] == pytest.approx(1.5)
    assert r["Debt Equity Ratio"] == pytest.approx(1.2)
    assert r["TOL / TNW"] == pytest.approx(2.0)
    assert r["Interest Coverage Ratio"] == pytest.approx(5.0)
    assert r["DSCR"] == pytest.approx((90 + 50 + 30) / (30 + 60))
    assert r["EBITDA Margin %"] == pytest.approx(20)
    assert r["ROCE %"] == pytest.approx(25)
    assert r["ROE %"] == pytest.approx(36)
    assert r["Working Capital Gap"] == 250
    assert r["Total Debt / EBITDA"] == pytest.approx(1.5)


BASE = BaseYear(1000e5, .65, 150e5, 300e5, 60e5, 150e5, 20e5, 40e5, 50e5, 20e5, 100e5, 80e5, 320e5)


@pytest.mark.parametrize("years", [5, 7, 10])
@pytest.mark.parametrize("mi", ["serviced", "capitalised"])
def test_projection_integrity(years, mi):
    a = Assumptions(years=years, capex=[200e5], proposed_loan=LoanSpec(200e5, .12, 5, "quarterly", 4, mi))
    r = project(BASE, a)
    assert all(r["checks"].values()), r["checks"]
    assert len(r["pl"]) == years
    # independent check: DSCR year-1 from components
    y1 = r["debt_service"].iloc[0]
    pl = r["pl"].iloc[0]
    cap = r["schedules"]["proposed"]["capitalised"].iloc[:4].sum() if mi == "capitalised" else 0
    exp = (pl.pat + pl.depreciation + y1.interest_tl + cap) / (y1.interest_tl + y1.principal)
    assert y1.dscr == pytest.approx(exp, rel=1e-9)


def test_projection_rejects_unbalanced_opening():
    bad = BaseYear(1000e5, .65, 150e5, 300e5, 60e5, 150e5, 20e5, 40e5, 50e5, 20e5, 100e5, 80e5, 400e5)
    with pytest.raises(ValueError):
        project(bad, Assumptions())


def test_projection_bad_horizon():
    with pytest.raises(ValueError):
        project(BASE, Assumptions(years=6))
