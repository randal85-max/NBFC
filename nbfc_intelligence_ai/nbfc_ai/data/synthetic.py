"""Synthetic DEMONSTRATION data. All names/IDs are fictional. NOT real customer data."""
from __future__ import annotations

import numpy as np
import pandas as pd

SECTORS = ["Manufacturing", "Trading", "Real Estate", "Agriculture", "Services", "Transport", "MSME Retail"]
CITIES = ["Mumbai", "Pune", "Nashik", "Surat", "Indore", "Jaipur", "Chennai", "Kochi"]
PRODUCTS = ["Term Loan", "Working Capital", "LAP", "Vehicle Loan", "Business Loan"]
LABEL = "SYNTHETIC DEMONSTRATION DATA - FICTIONAL, NOT REAL CUSTOMER INFORMATION"


def borrowers(n=50, seed=7) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    rows = []
    for i in range(1, n + 1):
        rows.append(dict(borrower_id=f"B{i:03d}", name=f"Demo Enterprise {i:03d} (Synthetic)",
                         constitution=r.choice(["Proprietorship", "Partnership", "Private Limited", "LLP"]),
                         pan=f"DEMO{i:05d}X", gstin=f"00DEMO{i:05d}Z0", sector=r.choice(SECTORS),
                         location=r.choice(CITIES), incorporation_year=int(r.integers(1998, 2022)),
                         data_label=LABEL))
    return pd.DataFrame(rows)


def loans(b: pd.DataFrame, seed=11) -> pd.DataFrame:
    """50 loan accounts spanning risk grades / DPD buckets (Stage 1/2/3)."""
    r = np.random.default_rng(seed)
    rows = []
    for i, br in enumerate(b.itertuples(), 1):
        u = r.random()
        dpd = 0 if u < .62 else int(r.integers(1, 30)) if u < .74 else int(r.integers(31, 89)) if u < .88 else int(r.integers(90, 400))
        grade = "AB"[r.integers(0, 2)] if dpd == 0 else "C" if dpd < 30 else "D" if dpd < 90 else "E"
        san = float(r.choice([5, 10, 15, 25, 40, 60]) * 1e5)
        out = san * float(r.uniform(.35, .95))
        sec = out * float(r.uniform(.9, 1.8))
        rows.append(dict(
            loan_id=f"L{i:04d}", borrower_id=br.borrower_id, product=r.choice(PRODUCTS),
            sanctioned_amount=san, disbursed_amount=san, outstanding_principal=round(out, 2),
            interest_receivable=round(out * 0.01 * min(dpd, 180) / 30 * 0.9, 2),
            emi_amount=round(san / 48 * 1.35, 2), interest_rate=float(r.uniform(.12, .22)),
            eir=float(r.uniform(.13, .23)), dpd=dpd, overdue_amount=round(out * min(dpd, 180) / 1800, 2),
            collateral_value=round(sec, 2), security_type=r.choice(["Property", "Vehicle", "Stock", "Unsecured"]),
            sector=br.sector, location=br.location, risk_grade=grade,
            origination_grade="B" if grade in "DE" else grade, remaining_years=float(r.integers(1, 6)),
            watchlist=bool(30 <= dpd < 90 and r.random() < .5), restructured=bool(r.random() < .05),
            prev_stage=1 if dpd < 30 else 2 if dpd < 90 else 3, prev_provision=0.0,
            data_label=LABEL))
    d = pd.DataFrame(rows)
    d.loc[d["security_type"] == "Unsecured", "collateral_value"] = 0.0
    return d


def financials(b: pd.DataFrame, seed=21) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    rows = []
    for br in b.itertuples():
        rev = float(r.uniform(1, 12) * 1e7)
        for y in range(2021, 2026):
            rev *= float(r.uniform(.95, 1.15))
            m = float(r.uniform(.07, .2))
            ebitda = rev * m
            dep, intr = rev * .03, rev * float(r.uniform(.01, .04))
            pbt = ebitda - dep - intr
            pat = pbt * .75 if pbt > 0 else pbt
            tnw = rev * float(r.uniform(.2, .5))
            debt = tnw * float(r.uniform(.5, 2.5))
            rows.append(dict(borrower_id=br.borrower_id, fy=y, revenue=rev, ebitda=ebitda, depreciation=dep,
                             interest=intr, pbt=pbt, pat=pat, tangible_net_worth=tnw, total_debt=debt,
                             current_assets=rev * .3, current_liabilities=rev * .2, data_label=LABEL))
    return pd.DataFrame(rows)


def bank_statement(months=12, seed=3, stressed=False) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    bal, rows = 800000.0, []
    start = pd.Timestamp("2025-01-01")
    for m in range(months):
        base = start + pd.DateOffset(months=m)
        def add(day, nar, dr=0.0, cr=0.0):
            nonlocal bal
            bal += cr - dr
            rows.append(dict(Date=(base + pd.Timedelta(days=day)).strftime("%d-%m-%Y"),
                             Narration=nar, Debit=dr or "", Credit=cr or "", Balance=round(bal, 2)))
        for k in range(r.integers(4, 8)):
            add(int(r.integers(1, 26)), f"NEFT-CUSTOMER{k} INVOICE PAYMENT", cr=round(float(r.uniform(1.5, 6)) * 1e5 * (0.6 if stressed else 1), 2))
        if m == 2:
            add(5, "TERM LOAN DISBURSEMENT CR", cr=1500000.0)
        if m == 4:
            add(6, "CAPITAL INTRODUCED BY PROMOTER", cr=300000.0)
        add(8, "SELF TRF TO OWN A/C SB", dr=200000.0)
        add(8, "SELF TRF FROM OWN A/C CA", cr=200000.0)
        if r.random() < .5:
            add(12, "CASH DEPOSIT CDM", cr=round(float(r.uniform(.5, 2)) * 1e5, 2))
        add(2, "SALARY PAYMENT STAFF", dr=250000.0)
        add(3, "OFFICE RENT", dr=60000.0)
        add(10, "NACH LOAN EMI HDFC TL", dr=85000.0)
        add(15, "GST PAYMENT CHALLAN", dr=round(float(r.uniform(.4, .9)) * 1e5, 2))
        for k in range(r.integers(3, 6)):
            add(int(r.integers(1, 27)), f"NEFT-VENDOR{k} PURCHASE", dr=round(float(r.uniform(.8, 3)) * 1e5, 2))
        add(20, "ATM CASH WDL", dr=round(float(r.uniform(.2, .8)) * 1e5, 2))
        if stressed and m % 3 == 1:
            add(11, "NACH EMI RETURN INSUFFICIENT FUNDS", cr=0.0)
            add(11, "RETURN CHARGES INSUFF FUNDS", dr=590.0)
    df = pd.DataFrame(rows)
    df["_d"] = pd.to_datetime(df["Date"], dayfirst=True)
    return df.sort_values("_d", kind="stable").drop(columns="_d").reset_index(drop=True)


def labelled_history(n=3000, seed=5) -> pd.DataFrame:
    """Synthetic labelled history for demonstrating the ML pipeline only.
    Outcome is generated from a hidden stochastic process, so any metrics computed
    on it demonstrate the machinery, NOT real-world predictive power."""
    r = np.random.default_rng(seed)
    df = pd.DataFrame({
        "dpd": np.where(r.random(n) < .7, 0, r.integers(1, 120, n)),
        "overdue_ratio": r.beta(1, 8, n), "late_payments_12m": r.poisson(1.2, n),
        "bounces_12m": r.poisson(.4, n), "ltv": r.uniform(.3, 1.3, n), "leverage": r.uniform(.5, 7, n),
        "credit_decline_pct": r.uniform(-10, 60, n), "restructured_count": r.poisson(.15, n),
        "emi_to_income": r.uniform(.1, .8, n), "sector_stress": r.uniform(0, 1, n)})
    z = (-4.2 + .025 * df.dpd + 2.0 * df.overdue_ratio + .25 * df.late_payments_12m + .5 * df.bounces_12m
         + 1.2 * (df.ltv - .8) + .15 * df.leverage + .02 * df.credit_decline_pct + .6 * df.restructured_count
         + 1.0 * df.emi_to_income + .8 * df.sector_stress + r.normal(0, .8, n))
    df["default_flag"] = (r.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    df["data_label"] = LABEL
    return df


def ews_snapshot(loan_df: pd.DataFrame, seed=9) -> pd.DataFrame:
    """Derive EWI features for the 50 demo loans."""
    r = np.random.default_rng(seed)
    d = loan_df.copy()
    n = len(d)
    d["overdue_ratio"] = (d["overdue_amount"] / d["outstanding_principal"]).clip(0, 1)
    d["late_payments_12m"] = np.where(d.dpd > 0, r.integers(2, 9, n), r.integers(0, 2, n))
    d["bounces_12m"] = np.where(d.dpd > 30, r.integers(1, 5, n), 0)
    d["ltv"] = np.where(d.collateral_value > 0, d.outstanding_principal / d.collateral_value.replace(0, np.nan), 1.5).clip(0, 3)
    d["leverage"] = r.uniform(1, 6, n)
    d["credit_decline_pct"] = np.where(d.dpd > 0, r.uniform(10, 60, n), r.uniform(-10, 15, n))
    d["restructured_count"] = d["restructured"].astype(int)
    d["emi_to_income"] = r.uniform(.15, .7, n)
    d["sector_stress"] = d["sector"].map({s: v for s, v in zip(SECTORS, np.linspace(.1, .8, len(SECTORS)))})
    return d
