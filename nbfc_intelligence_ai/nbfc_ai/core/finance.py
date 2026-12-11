"""Deterministic finance primitives: amortisation, NPV, IRR, DSCR.

All functions are pure and offline. Every schedule carries its own
reconciliation check so callers can prove that debt schedules tie out.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

FREQ = {"monthly": 12, "quarterly": 4, "half-yearly": 2, "yearly": 1}


@dataclass
class ScheduleResult:
    table: pd.DataFrame
    total_interest: float
    total_principal: float
    capitalised_interest: float
    reconciles: bool
    note: str = ""


def periodic_payment(principal: float, rate_per_period: float, n: int) -> float:
    """Standard annuity: P*i / (1-(1+i)^-n); P/n when i == 0."""
    if n <= 0:
        raise ValueError("Number of repayment periods must be positive")
    if abs(rate_per_period) < 1e-12:
        return principal / n
    return principal * rate_per_period / (1 - (1 + rate_per_period) ** (-n))


def build_schedule(principal: float, annual_rate: float, years: float,
                   frequency: str = "monthly", moratorium_periods: int = 0,
                   moratorium_interest: str = "serviced",
                   method: str = "emi") -> ScheduleResult:
    """Build a repayment schedule.

    years               total tenor INCLUDING moratorium
    moratorium_periods  number of periods (of `frequency`) with no principal
    moratorium_interest 'serviced' (interest paid) or 'capitalised' (added to loan)
    method              'emi' (equal instalments) or 'equal_principal'
    """
    if principal <= 0:
        raise ValueError("Principal must be positive")
    if frequency not in FREQ:
        raise ValueError(f"frequency must be one of {list(FREQ)}")
    if moratorium_interest not in ("serviced", "capitalised"):
        raise ValueError("moratorium_interest must be 'serviced' or 'capitalised'")
    ppy = FREQ[frequency]
    total_n = int(round(years * ppy))
    if moratorium_periods < 0 or moratorium_periods >= total_n:
        raise ValueError("Moratorium must be shorter than total tenor")
    i = annual_rate / ppy
    rep_n = total_n - moratorium_periods

    rows = []
    bal = float(principal)
    cap_total = 0.0
    # moratorium phase
    for k in range(1, moratorium_periods + 1):
        interest = bal * i
        if moratorium_interest == "capitalised":
            rows.append((k, bal, interest, 0.0, 0.0, bal + interest, interest))
            bal += interest
            cap_total += interest
        else:
            rows.append((k, bal, interest, 0.0, interest, bal, 0.0))
    # repayment phase (payment sized on balance after capitalisation)
    pmt = periodic_payment(bal, i, rep_n) if method == "emi" else None
    prin_fixed = bal / rep_n
    for j in range(1, rep_n + 1):
        k = moratorium_periods + j
        interest = bal * i
        principal_pay = (pmt - interest) if method == "emi" else prin_fixed
        if j == rep_n:  # clear residual rounding drift
            principal_pay = bal
        inst = principal_pay + interest
        rows.append((k, bal, interest, principal_pay, inst, bal - principal_pay, 0.0))
        bal -= principal_pay
    df = pd.DataFrame(rows, columns=["period", "opening", "interest", "principal",
                                     "instalment", "closing", "capitalised"])
    df["year"] = np.ceil(df["period"] / ppy).astype(int)
    tp = float(df["principal"].sum())
    ok = abs(tp - (principal + cap_total)) < 0.01 and abs(df["closing"].iloc[-1]) < 0.01
    return ScheduleResult(df, float(df["interest"].sum()), tp, cap_total, bool(ok),
                          "" if ok else "Schedule failed to reconcile")


def annual_summary(res: ScheduleResult, n_years: int) -> pd.DataFrame:
    """Aggregate schedule to year buckets 1..n_years (zeros beyond maturity)."""
    t = res.table
    g = t.groupby("year").agg(opening=("opening", "first"), interest=("interest", "sum"),
                              principal=("principal", "sum"),
                              closing=("closing", "last"),
                              capitalised=("capitalised", "sum"))
    g = g.reindex(range(1, n_years + 1))
    g["opening"] = g["opening"].fillna(0.0)
    for c in ("interest", "principal", "capitalised"):
        g[c] = g[c].fillna(0.0)
    g["closing"] = g["closing"].fillna(0.0)
    return g


def npv(rate: float, cashflows: Sequence[float], t0: bool = True) -> float:
    """NPV where cashflows[0] occurs at t=0 (t0=True) else at t=1."""
    cf = np.asarray(cashflows, dtype=float)
    start = 0 if t0 else 1
    return float(sum(c / (1 + rate) ** (k + start) for k, c in enumerate(cf)))


def irr(cashflows: Sequence[float], lo: float = -0.99, hi: float = 10.0) -> float | None:
    """IRR by bisection; None when no sign change (IRR undefined)."""
    cf = np.asarray(cashflows, dtype=float)
    if not (cf.min() < 0 < cf.max()):
        return None
    f = lambda r: npv(r, cf)
    flo, fhi = f(lo), f(hi)
    if flo * fhi > 0:
        return None
    for _ in range(300):
        mid = (lo + hi) / 2
        fm = f(mid)
        if abs(fm) < 1e-9:
            return mid
        if flo * fm < 0:
            hi, fhi = mid, fm
        else:
            lo, flo = mid, fm
    return (lo + hi) / 2


def dscr(pat: float, depreciation: float, interest_term_loan: float,
         principal_repayment: float, other_noncash: float = 0.0) -> float | None:
    """DSCR = (PAT + Depreciation + Interest on TL + other non-cash) /
              (Interest on TL + Principal repayment due)."""
    denom = interest_term_loan + principal_repayment
    if denom <= 0:
        return None
    return (pat + depreciation + interest_term_loan + other_noncash) / denom
