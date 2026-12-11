"""Driver-based integrated projections (P&L, Balance Sheet, Cash Flow).

Cash is derived from the cash-flow statement, NOT used as a plug, so the
balance-sheet identity check is a genuine integrity test.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import pandas as pd

from .finance import build_schedule, annual_summary, irr, npv, dscr


@dataclass
class BaseYear:
    revenue: float
    cogs_pct: float                 # COGS as fraction of revenue (variable)
    opex: float                     # fixed operating expense
    net_fixed_assets: float
    inventory: float
    receivables: float
    other_current_assets: float
    cash: float
    payables: float
    other_current_liabilities: float
    working_capital_loan: float
    existing_term_debt: float
    share_capital_reserves: float


@dataclass
class LoanSpec:
    principal: float
    annual_rate: float
    years: float
    frequency: str = "quarterly"
    moratorium_periods: int = 0
    moratorium_interest: str = "serviced"
    method: str = "emi"


@dataclass
class Assumptions:
    years: int = 5
    revenue_growth: float = 0.10
    cogs_pct: float | None = None   # override base
    opex_growth: float = 0.06
    dep_rate: float = 0.10
    capex: list[float] = field(default_factory=list)  # per year; padded with 0
    tax_rate: float = 0.25
    dividend_payout: float = 0.0
    debtor_days: float = 60
    inventory_days: float = 45
    creditor_days: float = 40
    wc_interest_rate: float = 0.11
    existing_debt_rate: float = 0.11
    existing_debt_years: float = 5
    proposed_loan: LoanSpec | None = None
    discount_rate: float = 0.12
    terminal_multiple: float = 0.0  # x EBITDA at end, 0 = none


def project(base: BaseYear, a: Assumptions) -> dict:
    n = a.years
    if n not in (5, 7, 10):
        raise ValueError("Projection horizon must be 5, 7 or 10 years")
    base_assets = (base.net_fixed_assets + base.inventory + base.receivables
                   + base.other_current_assets + base.cash)
    base_liabs = (base.share_capital_reserves + base.existing_term_debt + base.working_capital_loan
                  + base.payables + base.other_current_liabilities)
    if abs(base_assets - base_liabs) > 0.5:
        raise ValueError(f"Opening balance sheet does not balance: assets {base_assets:,.2f} "
                         f"vs liabilities+equity {base_liabs:,.2f}")
    capex = (list(a.capex) + [0.0] * n)[:n]
    cogs_pct = base.cogs_pct if a.cogs_pct is None else a.cogs_pct

    sched = {}
    if a.proposed_loan:
        L = a.proposed_loan
        sched["proposed"] = build_schedule(L.principal, L.annual_rate, L.years, L.frequency,
                                           L.moratorium_periods, L.moratorium_interest, L.method)
    if base.existing_term_debt > 0:
        sched["existing"] = build_schedule(base.existing_term_debt, a.existing_debt_rate,
                                           a.existing_debt_years, "quarterly")
    ann = {k: annual_summary(v, n) for k, v in sched.items()}

    rows_pl, rows_bs, rows_cf, rows_ff, rows_ds = [], [], [], [], []
    prev = dict(rev=base.revenue, opex=base.opex, fa=base.net_fixed_assets, inv=base.inventory,
                rec=base.receivables, oca=base.other_current_assets, cash=base.cash,
                pay=base.payables, ocl=base.other_current_liabilities,
                wc=base.working_capital_loan, eq=base.share_capital_reserves)
    prev_tl = {k: v.table.loc[0, "opening"] for k, v in sched.items() if k == "existing"}
    # proposed loan is disbursed at start of year 1
    prop_open = a.proposed_loan.principal if a.proposed_loan else 0.0
    cap_interest_total = 0.0
    fcff = []
    warnings = []
    for y in range(1, n + 1):
        rev = prev["rev"] * (1 + a.revenue_growth)
        cogs = rev * cogs_pct
        opex = prev["opex"] * (1 + a.opex_growth)
        ebitda = rev - cogs - opex
        cx = capex[y - 1]
        dep = a.dep_rate * (prev["fa"] + cx)
        fa = prev["fa"] + cx - dep
        int_prop = ann["proposed"].loc[y, "interest"] if "proposed" in ann else 0.0
        prin_prop = ann["proposed"].loc[y, "principal"] if "proposed" in ann else 0.0
        cap_prop = ann["proposed"].loc[y, "capitalised"] if "proposed" in ann else 0.0
        int_ex = ann["existing"].loc[y, "interest"] if "existing" in ann else 0.0
        prin_ex = ann["existing"].loc[y, "principal"] if "existing" in ann else 0.0
        int_wc = prev["wc"] * a.wc_interest_rate
        interest = int_prop + int_ex + int_wc
        cash_interest = interest - cap_prop       # capitalised interest is non-cash
        pbt = ebitda - dep - interest
        tax = max(0.0, pbt) * a.tax_rate
        pat = pbt - tax
        div = max(0.0, pat) * a.dividend_payout
        eq = prev["eq"] + pat - div
        inv = cogs * a.inventory_days / 365
        rec = rev * a.debtor_days / 365
        pay = cogs * a.creditor_days / 365
        d_nwc = (rec - prev["rec"]) + (inv - prev["inv"]) - (pay - prev["pay"])
        cfo = pat + dep + cap_prop - d_nwc
        cfi = -cx
        disb = prop_open if y == 1 else 0.0
        cff = disb - prin_prop - prin_ex - div
        net = cfo + cfi + cff
        cash = prev["cash"] + net
        if cash < 0:
            warnings.append(f"Year {y}: negative cash {cash:,.0f} - funding gap (not plugged)")
        tl_prop = ann["proposed"].loc[y, "closing"] if "proposed" in ann else 0.0
        tl_ex = ann["existing"].loc[y, "closing"] if "existing" in ann else 0.0
        assets = fa + inv + rec + prev["oca"] + cash
        liabs = eq + tl_prop + tl_ex + prev["wc"] + pay + prev["ocl"]
        diff = assets - liabs
        dscr_y = dscr(pat, dep, int_prop + int_ex, prin_prop + prin_ex, cap_prop)
        rows_pl.append(dict(year=y, revenue=rev, cogs=cogs, opex=opex, ebitda=ebitda,
                            depreciation=dep, interest=interest, pbt=pbt, tax=tax, pat=pat))
        rows_bs.append(dict(year=y, net_fixed_assets=fa, inventory=inv, receivables=rec,
                            other_current_assets=prev["oca"], cash=cash, total_assets=assets,
                            equity=eq, term_loan_proposed=tl_prop, term_loan_existing=tl_ex,
                            working_capital_loan=prev["wc"], payables=pay,
                            other_current_liabilities=prev["ocl"], total_liabilities=liabs,
                            difference=diff))
        rows_cf.append(dict(year=y, pat=pat, depreciation=dep, noncash_capitalised_interest=cap_prop,
                            change_in_nwc=-d_nwc, cfo=cfo, capex=-cx, cfi=cfi,
                            loan_disbursed=disb, principal_repaid=-(prin_prop + prin_ex),
                            dividends=-div, cff=cff, net_cash_flow=net,
                            opening_cash=prev["cash"], closing_cash=cash))
        rows_ff.append(dict(year=y, src_pat_dep=pat + dep + cap_prop, src_loans=disb,
                            src_total=pat + dep + cap_prop + disb,
                            use_capex=cx, use_nwc_increase=d_nwc,
                            use_repayment=prin_prop + prin_ex, use_dividend=div,
                            use_total=cx + d_nwc + prin_prop + prin_ex + div,
                            net_change_in_cash=net))
        rows_ds.append(dict(year=y, interest_tl=int_prop + int_ex, principal=prin_prop + prin_ex,
                            debt_service=int_prop + int_ex + prin_prop + prin_ex, dscr=dscr_y))
        ebit = ebitda - dep
        fcff.append(ebitda - max(0.0, ebit) * a.tax_rate - cx - d_nwc)
        prev.update(rev=rev, opex=opex, fa=fa, inv=inv, rec=rec, cash=cash, pay=pay, eq=eq)

    pl, bs, cf = map(pd.DataFrame, (rows_pl, rows_bs, rows_cf))
    ff, ds = pd.DataFrame(rows_ff), pd.DataFrame(rows_ds)
    t0 = -(a.proposed_loan.principal if a.proposed_loan else 0.0)
    flows = [t0] + fcff
    if a.terminal_multiple:
        flows[-1] += a.terminal_multiple * pl["ebitda"].iloc[-1]
    # Break-even in final year: fixed = opex + dep + interest; contribution ratio = 1 - cogs%
    last = pl.iloc[-1]
    contrib = 1 - cogs_pct
    bep = (last.opex + last.depreciation + last.interest) / contrib if contrib > 0 else None
    checks = {
        "balance_sheet_balances": bool((bs["difference"].abs() < 0.5).all()),
        "cash_ties_to_cf": bool(((bs["cash"] - cf["closing_cash"]).abs() < 0.01).all()),
        "debt_schedules_reconcile": all(s.reconciles for s in sched.values()),
    }
    return {
        "pl": pl, "bs": bs, "cf": cf, "fund_flow": ff, "debt_service": ds,
        "schedules": {k: v.table for k, v in sched.items()},
        "irr": irr(flows), "npv": npv(a.discount_rate, flows), "cashflows_for_irr": flows,
        "avg_dscr": float(ds["dscr"].dropna().mean()) if ds["dscr"].notna().any() else None,
        "min_dscr": float(ds["dscr"].dropna().min()) if ds["dscr"].notna().any() else None,
        "breakeven_revenue_final_year": bep,
        "breakeven_margin_of_safety_pct": None if not bep else 100 * (last.revenue - bep) / last.revenue,
        "checks": checks, "warnings": warnings,
    }


def sensitivity(base: BaseYear, a: Assumptions) -> pd.DataFrame:
    """Re-run the model under shocks; reports DSCR/profit impact (a scenario test, not a forecast)."""
    cases = [("Base", {}),
             ("Revenue growth -5pp", {"revenue_growth": a.revenue_growth - 0.05}),
             ("Revenue growth -10pp", {"revenue_growth": a.revenue_growth - 0.10}),
             ("COGS +3pp", {"cogs_pct": (base.cogs_pct if a.cogs_pct is None else a.cogs_pct) + 0.03}),
             ("Opex growth +5pp", {"opex_growth": a.opex_growth + 0.05})]
    if a.proposed_loan:
        cases.append(("Interest rate +2pp", {"proposed_loan": replace(a.proposed_loan,
                      annual_rate=a.proposed_loan.annual_rate + 0.02)}))
    out = []
    for name, kw in cases:
        r = project(base, replace(a, **kw))
        out.append({"scenario": name, "avg_dscr": r["avg_dscr"], "min_dscr": r["min_dscr"],
                    "final_year_pat": float(r["pl"]["pat"].iloc[-1]), "irr": r["irr"],
                    "npv": r["npv"], "bs_balances": r["checks"]["balance_sheet_balances"]})
    return pd.DataFrame(out)
