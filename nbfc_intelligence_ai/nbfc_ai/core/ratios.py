"""Financial ratio engine with formula text and visible workings."""
from __future__ import annotations

from dataclasses import dataclass, asdict


@dataclass
class Financials:
    """One year of statements (INR; consistent units)."""
    revenue: float = 0.0
    ebitda: float = 0.0
    depreciation: float = 0.0
    interest: float = 0.0
    pbt: float = 0.0
    tax: float = 0.0
    pat: float = 0.0
    current_assets: float = 0.0
    inventory: float = 0.0
    current_liabilities: float = 0.0
    short_term_borrowings: float = 0.0
    long_term_debt: float = 0.0          # incl. current maturities
    total_outside_liabilities: float = 0.0
    tangible_net_worth: float = 0.0
    capital_employed: float = 0.0
    principal_repayment: float = 0.0     # scheduled in the year
    current_liabilities_excl_bank: float = 0.0  # for working capital gap
    current_assets_excl_cash: float = 0.0

    def as_dict(self):
        return asdict(self)


def _div(n, d):
    return None if d in (0, None) or n is None else n / d


def compute_ratios(f: Financials) -> list[dict]:
    """Return list of {name, value, formula, working} dicts."""
    debt = f.short_term_borrowings + f.long_term_debt
    ebit = f.ebitda - f.depreciation
    out = []

    def add(name, value, formula, working):
        out.append({"name": name, "value": value, "formula": formula, "working": working})

    add("Current Ratio", _div(f.current_assets, f.current_liabilities),
        "Current Assets / Current Liabilities",
        f"{f.current_assets:,.2f} / {f.current_liabilities:,.2f}")
    add("Quick Ratio", _div(f.current_assets - f.inventory, f.current_liabilities),
        "(Current Assets - Inventory) / Current Liabilities",
        f"({f.current_assets:,.2f} - {f.inventory:,.2f}) / {f.current_liabilities:,.2f}")
    add("Debt Equity Ratio", _div(debt, f.tangible_net_worth),
        "(Short-term borrowings + Long-term debt) / Tangible Net Worth",
        f"({f.short_term_borrowings:,.2f} + {f.long_term_debt:,.2f}) / {f.tangible_net_worth:,.2f}")
    add("TOL / TNW", _div(f.total_outside_liabilities, f.tangible_net_worth),
        "Total Outside Liabilities / Tangible Net Worth",
        f"{f.total_outside_liabilities:,.2f} / {f.tangible_net_worth:,.2f}")
    add("Interest Coverage Ratio", _div(ebit, f.interest),
        "EBIT / Interest ; EBIT = EBITDA - Depreciation",
        f"({f.ebitda:,.2f} - {f.depreciation:,.2f}) / {f.interest:,.2f}")
    d = _div(f.pat + f.depreciation + f.interest, f.interest + f.principal_repayment)
    add("DSCR", d, "(PAT + Depreciation + Interest) / (Interest + Principal repayment)",
        f"({f.pat:,.2f} + {f.depreciation:,.2f} + {f.interest:,.2f}) / "
        f"({f.interest:,.2f} + {f.principal_repayment:,.2f})")
    add("EBITDA Margin %", None if not f.revenue else 100 * f.ebitda / f.revenue,
        "EBITDA / Revenue x 100", f"{f.ebitda:,.2f} / {f.revenue:,.2f} x 100")
    add("Net Profit Margin %", None if not f.revenue else 100 * f.pat / f.revenue,
        "PAT / Revenue x 100", f"{f.pat:,.2f} / {f.revenue:,.2f} x 100")
    roce = _div(f.pbt + f.interest, f.capital_employed)
    add("ROCE %", None if roce is None else 100 * roce,
        "(PBT + Interest) / Capital Employed x 100",
        f"({f.pbt:,.2f} + {f.interest:,.2f}) / {f.capital_employed:,.2f} x 100")
    roe = _div(f.pat, f.tangible_net_worth)
    add("ROE %", None if roe is None else 100 * roe,
        "PAT / Tangible Net Worth x 100", f"{f.pat:,.2f} / {f.tangible_net_worth:,.2f} x 100")
    wcg = f.current_assets_excl_cash - f.current_liabilities_excl_bank
    add("Working Capital Gap", wcg,
        "Current Assets (excl. cash) - Current Liabilities (excl. bank borrowings)",
        f"{f.current_assets_excl_cash:,.2f} - {f.current_liabilities_excl_bank:,.2f}")
    add("Total Debt / EBITDA", _div(debt, f.ebitda), "Total Debt / EBITDA",
        f"{debt:,.2f} / {f.ebitda:,.2f}")
    return out
