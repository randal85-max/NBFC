"""Regulatory (IRACP-style) asset classification & provisioning - SEPARATE from Ind AS ECL.

No percentages are hardcoded as regulatory fact. The user supplies the
policy (from the applicable RBI Master Direction for the NBFC's category)
along with the source reference and effective date; the engine refuses to
run without them.
"""
from __future__ import annotations

from dataclasses import dataclass
import pandas as pd


@dataclass
class RegulatoryPolicy:
    npa_dpd: int                       # DPD at which account is NPA
    substandard_to_doubtful_months: int
    standard_rate: float               # provision % on standard assets (fraction)
    substandard_rate: float
    doubtful_rates: tuple              # (<=1y, 1-3y, >3y) as fractions
    loss_rate: float
    source_reference: str              # e.g. title/URL of the RBI direction used
    effective_date: str                # ISO date

    def validate(self):
        if not self.source_reference.strip() or not self.effective_date.strip():
            raise ValueError("Regulatory policy requires source_reference and effective_date "
                             "(verify against the official RBI document).")


def classify_regulatory(df: pd.DataFrame, pol: RegulatoryPolicy) -> pd.DataFrame:
    """Needs: loan_id, outstanding_principal, dpd, months_npa (0 for standard), collateral_value, loss_flag."""
    pol.validate()
    d = df.copy()
    if "months_npa" not in d:
        d["months_npa"] = (d["dpd"] - pol.npa_dpd).clip(lower=0) / 30.0
    if "loss_flag" not in d:
        d["loss_flag"] = False

    def cls(r):
        if r["loss_flag"]:
            return "Loss"
        if r["dpd"] < pol.npa_dpd:
            return "Standard"
        return "Sub-standard" if r["months_npa"] * 1 <= pol.substandard_to_doubtful_months else "Doubtful"

    d["reg_class"] = d.apply(cls, axis=1)

    def prov(r):
        c, o = r["reg_class"], r["outstanding_principal"]
        if c == "Standard":
            return o * pol.standard_rate
        if c == "Sub-standard":
            return o * pol.substandard_rate
        if c == "Loss":
            return o * pol.loss_rate
        sec = min(o, r.get("collateral_value", 0) or 0)
        yrs = r["months_npa"] / 12 - pol.substandard_to_doubtful_months / 12
        idx = 0 if yrs <= 1 else (1 if yrs <= 3 else 2)
        return (o - sec) * 1.0 + sec * pol.doubtful_rates[idx]

    d["reg_provision"] = d.apply(prov, axis=1)
    return d


def compare_with_ecl(reg_total: float, ecl_total: float) -> dict:
    """Comparison only - treatment of any shortfall (e.g. reserve) is per applicable RBI instruction."""
    return {"regulatory_provision": reg_total, "ind_as_ecl": ecl_total,
            "shortfall_of_ecl_vs_regulatory": max(0.0, reg_total - ecl_total),
            "note": "Accounting ECL and regulatory provisions are computed independently; "
                    "apply the entity's applicable RBI instruction for any shortfall."}
