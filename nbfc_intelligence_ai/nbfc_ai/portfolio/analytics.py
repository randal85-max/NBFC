"""Portfolio analytics, risk indicators and stress testing."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import numpy as np
import pandas as pd

from ..ecl.engine import ECLConfig, compute_ecl


@dataclass
class Definitions:
    """Keep accounting / regulatory / management definitions separately configurable."""
    npa_dpd: int = 90
    par_buckets: tuple = (30, 60, 90)
    label: str = "Management reporting"


def par(df, dpd_threshold, exposure="outstanding_principal"):
    tot = df[exposure].sum()
    return 0.0 if tot == 0 else 100 * df.loc[df["dpd"] > dpd_threshold, exposure].sum() / tot


def risk_indicators(df: pd.DataFrame, provisions_on_npa: float | None = None,
                    defs: Definitions | None = None, tier1: float | None = None,
                    tier2: float | None = None, rwa: float | None = None) -> dict:
    defs = defs or Definitions()
    tot = df["outstanding_principal"].sum()
    gnpa = df.loc[df["dpd"] >= defs.npa_dpd, "outstanding_principal"].sum()
    out = {"definition_set": defs.label, "npa_dpd": defs.npa_dpd, "total_outstanding": tot,
           "gross_npa": gnpa, "gnpa_ratio_pct": 100 * gnpa / tot if tot else 0.0}
    for b in defs.par_buckets:
        out[f"PAR_{b}_pct"] = par(df, b)
    if provisions_on_npa is not None:
        nnpa = max(0.0, gnpa - provisions_on_npa)
        out.update(provision_on_npa=provisions_on_npa, net_npa=nnpa,
                   nnpa_ratio_pct=100 * nnpa / (tot - provisions_on_npa) if tot > provisions_on_npa else 0.0,
                   provision_coverage_ratio_pct=100 * provisions_on_npa / gnpa if gnpa else None)
    if None not in (tier1, tier2, rwa) and rwa:
        out["capital_adequacy_ratio_pct"] = 100 * (tier1 + tier2) / rwa
    top = df.groupby("borrower_id")["outstanding_principal"].sum().sort_values(ascending=False)
    out["top10_borrower_concentration_pct"] = 100 * top.head(10).sum() / tot if tot else 0.0
    sec = df.groupby("sector")["outstanding_principal"].sum()
    share = sec / tot if tot else sec
    out["sector_hhi"] = float((share ** 2).sum() * 10000)
    out["largest_sector"] = None if sec.empty else (sec.idxmax(), float(100 * share.max()))
    return out


def exposure_by(df: pd.DataFrame, col: str) -> pd.DataFrame:
    g = df.groupby(col).agg(accounts=("loan_id", "count"),
                            outstanding=("outstanding_principal", "sum"),
                            overdue=("overdue_amount", "sum") if "overdue_amount" in df else ("dpd", "size"),
                            avg_dpd=("dpd", "mean"))
    g["share_pct"] = 100 * g["outstanding"] / g["outstanding"].sum()
    return g.sort_values("outstanding", ascending=False)


@dataclass
class StressScenario:
    name: str
    pd_multiplier: float = 1.0
    collateral_decline: float = 0.0       # fraction
    rate_increase: float = 0.0            # absolute, on lending rate for floating share
    cashflow_reduction: float = 0.0       # fraction -> dpd migration
    sector_shock: dict = field(default_factory=dict)   # sector -> extra pd multiplier
    collection_delay_days: int = 0
    kind: str = "scenario simulation (NOT a forecast)"


def apply_stress(df: pd.DataFrame, sc: StressScenario, base_cfg: ECLConfig) -> pd.DataFrame:
    d = df.copy()
    d["collateral_value"] = d["collateral_value"] * (1 - sc.collateral_decline)
    # Reduced cash flows / collection delay push DPD (transparent, linear assumption)
    d["dpd"] = d["dpd"] + sc.collection_delay_days + (sc.cashflow_reduction * 60).__int__()
    return d


def run_stress(df: pd.DataFrame, scenarios: list[StressScenario], cfg: ECLConfig,
               net_interest_income: float, opex: float, capital: float, rwa: float,
               tax_rate: float = 0.25, monthly_obligations: float = 0.0,
               monthly_collections: float | None = None) -> pd.DataFrame:
    base_ecl = compute_ecl(df, cfg)["accounts"]["ecl"].sum()
    rows = []
    for sc in scenarios:
        d = apply_stress(df, sc, cfg)
        c = replace(cfg, scenarios=[replace(s, pd_multiplier=s.pd_multiplier * sc.pd_multiplier)
                                    for s in cfg.scenarios])
        res = compute_ecl(d, c)
        acc = res["accounts"].copy()
        for sec, m in sc.sector_shock.items():     # sector add-on: scale ECL of sector accounts
            acc.loc[acc["sector"] == sec, "ecl"] *= m
        ecl = acc["ecl"].sum()
        nii = net_interest_income * (1 - sc.cashflow_reduction * 0.5) - \
            d["outstanding_principal"].sum() * sc.rate_increase * 0.3  # 30% of book assumed funded floating
        pre_prov = nii - opex
        pbt = pre_prov - ecl
        pat = pbt - max(0, pbt) * tax_rate
        cap_after = capital - max(0.0, ecl - base_ecl) * (1 - tax_rate)
        coll = None if monthly_collections is None else monthly_collections * (1 - min(1, sc.collection_delay_days / 30))
        rows.append({
            "scenario": sc.name, "kind": sc.kind, "total_ecl": ecl, "ecl_increase_vs_base": ecl - base_ecl,
            "stage3_exposure": float(acc.loc[acc["stage"] == 3, "ead"].sum()),
            "gnpa_ratio_pct": 100 * acc.loc[acc["stage"] == 3, "ead"].sum() / acc["ead"].sum(),
            "pbt": pbt, "pat": pat, "capital_after": cap_after,
            "crar_pct": 100 * cap_after / rwa if rwa else None,
            "monthly_liquidity_gap": None if coll is None else coll - monthly_obligations})
    return pd.DataFrame(rows)
