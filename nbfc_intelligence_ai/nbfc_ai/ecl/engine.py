"""Ind AS 109 style ECL engine (accounting). Kept separate from regulatory IRACP.

ECL_account = sum_t [ marginal PD_t x LGD x EAD_t / (1+EIR)^t ] per scenario,
probability-weighted across macro scenarios.  Stage 3 uses PD = 1.

IMPORTANT: default PD grade tables are ILLUSTRATIVE PLACEHOLDERS that the
user must replace with calibrated values; they are not regulatory figures.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd


@dataclass
class StagingPolicy:
    """User-configurable accounting policy (nothing here is a regulatory claim)."""
    sicr_dpd: int = 30
    default_dpd: int = 90
    sicr_grade_downgrade_notches: int = 2
    watchlist_is_sicr: bool = True
    restructured_is_sicr: bool = True
    policy_note: str = "Set per entity accounting policy; document approval date."


@dataclass
class Scenario:
    name: str
    weight: float
    pd_multiplier: float = 1.0
    collateral_multiplier: float = 1.0


@dataclass
class ECLConfig:
    staging: StagingPolicy = field(default_factory=StagingPolicy)
    # 12-month PD by internal grade (ILLUSTRATIVE - replace with calibrated PDs)
    pd12_by_grade: dict = field(default_factory=lambda: {
        "A": 0.01, "B": 0.03, "C": 0.07, "D": 0.15, "E": 0.30})
    collateral_haircut: float = 0.25
    unsecured_recovery_rate: float = 0.10
    lgd_floor: float = 0.05
    recovery_lag_years: float = 2.0       # for Stage 3 discounting
    default_remaining_years: float = 3.0
    scenarios: list = field(default_factory=lambda: [
        Scenario("Base", 0.5, 1.0, 1.0), Scenario("Upside", 0.2, 0.8, 1.05),
        Scenario("Downside", 0.3, 1.4, 0.85)])

    def validate(self):
        w = sum(s.weight for s in self.scenarios)
        if abs(w - 1) > 1e-6:
            raise ValueError(f"Scenario weights sum to {w}, must be 1.0")
        if not 0 <= self.staging.sicr_dpd <= self.staging.default_dpd:
            raise ValueError("SICR DPD must be <= default DPD")


REQUIRED = ["loan_id", "outstanding_principal", "interest_receivable", "dpd", "eir",
            "risk_grade", "collateral_value"]
OPTIONAL_DEFAULTS = {"remaining_years": None, "origination_grade": None, "sector": "NA",
                     "watchlist": False, "restructured": False, "borrower_id": "",
                     "prev_stage": None, "prev_provision": 0.0}


def _grade_idx(g, grades):
    return grades.index(g) if g in grades else len(grades) - 1


def classify_stage(row, cfg: ECLConfig) -> tuple[int, str]:
    p, grades = cfg.staging, sorted(cfg.pd12_by_grade)
    if row["dpd"] >= p.default_dpd:
        return 3, f"DPD {row['dpd']} >= default threshold {p.default_dpd}"
    reasons = []
    if row["dpd"] >= p.sicr_dpd:
        reasons.append(f"DPD {row['dpd']} >= SICR threshold {p.sicr_dpd}")
    og = row.get("origination_grade")
    if og is not None and not pd.isna(og):
        n = _grade_idx(row["risk_grade"], grades) - _grade_idx(og, grades)
        if n >= p.sicr_grade_downgrade_notches:
            reasons.append(f"Grade downgraded {n} notches ({og}->{row['risk_grade']})")
    if p.watchlist_is_sicr and bool(row.get("watchlist", False)):
        reasons.append("On watchlist")
    if p.restructured_is_sicr and bool(row.get("restructured", False)):
        reasons.append("Restructured")
    if reasons:
        return 2, "; ".join(reasons)
    return 1, "No SICR indicator"


def _ead_profile(ead0, eir, years_left):
    """Annual EAD at start of each year assuming level annuity amortisation at EIR."""
    n = max(1, int(np.ceil(years_left)))
    if eir <= 1e-9:
        bal = [ead0 * (1 - k / n) for k in range(n)]
    else:
        pmt = ead0 * eir / (1 - (1 + eir) ** (-n))
        bal, b = [], ead0
        for _ in range(n):
            bal.append(b)
            b = b * (1 + eir) - pmt
    return np.array(bal)


def account_ecl(row, stage, cfg: ECLConfig, scenario: Scenario) -> dict:
    ead0 = float(row["outstanding_principal"] + row["interest_receivable"])
    eir = float(row["eir"])
    yl = row.get("remaining_years")
    yl = cfg.default_remaining_years if yl is None or pd.isna(yl) else float(yl)
    coll = float(row["collateral_value"]) * scenario.collateral_multiplier * (1 - cfg.collateral_haircut)
    pd12 = min(1.0, cfg.pd12_by_grade.get(row["risk_grade"], max(cfg.pd12_by_grade.values())) * scenario.pd_multiplier)
    if stage == 3:
        disc = (1 + eir) ** cfg.recovery_lag_years
        secured = min(coll, ead0)
        rec = (secured + (ead0 - secured) * cfg.unsecured_recovery_rate) / disc
        lgd = max(cfg.lgd_floor, 1 - rec / ead0) if ead0 > 0 else 0.0
        return dict(ead=ead0, pd=1.0, lgd=lgd, ecl=lgd * ead0, horizon_years=cfg.recovery_lag_years,
                    pd12=pd12, pd_lifetime=1.0)
    horizon = 1.0 if stage == 1 else yl
    horizon = min(horizon, yl)
    eads = _ead_profile(ead0, eir, yl)
    # LGD from collateral against ead0 (discounted at EIR over recovery lag)
    secured = min(coll, ead0)
    rec = (secured + (ead0 - secured) * cfg.unsecured_recovery_rate) / (1 + eir) ** cfg.recovery_lag_years
    lgd = max(cfg.lgd_floor, 1 - rec / ead0) if ead0 > 0 else 0.0
    ecl, surv = 0.0, 1.0
    steps = int(np.ceil(horizon))
    for t in range(1, steps + 1):
        frac = min(1.0, horizon - (t - 1))
        marg = surv * (1 - (1 - pd12) ** frac)
        surv -= marg
        ecl += marg * lgd * eads[min(t - 1, len(eads) - 1)] / (1 + eir) ** t
    return dict(ead=ead0, pd=1 - (1 - pd12) ** horizon, lgd=lgd, ecl=ecl, horizon_years=horizon,
                pd12=pd12, pd_lifetime=1 - (1 - pd12) ** yl)


def compute_ecl(df: pd.DataFrame, cfg: ECLConfig | None = None) -> dict:
    """Return {'accounts': DataFrame, 'summary': ..., 'audit': [...]}"""
    cfg = cfg or ECLConfig()
    cfg.validate()
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    d = df.copy()
    for k, v in OPTIONAL_DEFAULTS.items():
        if k not in d.columns:
            d[k] = v
    rows, audit = [], []
    for _, r in d.iterrows():
        stage, why = classify_stage(r, cfg)
        parts = [account_ecl(r, stage, cfg, s) for s in cfg.scenarios]
        w = np.array([s.weight for s in cfg.scenarios])
        ecl = float(sum(wi * p["ecl"] for wi, p in zip(w, parts)))
        rows.append({
            "loan_id": r["loan_id"], "borrower_id": r["borrower_id"], "sector": r["sector"],
            "stage": stage, "stage_reason": why, "ead": parts[0]["ead"],
            "pd12_base": parts[0]["pd12"], "pd_applied_base": parts[0]["pd"],
            "lgd_base": parts[0]["lgd"], "ecl": ecl,
            "ecl_pct": ecl / parts[0]["ead"] if parts[0]["ead"] else 0.0,
            "prev_stage": r["prev_stage"], "prev_provision": r["prev_provision"],
            **{f"ecl_{s.name}": p["ecl"] for s, p in zip(cfg.scenarios, parts)}})
        audit.append(f"{r['loan_id']}: stage {stage} ({why}); EAD={parts[0]['ead']:,.2f}; "
                     + "; ".join(f"{s.name}[w={s.weight}] PD={p['pd']:.4f} LGD={p['lgd']:.4f} ECL={p['ecl']:,.2f}"
                                 for s, p in zip(cfg.scenarios, parts)) + f"; weighted ECL={ecl:,.2f}")
    acc = pd.DataFrame(rows)
    summ = acc.groupby("stage").agg(accounts=("loan_id", "count"), exposure=("ead", "sum"),
                                    allowance=("ecl", "sum")).reindex([1, 2, 3]).fillna(0)
    summ["coverage_pct"] = np.where(summ["exposure"] > 0, 100 * summ["allowance"] / summ["exposure"], 0)
    return {"accounts": acc, "summary": summ, "audit": audit, "config": cfg}


def stage_migration(acc: pd.DataFrame) -> pd.DataFrame:
    a = acc.dropna(subset=["prev_stage"])
    if a.empty:
        return pd.DataFrame()
    return pd.crosstab(a["prev_stage"].astype(int), a["stage"], values=a["ead"], aggfunc="sum").fillna(0)


def ecl_movement(acc: pd.DataFrame) -> dict:
    """Opening (previous provision) -> closing allowance, with stage-transfer split."""
    opening = float(acc["prev_provision"].fillna(0).sum())
    closing = float(acc["ecl"].sum())
    return {"opening_allowance": opening, "closing_allowance": closing, "net_movement": closing - opening}


def recalc_account(row: pd.Series, cfg: ECLConfig) -> float:
    """Independent recomputation of one account's weighted ECL from raw inputs (traceability)."""
    r = row.copy()
    for k, v in OPTIONAL_DEFAULTS.items():
        if k not in r.index:
            r[k] = v
    stage, _ = classify_stage(r, cfg)
    return float(sum(s.weight * account_ecl(r, stage, cfg, s)["ecl"] for s in cfg.scenarios))
