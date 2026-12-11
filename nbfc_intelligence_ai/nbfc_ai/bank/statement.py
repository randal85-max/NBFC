"""Bank statement ingestion, classification and credit indicators."""
from __future__ import annotations

import re
from pathlib import Path
import numpy as np
import pandas as pd

CATEGORIES = ["Sales receipts", "Business expenses", "Loan EMI", "Interest payments", "Salary",
              "Rent", "Tax payments", "Capital introduced", "Loan proceeds",
              "Inter-account transfers", "Cash deposits", "Cash withdrawals", "Other transactions"]
NON_REVENUE = {"Capital introduced", "Loan proceeds", "Inter-account transfers", "Cash deposits_non_sales"}

# ordered rules: first match wins. (category, regex, applies_to)
RULES = [
    ("Inter-account transfers", r"\b(OWN A/?C|SELF|OWN ACCOUNT|SWEEP|FD (BREAK|CLOSURE|PREMAT)|SAVINGS? TRF|INTER ?A/?C|TRF (TO|FROM) (OWN|SELF))\b", "any"),
    ("Loan proceeds", r"(LOAN (DISB|CREDIT|A/?C)|DISBURSEMENT|TERM LOAN|SANCTION CR|CC LIMIT CR)", "credit"),
    ("Capital introduced", r"(CAPITAL (INTRO|INFUSION)|SHARE (CAPITAL|APPLICATION)|PROMOTER (CONTRIB|FUND)|UNSECURED LOAN FROM (DIRECTOR|PROMOTER)|DIRECTOR LOAN)", "credit"),
    ("Loan EMI", r"(\bEMI\b|ECS[- ]?(DR)?.*LOAN|NACH.*(LOAN|EMI)|LOAN (REPAY|INSTAL|RECOVERY)|\bLN[- ]?(A/?C|EMI)|INSTALMENT)", "debit"),
    ("Interest payments", r"(INT(EREST)?\.? (DEBIT|CHARGED|ON (CC|OD|LOAN))|CC INT|OD INT)", "debit"),
    ("Salary", r"(SALARY|PAYROLL|\bSAL\b|WAGES|STAFF PAY)", "debit"),
    ("Rent", r"(\bRENT\b|LEASE RENT|OFFICE RENT)", "debit"),
    ("Tax payments", r"(\bGST\b|GSTN|\bTDS\b|INCOME ?TAX|ADVANCE TAX|CBDT|EPFO|\bPF\b|\bESI\b|CHALLAN)", "debit"),
    ("Cash deposits", r"(CASH (DEP|DEPOSIT)|CDM|BY CASH)", "credit"),
    ("Cash withdrawals", r"(CASH (WDL|WITHDRAWAL)|ATM[- ]?(WDL|CASH)|SELF CHEQUE|CHQ SELF)", "debit"),
    ("Sales receipts", r"(NEFT|RTGS|IMPS|UPI|CHQ DEP|CHEQUE DEP|CLG|CLEARING|INW|RECEIPT|INVOICE|PAYMENT FROM)", "credit"),
    ("Business expenses", r"(NEFT|RTGS|IMPS|UPI|CHQ|CHEQUE|VENDOR|SUPPLIER|PURCHASE|PAYMENT TO|FREIGHT|ELECTRICITY|POS)", "debit"),
]
BOUNCE = re.compile(r"(CHQ|CHEQUE|ECS|NACH|EMI)?.*(RETURN|RTN|BOUNCE|DISHON|UNPAID|INSUFF)", re.I)
BOUNCE_CHG = re.compile(r"(RET(URN)? CH(AR)?GES?|BOUNCE CHARGE|CHQ RTN CHG|CHARGES? FOR RETURN|INSUFF.*CHG|DISHONOU?R CHG)", re.I)

COLMAP = {
    "date": ["date", "txn date", "transaction date", "value date", "tran date", "posting date"],
    "narration": ["narration", "description", "particulars", "remarks", "transaction remarks"],
    "debit": ["debit", "withdrawal", "withdrawals", "dr", "withdrawal amt.", "debit amount"],
    "credit": ["credit", "deposit", "deposits", "cr", "deposit amt.", "credit amount"],
    "balance": ["balance", "closing balance", "running balance", "bal"],
    "cheque_no": ["cheque no", "chq no", "chq./ref.no.", "cheque number", "instrument no"],
    "reference": ["ref no", "reference", "utr", "txn ref", "reference no"],
}


def _num(s):
    return pd.to_numeric(s.astype(str).str.replace(r"[,\sINRCrDr₹]", "", regex=True)
                         .replace({"": np.nan, "nan": np.nan, "-": np.nan}), errors="coerce")


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    low = {c: str(c).strip().lower() for c in df.columns}
    ren = {}
    for std, alts in COLMAP.items():
        for c, l in low.items():
            if l in alts and std not in ren.values():
                ren[c] = std
                break
    d = df.rename(columns=ren)
    for need in ("date", "narration"):
        if need not in d:
            raise ValueError(f"Could not identify '{need}' column; found {list(df.columns)}")
    for c in ("debit", "credit", "balance"):
        d[c] = _num(d[c]) if c in d else np.nan
    for c in ("cheque_no", "reference"):
        if c not in d:
            d[c] = ""
    d["date"] = pd.to_datetime(d["date"], dayfirst=True, errors="coerce")
    d = d.dropna(subset=["date"]).copy()
    d["debit"], d["credit"] = d["debit"].fillna(0.0), d["credit"].fillna(0.0)
    d["narration"] = d["narration"].astype(str)
    return d[["date", "narration", "debit", "credit", "balance", "cheque_no", "reference"]].reset_index(drop=True)


def load_statement(path: str) -> pd.DataFrame:
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".csv":
        return normalise_columns(pd.read_csv(p))
    if ext in (".xlsx", ".xls"):
        return normalise_columns(pd.read_excel(p))
    if ext == ".pdf":
        return normalise_columns(_pdf_table(p))
    raise ValueError(f"Unsupported file type {ext}")


def _pdf_table(p: Path) -> pd.DataFrame:
    import pdfplumber
    rows, header = [], None
    with pdfplumber.open(p) as pdf:
        for page in pdf.pages:
            for tb in page.extract_tables():
                for r in tb:
                    if r and header is None and any(x and "date" in str(x).lower() for x in r):
                        header = [str(x or "").strip() for x in r]
                    elif header and r and len(r) == len(header):
                        rows.append(r)
    if not rows:
        # scanned PDF -> OCR path (optional dependency; raises a clear error if Tesseract is missing)
        from .ocr import ocr_pdf
        return ocr_pdf(str(p))
    return pd.DataFrame(rows, columns=header)


def classify(df: pd.DataFrame, overrides: dict | None = None) -> pd.DataFrame:
    d = df.copy()
    cats = []
    for i, r in d.iterrows():
        if overrides and i in overrides:
            cats.append(overrides[i])
            continue
        side = "credit" if r["credit"] > 0 else "debit"
        nar = r["narration"].upper()
        cat = "Other transactions"
        for c, rx, app in RULES:
            if app in ("any", side) and re.search(rx, nar):
                cat = c
                break
        cats.append(cat)
    d["category"] = cats
    d["is_bounce_charge"] = d["narration"].apply(lambda s: bool(BOUNCE_CHG.search(s)))
    d["is_return"] = d.apply(lambda r: (not r["is_bounce_charge"]) and bool(
        re.search(r"(RETURN|RTN|BOUNCE|DISHON|UNPAID)", r["narration"], re.I)), axis=1)
    return d


def irregular_flags(d: pd.DataFrame) -> list[str]:
    flags = []
    cr = d[d["credit"] > 0]
    # round-tripping: credit then >=90% debit within 3 days
    for i, r in cr.iterrows():
        if r["credit"] < 100000:
            continue
        w = d[(d["date"] >= r["date"]) & (d["date"] <= r["date"] + pd.Timedelta(days=3)) & (d.index > i)]
        if (w["debit"] >= 0.9 * r["credit"]).any():
            flags.append(f"Possible round-tripping: credit {r['credit']:,.0f} on {r['date']:%d-%b-%Y} "
                         f"reversed within 3 days")
    big_round = cr[(cr["credit"] >= 100000) & (cr["credit"] % 100000 == 0)]
    if len(cr) and len(big_round) / len(cr) > 0.4:
        flags.append("High share of large round-figure credits")
    if (d["balance"].dropna() < 0).any():
        flags.append("Negative balance days (overdrawn)")
    return flags


def indicators(d: pd.DataFrame) -> dict:
    """d must be classified. Business turnover = Sales receipts only."""
    d = d.copy()
    d["month"] = d["date"].dt.to_period("M")
    months = d["month"].nunique()
    tot_cr, tot_dr = d["credit"].sum(), d["debit"].sum()
    sales = d.loc[d["category"] == "Sales receipts", "credit"].sum()
    non_rev = d.loc[d["category"].isin(["Loan proceeds", "Capital introduced", "Inter-account transfers"]), "credit"].sum()
    cash_dep = d.loc[d["category"] == "Cash deposits", "credit"].sum()
    cash_wd = d.loc[d["category"] == "Cash withdrawals", "debit"].sum()
    bal = d.dropna(subset=["balance"]).groupby(d["date"].dt.date)["balance"].last()
    monthly = d.groupby("month").agg(credits=("credit", "sum"), debits=("debit", "sum"))
    monthly["sales"] = d[d["category"] == "Sales receipts"].groupby("month")["credit"].sum()
    monthly["sales"] = monthly["sales"].fillna(0)
    monthly["net_cash_flow"] = monthly["credits"] - monthly["debits"]
    emi = d.loc[d["category"] == "Loan EMI", "debit"].sum()
    return {
        "months_covered": months,
        "avg_monthly_credits": tot_cr / months, "avg_monthly_debits": tot_dr / months,
        "avg_monthly_sales_turnover": sales / months,
        "non_revenue_credits_excluded": float(non_rev),
        "avg_balance": float(bal.mean()) if len(bal) else None,
        "min_balance": float(bal.min()) if len(bal) else None,
        "max_balance": float(bal.max()) if len(bal) else None,
        "monthly_emi_obligation_avg": emi / months,
        "bounce_charges": float(d.loc[d["is_bounce_charge"], "debit"].sum()),
        "cheque_returns": int(d["is_return"].sum()),
        "cash_deposit_pct_of_credits": 100 * cash_dep / tot_cr if tot_cr else 0.0,
        "cash_withdrawal_pct_of_debits": 100 * cash_wd / tot_dr if tot_dr else 0.0,
        "irregular_flags": irregular_flags(d), "monthly": monthly,
        "credit_sources": d[d["credit"] > 0].groupby("category")["credit"].sum().sort_values(ascending=False),
        "debit_categories": d[d["debit"] > 0].groupby("category")["debit"].sum().sort_values(ascending=False),
    }
