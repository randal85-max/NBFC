import numpy as np
import pandas as pd
import pytest

from nbfc_ai.ecl.engine import ECLConfig, Scenario, StagingPolicy, compute_ecl, recalc_account
from nbfc_ai.ecl.regulatory import RegulatoryPolicy, classify_regulatory
from nbfc_ai.bank.statement import normalise_columns, classify, indicators
from nbfc_ai.portfolio.analytics import risk_indicators, run_stress, StressScenario
from nbfc_ai.ml.early_warning import rule_score, train, predict_with_explanations, anomaly_flags
from nbfc_ai.data import synthetic as syn
from nbfc_ai.security.security import mask_text, verify_password, hash_password, can
from nbfc_ai.core.finance import irr


def one(**kw):
    base = dict(loan_id="L1", borrower_id="B1", outstanding_principal=1_000_000.0, interest_receivable=0.0,
                dpd=0, eir=0.10, risk_grade="B", collateral_value=0.0, remaining_years=1.0, sector="X")
    base.update(kw)
    return pd.DataFrame([base])


CFG = ECLConfig(pd12_by_grade={"A": .01, "B": .04, "E": .3}, collateral_haircut=0.0,
                unsecured_recovery_rate=0.0, lgd_floor=0.0, recovery_lag_years=1.0,
                scenarios=[Scenario("Base", 1.0)])


def test_stage1_hand_benchmark():
    # ECL = PD * LGD * EAD / (1+EIR)  ; unsecured, recovery 0 => undiscounted LGD(discounted) = 1 - 0 = 1
    r = compute_ecl(one(), CFG)["accounts"].iloc[0]
    assert r.stage == 1
    assert r.ecl == pytest.approx(0.04 * 1.0 * 1_000_000 / 1.10, rel=1e-9)


def test_stage3_benchmark_with_collateral():
    cfg = ECLConfig(pd12_by_grade={"E": .3}, collateral_haircut=0.25, unsecured_recovery_rate=0.0,
                    lgd_floor=0.0, recovery_lag_years=2.0, scenarios=[Scenario("Base", 1.0)])
    r = compute_ecl(one(dpd=120, risk_grade="E", collateral_value=800_000.0), cfg)["accounts"].iloc[0]
    rec = 800_000 * 0.75 / 1.1 ** 2           # 600000/1.21
    assert r.stage == 3
    assert r.ecl == pytest.approx(1_000_000 - rec, rel=1e-9)


def test_staging_is_configurable_not_hardcoded():
    d = one(dpd=45)
    assert compute_ecl(d, CFG)["accounts"].stage.iloc[0] == 2
    lax = ECLConfig(staging=StagingPolicy(sicr_dpd=60, default_dpd=120), pd12_by_grade=CFG.pd12_by_grade,
                    scenarios=CFG.scenarios)
    assert compute_ecl(d, lax)["accounts"].stage.iloc[0] == 1
    strict = ECLConfig(staging=StagingPolicy(sicr_dpd=15, default_dpd=30), pd12_by_grade=CFG.pd12_by_grade,
                       scenarios=CFG.scenarios)
    assert compute_ecl(d, strict)["accounts"].stage.iloc[0] == 3


def test_sicr_by_grade_downgrade_watchlist():
    d = one(risk_grade="E", origination_grade="A")
    assert compute_ecl(d, CFG)["accounts"].stage.iloc[0] == 2
    assert compute_ecl(one(watchlist=True), CFG)["accounts"].stage.iloc[0] == 2


def test_probability_weighting_and_validation():
    cfg = ECLConfig(pd12_by_grade={"B": .04}, collateral_haircut=0, unsecured_recovery_rate=0, lgd_floor=0,
                    scenarios=[Scenario("Base", .6, 1.0), Scenario("Down", .4, 2.0)])
    r = compute_ecl(one(), cfg)["accounts"].iloc[0]
    exp = (.6 * .04 + .4 * .08) * 1_000_000 / 1.1
    assert r.ecl == pytest.approx(exp, rel=1e-9)
    bad = ECLConfig(scenarios=[Scenario("a", .5), Scenario("b", .4)])
    with pytest.raises(ValueError):
        compute_ecl(one(), bad)


def test_lifetime_ecl_greater_than_12m_and_recalculable():
    d = one(dpd=40, remaining_years=4.0)
    res = compute_ecl(d, CFG)
    s2 = res["accounts"].iloc[0]
    d1 = one(dpd=0, remaining_years=4.0)
    s1 = compute_ecl(d1, CFG)["accounts"].iloc[0]
    assert s2.ecl > s1.ecl
    assert recalc_account(d.iloc[0], CFG) == pytest.approx(s2.ecl, rel=1e-12)


def test_ecl_demo_portfolio_traceable():
    L = syn.loans(syn.borrowers())
    res = compute_ecl(L, ECLConfig())
    acc = res["accounts"]
    assert set(acc.stage.unique()) == {1, 2, 3}, "demo data must exhibit all three stages"
    assert len(res["audit"]) == len(L)
    for i in (0, 10, 25):
        assert recalc_account(L.iloc[i], res["config"]) == pytest.approx(acc.ecl.iloc[i], rel=1e-9)
    assert res["summary"]["exposure"].sum() == pytest.approx(acc.ead.sum())


def test_regulatory_requires_source():
    pol = RegulatoryPolicy(90, 12, .004, .10, (.2, .3, .5), 1.0, "", "")
    with pytest.raises(ValueError):
        classify_regulatory(one(), pol)
    pol = RegulatoryPolicy(90, 12, .01, .10, (.25, .4, 1.0), 1.0, "user-supplied test policy", "2025-01-01")
    out = classify_regulatory(pd.concat([one(dpd=0), one(dpd=100, loan_id="L2")]), pol)
    assert list(out.reg_class) == ["Standard", "Sub-standard"]
    assert out.reg_provision.tolist() == pytest.approx([10_000, 100_000])


# ---------------- bank statement ----------------
def stmt():
    return normalise_columns(syn.bank_statement(12, stressed=True))


def test_bank_classification_and_exclusions():
    d = classify(stmt())
    cat = lambda t: d.loc[d.narration.str.contains(t), "category"].unique().tolist()
    assert cat("TERM LOAN DISBURSEMENT") == ["Loan proceeds"]
    assert cat("CAPITAL INTRODUCED") == ["Capital introduced"]
    assert set(cat("SELF TRF")) == {"Inter-account transfers"}
    assert cat("SALARY") == ["Salary"] and cat("OFFICE RENT") == ["Rent"]
    assert cat("NACH LOAN EMI") == ["Loan EMI"] and cat("GST PAYMENT") == ["Tax payments"]
    assert cat("CASH DEPOSIT") == ["Cash deposits"]


def test_turnover_excludes_loans_capital_transfers():
    d = classify(stmt())
    ind = indicators(d)
    sales_manual = d.loc[d.narration.str.contains("INVOICE PAYMENT"), "credit"].sum() / 12
    assert ind["avg_monthly_sales_turnover"] == pytest.approx(sales_manual)
    assert ind["non_revenue_credits_excluded"] >= 1_500_000 + 300_000 + 12 * 200_000
    assert ind["avg_monthly_credits"] > ind["avg_monthly_sales_turnover"]
    assert ind["cheque_returns"] == 4 and ind["bounce_charges"] == pytest.approx(4 * 590)
    assert ind["monthly_emi_obligation_avg"] == pytest.approx(85_000)
    assert ind["min_balance"] <= ind["avg_balance"] <= ind["max_balance"]


def test_user_override():
    s = stmt()
    d = classify(s, overrides={0: "Other transactions"})
    assert d.category.iloc[0] == "Other transactions"


def test_round_tripping_flag():
    df = pd.DataFrame({"Date": ["01-01-2025", "02-01-2025"], "Narration": ["NEFT X", "NEFT Y"],
                       "Debit": ["", 500000], "Credit": [500000, ""], "Balance": [500000, 0]})
    f = indicators(classify(normalise_columns(df)))["irregular_flags"]
    assert any("round-tripping" in x for x in f)


# ---------------- portfolio / stress ----------------
def test_portfolio_ratios_hand_benchmark():
    df = pd.DataFrame({"loan_id": list("abcd"), "borrower_id": list("ABCD"), "sector": ["X", "X", "Y", "Y"],
                       "outstanding_principal": [100., 200., 300., 400.], "dpd": [0, 45, 95, 200]})
    r = risk_indicators(df, provisions_on_npa=350.0)
    assert r["gross_npa"] == 700 and r["gnpa_ratio_pct"] == pytest.approx(70)
    assert r["net_npa"] == 350 and r["nnpa_ratio_pct"] == pytest.approx(100 * 350 / 650)
    assert r["provision_coverage_ratio_pct"] == pytest.approx(50)
    assert r["PAR_30_pct"] == pytest.approx(90) and r["PAR_60_pct"] == pytest.approx(70)
    assert r["sector_hhi"] == pytest.approx((.3 ** 2 + .7 ** 2) * 10000)
    r2 = risk_indicators(df, tier1=100, tier2=20, rwa=800)
    assert r2["capital_adequacy_ratio_pct"] == pytest.approx(15)


def test_stress_monotonic():
    L = syn.loans(syn.borrowers())
    scs = [StressScenario("Base"), StressScenario("Moderate", 1.5, .15, .01, .1, collection_delay_days=15),
           StressScenario("Severe", 2.5, .35, .03, .3, collection_delay_days=45)]
    out = run_stress(L, scs, ECLConfig(), net_interest_income=2e6, opex=1e6, capital=5e6, rwa=3e7)
    assert out.total_ecl.is_monotonic_increasing
    assert out.crar_pct.is_monotonic_decreasing
    assert out.loc[0, "ecl_increase_vs_base"] == pytest.approx(0)
    assert "NOT a forecast" in out.kind[0]


# ---------------- ML / early warning ----------------
def test_rule_score_range_and_bands():
    L = syn.ews_snapshot(syn.loans(syn.borrowers()))
    s = rule_score(L)
    assert s.risk_score.between(0, 100).all()
    assert s[s.dpd >= 90].risk_score.mean() > s[s.dpd == 0].risk_score.mean()
    assert set(s.risk_band.astype(str)) >= {"Low"}


def test_ml_training_reports_honest_metrics_and_no_leakage():
    h = syn.labelled_history(2000)
    m = train(h, model="logistic")
    mt = m.metrics
    assert mt["train_size"] + mt["test_size"] == 2000
    assert 0.5 < mt["roc_auc"] <= 1.0 and mt["roc_auc"] < 0.999   # not "perfect"
    assert np.array(mt["confusion_matrix"]).sum() == mt["test_size"]
    assert "default_flag" not in m.features
    h2 = h.copy(); h2["default_flag"] = 0
    with pytest.raises(ValueError):
        train(h2)
    pred = predict_with_explanations(m, h.head(5))
    assert pred.model_pd.between(0, 1).all() and (pred.prediction_type.str.contains("not an observed")).all()


def test_gradient_boosting_and_anomaly():
    h = syn.labelled_history(1500)
    m = train(h, model="gradient_boosting")
    assert m.metrics["roc_auc"] > .6
    assert anomaly_flags(h).sum() > 0


# ---------------- security ----------------
def test_password_and_masking_and_rbac():
    h, s = hash_password("S3cret!")
    assert verify_password("S3cret!", h, s) and not verify_password("bad", h, s)
    t = mask_text("Acme Traders PAN ABCDE1234F GST 27ABCDE1234F1Z5 acct 123456789012 mail a@b.com", ["Acme Traders"])
    for leak in ("Acme", "ABCDE1234F", "123456789012", "a@b.com"):
        assert leak not in t
    assert can("admin", "upload_regulatory") and not can("viewer", "write") and not can("analyst", "manage_users")


def test_ocr_line_parser_and_pdf_roundtrip(tmp_path):
    from nbfc_ai.bank.ocr import parse_ocr_lines
    txt = "01-01-2025 NEFT-ACME INVOICE 50,000.00 150,000.00\n02-01-2025 SALARY PAYMENT 20,000.00 130,000.00\nnoise line"
    df = parse_ocr_lines(txt)
    assert len(df) == 2 and df.Debit.iloc[1] == 20000.0 and df.Credit.iloc[0] == 50000.0


def test_pdf_text_table_extraction(tmp_path):
    """Generate a real text PDF with a transaction table and extract it back."""
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import SimpleDocTemplate, Table
    from nbfc_ai.bank.statement import load_statement
    data = [["Date", "Narration", "Debit", "Credit", "Balance"],
            ["01-01-2025", "NEFT-X INVOICE", "", "50000.00", "150000.00"],
            ["02-01-2025", "SALARY PAYMENT", "20000.00", "", "130000.00"]]
    p = tmp_path / "s.pdf"
    SimpleDocTemplate(str(p), pagesize=A4).build([Table(data, style=[("GRID", (0, 0), (-1, -1), 1, (0, 0, 0))])])
    d = load_statement(str(p))
    assert len(d) == 2 and d.credit.iloc[0] == 50000 and d.debit.iloc[1] == 20000


def test_excel_and_csv_statement_load(tmp_path):
    from nbfc_ai.bank.statement import load_statement
    raw = syn.bank_statement(3)
    raw.to_csv(tmp_path / "a.csv", index=False); raw.to_excel(tmp_path / "a.xlsx", index=False)
    a, b = load_statement(str(tmp_path / "a.csv")), load_statement(str(tmp_path / "a.xlsx"))
    assert len(a) == len(b) == len(raw) and a.credit.sum() == pytest.approx(b.credit.sum())
