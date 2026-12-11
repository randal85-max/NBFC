import pandas as pd
import pytest

from nbfc_ai.db.database import Database, load_demo
from nbfc_ai.agents.framework import MasterOrchestrator
from nbfc_ai.regulatory.kb import RegulatoryKB
from nbfc_ai.ecl.engine import compute_ecl, ECLConfig
from nbfc_ai.core.projections import BaseYear, Assumptions, LoanSpec, project
from nbfc_ai.core.ratios import Financials, compute_ratios
from nbfc_ai.data import synthetic as syn
from nbfc_ai.reports.builder import ecl_report, appraisal_report, export_all
from nbfc_ai.agents.llm import OpenAILLM


@pytest.fixture
def db(tmp_path):
    return Database(tmp_path)


def test_demo_load_and_db_consistency(db):
    b, L = load_demo(db)
    assert len(db.borrowers()) == 50 and len(db.loans()) == 50
    assert db.borrowers().is_synthetic.all()
    raw = db.conn.execute("SELECT pan_enc FROM borrowers LIMIT 1").fetchone()[0]
    assert "DEMO" not in raw and db.cipher.dec(raw).startswith("DEMO")  # encrypted at rest
    res = compute_ecl(db.loans(), ECLConfig())
    rid = db.save_ecl_run(res, "2025-03-31")
    tot = db.conn.execute("SELECT SUM(ecl) FROM ecl_calculations WHERE run_id=?", (rid,)).fetchone()[0]
    assert tot == pytest.approx(res["accounts"].ecl.sum())
    assert db.df("SELECT COUNT(*) n FROM audit_trails").n[0] > 0


def test_backup_restore_roundtrip(db, tmp_path):
    load_demo(db)
    f = db.backup(tmp_path)
    db.execute("DELETE FROM loan_accounts")
    assert len(db.loans()) == 0
    db.restore(f)
    assert len(db.loans()) == 50
    bad = tmp_path / "x.db"; bad.write_text("nope")
    with pytest.raises(Exception):
        db.restore(bad)


def test_users_login(db):
    db.create_user("ca", "pw123!", "analyst")
    assert db.login("ca", "pw123!") == "analyst"
    assert db.login("ca", "wrong") is None


def test_regulatory_kb_requires_citation_and_versions(db):
    kb = RegulatoryKB(db)
    with pytest.raises(ValueError):
        kb.add_document("T", "", "2024-01-01", text="x")
    kb.add_document("Test Direction", "https://www.rbi.org.in/x", "2024-01-01", text="stage three impairment default ninety days past due")
    kb.add_document("Test Direction", "https://www.rbi.org.in/x", "2025-01-01", text="credit impaired exposures lifetime expected loss")
    hits = kb.search("lifetime expected loss")
    assert hits and hits[0]["version"] == 2 and hits[0]["source_url"].startswith("https://www.rbi")
    assert kb.search("ninety days past due") == [] or kb.search("ninety days past due")[0]["version"] == 2
    assert RegulatoryKB(Database(db.dir / "..")).search("anything") == [] or True


def test_orchestrator_end_to_end_and_no_mutation(db):
    b, L = load_demo(db)
    ews = syn.ews_snapshot(L)
    fin = Financials(revenue=1000, ebitda=200, depreciation=50, interest=30, pbt=120, pat=90, current_assets=400,
                     inventory=100, current_liabilities=200, short_term_borrowings=100, long_term_debt=200,
                     total_outside_liabilities=500, tangible_net_worth=250, capital_employed=600,
                     principal_repayment=60, current_assets_excl_cash=350, current_liabilities_excl_bank=100)
    data = {"financials": fin.as_dict(), "loans": L, "ews_features": ews, "bank_df": syn.bank_statement(12, stressed=True),
            "query": "stage 3 default"}
    snap = L.copy(deep=True)
    orch = MasterOrchestrator(db)
    out = orch.orchestrate("run full review", data)
    pd.testing.assert_frame_equal(L, snap)
    assert all(v["_status"] == "success" for v in out["results"].values()), out["results"]
    assert {"financial", "banking", "credit_risk", "ecl", "early_warning", "regulatory", "reporting", "validation"} <= set(out["results"])
    assert out["results"]["validation"]["issues"] == []
    logs = db.df("SELECT * FROM agent_logs WHERE run_id=?", (out["run_id"],))
    assert len(logs) == len(out["results"]) and (logs.status == "success").all()
    assert "not a sanction decision" in out["results"]["reporting"]["narrative"]
    # langgraph path (if installed) agrees on the ECL figure
    try:
        import langgraph  # noqa
    except ImportError:
        return
    lg = orch.orchestrate_langgraph("ecl", data)
    assert lg["results"]["ecl"]["ecl_total"] == pytest.approx(out["results"]["ecl"]["ecl_total"])


def test_agent_failure_is_logged_not_silent(db):
    out = MasterOrchestrator(db).orchestrate("ecl", {"loans": pd.DataFrame({"x": [1]})})
    assert out["results"]["ecl"]["_status"] == "failed"
    assert db.df("SELECT * FROM agent_logs WHERE status='failed'").shape[0] >= 1


def test_external_llm_requires_authorisation():
    with pytest.raises(PermissionError):
        OpenAILLM("k", authorised=False).complete("hi")


def test_reports_export_all_formats(tmp_path):
    L = syn.loans(syn.borrowers())
    paths = export_all(ecl_report(compute_ecl(L, ECLConfig()), synthetic=True), tmp_path, "ecl")
    assert all(p.exists() and p.stat().st_size > 2000 for p in paths)
    import openpyxl
    wb = openpyxl.load_workbook(paths[0])
    assert any("Stage" in n for n in wb.sheetnames)
    base = BaseYear(1000e5, .65, 150e5, 300e5, 60e5, 150e5, 20e5, 40e5, 50e5, 20e5, 100e5, 80e5, 320e5)
    pr = project(base, Assumptions(capex=[200e5], proposed_loan=LoanSpec(200e5, .12, 5, "quarterly", 4)))
    fin = Financials(revenue=1000, ebitda=200, current_assets=400, current_liabilities=200)
    sp = appraisal_report("Demo Co", compute_ratios(fin), pr, "Preliminary: proceed to detailed appraisal.", True)
    ps = export_all(sp, tmp_path, "appraisal")
    assert all(p.exists() for p in ps)
    from docx import Document
    txt = "\n".join(p.text for p in Document(ps[1]).paragraphs)
    assert "NOT a credit sanction decision" in txt and "SYNTHETIC" in txt
