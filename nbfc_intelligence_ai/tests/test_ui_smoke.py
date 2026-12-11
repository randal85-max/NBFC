"""Headless UI smoke test: builds the window and drives each page's main action."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pytest
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication
from nbfc_ai.db.database import Database
from nbfc_ai.ui.main_window import MainWindow, PAGES


@pytest.fixture(scope="module")
def win(tmp_path_factory):
    app = QApplication.instance() or QApplication([])
    db = Database(tmp_path_factory.mktemp("ui"))
    w = MainWindow(db, "admin")
    w.show()
    yield w
    w.close()


def test_all_13_pages_and_actions(win):
    assert win.stack.count() == 13 == len(PAGES)
    win.load_demo_data()
    win.refresh_dashboard()
    assert win.kp["Loan accounts"].v.text() == "50"
    win.run_appraisal(); assert "ALL PASSED" in win.ap_summary.text()
    win.calc_ratios(); assert win.rt.rowCount() == 12
    win.demo_stmt(); assert win.bk_tbl.rowCount() > 100
    win.run_ews(); assert win.ews_tbl.rowCount() == 50
    win.train_ews(True); assert "ROC-AUC" in win.ews_metrics.toPlainText()
    win.run_ecl(); assert win.ecl_sum.rowCount() == 3
    win.run_portfolio(); assert "gross_npa" in win.pf_k.toPlainText()
    win.run_stress_ui(); assert win.st_out.rowCount() == 3
    win.run_agents(); assert "failed" not in win.ag_out.toPlainText().lower().split("narrative")[0]
    win.refresh_audit()


def test_viewer_cannot_write(win, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    win.role = "viewer"
    assert win.need("write") is False
    win.role = "admin"
