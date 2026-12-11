"""Main window: 13 pages wired to the engines. Every button performs a real action."""
from __future__ import annotations

import traceback
from pathlib import Path
import pandas as pd
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox,
                               QPlainTextEdit, QPushButton, QScrollArea, QSpinBox, QStackedWidget, QStatusBar,
                               QTabWidget, QTextEdit, QVBoxLayout, QWidget, QButtonGroup, QProgressBar)

from ..agents.framework import MasterOrchestrator
from ..agents.llm import OfflineLLM, OpenAILLM
from ..bank.statement import CATEGORIES, classify, indicators, load_statement, normalise_columns
from ..core.projections import Assumptions, BaseYear, LoanSpec, project, sensitivity
from ..core.ratios import Financials, compute_ratios
from ..data import synthetic as syn
from ..db.database import Database, load_demo
from ..ecl.engine import ECLConfig, StagingPolicy, compute_ecl, ecl_movement, stage_migration
from ..ml.early_warning import anomaly_flags, predict_with_explanations, rule_score, train
from ..portfolio.analytics import StressScenario, exposure_by, risk_indicators, run_stress
from ..regulatory.kb import RegulatoryKB
from ..reports.builder import appraisal_report, ecl_report, export_all, ReportSpec, Section
from ..security.security import SessionLock, can, safe_error
from .widgets import KPICard, Chart, fill_table, make_table, header, QSS

APP_NAME = "NBFC INTELLIGENCE AI"
TAGLINE = "Intelligent Credit Decisions. Predictive Risk Management. Smarter Lending."
PAGES = ["Executive Dashboard", "Borrower Management", "Loan Appraisal", "Financial Analysis",
         "Bank Statement Intelligence", "Early Warning System", "ECL Intelligence", "Portfolio Analytics",
         "Stress Testing", "AI Research Assistant", "Reports and Exports", "Agent Monitoring", "Settings"]
SYN_BANNER = "Demonstration mode uses SYNTHETIC fictional data - not real customer information."


def dspin(val=0.0, lo=-1e12, hi=1e12, dec=2, step=1.0):
    s = QDoubleSpinBox(); s.setRange(lo, hi); s.setDecimals(dec); s.setValue(val); s.setSingleStep(step)
    s.setGroupSeparatorShown(True); s.setMinimumWidth(130)
    return s


def page_wrap(*widgets) -> QWidget:
    w = QWidget(); w.setObjectName("page")
    l = QVBoxLayout(w)
    for x in widgets:
        l.addWidget(x) if not isinstance(x, tuple) else l.addWidget(x[0], x[1])
    sa = QScrollArea(); sa.setWidgetResizable(True); sa.setWidget(w)
    return sa


class MainWindow(QMainWindow):
    def __init__(self, db: Database, role: str = "admin", lock_seconds: int = 900):
        super().__init__()
        self.db, self.role = db, role
        self.lock = SessionLock(lock_seconds)
        self.state: dict = {}
        self.setWindowTitle(f"{APP_NAME} - Developed by Coder Randal Rodrigues")
        self.resize(1366, 768); self.setMinimumSize(1100, 680)
        self.setStyleSheet(QSS)
        root = QWidget(); self.setCentralWidget(root)
        h = QHBoxLayout(root); h.setContentsMargins(0, 0, 0, 0); h.setSpacing(0)
        # sidebar
        sb = QWidget(); sb.setObjectName("sidebar"); sb.setFixedWidth(230)
        sl = QVBoxLayout(sb)
        t = QLabel(f"<b>{APP_NAME}</b>"); t.setStyleSheet("font-size:12pt;color:#4A9AE8;padding:8px")
        sl.addWidget(t)
        self.stack = QStackedWidget(); grp = QButtonGroup(self); grp.setExclusive(True)
        self.builders = [self.p_dashboard, self.p_borrowers, self.p_appraisal, self.p_fin, self.p_bank, self.p_ews,
                         self.p_ecl, self.p_portfolio, self.p_stress, self.p_research, self.p_reports,
                         self.p_agents, self.p_settings]
        self.navbtns = []
        for i, (name, b) in enumerate(zip(PAGES, self.builders)):
            btn = QPushButton(f"{i + 1}. {name}"); btn.setObjectName("nav"); btn.setCheckable(True)
            btn.clicked.connect(lambda _=False, k=i: self.goto(k)); grp.addButton(btn); sl.addWidget(btn)
            self.navbtns.append(btn); self.stack.addWidget(b())
        sl.addStretch()
        who = QLabel(f"User: {db.user} ({role})"); who.setStyleSheet("color:#8FA3BF;padding:6px"); sl.addWidget(who)
        h.addWidget(sb); h.addWidget(self.stack, 1)
        self.setStatusBar(QStatusBar()); self.statusBar().showMessage(f"{TAGLINE}   |   AI output is preliminary and not a sanction decision.")
        self.navbtns[0].setChecked(True)
        self.timer = QTimer(self); self.timer.timeout.connect(self._check_lock); self.timer.start(5000)
        QApplication.instance().installEventFilter(self)

    # ---- plumbing
    def eventFilter(self, o, e):
        if e.type() in (e.Type.MouseButtonPress, e.Type.KeyPress):
            self.lock.touch()
        return super().eventFilter(o, e)

    def _check_lock(self):
        if self.lock.locked and self.isVisible() and not getattr(self, "_locked", False):
            self._locked = True
            from .login import LoginDialog
            d = LoginDialog(self.db, locked_user=self.db.user)
            if d.exec():
                self.lock.touch()
            else:
                self.close()
            self._locked = False

    def goto(self, i):
        self.stack.setCurrentIndex(i)
        self.navbtns[i].setChecked(True)
        if i == 0:
            self.refresh_dashboard()

    def need(self, perm) -> bool:
        if not can(self.role, perm):
            QMessageBox.warning(self, "Permission", f"Your role '{self.role}' cannot perform this action.")
            return False
        return True

    def run_safe(self, fn, *a):
        try:
            return fn(*a)
        except Exception as e:      # noqa: BLE001 - surfaced to user, logged without sensitive data
            self.db.audit("error", "ui", fn.__name__, safe_error(e))
            QMessageBox.critical(self, "Error", safe_error(e))
            self.statusBar().showMessage("Error: " + safe_error(e), 8000)

    def loans_df(self) -> pd.DataFrame:
        d = self.db.loans()
        if d.empty:
            raise ValueError("No loan accounts. Import a portfolio or load demo data (Settings / Borrower Management).")
        d["borrower_id"] = d["borrower_id"].astype(str)
        for c in ("watchlist", "restructured"):
            d[c] = d[c].fillna(0).astype(bool)
        return d

    def load_demo_data(self):
        if not self.need("write"):
            return
        load_demo(self.db)
        self.statusBar().showMessage("Loaded 50 synthetic borrowers and loan accounts", 6000)
        self.refresh_borrowers(); self.refresh_dashboard()

    def import_loans(self):
        if not self.need("write"):
            return
        f, _ = QFileDialog.getOpenFileName(self, "Import loan portfolio", "", "Data (*.xlsx *.csv)")
        if f:
            d = pd.read_csv(f) if f.endswith(".csv") else pd.read_excel(f)
            ids = set(self.db.borrowers().borrower_id)
            for bid in set(d["borrower_id"].astype(str)) - ids:
                self.db.add_borrower(bid, f"Borrower {bid}")
            d["borrower_id"] = d["borrower_id"].astype(str)
            self.db.load_loans(d)
            self.statusBar().showMessage(f"Imported {len(d)} loan accounts", 6000)

    def save_df(self, df: pd.DataFrame, name: str):
        f, _ = QFileDialog.getSaveFileName(self, "Save", f"{name}.xlsx", "Excel (*.xlsx);;CSV (*.csv)")
        if f:
            df.to_csv(f, index=False) if f.endswith(".csv") else df.to_excel(f, index=False)
            self.db.audit("export", "table", name, f)

    # ---- 1 dashboard
    def p_dashboard(self):
        self.kp = {k: KPICard(k) for k in ("Borrowers", "Loan accounts", "Outstanding", "Gross NPA %", "PAR 30 %", "Total ECL")}
        g = QGridLayout(); w = QWidget()
        for i, c in enumerate(self.kp.values()):
            g.addWidget(c, 0, i)
        w.setLayout(g)
        self.dash_c1, self.dash_c2 = Chart(), Chart()
        row = QHBoxLayout(); row.addWidget(self.dash_c1); row.addWidget(self.dash_c2); rw = QWidget(); rw.setLayout(row)
        b = QPushButton("Load synthetic demo portfolio"); b.clicked.connect(lambda: self.run_safe(self.load_demo_data))
        r = QPushButton("Refresh"); r.clicked.connect(lambda: self.run_safe(self.refresh_dashboard))
        bl = QHBoxLayout(); bl.addWidget(b); bl.addWidget(r); bl.addStretch(); bw = QWidget(); bw.setLayout(bl)
        return page_wrap(header("Executive Dashboard", TAGLINE), bw, w, rw)

    def refresh_dashboard(self):
        d = self.db.loans()
        self.kp["Borrowers"].set(str(len(self.db.borrowers())))
        self.kp["Loan accounts"].set(str(len(d)))
        if d.empty:
            return
        d = self.loans_df()
        ri = risk_indicators(d)
        res = compute_ecl(d, ECLConfig())
        self.kp["Outstanding"].set(f"{ri['total_outstanding'] / 1e7:,.2f} Cr")
        self.kp["Gross NPA %"].set(f"{ri['gnpa_ratio_pct']:.2f}", f"DPD >= {ri['npa_dpd']} ({ri['definition_set']})")
        self.kp["PAR 30 %"].set(f"{ri['PAR_30_pct']:.2f}")
        self.kp["Total ECL"].set(f"{res['accounts'].ecl.sum() / 1e5:,.2f} L", "Ind AS 109 (illustrative PD table)")
        self.dash_c1.draw_bars(res["summary"]["exposure"] / 1e5, "Stage-wise exposure (INR lakh)")
        self.dash_c2.draw_bars(exposure_by(d, "sector")["outstanding"] / 1e5, "Sector exposure (INR lakh)", "#58B19F")

    # ---- 2 borrowers
    def p_borrowers(self):
        self.bt = make_table()
        self.f_name, self.f_pan, self.f_gst, self.f_sector, self.f_loc = QLineEdit(), QLineEdit(), QLineEdit(), QLineEdit(), QLineEdit()
        self.f_const = QComboBox(); self.f_const.addItems(["Proprietorship", "Partnership", "LLP", "Private Limited", "Public Limited", "Trust/Society"])
        self.f_udyam, self.f_addr, self.f_act, self.f_amt = QLineEdit(), QLineEdit(), QLineEdit(), dspin(0, 0, 1e12)
        f = QFormLayout()
        for k, w in [("Borrower name", self.f_name), ("Constitution", self.f_const), ("PAN", self.f_pan), ("GSTIN", self.f_gst),
                     ("Udyam No.", self.f_udyam), ("Registered address", self.f_addr), ("Business activity", self.f_act),
                     ("Sector", self.f_sector), ("Location", self.f_loc), ("Proposed loan amount", self.f_amt)]:
            f.addRow(k, w)
        gb = QGroupBox("Onboard borrower (PAN / GSTIN stored encrypted)"); gb.setLayout(f)
        add = QPushButton("Save borrower"); add.clicked.connect(lambda: self.run_safe(self.save_borrower))
        demo = QPushButton("Load synthetic demo data"); demo.clicked.connect(lambda: self.run_safe(self.load_demo_data))
        imp = QPushButton("Import loan portfolio (Excel/CSV)"); imp.clicked.connect(lambda: self.run_safe(self.import_loans))
        up = QPushButton("Attach financial document..."); up.clicked.connect(lambda: self.run_safe(self.attach_doc))
        r = QHBoxLayout()
        for b in (add, demo, imp, up):
            r.addWidget(b)
        rw = QWidget(); rw.setLayout(r)
        self.refresh_borrowers()
        return page_wrap(header("Borrower Management", SYN_BANNER), gb, rw, self.bt)

    def refresh_borrowers(self):
        fill_table(self.bt, self.db.borrowers())

    def save_borrower(self):
        if not self.need("write"):
            return
        n = self.f_name.text().strip()
        if not n:
            raise ValueError("Borrower name is required")
        bid = f"B{self.db.conn.execute('SELECT COUNT(*) FROM borrowers').fetchone()[0] + 1:04d}X"
        self.db.add_borrower(bid, n, self.f_pan.text() or None, self.f_gst.text() or None, 0,
                             constitution=self.f_const.currentText(), udyam=self.f_udyam.text(), address=self.f_addr.text(),
                             business_activity=self.f_act.text(), sector=self.f_sector.text(), location=self.f_loc.text())
        self.refresh_borrowers(); self.statusBar().showMessage(f"Saved {bid}", 5000)

    def attach_doc(self):
        f, _ = QFileDialog.getOpenFileName(self, "Financial document", "", "Documents (*.pdf *.xlsx *.csv *.png *.jpg)")
        if not f:
            return
        from ..regulatory.kb import extract_text
        txt = ""
        if f.lower().endswith(".pdf"):
            txt = extract_text(f)[:300]
        elif f.lower().endswith((".csv", ".xlsx")):
            d = pd.read_csv(f) if f.endswith(".csv") else pd.read_excel(f)
            txt = f"{len(d)} rows, columns: {list(d.columns)[:10]}"
        self.db.audit("attach_document", "financial_documents", Path(f).name, txt[:200])
        QMessageBox.information(self, "Document", f"Registered {Path(f).name}.\n{txt or 'Image: run OCR (Tesseract) to extract data; review manually.'}")

    # ---- 3 appraisal
    def p_appraisal(self):
        self.ap = {k: dspin(v, 0, 1e13) for k, v in dict(
            revenue=100_000_000, cogs_pct=65, opex=15_000_000, fa=30_000_000, inv=6_000_000, rec=15_000_000, oca=2_000_000,
            cash=4_000_000, pay=5_000_000, ocl=2_000_000, wcl=10_000_000, term=8_000_000, eq=32_000_000).items()}
        self.ap_labels = dict(revenue="Revenue", cogs_pct="COGS % of revenue", opex="Operating expenses (fixed)", fa="Net fixed assets",
                              inv="Inventory", rec="Receivables", oca="Other current assets", cash="Cash",
                              pay="Payables", ocl="Other current liabilities", wcl="Working capital loan",
                              term="Existing term debt", eq="Net worth (capital + reserves)")
        f1 = QFormLayout()
        for k, w in self.ap.items():
            f1.addRow(self.ap_labels[k], w)
        g1 = QGroupBox("Base year (balance sheet must balance)"); g1.setLayout(f1)
        self.as_ = dict(years=QComboBox(), growth=dspin(10, -50, 200), opex_g=dspin(6, -50, 100), dep=dspin(10, 0, 100),
                        capex=dspin(20_000_000, 0, 1e13), tax=dspin(25, 0, 60), payout=dspin(0, 0, 100),
                        dd=dspin(60, 0, 365), idays=dspin(45, 0, 365), cd=dspin(40, 0, 365),
                        loan=dspin(20_000_000, 0, 1e13), rate=dspin(12, 0, 60), tenor=dspin(5, .5, 30), mor=QSpinBox(),
                        freq=QComboBox(), moi=QComboBox(), meth=QComboBox(), disc=dspin(12, 0, 60))
        self.as_["years"].addItems(["5", "7", "10"]); self.as_["freq"].addItems(["monthly", "quarterly", "half-yearly"])
        self.as_["freq"].setCurrentText("quarterly"); self.as_["moi"].addItems(["serviced", "capitalised"])
        self.as_["meth"].addItems(["emi", "equal_principal"]); self.as_["mor"].setValue(4)
        lab = dict(years="Projection years", growth="Revenue growth %", opex_g="Opex growth %", dep="Depreciation %", capex="Year-1 capex",
                   tax="Tax rate %", payout="Dividend payout %", dd="Debtor days", idays="Inventory days", cd="Creditor days",
                   loan="Proposed loan", rate="Interest rate %", tenor="Tenor (years incl. moratorium)", mor="Moratorium periods",
                   freq="Repayment frequency", moi="Moratorium interest", meth="Method", disc="Discount rate % (NPV)")
        f2 = QFormLayout()
        for k, w in self.as_.items():
            f2.addRow(lab[k], w)
        g2 = QGroupBox("Assumptions and proposed loan"); g2.setLayout(f2)
        top = QHBoxLayout(); top.addWidget(g1); top.addWidget(g2); tw = QWidget(); tw.setLayout(top)
        run = QPushButton("Run appraisal projection"); run.clicked.connect(lambda: self.run_safe(self.run_appraisal))
        rep = QPushButton("Export appraisal report (XLSX/DOCX/PDF)"); rep.clicked.connect(lambda: self.run_safe(self.export_appraisal))
        r = QHBoxLayout(); r.addWidget(run); r.addWidget(rep); r.addStretch(); rw = QWidget(); rw.setLayout(r)
        self.ap_tabs = QTabWidget(); self.ap_tabs.setMinimumHeight(300)
        self.ap_summary = QLabel("Run the projection to see results."); self.ap_summary.setWordWrap(True)
        return page_wrap(header("Loan Appraisal", "AI-generated outputs are PRELIMINARY recommendations, not credit sanction decisions."),
                         tw, rw, self.ap_summary, (self.ap_tabs, 1))

    def _appraisal_inputs(self):
        a, s = self.ap, self.as_
        base = BaseYear(a["revenue"].value(), a["cogs_pct"].value() / 100, a["opex"].value(), a["fa"].value(), a["inv"].value(),
                        a["rec"].value(), a["oca"].value(), a["cash"].value(), a["pay"].value(), a["ocl"].value(),
                        a["wcl"].value(), a["term"].value(), a["eq"].value())
        loan = LoanSpec(s["loan"].value(), s["rate"].value() / 100, s["tenor"].value(), s["freq"].currentText(),
                        s["mor"].value(), s["moi"].currentText(), s["meth"].currentText()) if s["loan"].value() > 0 else None
        asm = Assumptions(int(s["years"].currentText()), s["growth"].value() / 100, None, s["opex_g"].value() / 100,
                          s["dep"].value() / 100, [s["capex"].value()], s["tax"].value() / 100, s["payout"].value() / 100,
                          s["dd"].value(), s["idays"].value(), s["cd"].value(), proposed_loan=loan, discount_rate=s["disc"].value() / 100)
        return base, asm

    def run_appraisal(self):
        base, asm = self._appraisal_inputs()
        r = project(base, asm)
        self.state["projection"] = r; self.state["proj_inputs"] = (base, asm)
        self.ap_tabs.clear()
        sens = sensitivity(base, asm)
        for name, df in [("Projected P&L", r["pl"]), ("Balance Sheet", r["bs"]), ("Cash Flow", r["cf"]), ("Fund Flow", r["fund_flow"]),
                         ("Debt service & DSCR", r["debt_service"]), ("Sensitivity", sens)] + \
                        [(f"Schedule: {k}", v) for k, v in r["schedules"].items()]:
            t = make_table(); fill_table(t, df); self.ap_tabs.addTab(t, name)
        ok = all(r["checks"].values())
        self.ap_summary.setText(
            f"Integrity checks: {'ALL PASSED' if ok else 'FAILED ' + str(r['checks'])}  |  Avg DSCR: {r['avg_dscr']:.2f}  |  Min DSCR: {r['min_dscr']:.2f}  |  "
            f"IRR: {'n/a' if r['irr'] is None else f'{r['irr']:.2%}'}  |  NPV: {r['npv']:,.0f}  |  Break-even revenue (final yr): {r['breakeven_revenue_final_year']:,.0f}"
            + ("\nWARNINGS: " + "; ".join(r["warnings"]) if r["warnings"] else ""))
        self.db.audit("run_appraisal", "projection", "", f"avg_dscr={r['avg_dscr']:.2f}")

    def export_appraisal(self):
        if not self.need("export"):
            return
        if "projection" not in self.state:
            self.run_appraisal()
        base, asm = self.state["proj_inputs"]; r = self.state["projection"]
        fin = Financials(revenue=base.revenue, ebitda=r["pl"]["ebitda"].iloc[0], depreciation=r["pl"]["depreciation"].iloc[0],
                         interest=r["pl"]["interest"].iloc[0], pbt=r["pl"]["pbt"].iloc[0], pat=r["pl"]["pat"].iloc[0],
                         current_assets=base.inventory + base.receivables + base.other_current_assets + base.cash, inventory=base.inventory,
                         current_liabilities=base.payables + base.other_current_liabilities + base.working_capital_loan,
                         short_term_borrowings=base.working_capital_loan, long_term_debt=base.existing_term_debt,
                         tangible_net_worth=base.share_capital_reserves,
                         total_outside_liabilities=base.payables + base.other_current_liabilities + base.working_capital_loan + base.existing_term_debt,
                         capital_employed=base.share_capital_reserves + base.existing_term_debt + base.working_capital_loan,
                         principal_repayment=r["debt_service"]["principal"].iloc[0],
                         current_assets_excl_cash=base.inventory + base.receivables + base.other_current_assets,
                         current_liabilities_excl_bank=base.payables + base.other_current_liabilities)
        reco = (f"Preliminary view: average DSCR {r['avg_dscr']:.2f}, minimum {r['min_dscr']:.2f}. "
                + ("Projection integrity checks passed. " if all(r["checks"].values()) else "INTEGRITY CHECKS FAILED. ")
                + "Proceed to detailed appraisal subject to verification of source documents, security valuation, management "
                  "assessment and bank statement analysis. This is not a sanction decision.")
        folder = QFileDialog.getExistingDirectory(self, "Save reports to")
        if folder:
            ps = export_all(appraisal_report("Applicant", compute_ratios(fin), r, reco), folder, "Loan_Appraisal_Note")
            for p in ps:
                self.db.execute("INSERT INTO generated_reports(report_type,fmt,file_path,generated_by) VALUES(?,?,?,?)",
                                ("appraisal", p.suffix[1:], str(p), self.db.user))
            QMessageBox.information(self, "Done", "Saved:\n" + "\n".join(map(str, ps)))

    # ---- 4 financial analysis
    def p_fin(self):
        defaults = dict(revenue=1000, ebitda=200, depreciation=50, interest=30, pbt=120, tax=30, pat=90, current_assets=400, inventory=100,
                        current_liabilities=200, short_term_borrowings=100, long_term_debt=200, total_outside_liabilities=500,
                        tangible_net_worth=250, capital_employed=600, principal_repayment=60, current_assets_excl_cash=350,
                        current_liabilities_excl_bank=100)
        self.fin_in = {k: dspin(v, -1e13, 1e13) for k, v in defaults.items()}
        f = QFormLayout()
        for k, w in self.fin_in.items():
            f.addRow(k.replace("_", " ").title(), w)
        gb = QGroupBox("Financial statement inputs (consistent units)"); gb.setLayout(f)
        b = QPushButton("Calculate ratios"); b.clicked.connect(lambda: self.run_safe(self.calc_ratios))
        imp = QPushButton("Load from Excel/CSV (one row, column names as above)"); imp.clicked.connect(lambda: self.run_safe(self.load_fin))
        self.rt = make_table(); self.rt.setMinimumHeight(320)
        r = QHBoxLayout(); r.addWidget(b); r.addWidget(imp); r.addStretch(); rw = QWidget(); rw.setLayout(r)
        return page_wrap(header("Financial Analysis", "Every ratio shows its formula and underlying working."), gb, rw, self.rt)

    def load_fin(self):
        f, _ = QFileDialog.getOpenFileName(self, "Financials", "", "Data (*.xlsx *.csv)")
        if f:
            d = (pd.read_csv(f) if f.endswith(".csv") else pd.read_excel(f)).iloc[0]
            for k, w in self.fin_in.items():
                if k in d.index and pd.notna(d[k]):
                    w.setValue(float(d[k]))

    def calc_ratios(self):
        fin = Financials(**{k: w.value() for k, w in self.fin_in.items()})
        fill_table(self.rt, pd.DataFrame(compute_ratios(fin)))
        self.state["ratios"] = compute_ratios(fin)

    # ---- 5 bank statement
    def p_bank(self):
        self.bk_tbl, self.bk_ind = make_table(), make_table()
        self.bk_tbl.setMinimumHeight(260)
        o = QPushButton("Open statement (PDF/Excel/CSV)"); o.clicked.connect(lambda: self.run_safe(self.open_stmt))
        d = QPushButton("Use synthetic demo statement"); d.clicked.connect(lambda: self.run_safe(self.demo_stmt))
        self.bk_cat = QComboBox(); self.bk_cat.addItems(CATEGORIES)
        ap = QPushButton("Apply category to selected rows"); ap.clicked.connect(lambda: self.run_safe(self.recat))
        ex = QPushButton("Export transactions"); ex.clicked.connect(lambda: self.run_safe(lambda: self.save_df(self.state["bank"], "bank_transactions")))
        r = QHBoxLayout()
        for w in (o, d, self.bk_cat, ap, ex):
            r.addWidget(w)
        rw = QWidget(); rw.setLayout(r)
        self.bk_flags = QLabel(""); self.bk_flags.setWordWrap(True)
        self.bk_chart = Chart()
        return page_wrap(header("Bank Statement Intelligence", "Business turnover counts SALES RECEIPTS only; loan proceeds, capital and own-account transfers are excluded."),
                         rw, self.bk_tbl, self.bk_flags, self.bk_ind, self.bk_chart)

    def open_stmt(self):
        f, _ = QFileDialog.getOpenFileName(self, "Bank statement", "", "Statements (*.pdf *.xlsx *.xls *.csv)")
        if f:
            self.state["bank_raw"] = load_statement(f); self.state["bank_over"] = {}; self.analyse_bank()

    def demo_stmt(self):
        self.state["bank_raw"] = normalise_columns(syn.bank_statement(12, stressed=True)); self.state["bank_over"] = {}; self.analyse_bank()

    def analyse_bank(self):
        d = classify(self.state["bank_raw"], self.state.get("bank_over"))
        self.state["bank"] = d
        ind = indicators(d)
        fill_table(self.bk_tbl, d.assign(date=d["date"].dt.strftime("%d-%b-%Y")))
        rows = [(k, v) for k, v in ind.items() if isinstance(v, (int, float))]
        fill_table(self.bk_ind, pd.DataFrame(rows, columns=["Indicator", "Value"]))
        self.bk_flags.setText("Risk indicators: " + ("; ".join(ind["irregular_flags"]) or "none detected"))
        self.bk_chart.draw_lines(ind["monthly"].assign(month=lambda x: x.index.astype(str)).set_index("month")[["credits", "debits", "sales"]] / 1e5,
                                 "Monthly credits / debits / sales (INR lakh)")

    def recat(self):
        rows = {i.row() for i in self.bk_tbl.selectedItems()}
        if not rows:
            raise ValueError("Select one or more transaction rows first")
        for r in rows:
            self.state["bank_over"][r] = self.bk_cat.currentText()
        self.analyse_bank(); self.db.audit("reclassify", "bank_transactions", "", f"{len(rows)} rows")

    # ---- 6 EWS
    def p_ews(self):
        self.ews_tbl, self.ews_metrics = make_table(), QPlainTextEdit(); self.ews_metrics.setReadOnly(True); self.ews_metrics.setMaximumHeight(170)
        a = QPushButton("Run early-warning scoring"); a.clicked.connect(lambda: self.run_safe(self.run_ews))
        self.ews_model = QComboBox(); self.ews_model.addItems(["gradient_boosting", "random_forest", "logistic", "xgboost"])
        t = QPushButton("Train on labelled history (CSV/Excel)..."); t.clicked.connect(lambda: self.run_safe(self.train_ews, False))
        td = QPushButton("Train on SYNTHETIC history (demo only)"); td.clicked.connect(lambda: self.run_safe(self.train_ews, True))
        ex = QPushButton("Export report"); ex.clicked.connect(lambda: self.run_safe(lambda: self.save_df(self.state["ews"], "early_warning")))
        self.ews_k = {k: KPICard(k) for k in ("Low", "Medium", "High", "Critical", "Immediate review", "PAR 30 %", "PAR 60 %", "PAR 90 %")}
        kg = QGridLayout()
        for i, c in enumerate(self.ews_k.values()):
            kg.addWidget(c, i // 4, i % 4)
        kw = QWidget(); kw.setLayout(kg)
        r = QHBoxLayout()
        for w in (a, self.ews_model, t, td, ex):
            r.addWidget(w)
        rw = QWidget(); rw.setLayout(r)
        self.ews_chart = Chart()
        return page_wrap(header("Early Warning System", "Rule score = transparent policy weights. Model PD = estimate from user-supplied labelled history, NOT an observed default."),
                         rw, kw, self.ews_tbl, self.ews_metrics, self.ews_chart)

    def run_ews(self):
        L = self.loans_df()
        s = rule_score(syn.ews_snapshot(L) if "ltv" not in L else L)
        s["anomaly"] = anomaly_flags(s)
        m = self.state.get("ml_model")
        if m:
            s = predict_with_explanations(m, s)
        self.state["ews"] = s
        vc = s["risk_band"].astype(str).value_counts()
        for k in ("Low", "Medium", "High", "Critical"):
            self.ews_k[k].set(str(int(vc.get(k, 0))))
        self.ews_k["Immediate review"].set(str(int(s["needs_immediate_review"].sum())))
        ri = risk_indicators(L)
        for b in (30, 60, 90):
            self.ews_k[f"PAR {b} %"].set(f"{ri[f'PAR_{b}_pct']:.2f}")
        cols = ["loan_id", "borrower_id", "sector", "location", "dpd", "risk_score", "risk_band", "top_drivers",
                "needs_immediate_review", "potentially_stressed", "anomaly"] + (["model_pd", "model_explanation"] if m else [])
        fill_table(self.ews_tbl, s.sort_values("risk_score", ascending=False)[cols], color_col="risk_band")
        heat = pd.crosstab(s["sector"], s["risk_band"].astype(str))
        self.ews_chart.draw_heat(heat, "Risk heatmap: sector x band (accounts)")

    def train_ews(self, synthetic: bool):
        if not self.need("run_models"):
            return
        if synthetic:
            h = syn.labelled_history(); tag = "SYNTHETIC labelled history - metrics demonstrate the pipeline only"
        else:
            f, _ = QFileDialog.getOpenFileName(self, "Labelled history (needs 'default_flag')", "", "Data (*.xlsx *.csv)")
            if not f:
                return
            h = pd.read_csv(f) if f.endswith(".csv") else pd.read_excel(f); tag = Path(f).name
        m = train(h, model=self.ews_model.currentText())
        self.state["ml_model"] = m; mt = m.metrics
        self.ews_metrics.setPlainText(
            f"Data: {tag}\nModel: {mt['model']}  train={mt['train_size']}  test={mt['test_size']} (defaults in test: {mt['test_defaults']})\n"
            f"Precision {mt['precision']:.3f}  Recall {mt['recall']:.3f}  F1 {mt['f1']:.3f}  ROC-AUC {mt['roc_auc']:.3f}\n"
            f"Confusion matrix [[TN, FP],[FN, TP]]: {mt['confusion_matrix']}\nTop features: {', '.join(m.importance.head(5).index)}\n"
            f"Limitations: {m.note} Leakage safeguard: outcome-derived columns are excluded; evaluation is on a held-out stratified split.")
        self.run_ews()

    # ---- 7 ECL
    def p_ecl(self):
        self.e_sicr, self.e_def = QSpinBox(), QSpinBox()
        self.e_sicr.setRange(0, 365); self.e_sicr.setValue(30); self.e_def.setRange(1, 365); self.e_def.setValue(90)
        self.e_w = [dspin(w, 0, 1, 2, .05) for w in (0.5, 0.2, 0.3)]
        self.e_pm = [dspin(m, 0, 10, 2, .1) for m in (1.0, 0.8, 1.4)]
        f = QFormLayout()
        f.addRow("SICR DPD threshold", self.e_sicr); f.addRow("Default DPD threshold", self.e_def)
        for n, w, m in zip(("Base", "Upside", "Downside"), self.e_w, self.e_pm):
            f.addRow(f"{n}: weight / PD multiplier", self._pair(w, m))
        gb = QGroupBox("Accounting policy (configurable; PD grade table in code is an ILLUSTRATIVE placeholder)"); gb.setLayout(f)
        run = QPushButton("Run ECL"); run.clicked.connect(lambda: self.run_safe(self.run_ecl))
        rep = QPushButton("Export ECL statement"); rep.clicked.connect(lambda: self.run_safe(self.export_ecl))
        self.ecl_sum, self.ecl_acc, self.ecl_mig = make_table(), make_table(), make_table()
        self.ecl_chart = Chart(); self.ecl_note = QLabel(""); self.ecl_note.setWordWrap(True)
        r = QHBoxLayout(); r.addWidget(run); r.addWidget(rep); r.addStretch(); rw = QWidget(); rw.setLayout(r)
        return page_wrap(header("ECL Intelligence (Ind AS 109)", "Accounting ECL is kept separate from regulatory IRACP provisioning."),
                         gb, rw, self.ecl_note, self.ecl_sum, self.ecl_chart, self.ecl_mig, self.ecl_acc)

    @staticmethod
    def _pair(a, b):
        w = QWidget(); l = QHBoxLayout(w); l.setContentsMargins(0, 0, 0, 0); l.addWidget(a); l.addWidget(b); return w

    def run_ecl(self):
        if not self.need("run_models"):
            return
        from ..ecl.engine import Scenario
        cfg = ECLConfig(staging=StagingPolicy(self.e_sicr.value(), self.e_def.value()),
                        scenarios=[Scenario(n, w.value(), m.value(), c) for n, w, m, c in
                                   zip(("Base", "Upside", "Downside"), self.e_w, self.e_pm, (1.0, 1.05, 0.85))])
        res = compute_ecl(self.loans_df(), cfg)
        self.state["ecl"] = res
        mv = ecl_movement(res["accounts"])
        self.ecl_note.setText(f"Total EAD {res['accounts'].ead.sum():,.0f} | Total ECL {mv['closing_allowance']:,.0f} | "
                              f"ECL % {100 * mv['closing_allowance'] / res['accounts'].ead.sum():.2f}% | Opening allowance {mv['opening_allowance']:,.0f} | "
                              f"Net movement {mv['net_movement']:,.0f}")
        fill_table(self.ecl_sum, res["summary"].reset_index())
        mig = stage_migration(res["accounts"])
        fill_table(self.ecl_mig, mig.reset_index() if not mig.empty else pd.DataFrame({"note": ["No prior-stage data"]}))
        fill_table(self.ecl_acc, res["accounts"])
        self.ecl_chart.draw_bars(res["summary"]["allowance"] / 1e5, "Stage-wise allowance (INR lakh)", "#E67E22")
        rid = self.db.save_ecl_run(res, pd.Timestamp.today().strftime("%Y-%m-%d"))
        self.statusBar().showMessage(f"ECL run #{rid} saved with audit trail", 6000)

    def export_ecl(self):
        if not self.need("export"):
            return
        if "ecl" not in self.state:
            self.run_ecl()
        folder = QFileDialog.getExistingDirectory(self, "Save ECL report to")
        if folder:
            QMessageBox.information(self, "Done", "\n".join(map(str, export_all(ecl_report(self.state["ecl"], self.db.loans().is_synthetic.any()), folder, "ECL_Statement"))))

    # ---- 8 portfolio
    def p_portfolio(self):
        self.pf_k = QPlainTextEdit(); self.pf_k.setReadOnly(True); self.pf_k.setMinimumHeight(220)
        self.pf_dim = QComboBox(); self.pf_dim.addItems(["sector", "location", "product", "risk_grade"])
        self.pf_prov, self.pf_t1, self.pf_t2, self.pf_rwa = dspin(0, 0, 1e13), dspin(0, 0, 1e13), dspin(0, 0, 1e13), dspin(0, 0, 1e14)
        self.pf_npa = QSpinBox(); self.pf_npa.setRange(1, 365); self.pf_npa.setValue(90)
        self.pf_def = QComboBox(); self.pf_def.addItems(["Management reporting", "Accounting", "RBI regulatory (configure DPD)"])
        f = QFormLayout()
        f.addRow("Definition set", self.pf_def); f.addRow("NPA DPD threshold", self.pf_npa)
        f.addRow("Provisions held on NPA", self.pf_prov); f.addRow("Tier 1 capital", self.pf_t1)
        f.addRow("Tier 2 capital", self.pf_t2); f.addRow("Risk weighted assets", self.pf_rwa)
        f.addRow("Exposure dimension", self.pf_dim)
        gb = QGroupBox("Inputs (CRAR is shown only if capital and RWA are supplied)"); gb.setLayout(f)
        run = QPushButton("Analyse portfolio"); run.clicked.connect(lambda: self.run_safe(self.run_portfolio))
        self.pf_tbl, self.pf_chart = make_table(), Chart()
        return page_wrap(header("Portfolio Analytics", "Management, accounting and RBI definitions are configured separately - verify thresholds against the applicable direction."),
                         gb, run, self.pf_k, self.pf_tbl, self.pf_chart)

    def run_portfolio(self):
        from ..portfolio.analytics import Definitions
        L = self.loans_df()
        t1, t2, rwa = self.pf_t1.value(), self.pf_t2.value(), self.pf_rwa.value()
        ri = risk_indicators(L, self.pf_prov.value() or None, Definitions(self.pf_npa.value(), (30, 60, 90), self.pf_def.currentText()),
                             t1 or None, t2 or None, rwa or None)
        self.pf_k.setPlainText("\n".join(f"{k:40s} {v:,.2f}" if isinstance(v, float) else f"{k:40s} {v}" for k, v in ri.items()))
        ex = exposure_by(L, self.pf_dim.currentText()); fill_table(self.pf_tbl, ex)
        self.pf_chart.draw_bars(ex["outstanding"] / 1e5, f"Exposure by {self.pf_dim.currentText()} (INR lakh)")
        self.state["portfolio"] = ri

    # ---- 9 stress
    def p_stress(self):
        self.st_in = dict(nii=dspin(2_000_000, 0, 1e13), opex=dspin(1_000_000, 0, 1e13), cap=dspin(5_000_000, 0, 1e13),
                          rwa=dspin(30_000_000, 1, 1e14), mc=dspin(1_500_000, 0, 1e13), mo=dspin(1_400_000, 0, 1e13))
        f = QFormLayout()
        for k, lab in zip(self.st_in, ["Annual net interest income", "Annual operating expenses", "Capital (Tier 1+2)", "Risk weighted assets",
                                       "Monthly collections (base)", "Monthly obligations"]):
            f.addRow(lab, self.st_in[k])
        gb = QGroupBox("Entity inputs"); gb.setLayout(f)
        self.st_sc = make_table(); self.st_sc.setMaximumHeight(150)
        sc = pd.DataFrame([("Base", 1, 0, 0, 0, 0), ("Moderate stress", 1.5, .15, .01, .10, 15), ("Severe stress", 2.5, .35, .03, .30, 45)],
                          columns=["scenario", "pd_multiplier", "collateral_decline", "rate_increase", "cashflow_reduction", "collection_delay_days"])
        fill_table(self.st_sc, sc); self.st_sc.setEditTriggers(self.st_sc.EditTrigger.AllEditTriggers)
        run = QPushButton("Run stress scenarios (editable table above)"); run.clicked.connect(lambda: self.run_safe(self.run_stress_ui))
        self.st_out, self.st_chart = make_table(), Chart()
        return page_wrap(header("Stress Testing", "Results are SCENARIO SIMULATIONS under user-set shocks - they are not forecasts."),
                         gb, self.st_sc, run, self.st_out, self.st_chart)

    def run_stress_ui(self):
        scs = []
        for r in range(self.st_sc.rowCount()):
            v = [self.st_sc.item(r, c).text().replace(",", "") for c in range(6)]
            scs.append(StressScenario(v[0], float(v[1]), float(v[2]), float(v[3]), float(v[4]), collection_delay_days=int(float(v[5]))))
        i = self.st_in
        out = run_stress(self.loans_df(), scs, ECLConfig(), i["nii"].value(), i["opex"].value(), i["cap"].value(), i["rwa"].value(),
                         monthly_obligations=i["mo"].value(), monthly_collections=i["mc"].value())
        self.state["stress"] = out; fill_table(self.st_out, out)
        self.st_chart.draw_bars(out.set_index("scenario")["total_ecl"] / 1e5, "Total ECL under scenarios (INR lakh)", "#C0392B")

    # ---- 10 research
    def p_research(self):
        self.rq = QLineEdit(); self.rq.setPlaceholderText("e.g. staging criteria for credit-impaired exposures")
        b = QPushButton("Search regulatory knowledge base"); b.clicked.connect(lambda: self.run_safe(self.do_research))
        up = QPushButton("Upload official regulatory document (admin)..."); up.clicked.connect(lambda: self.run_safe(self.upload_reg))
        self.ro = QTextEdit(); self.ro.setReadOnly(True); self.ro.setMinimumHeight(300)
        r = QHBoxLayout(); r.addWidget(self.rq, 1); r.addWidget(b); r.addWidget(up); rw = QWidget(); rw.setLayout(r)
        src = QLabel("Official sources: RBI https://www.rbi.org.in/ | MCA https://www.mca.gov.in/ | ICAI https://www.icai.org/ - the app ships no regulatory text; "
                     "answers cite only documents an administrator uploaded with source URL and effective date.")
        src.setWordWrap(True)
        return page_wrap(header("AI Research Assistant"), src, rw, self.ro)

    def do_research(self):
        hits = RegulatoryKB(self.db).search(self.rq.text())
        if not hits:
            self.ro.setPlainText("No uploaded regulatory document matched. Upload the relevant official document first (nothing is answered from memory).")
            return
        self.ro.setHtml("".join(f"<h4>{h['title']} (v{h['version']}, effective {h['effective_date']})</h4><p>{h['excerpt']}</p>"
                                f"<p><i>Source: {h['source_url']} {h['reference_no']} | relevance {h['score']:.2f}</i></p><hr>" for h in hits))

    def upload_reg(self):
        if not self.need("upload_regulatory"):
            return
        f, _ = QFileDialog.getOpenFileName(self, "Regulatory document", "", "Docs (*.pdf *.txt)")
        if not f:
            return
        from PySide6.QtWidgets import QInputDialog
        title, ok1 = QInputDialog.getText(self, "Title", "Document title:", text=Path(f).stem)
        url, ok2 = QInputDialog.getText(self, "Source", "Official source URL:", text="https://www.rbi.org.in/")
        eff, ok3 = QInputDialog.getText(self, "Effective date", "Effective date (YYYY-MM-DD):")
        if ok1 and ok2 and ok3:
            v = RegulatoryKB(self.db).add_document(title, url, eff, file_path=f, uploaded_by=self.db.user)
            QMessageBox.information(self, "Uploaded", f"Stored as version {v}.")

    # ---- 11 reports
    def p_reports(self):
        self.rep_type = QComboBox()
        self.rep_type.addItems(["ECL calculation statement", "Early warning report", "Portfolio risk report", "Stress testing report",
                                "Bank statement analysis", "Loan repayment schedule / DSCR / projections", "Management Information System (MIS) report"])
        self.rep_fmt = [QCheckBox(x) for x in ("xlsx", "docx", "pdf")]
        for c in self.rep_fmt:
            c.setChecked(True)
        b = QPushButton("Generate"); b.clicked.connect(lambda: self.run_safe(self.make_report))
        r = QHBoxLayout(); r.addWidget(self.rep_type)
        for c in self.rep_fmt:
            r.addWidget(c)
        r.addWidget(b); rw = QWidget(); rw.setLayout(r)
        self.rep_hist = make_table(); self.refresh_reports()
        return page_wrap(header("Reports and Exports"), rw, QLabel("Previously generated reports:"), self.rep_hist)

    def refresh_reports(self):
        fill_table(self.rep_hist, self.db.df("SELECT report_type,fmt,file_path,generated_by,generated_at FROM generated_reports ORDER BY report_id DESC"))

    def make_report(self):
        if not self.need("export"):
            return
        t = self.rep_type.currentText(); L = self.loans_df(); syn_flag = bool(self.db.loans().is_synthetic.any())
        if t.startswith("ECL"):
            spec = ecl_report(compute_ecl(L, ECLConfig()), syn_flag)
        elif t.startswith("Early"):
            s = self.state.get("ews")
            if s is None:
                self.run_ews(); s = self.state["ews"]
            spec = ReportSpec("Early Warning Report", sections=[Section("Accounts by risk score", tables=[("Scored accounts",
                              s.sort_values("risk_score", ascending=False)[["loan_id", "borrower_id", "sector", "dpd", "risk_score", "risk_band", "top_drivers"]])])], synthetic=syn_flag)
        elif t.startswith("Portfolio") or t.startswith("Management"):
            ri = risk_indicators(L)
            spec = ReportSpec(t, sections=[Section("Risk indicators", tables=[("Indicators", pd.DataFrame([(k, str(v)) for k, v in ri.items()], columns=["Indicator", "Value"]))]),
                              Section("Exposure by sector", tables=[("Sector", exposure_by(L, "sector"))], charts=[("Sector exposure", exposure_by(L, "sector")[["outstanding"]], "bar")])], synthetic=syn_flag)
        elif t.startswith("Stress"):
            if "stress" not in self.state:
                raise ValueError("Run Stress Testing first")
            spec = ReportSpec("Stress Testing Report", "Scenario simulations - not forecasts", [Section("Results", tables=[("Scenarios", self.state["stress"])])], synthetic=syn_flag)
        elif t.startswith("Bank"):
            if "bank" not in self.state:
                raise ValueError("Analyse a bank statement first")
            ind = indicators(self.state["bank"])
            spec = ReportSpec("Bank Statement Analysis", sections=[Section("Credit assessment indicators", tables=[("Indicators", pd.DataFrame([(k, v) for k, v in ind.items() if isinstance(v, (int, float))], columns=["Indicator", "Value"])),
                              ("Credit sources", ind["credit_sources"].reset_index()), ("Debit categories", ind["debit_categories"].reset_index())]),
                              Section("Risk indicators", ind["irregular_flags"] or ["None detected"])], synthetic=True)
        else:
            if "projection" not in self.state:
                self.run_appraisal()
            r = self.state["projection"]
            spec = ReportSpec("Projected Financial Statements and DSCR", sections=[Section(n, tables=[(n, r[k].round(2))]) for n, k in
                              [("Projected P&L", "pl"), ("Balance Sheet", "bs"), ("Cash Flow", "cf"), ("Fund Flow", "fund_flow"), ("DSCR", "debt_service")]] +
                              [Section(f"Repayment schedule: {k}", tables=[(k, v.round(2))]) for k, v in r["schedules"].items()])
        folder = QFileDialog.getExistingDirectory(self, "Save to")
        if folder:
            ps = export_all(spec, folder, t.split()[0] + "_report", [c.text() for c in self.rep_fmt if c.isChecked()])
            for p in ps:
                self.db.execute("INSERT INTO generated_reports(report_type,fmt,file_path,generated_by) VALUES(?,?,?,?)", (t, p.suffix[1:], str(p), self.db.user))
            self.refresh_reports(); QMessageBox.information(self, "Done", "\n".join(map(str, ps)))

    # ---- 12 agents
    def p_agents(self):
        self.ag_in = QLineEdit("run full review"); self.ag_in.setPlaceholderText("e.g. ecl and early warning for the portfolio")
        b = QPushButton("Run orchestrator"); b.clicked.connect(lambda: self.run_safe(self.run_agents))
        self.ag_bar = QProgressBar(); self.ag_bar.setRange(0, 100)
        self.ag_tbl, self.ag_out = make_table(), QPlainTextEdit(); self.ag_out.setReadOnly(True)
        r = QHBoxLayout(); r.addWidget(self.ag_in, 1); r.addWidget(b); rw = QWidget(); rw.setLayout(r)
        self.refresh_agents()
        return page_wrap(header("Agent Monitoring", "Agents exchange schema-validated JSON and cannot modify source data."), rw, self.ag_bar, self.ag_out, self.ag_tbl)

    def refresh_agents(self):
        fill_table(self.ag_tbl, self.db.df("SELECT run_id,agent,status,started_at,finished_at,error FROM agent_logs ORDER BY log_id DESC LIMIT 200"))

    def run_agents(self):
        if not self.need("run_models"):
            return
        L = self.loans_df()
        fin = Financials(**{k: w.value() for k, w in self.fin_in.items()})
        data = {"financials": fin.as_dict(), "loans": L, "ews_features": syn.ews_snapshot(L),
                "bank_df": self.state.get("bank_raw", normalise_columns(syn.bank_statement(12, stressed=True))), "query": self.ag_in.text()}
        llm = OfflineLLM()
        self.ag_bar.setValue(10)
        out = MasterOrchestrator(self.db, llm).orchestrate(self.ag_in.text(), data)
        self.ag_bar.setValue(100)
        self.ag_out.setPlainText(f"Run {out['run_id']}\nPlan: {out['plan']}\nSkipped (missing input): {out['skipped_missing_input']}\n\n" +
                                 "\n".join(f"[{v['_status']}] {k}: {v['summary']}" for k, v in out["results"].items()) +
                                 "\n\n" + out["results"].get("reporting", {}).get("narrative", ""))
        self.refresh_agents()

    # ---- 13 settings
    def p_settings(self):
        from ..security.security import SecureConfig
        self.cfg = SecureConfig(self.db.dir, self.db.cipher)
        self.s_key = QLineEdit(); self.s_key.setEchoMode(QLineEdit.Password); self.s_key.setPlaceholderText("OpenAI API key (stored encrypted)")
        self.s_model = QLineEdit(self.cfg.get("openai_model", "gpt-4o-mini"))
        self.s_auth = QCheckBox("I authorise sending MASKED data to the external AI API"); self.s_auth.setChecked(bool(self.cfg.get("ai_authorised", False)))
        self.s_local = QLineEdit(self.cfg.get("local_llm_url", "http://localhost:11434/v1"))
        self.s_lock = QSpinBox(); self.s_lock.setRange(1, 240); self.s_lock.setValue(int(self.lock.timeout / 60))
        sv = QPushButton("Save settings"); sv.clicked.connect(lambda: self.run_safe(self.save_settings))
        bk = QPushButton("Backup database..."); bk.clicked.connect(lambda: self.run_safe(self.do_backup))
        rs = QPushButton("Restore database..."); rs.clicked.connect(lambda: self.run_safe(self.do_restore))
        dm = QPushButton("Load synthetic demo data"); dm.clicked.connect(lambda: self.run_safe(self.load_demo_data))
        us = QPushButton("Create user (admin)..."); us.clicked.connect(lambda: self.run_safe(self.new_user))
        f = QFormLayout()
        f.addRow("OpenAI key", self.s_key); f.addRow("Model", self.s_model); f.addRow("", self.s_auth)
        f.addRow("Local LLM URL (OpenAI-compatible, optional)", self.s_local); f.addRow("Auto-lock after (minutes)", self.s_lock)
        gb = QGroupBox("AI and security (the app is fully functional offline without any key)"); gb.setLayout(f)
        r = QHBoxLayout()
        for b in (sv, bk, rs, dm, us):
            r.addWidget(b)
        rw = QWidget(); rw.setLayout(r)
        self.audit_t = make_table(); self.refresh_audit()
        return page_wrap(header("Settings"), gb, rw, QLabel("Audit log (latest 200):"), self.audit_t)

    def refresh_audit(self):
        fill_table(self.audit_t, self.db.df("SELECT ts,username,action,entity,entity_id,detail FROM audit_trails ORDER BY audit_id DESC LIMIT 200"))

    def save_settings(self):
        if not self.need("settings"):
            return
        if self.s_key.text():
            self.cfg.set("openai_api_key", self.s_key.text()); self.s_key.clear()
        self.cfg.set("openai_model", self.s_model.text()); self.cfg.set("ai_authorised", self.s_auth.isChecked())
        self.cfg.set("local_llm_url", self.s_local.text()); self.lock.timeout = self.s_lock.value() * 60
        self.db.audit("settings_saved"); self.refresh_audit(); self.statusBar().showMessage("Settings saved", 4000)

    def do_backup(self):
        d = QFileDialog.getExistingDirectory(self, "Backup folder")
        if d:
            QMessageBox.information(self, "Backup", f"Saved {self.db.backup(d)}")

    def do_restore(self):
        if not self.need("settings"):
            return
        f, _ = QFileDialog.getOpenFileName(self, "Backup file", "", "Database (*.db)")
        if f and QMessageBox.question(self, "Restore", "Replace current data with this backup?") == QMessageBox.Yes:
            self.db.restore(f); self.refresh_borrowers(); self.refresh_dashboard()

    def new_user(self):
        if not self.need("manage_users"):
            return
        from PySide6.QtWidgets import QInputDialog
        u, a = QInputDialog.getText(self, "User", "Username:")
        p, b = QInputDialog.getText(self, "User", "Password:", QLineEdit.Password)
        r, c = QInputDialog.getItem(self, "User", "Role:", ["analyst", "viewer", "admin"], 0, False)
        if a and b and c and u and p:
            self.db.create_user(u, p, r); self.refresh_audit()
