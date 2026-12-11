# User manual - NBFC INTELLIGENCE AI

## Install (Windows 10/11)
1. Install Python 3.12+ (tick "Add to PATH").
2. In the project folder: `python -m venv .venv`, `.venv\Scripts\activate`, `pip install -r requirements.txt`.
3. Start: `python main.py` (or double-click `run_app.bat`).
4. First launch asks you to create the administrator account (min 8 characters).
5. Optional EXE: run `build_exe.bat` -> `dist\NBFC_Intelligence_AI\NBFC_Intelligence_AI.exe`.
6. Tests: `python -m pytest -q`.

## Quick start with demo data
Settings (or Dashboard) -> **Load synthetic demo data** (50 fictional borrowers/loans). All demo records are marked synthetic.

## Pages
1. **Executive Dashboard** - KPIs, stage and sector exposure.
2. **Borrower Management** - onboard borrowers (PAN/GSTIN encrypted), import portfolio (Excel/CSV with columns: loan_id, borrower_id,
   outstanding_principal, interest_receivable, dpd, eir, risk_grade, collateral_value, sector, location, ...), register documents.
3. **Loan Appraisal** - enter base year (must balance), assumptions and proposed loan; *Run* gives P&L, BS, CF, fund flow, DSCR,
   sensitivity, repayment schedules, IRR/NPV, break-even and integrity checks; export report. Output is a *preliminary* view, not a sanction.
4. **Financial Analysis** - 12 ratios with formulas and workings.
5. **Bank Statement Intelligence** - open PDF/Excel/CSV; review classifications; select rows -> pick category -> *Apply*. Turnover counts only sales receipts.
6. **Early Warning System** - rule score and bands; train a model on *your* labelled history (needs `default_flag`) to see held-out metrics.
7. **ECL Intelligence** - set SICR/default DPD and scenario weights; run; export statement with audit trail.
8. **Portfolio Analytics** - GNPA/NNPA/PCR/PAR, concentration, CRAR (when capital and RWA supplied).
9. **Stress Testing** - edit scenarios in the table (base / moderate / severe) and run. These are simulations, not forecasts.
10. **AI Research Assistant** - search uploaded official regulatory documents (admin uploads with URL + effective date).
11. **Reports and Exports** - 7 report types in XLSX/DOCX/PDF.
12. **Agent Monitoring** - run the multi-agent orchestrator; see logs.
13. **Settings** - API key (encrypted), authorise external AI, local LLM URL, auto-lock, backup/restore, users, audit log.

## Roles
admin: everything. analyst: read/write/run models/export. viewer: read only.

## Privacy
Data stays local. External AI calls are blocked unless you tick the authorisation box, and identifiers are masked first.
