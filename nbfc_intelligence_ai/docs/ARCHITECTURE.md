# NBFC INTELLIGENCE AI - Technical Architecture
Developed by Coder Randal Rodrigues.

## Layers
```
PySide6 UI (13 pages)  ->  Agents (10, JSON-schema'd)  ->  Deterministic engines  ->  SQLite (+ Fernet-encrypted fields)
                                   |                              |
                               LLM provider                 Reports (XLSX/DOCX/PDF)
                       (offline | OpenAI | local)
```
Principle: **numbers come from deterministic engines only**. The LLM may phrase narrative text; it never
produces financial figures. Everything works with no API key.

## Folder structure
```
main.py                     entry point (login -> main window)
nbfc_ai/core/               finance.py (schedules, NPV, IRR, DSCR) ratios.py projections.py
nbfc_ai/ecl/                engine.py (Ind AS 109 ECL)  regulatory.py (IRACP-style, SEPARATE)
nbfc_ai/ml/                 early_warning.py (rule score, anomaly, trained models + metrics)
nbfc_ai/bank/               statement.py (ingest/classify/indicators)  ocr.py
nbfc_ai/portfolio/          analytics.py (GNPA/NNPA/PAR/HHI/CRAR, stress testing)
nbfc_ai/agents/             framework.py (10 agents + orchestrator)  llm.py
nbfc_ai/regulatory/         kb.py (versioned docs + cited retrieval)
nbfc_ai/security/           security.py (PBKDF2, RBAC, Fernet, masking, session lock)
nbfc_ai/db/                 schema.sql  database.py (audit, backup/restore)
nbfc_ai/reports/            builder.py
nbfc_ai/data/               synthetic.py (clearly labelled fictional data)
nbfc_ai/ui/                 main_window.py widgets.py login.py
tests/                      unit + integration + UI smoke tests
```

## Database
18 tables as specified (users, borrowers, promoters, loan_applications, loan_accounts, financial_statements,
bank_transactions, repayment_schedules, repayment_history, collateral, credit_ratings, ecl_runs/ecl_calculations,
risk_scores, portfolio_records, regulatory_documents, agent_logs, audit_trails, generated_reports) with foreign keys.
See `nbfc_ai/db/schema.sql`. PAN/GSTIN are Fernet-encrypted at rest; the key lives in the app data folder.

## Agents (all return schema-validated dicts; every run is logged to `agent_logs`)
Master Orchestrator (keyword routing; LangGraph StateGraph path + built-in runner), Document Intelligence,
Financial Analysis, Credit Risk, ECL, Early Warning, Banking Intelligence, Regulatory Research, Reporting, Validation.
Safeguard: input hashes are compared before/after each agent; any mutation fails the run.

## Key modelling decisions
* Projections: cash is derived from the cash-flow statement (never plugged), so "balance sheet balances" is a real test.
  Opening balance sheet must balance or projection is refused.
* Moratorium: interest either serviced or capitalised; schedule reconciles principal = loan + capitalised interest.
* ECL: marginal-PD x LGD x EAD_t discounted at EIR, per scenario, probability-weighted; Stage 3 PD = 1.
  Staging thresholds are user policy (`StagingPolicy`). Each account yields an audit line and can be recomputed with `recalc_account`.
* Regulatory provisioning requires a user-supplied policy with source reference + effective date; none is hardcoded.
* ML: trained only on user-supplied labelled history; held-out stratified split; leakage columns excluded; precision/recall/F1/AUC/
  confusion matrix and sizes reported. Predictions are labelled "model estimate, not an observed default".
* Stress tests are labelled scenario simulations, not forecasts.

## Security
PBKDF2-SHA256 (200k) passwords, RBAC (admin/analyst/viewer), Fernet field encryption, encrypted API key storage, audit trail,
inactivity lock, masked prompts, external AI calls blocked unless the user ticks the authorisation box, errors logged via `safe_error`.
