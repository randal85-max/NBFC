PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS users (
  user_id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT UNIQUE NOT NULL,
  password_hash TEXT NOT NULL, salt TEXT NOT NULL,
  role TEXT NOT NULL CHECK(role IN ('admin','analyst','viewer')),
  active INTEGER DEFAULT 1, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS borrowers (
  borrower_id TEXT PRIMARY KEY, name TEXT NOT NULL, constitution TEXT,
  pan_enc TEXT, gstin_enc TEXT, udyam TEXT, address TEXT, business_activity TEXT,
  incorporation_date TEXT, sector TEXT, location TEXT, banking_relationships TEXT,
  existing_facilities TEXT, is_synthetic INTEGER DEFAULT 0, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS promoters (
  promoter_id INTEGER PRIMARY KEY AUTOINCREMENT,
  borrower_id TEXT NOT NULL REFERENCES borrowers(borrower_id) ON DELETE CASCADE,
  name TEXT NOT NULL, pan_enc TEXT, shareholding_pct REAL, net_worth REAL, experience_years REAL);
CREATE TABLE IF NOT EXISTS loan_applications (
  application_id INTEGER PRIMARY KEY AUTOINCREMENT,
  borrower_id TEXT NOT NULL REFERENCES borrowers(borrower_id) ON DELETE CASCADE,
  proposed_amount REAL, purpose TEXT, tenor_years REAL, interest_rate REAL, frequency TEXT,
  moratorium_periods INTEGER DEFAULT 0, security_details TEXT, status TEXT DEFAULT 'Draft',
  ai_preliminary_recommendation TEXT,
  disclaimer TEXT DEFAULT 'AI-generated preliminary view; NOT a credit sanction decision.',
  created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS loan_accounts (
  loan_id TEXT PRIMARY KEY, borrower_id TEXT NOT NULL REFERENCES borrowers(borrower_id),
  product TEXT, sanctioned_amount REAL, disbursed_amount REAL, outstanding_principal REAL,
  interest_receivable REAL, emi_amount REAL, interest_rate REAL, eir REAL, dpd INTEGER,
  overdue_amount REAL, collateral_value REAL, security_type TEXT, risk_grade TEXT, origination_grade TEXT, remaining_years REAL,
  watchlist INTEGER, restructured INTEGER, classification TEXT, sector TEXT, location TEXT,
  is_synthetic INTEGER DEFAULT 0, as_of TEXT);
CREATE TABLE IF NOT EXISTS financial_statements (
  fs_id INTEGER PRIMARY KEY AUTOINCREMENT,
  borrower_id TEXT NOT NULL REFERENCES borrowers(borrower_id) ON DELETE CASCADE,
  fy INTEGER, kind TEXT DEFAULT 'Audited', data_json TEXT, source_document TEXT,
  UNIQUE(borrower_id, fy, kind));
CREATE TABLE IF NOT EXISTS bank_transactions (
  txn_id INTEGER PRIMARY KEY AUTOINCREMENT,
  borrower_id TEXT REFERENCES borrowers(borrower_id) ON DELETE CASCADE,
  account_ref TEXT, txn_date TEXT, narration TEXT, debit REAL, credit REAL, balance REAL,
  cheque_no TEXT, reference TEXT, category TEXT, user_corrected INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS repayment_schedules (
  schedule_id INTEGER PRIMARY KEY AUTOINCREMENT,
  loan_id TEXT REFERENCES loan_accounts(loan_id) ON DELETE CASCADE, application_id INTEGER,
  period INTEGER, opening REAL, interest REAL, principal REAL, instalment REAL, closing REAL);
CREATE TABLE IF NOT EXISTS repayment_history (
  hist_id INTEGER PRIMARY KEY AUTOINCREMENT,
  loan_id TEXT NOT NULL REFERENCES loan_accounts(loan_id) ON DELETE CASCADE,
  due_date TEXT, paid_date TEXT, due_amount REAL, paid_amount REAL, returned INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS collateral (
  collateral_id INTEGER PRIMARY KEY AUTOINCREMENT,
  loan_id TEXT REFERENCES loan_accounts(loan_id) ON DELETE CASCADE, borrower_id TEXT,
  type TEXT, description TEXT, market_value REAL, valuation_date TEXT);
CREATE TABLE IF NOT EXISTS credit_ratings (
  rating_id INTEGER PRIMARY KEY AUTOINCREMENT, borrower_id TEXT REFERENCES borrowers(borrower_id),
  rating TEXT, agency_or_internal TEXT, rating_date TEXT);
CREATE TABLE IF NOT EXISTS ecl_runs (
  run_id INTEGER PRIMARY KEY AUTOINCREMENT, run_date TEXT DEFAULT CURRENT_TIMESTAMP,
  reporting_date TEXT, config_json TEXT, total_ead REAL, total_ecl REAL, run_by TEXT);
CREATE TABLE IF NOT EXISTS ecl_calculations (
  calc_id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id INTEGER NOT NULL REFERENCES ecl_runs(run_id) ON DELETE CASCADE,
  loan_id TEXT, stage INTEGER, stage_reason TEXT, ead REAL, pd12 REAL, lgd REAL, ecl REAL);
CREATE TABLE IF NOT EXISTS risk_scores (
  score_id INTEGER PRIMARY KEY AUTOINCREMENT, loan_id TEXT, scored_at TEXT DEFAULT CURRENT_TIMESTAMP,
  risk_score REAL, risk_band TEXT, model_pd REAL, drivers TEXT,
  kind TEXT DEFAULT 'rule_score' CHECK(kind IN ('rule_score','model_estimate')));
CREATE TABLE IF NOT EXISTS portfolio_records (
  record_id INTEGER PRIMARY KEY AUTOINCREMENT, as_of TEXT, metric TEXT, value REAL, definition_set TEXT);
CREATE TABLE IF NOT EXISTS regulatory_documents (
  doc_id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, issuer TEXT, reference_no TEXT,
  source_url TEXT NOT NULL, effective_date TEXT NOT NULL, nbfc_category TEXT, version INTEGER DEFAULT 1,
  file_path TEXT, text_content TEXT, uploaded_by TEXT, uploaded_at TEXT DEFAULT CURRENT_TIMESTAMP,
  superseded INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS agent_logs (
  log_id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, agent TEXT, task TEXT, status TEXT,
  started_at TEXT, finished_at TEXT, input_json TEXT, output_json TEXT, error TEXT);
CREATE TABLE IF NOT EXISTS audit_trails (
  audit_id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT DEFAULT CURRENT_TIMESTAMP, username TEXT,
  action TEXT, entity TEXT, entity_id TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS generated_reports (
  report_id INTEGER PRIMARY KEY AUTOINCREMENT, report_type TEXT, fmt TEXT, file_path TEXT,
  generated_by TEXT, generated_at TEXT DEFAULT CURRENT_TIMESTAMP, params_json TEXT);
CREATE INDEX IF NOT EXISTS ix_loans_borrower ON loan_accounts(borrower_id);
CREATE INDEX IF NOT EXISTS ix_bank_borrower ON bank_transactions(borrower_id, txn_date);
CREATE INDEX IF NOT EXISTS ix_audit_ts ON audit_trails(ts);
