"""Write the synthetic demonstration dataset to sample_data/ (CSV + one Excel workbook)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pathlib import Path
import pandas as pd
from nbfc_ai.data import synthetic as syn
out = Path(__file__).resolve().parent.parent / "sample_data"; out.mkdir(exist_ok=True)
b = syn.borrowers(); L = syn.loans(b)
b.to_csv(out / "borrowers_SYNTHETIC.csv", index=False); L.to_csv(out / "loan_portfolio_SYNTHETIC.csv", index=False)
syn.financials(b).to_csv(out / "financials_5yr_SYNTHETIC.csv", index=False)
syn.bank_statement(12, seed=3).to_csv(out / "bank_statement_healthy_SYNTHETIC.csv", index=False)
syn.bank_statement(12, seed=4, stressed=True).to_csv(out / "bank_statement_stressed_SYNTHETIC.csv", index=False)
syn.labelled_history().to_csv(out / "labelled_default_history_SYNTHETIC.csv", index=False)
with pd.ExcelWriter(out / "NBFC_demo_workbook_SYNTHETIC.xlsx") as w:
    b.to_excel(w, "borrowers", index=False); L.to_excel(w, "loans", index=False)
print("written to", out)
