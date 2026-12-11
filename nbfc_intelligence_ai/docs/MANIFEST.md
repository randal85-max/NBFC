# Project manifest: completed and pending (nothing silently omitted)

## Completed and tested (`python -m pytest` -> all pass)
| Area | Status |
|---|---|
| Borrower onboarding (encrypted PAN/GSTIN), borrower table, demo data | Done |
| Financial ratios (12) with formula + working | Done |
| Repayment schedules: monthly/quarterly/half-yearly, EMI/equal principal, moratorium (serviced/capitalised) | Done |
| Projections 5/7/10y: P&L, BS, CF, fund flow, debt service, DSCR, IRR, NPV, break-even, sensitivity, integrity checks | Done |
| Appraisal report (XLSX/DOCX/PDF) with AI-preliminary disclaimer | Done |
| Bank statements: CSV/Excel/text-PDF ingest, 13-category classifier, user correction, indicators, irregularity flags | Done |
| Early warning: rule score 0-100, bands, anomaly (Isolation Forest), ML (LogReg/RF/GB/XGBoost) with honest metrics, explanations | Done |
| ECL Ind AS 109: configurable staging/SICR, PD/LGD/EAD, discounting, scenarios, prob-weighting, migration, movement, audit trail | Done |
| Regulatory (IRACP-style) provisioning kept separate, requires source + effective date | Done |
| Portfolio: GNPA/NNPA/PCR/PAR/HHI/top-10/CRAR, separate definition sets | Done |
| Stress testing (base/moderate/severe, editable) -> ECL, profit, CRAR, NPA, liquidity | Done |
| 10 agents + orchestrator (LangGraph + built-in), logs, schema validation, no-mutation guard | Done |
| Regulatory KB: versioned uploads, cited retrieval (TF-IDF) | Done |
| Security: auth, RBAC, encryption, masking, session lock, audit, backup/restore | Done |
| Reports XLSX/DOCX/PDF for ECL, EWS, portfolio, stress, bank, projections/DSCR/schedule, MIS | Done |
| PySide6 UI, all 13 pages wired, dark theme, screenshots | Done (verified offscreen on Linux) |

## Pending / limitations (be aware)
1. **Windows .exe** - cannot be built on Linux. Run `build_exe.bat` on Windows 10/11 (PyInstaller). Not yet run on a real Windows PC;
   expect to possibly add `--hidden-import` flags if PyInstaller reports a missing module.
2. **UI visually verified only offscreen on Linux**, not on real Windows at multiple DPI scalings.
3. **ChromaDB** is not wired; retrieval uses a built-in TF-IDF index (same interface).
4. **Document intelligence**: structured extraction from audited financials/ITR/GST PDFs is *classification + manual entry/Excel load*;
   no trained extractor for arbitrary financial-statement layouts. Scanned bank statement OCR needs Tesseract + pytesseract and is best-effort.
5. **PD grade table** in `ECLConfig` is an ILLUSTRATIVE placeholder. Replace with the entity's calibrated PDs before any real use.
   Likewise regulatory provision percentages must be entered by the user from the applicable RBI direction (none are hardcoded).
6. **No RBI/Ind AS text is bundled** (to avoid fabricating provisions). Administrators upload official documents.
7. Local LLM is supported via any OpenAI-compatible endpoint (e.g. Ollama); not tested against a live server here. OpenAI path not tested live (no key).
8. Promoter, collateral, credit-rating and repayment-history *tables* exist in the schema, but dedicated data-entry screens are limited to borrower onboarding and portfolio import.
9. Interactive Plotly charts not used; charts are Matplotlib.
10. ML metrics shown in the demo are on SYNTHETIC labels and demonstrate the pipeline only.
