"""Report engine: one ReportSpec -> Excel / DOCX / PDF. Numbers come straight from engine outputs."""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

DISCLAIMER = ("AI-generated preliminary analysis for decision support. It is NOT a credit sanction decision "
              "and must be reviewed by an authorised credit officer.")
SYNTH = "Contains SYNTHETIC DEMONSTRATION DATA - not real customer information."


@dataclass
class Section:
    heading: str
    paragraphs: list = field(default_factory=list)
    tables: list = field(default_factory=list)       # (caption, DataFrame)
    charts: list = field(default_factory=list)       # (caption, DataFrame index=x, cols=series, kind)


@dataclass
class ReportSpec:
    title: str
    subtitle: str = ""
    sections: list = field(default_factory=list)
    footnotes: list = field(default_factory=lambda: [DISCLAIMER])
    synthetic: bool = False


def _flat(df):
    return df.reset_index() if (df.index.name is not None or isinstance(df.index, pd.MultiIndex)) else df


def _fmt(v):
    if isinstance(v, float):
        return f"{v:,.2f}"
    return "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v)


def _chart_png(df, caption, kind="bar") -> bytes:
    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=130)
    df.plot(kind=kind, ax=ax, color=["#1f4e79", "#c0504d", "#9bbb59", "#f79646"][:df.shape[1]])
    ax.set_title(caption, fontsize=10)
    ax.grid(alpha=.3)
    fig.tight_layout()
    b = io.BytesIO()
    fig.savefig(b, format="png")
    plt.close(fig)
    return b.getvalue()


def to_excel(spec: ReportSpec, path) -> Path:
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.drawing.image import Image as XImg
    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"
    ws["A1"], ws["A1"].font = spec.title, Font(bold=True, size=14, color="1F4E79")
    ws["A2"] = spec.subtitle
    r = 4
    for s in spec.sections:
        ws.cell(r, 1, s.heading).font = Font(bold=True, size=12)
        r += 1
        for p in s.paragraphs:
            ws.cell(r, 1, p)
            r += 1
        r += 1
    r += 1
    for n in spec.footnotes + ([SYNTH] if spec.synthetic else []):
        ws.cell(r, 1, n).font = Font(italic=True, color="7F7F7F")
        r += 1
    ws.column_dimensions["A"].width = 110
    k = 0
    for s in spec.sections:
        for cap, df in s.tables:
            k += 1
            sh = wb.create_sheet(f"{k}_{cap[:24]}".replace("/", "-").replace(":", ""))
            sh["A1"], sh["A1"].font = cap, Font(bold=True, size=12)
            d = _flat(df)
            for j, c in enumerate(d.columns, 1):
                cell = sh.cell(3, j, str(c))
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="1F4E79")
                cell.alignment = Alignment(horizontal="center", wrap_text=True)
                sh.column_dimensions[cell.column_letter].width = max(14, min(40, len(str(c)) + 4))
            for i, row in enumerate(d.itertuples(index=False), 4):
                for j, v in enumerate(row, 1):
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        sh.cell(i, j, float(v)).number_format = "#,##0.00"
                    else:
                        sh.cell(i, j, "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v))
            sh.freeze_panes = "A4"
        for cap, df, kind in s.charts:
            img = XImg(io.BytesIO(_chart_png(df, cap, kind)))
            img.width, img.height = 640, 320
            sh = wb.create_sheet(f"Chart_{cap[:20]}".replace("/", "-").replace(":", ""))
            sh.add_image(img, "A1")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return Path(path)


def to_docx(spec: ReportSpec, path) -> Path:
    from docx import Document
    from docx.shared import Pt, Inches, RGBColor
    doc = Document()
    doc.add_heading(spec.title, 0)
    if spec.subtitle:
        doc.add_paragraph(spec.subtitle)
    p = doc.add_paragraph(DISCLAIMER)
    p.runs[0].italic, p.runs[0].font.color.rgb = True, RGBColor(0xC0, 0x30, 0x30)
    if spec.synthetic:
        doc.add_paragraph(SYNTH).runs[0].bold = True
    for s in spec.sections:
        doc.add_heading(s.heading, 1)
        for t in s.paragraphs:
            doc.add_paragraph(t)
        for cap, df in s.tables:
            doc.add_paragraph(cap).runs[0].bold = True
            d = _flat(df)
            t = doc.add_table(rows=1, cols=len(d.columns))
            t.style = "Light Grid Accent 1"
            for j, c in enumerate(d.columns):
                t.rows[0].cells[j].text = str(c)
            for row in d.itertuples(index=False):
                cells = t.add_row().cells
                for j, v in enumerate(row):
                    cells[j].text = _fmt(v)
                    for pp in cells[j].paragraphs:
                        for rn in pp.runs:
                            rn.font.size = Pt(8)
        for cap, df, kind in s.charts:
            doc.add_picture(io.BytesIO(_chart_png(df, cap, kind)), width=Inches(6))
    doc.add_heading("Notes", 2)
    for n in spec.footnotes:
        doc.add_paragraph(n, style="List Bullet")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    return Path(path)


def to_pdf(spec: ReportSpec, path) -> Path:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
    ss = getSampleStyleSheet()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(path), pagesize=landscape(A4), leftMargin=1.5 * cm, rightMargin=1.5 * cm,
                            topMargin=1.5 * cm, bottomMargin=1.5 * cm, title=spec.title)
    el = [Paragraph(spec.title, ss["Title"]), Paragraph(spec.subtitle or "", ss["Normal"]),
          Paragraph(f"<font color='#C03030'><i>{DISCLAIMER}</i></font>", ss["Normal"]), Spacer(1, 8)]
    if spec.synthetic:
        el.append(Paragraph(f"<b>{SYNTH}</b>", ss["Normal"]))
    for s in spec.sections:
        el.append(Paragraph(s.heading, ss["Heading2"]))
        for t in s.paragraphs:
            el.append(Paragraph(t.replace("&", "&amp;").replace("<", "&lt;"), ss["Normal"]))
        for cap, df in s.tables:
            el.append(Paragraph(f"<b>{cap}</b>", ss["Normal"]))
            d = _flat(df)
            data = [[str(c) for c in d.columns]] + [[_fmt(v) for v in r] for r in d.itertuples(index=False)]
            tb = Table(data, repeatRows=1)
            tb.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E79")),
                                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTSIZE", (0, 0), (-1, -1), 7),
                                    ("GRID", (0, 0), (-1, -1), .25, colors.grey),
                                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EEF3F8")])]))
            el += [tb, Spacer(1, 8)]
        for cap, df, kind in s.charts:
            el.append(Image(io.BytesIO(_chart_png(df, cap, kind)), width=15 * cm, height=7.5 * cm))
    el.append(Spacer(1, 8))
    for n in spec.footnotes:
        el.append(Paragraph(f"<font size=7>* {n}</font>", ss["Normal"]))
    doc.build(el)
    return Path(path)


EXPORTERS = {"xlsx": to_excel, "docx": to_docx, "pdf": to_pdf}


def export_all(spec: ReportSpec, folder, stem, formats=("xlsx", "docx", "pdf")) -> list[Path]:
    return [EXPORTERS[f](spec, Path(folder) / f"{stem}.{f}") for f in formats]


# ---------- specific report builders (consistent with engine outputs) ----------
def ecl_report(res: dict, synthetic=False) -> ReportSpec:
    acc, summ = res["accounts"], res["summary"].reset_index()
    cfg = res["config"]
    scen = pd.DataFrame([{"Scenario": s.name, "Weight": s.weight, "PD multiplier": s.pd_multiplier,
                          "Collateral multiplier": s.collateral_multiplier} for s in cfg.scenarios])
    sec = acc.groupby("sector")[["ead", "ecl"]].sum().reset_index()
    return ReportSpec("Expected Credit Loss Statement (Ind AS 109)", "Probability-weighted ECL - accounting basis",
        [Section("Method", [
            "ECL = sum over periods of marginal PD x LGD x EAD, discounted at the effective interest rate; "
            "Stage 3 uses PD = 100%. Results are probability-weighted across the scenarios below.",
            f"Staging policy: SICR at {cfg.staging.sicr_dpd} DPD, default at {cfg.staging.default_dpd} DPD "
            "(configurable accounting policy). PD grade table is entity-supplied; verify calibration.",
            "Accounting ECL is kept separate from regulatory IRACP provisioning."],
            tables=[("Macro scenarios", scen)]),
         Section("Stage-wise exposure and allowance", tables=[("Stage summary", summ)],
                 charts=[("Allowance by stage", res["summary"][["allowance"]], "bar")]),
         Section("Sector-wise ECL", tables=[("Sector", sec)]),
         Section("Account-level working paper", tables=[("ECL computation sheet", acc.drop(columns=["stage_reason"]))]),
         Section("Audit trail", [a for a in res["audit"][:200]])],
        synthetic=synthetic)


def appraisal_report(name, ratios, projection, reco_text, synthetic=False) -> ReportSpec:
    rt = pd.DataFrame(ratios)[["name", "value", "formula", "working"]]
    pl = projection["pl"].round(0)
    return ReportSpec(f"Loan Appraisal Note - {name}", "Preliminary appraisal (AI-assisted)",
        [Section("1. Financial ratios (with working)", tables=[("Ratios", rt)]),
         Section("2. Projected P&L", tables=[("P&L", pl)],
                 charts=[("Revenue vs EBITDA", pl.set_index("year")[["revenue", "ebitda"]], "bar")]),
         Section("3. Balance sheet", tables=[("Balance sheet", projection["bs"].round(0))]),
         Section("4. Cash flow", tables=[("Cash flow", projection["cf"].round(0))]),
         Section("5. Debt service and DSCR", tables=[("DSCR", projection["debt_service"].round(2))],
                 charts=[("DSCR by year", projection["debt_service"].set_index("year")[["dscr"]], "line")]),
         Section("6. Returns", [f"Project IRR: {projection['irr']:.2%}" if projection["irr"] is not None else "IRR undefined",
                                f"NPV: {projection['npv']:,.0f}",
                                f"Integrity checks: {projection['checks']}"]),
         Section("7. Observations and preliminary recommendation", [reco_text])],
        synthetic=synthetic)
