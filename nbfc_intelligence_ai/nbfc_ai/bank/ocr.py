"""OCR path for scanned statements (requires Tesseract installed + `pip install pytesseract`).

OCR output is best-effort: every row must be reviewed by the user before analysis.
"""
from __future__ import annotations

import re
import pandas as pd

LINE = re.compile(r"^\s*(\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})\s+(.*?)\s+([\d,]+\.\d{2})\s+([\d,]+\.\d{2})\s*(Dr|Cr)?\s*$", re.I)


def parse_ocr_lines(text: str) -> pd.DataFrame:
    """Parse 'date narration amount balance' lines. Dr/Cr direction is inferred from balance movement."""
    rows = []
    for ln in text.splitlines():
        m = LINE.match(ln)
        if m:
            d, nar, amt, bal, _ = m.groups()
            rows.append((d, nar.strip(), float(amt.replace(",", "")), float(bal.replace(",", ""))))
    out, prev = [], None
    for d, nar, amt, bal in rows:
        if prev is None:
            is_credit = any(k in nar.upper() for k in ("CR", "DEPOSIT", "RECEIPT", "NEFT-"))
        else:
            is_credit = bal > prev
        out.append({"Date": d, "Narration": nar, "Debit": "" if is_credit else amt,
                    "Credit": amt if is_credit else "", "Balance": bal})
        prev = bal
    return pd.DataFrame(out)


def ocr_pdf(path: str, dpi: int = 300) -> pd.DataFrame:
    try:
        import fitz
        import pytesseract
        from PIL import Image
    except ImportError as e:
        raise RuntimeError("OCR needs PyMuPDF, Pillow, pytesseract and the Tesseract engine installed.") from e
    import io
    text = []
    with fitz.open(path) as doc:
        for page in doc:
            pix = page.get_pixmap(dpi=dpi)
            text.append(pytesseract.image_to_string(Image.open(io.BytesIO(pix.tobytes("png"))), config="--psm 6"))
    df = parse_ocr_lines("\n".join(text))
    if df.empty:
        raise RuntimeError("OCR found no transaction lines; check scan quality or enter data manually.")
    return df
