"""Regulatory knowledge base: versioned documents, local TF-IDF retrieval (ChromaDB if installed).

The app ships NO regulatory text. Administrators upload official documents
with source URL and effective date; every answer cites those records only.
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

OFFICIAL_SOURCES = {"RBI": "https://www.rbi.org.in/", "MCA": "https://www.mca.gov.in/",
                    "ICAI": "https://www.icai.org/"}


def extract_text(path: str) -> str:
    p = Path(path)
    if p.suffix.lower() == ".pdf":
        import pdfplumber
        with pdfplumber.open(p) as pdf:
            return "\n".join((pg.extract_text() or "") for pg in pdf.pages)
    return p.read_text(errors="ignore")


class RegulatoryKB:
    def __init__(self, db):
        self.db = db

    def add_document(self, title, source_url, effective_date, text=None, file_path=None,
                     issuer="", reference_no="", nbfc_category="", uploaded_by="admin"):
        if not source_url or not effective_date:
            raise ValueError("source_url and effective_date are mandatory (no uncited provisions)")
        if text is None:
            text = extract_text(file_path)
        prev = self.db.conn.execute("SELECT MAX(version) FROM regulatory_documents WHERE title=?", (title,)).fetchone()[0]
        ver = (prev or 0) + 1
        if prev:
            self.db.execute("UPDATE regulatory_documents SET superseded=1 WHERE title=?", (title,))
        self.db.execute("INSERT INTO regulatory_documents(title,issuer,reference_no,source_url,effective_date,"
                        "nbfc_category,version,file_path,text_content,uploaded_by) VALUES(?,?,?,?,?,?,?,?,?,?)",
                        (title, issuer, reference_no, source_url, effective_date, nbfc_category, ver,
                         file_path, text, uploaded_by))
        self.db.audit("regulatory_upload", "regulatory_documents", title, f"v{ver}")
        return ver

    def search(self, query: str, k: int = 3, nbfc_category: str | None = None) -> list[dict]:
        docs = self.db.df("SELECT * FROM regulatory_documents WHERE superseded=0")
        if nbfc_category:
            docs = docs[(docs["nbfc_category"] == nbfc_category) | (docs["nbfc_category"] == "")]
        if docs.empty:
            return []
        chunks = []
        for r in docs.itertuples():
            words = (r.text_content or "").split()
            for i in range(0, max(len(words), 1), 150):
                chunks.append((r, " ".join(words[i:i + 200])))
        vec = TfidfVectorizer(stop_words="english").fit([c[1] for c in chunks] + [query])
        sims = cosine_similarity(vec.transform([query]), vec.transform([c[1] for c in chunks]))[0]
        out = []
        for idx in sims.argsort()[::-1][:k]:
            if sims[idx] <= 0:
                continue
            r, txt = chunks[idx]
            out.append({"title": r.title, "version": r.version, "effective_date": r.effective_date,
                        "source_url": r.source_url, "reference_no": r.reference_no,
                        "score": float(sims[idx]), "excerpt": txt[:600]})
        return out
