"""SQLite access layer, audit logging, backup/restore, demo data loader."""
from __future__ import annotations

import shutil, sqlite3, os
from datetime import datetime
from pathlib import Path
import pandas as pd

from ..security.security import FieldCipher, hash_password, verify_password

SCHEMA = Path(__file__).with_name("schema.sql")


def app_data_dir() -> Path:
    base = os.environ.get("NBFC_AI_HOME") or os.path.join(
        os.environ.get("LOCALAPPDATA", os.path.expanduser("~/.local/share")), "NBFC_Intelligence_AI")
    p = Path(base)
    p.mkdir(parents=True, exist_ok=True)
    return p


class Database:
    def __init__(self, data_dir: Path | None = None):
        self.dir = Path(data_dir) if data_dir else app_data_dir()
        self.path = self.dir / "nbfc_ai.db"
        self.cipher = FieldCipher(self.dir)
        self.user = "system"
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA.read_text())
        self.conn.commit()

    # ---- generic
    def execute(self, sql, params=()):
        cur = self.conn.execute(sql, params)
        self.conn.commit()
        return cur

    def df(self, sql, params=()) -> pd.DataFrame:
        return pd.read_sql_query(sql, self.conn, params=params)

    def audit(self, action, entity="", entity_id="", detail=""):
        self.execute("INSERT INTO audit_trails(username,action,entity,entity_id,detail) VALUES(?,?,?,?,?)",
                     (self.user, action, entity, str(entity_id), detail[:500]))

    # ---- users
    def create_user(self, username, password, role="analyst"):
        h, s = hash_password(password)
        self.execute("INSERT INTO users(username,password_hash,salt,role) VALUES(?,?,?,?)",
                     (username, h, s, role))
        self.audit("create_user", "users", username, role)

    def login(self, username, password) -> str | None:
        r = self.conn.execute("SELECT * FROM users WHERE username=? AND active=1", (username,)).fetchone()
        ok = bool(r) and verify_password(password, r["password_hash"], r["salt"])
        self.audit("login_ok" if ok else "login_failed", "users", username)
        if ok:
            self.user = username
            return r["role"]
        return None

    def user_count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]

    # ---- borrowers
    def add_borrower(self, bid, name, pan=None, gstin=None, is_synthetic=0, **kw):
        cols = ["borrower_id", "name", "pan_enc", "gstin_enc", "is_synthetic"] + list(kw)
        vals = [bid, name, self.cipher.enc(pan), self.cipher.enc(gstin), is_synthetic] + list(kw.values())
        self.execute(f"INSERT OR REPLACE INTO borrowers({','.join(cols)}) VALUES({','.join('?' * len(cols))})", vals)
        self.audit("add_borrower", "borrowers", bid)

    def borrowers(self) -> pd.DataFrame:
        return self.df("SELECT borrower_id,name,constitution,sector,location,is_synthetic FROM borrowers")

    # ---- loans
    def load_loans(self, df: pd.DataFrame, synthetic=False):
        cols = ["loan_id", "borrower_id", "product", "sanctioned_amount", "disbursed_amount",
                "outstanding_principal", "interest_receivable", "emi_amount", "interest_rate", "eir", "dpd",
                "overdue_amount", "collateral_value", "security_type", "risk_grade", "origination_grade", "remaining_years", "watchlist",
                "restructured", "sector", "location"]
        d = df[[c for c in cols if c in df]].copy()
        d["is_synthetic"] = int(synthetic)
        d["as_of"] = datetime.now().strftime("%Y-%m-%d")
        for c in ("watchlist", "restructured"):
            if c in d:
                d[c] = d[c].astype(int)
        d.to_sql("loan_accounts", self.conn, if_exists="append", index=False)
        self.audit("load_loans", "loan_accounts", "", f"{len(d)} rows synthetic={synthetic}")

    def loans(self) -> pd.DataFrame:
        return self.df("SELECT * FROM loan_accounts")

    def save_ecl_run(self, res: dict, reporting_date: str):
        acc = res["accounts"]
        cur = self.execute("INSERT INTO ecl_runs(reporting_date,config_json,total_ead,total_ecl,run_by) VALUES(?,?,?,?,?)",
                           (reporting_date, repr(res["config"]), float(acc["ead"].sum()), float(acc["ecl"].sum()), self.user))
        rid = cur.lastrowid
        rows = [(rid, r.loan_id, int(r.stage), r.stage_reason, r.ead, r.pd12_base, r.lgd_base, r.ecl)
                for r in acc.itertuples()]
        self.conn.executemany("INSERT INTO ecl_calculations(run_id,loan_id,stage,stage_reason,ead,pd12,lgd,ecl) "
                              "VALUES(?,?,?,?,?,?,?,?)", rows)
        self.conn.commit()
        self.audit("ecl_run", "ecl_runs", rid)
        return rid

    # ---- backup / restore
    def backup(self, dest: str | Path) -> Path:
        dest = Path(dest)
        if dest.is_dir():
            dest = dest / f"nbfc_ai_backup_{datetime.now():%Y%m%d_%H%M%S}.db"
        with sqlite3.connect(dest) as out:
            self.conn.backup(out)
        self.audit("backup", "database", "", str(dest.name))
        return dest

    def restore(self, src: str | Path):
        src = Path(src)
        chk = sqlite3.connect(src)
        try:
            ok = chk.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            tables = {r[0] for r in chk.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        finally:
            chk.close()
        if not ok or "borrowers" not in tables:
            raise ValueError("Not a valid NBFC Intelligence AI backup")
        self.conn.close()
        shutil.copy2(src, self.path)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.audit("restore", "database", "", src.name)


def load_demo(db: Database):
    from ..data import synthetic as syn
    b = syn.borrowers()
    for r in b.itertuples():
        db.add_borrower(r.borrower_id, r.name, r.pan, r.gstin, 1, constitution=r.constitution,
                        sector=r.sector, location=r.location)
    L = syn.loans(b)
    db.execute("DELETE FROM loan_accounts WHERE is_synthetic=1")
    db.load_loans(L, synthetic=True)
    return b, L
