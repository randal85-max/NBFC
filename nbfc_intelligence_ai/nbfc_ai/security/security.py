"""Authentication, RBAC, field encryption, data masking, secure config."""
from __future__ import annotations

import base64, hashlib, hmac, json, os, re, secrets, time
from pathlib import Path
from cryptography.fernet import Fernet

ROLE_PERMS = {
    "admin": {"read", "write", "run_models", "upload_regulatory", "manage_users", "export", "settings"},
    "analyst": {"read", "write", "run_models", "export"},
    "viewer": {"read"},
}


def hash_password(pw: str, salt: bytes | None = None) -> tuple[str, str]:
    salt = salt or secrets.token_bytes(16)
    h = hashlib.pbkdf2_hmac("sha256", pw.encode(), salt, 200_000)
    return base64.b64encode(h).decode(), base64.b64encode(salt).decode()


def verify_password(pw: str, hash_b64: str, salt_b64: str) -> bool:
    h, _ = hash_password(pw, base64.b64decode(salt_b64))
    return hmac.compare_digest(h, hash_b64)


def can(role: str, perm: str) -> bool:
    return perm in ROLE_PERMS.get(role, set())


class FieldCipher:
    """Fernet encryption for PAN/GSTIN/API keys. Key file is created with 0600 perms
    in the app data dir (on Windows keep the data dir inside the user profile)."""

    def __init__(self, data_dir: Path):
        kf = Path(data_dir) / "app.key"
        if not kf.exists():
            kf.parent.mkdir(parents=True, exist_ok=True)
            kf.write_bytes(Fernet.generate_key())
            try:
                os.chmod(kf, 0o600)
            except OSError:
                pass
        self.f = Fernet(kf.read_bytes())

    def enc(self, s: str | None) -> str | None:
        return None if s is None else self.f.encrypt(s.encode()).decode()

    def dec(self, t: str | None) -> str | None:
        return None if t is None else self.f.decrypt(t.encode()).decode()


class SecureConfig:
    """JSON config; secrets (API keys) stored encrypted."""
    SECRET_KEYS = {"openai_api_key"}

    def __init__(self, data_dir: Path, cipher: FieldCipher):
        self.path, self.cipher = Path(data_dir) / "config.json", cipher
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {}

    def get(self, k, default=None):
        v = self.data.get(k, default)
        return self.cipher.dec(v) if k in self.SECRET_KEYS and v else v

    def set(self, k, v):
        self.data[k] = self.cipher.enc(v) if k in self.SECRET_KEYS and v else v
        self.path.write_text(json.dumps(self.data, indent=2))


class SessionLock:
    def __init__(self, timeout_s: int = 600):
        self.timeout, self.last = timeout_s, time.monotonic()

    def touch(self):
        self.last = time.monotonic()

    @property
    def locked(self) -> bool:
        return time.monotonic() - self.last > self.timeout


_PATTERNS = [
    (re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "[PAN]"),
    (re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][A-Z\d]Z[A-Z\d]\b"), "[GSTIN]"),
    (re.compile(r"\b\d{9,18}\b"), "[ACCOUNT_NO]"),
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"), "[EMAIL]"),
    (re.compile(r"\b(?:\+91[- ]?)?[6-9]\d{9}\b"), "[PHONE]"),
]


def mask_text(text: str, names: list[str] | None = None) -> str:
    """Mask identifiers (and any supplied names) before text leaves the machine."""
    for n in names or []:
        if n:
            text = re.sub(re.escape(n), "[BORROWER]", text, flags=re.I)
    for rx, rep in _PATTERNS:
        text = rx.sub(rep, text)
    return text


def safe_error(exc: Exception) -> str:
    """Error text for logs without leaking numbers/identifiers."""
    return mask_text(f"{type(exc).__name__}: {exc}")[:300]
