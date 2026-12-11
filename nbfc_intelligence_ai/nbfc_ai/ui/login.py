from PySide6.QtWidgets import QDialog, QVBoxLayout, QLabel, QLineEdit, QPushButton, QFormLayout, QMessageBox
from .widgets import QSS


class LoginDialog(QDialog):
    """First run: create the administrator. Afterwards: sign in (also used for session unlock)."""

    def __init__(self, db, locked_user: str | None = None):
        super().__init__()
        self.db, self.role = db, None
        self.first = db.user_count() == 0
        self.setStyleSheet(QSS); self.setWindowTitle("NBFC INTELLIGENCE AI - Sign in"); self.setMinimumWidth(380)
        l = QVBoxLayout(self)
        l.addWidget(QLabel("<h2>NBFC INTELLIGENCE AI</h2>Intelligent Credit Decisions. Predictive Risk Management. Smarter Lending."))
        l.addWidget(QLabel("<b>First run: create the administrator account</b>" if self.first else
                           ("<b>Session locked - sign in again</b>" if locked_user else "Sign in")))
        f = QFormLayout()
        self.u, self.p = QLineEdit(locked_user or ""), QLineEdit()
        self.p.setEchoMode(QLineEdit.Password)
        f.addRow("Username", self.u); f.addRow("Password", self.p); l.addLayout(f)
        b = QPushButton("Create administrator" if self.first else "Sign in"); b.clicked.connect(self.go); l.addWidget(b)
        self.p.returnPressed.connect(self.go)

    def go(self):
        u, p = self.u.text().strip(), self.p.text()
        if self.first:
            if len(p) < 8:
                return QMessageBox.warning(self, "Password", "Use at least 8 characters.")
            self.db.create_user(u, p, "admin")
        role = self.db.login(u, p)
        if role:
            self.role = role; self.accept()
        else:
            QMessageBox.warning(self, "Sign in", "Invalid credentials.")
