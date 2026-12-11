"""NBFC INTELLIGENCE AI - entry point. Developed by Coder Randal Rodrigues."""
import sys

from PySide6.QtWidgets import QApplication

from nbfc_ai.db.database import Database
from nbfc_ai.ui.login import LoginDialog
from nbfc_ai.ui.main_window import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    db = Database()
    dlg = LoginDialog(db)
    if not dlg.exec():
        return 0
    win = MainWindow(db, dlg.role)
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
