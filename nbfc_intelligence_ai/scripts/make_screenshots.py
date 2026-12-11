"""Render every page offscreen to docs/screenshots (uses synthetic demo data)."""
import os, sys, tempfile
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pathlib import Path
from PySide6.QtWidgets import QApplication
from nbfc_ai.db.database import Database
from nbfc_ai.ui.main_window import MainWindow, PAGES

out = Path(__file__).resolve().parent.parent / "docs" / "screenshots"; out.mkdir(parents=True, exist_ok=True)
app = QApplication([]); db = Database(tempfile.mkdtemp()); w = MainWindow(db, "admin"); w.resize(1366, 768); w.show()
w.load_demo_data(); w.run_appraisal(); w.calc_ratios(); w.demo_stmt(); w.train_ews(True); w.run_ecl(); w.run_portfolio(); w.run_stress_ui(); w.run_agents()
for i, n in enumerate(PAGES):
    w.goto(i); app.processEvents(); w.grab().save(str(out / f"{i + 1:02d}_{n.replace(' ', '_')}.png"))
print("saved", len(PAGES))
