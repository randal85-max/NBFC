"""Create an empty database (and optionally load synthetic demo data). Usage: python scripts/create_database.py [--demo]"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nbfc_ai.db.database import Database, load_demo
db = Database()
print("Database:", db.path)
if "--demo" in sys.argv:
    load_demo(db); print("Loaded 50 synthetic borrowers / loans (fictional).")
