import os
import sqlite3
from pathlib import Path

root = Path(os.environ.get("OUTPUT_DIR", Path(__file__).resolve().parent.parent / "output_v2"))
for task in ("wang", "cogmed"):
    src = root / "mistral7_clean_self" / f"{task}.sqlite"
    dst = root / "mistral7_clean_q14ev" / f"{task}.sqlite"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        with sqlite3.connect(dst) as db:
            db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS records (key TEXT PRIMARY KEY, payload TEXT NOT NULL)")
            db.execute(f"ATTACH DATABASE '{src}' AS s")
            db.execute("INSERT OR IGNORE INTO records SELECT key, payload FROM s.records WHERE key LIKE 'rubric_digit/%' OR key LIKE 'rubric_cont/%'")
            db.commit()
            n = db.execute("SELECT count(*) FROM records").fetchone()[0]
        print(f"Seeded mistral7_clean_q14ev/{task}.sqlite with {n} rubric_* records", flush=True)
