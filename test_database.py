"""test_database.py — tests of the SQLite layer (uses a temporary database, never touches panel.db).
Run: python test_database.py"""
import os
import sqlite3
import tempfile
import pandas as pd
import database as db

con = db.connect(os.path.join(tempfile.mkdtemp(), "test.db"))
results = []
def check(name, passed):
    results.append(passed)
    print(f"[{'GEÇTİ' if passed else 'KALDI'}] {name}")

db.add_patient(con, "p1", "A", 65, 1, 1)
db.add_model(con, "tcn_v2", "TCN", '{"hidden": 64}', 0.105)
pred5 = db.save_prediction(con, "p1", "tcn_v2", 5, 0.42)
check("Tahmin kaydı", pred5 > 0)
expl = pd.DataFrame({"variable": ["FiO2", "Temp", "Lactate"], "contribution": [0.6, 0.3, -0.1]})
a1 = db.save_alarm(con, pred5, 0.039, 3, expl)
a1_again = db.save_alarm(con, pred5, 0.039, 3, expl)
check("Aynı tahmin için ikinci alarm oluşmuyor", a1 == a1_again and len(db.alarm_history(con)) == 1)
check("Açıklama kaydı (3 değişken)", len(db.alarm_explanation(con, a1)) == 3)
db.review_alarm(con, a1, "appropriate", "Hasta sepsis şüphesiyle takipte")
h = db.alarm_history(con, "p1")[0]
check("Klinisyen geri bildirimi", h["status"] == "appropriate" and h["clinician_note"].startswith("Hasta"))
try:
    db.review_alarm(con, a1, "maybe"); check("Geçersiz durum reddediliyor", False)
except sqlite3.IntegrityError:
    check("Geçersiz durum reddediliyor", True)
try:
    db.save_prediction(con, "unknown_patient", "tcn_v2", 1, 0.1); check("Yabancı anahtar kontrolü", False)
except sqlite3.IntegrityError:
    check("Yabancı anahtar kontrolü", True)
check("Özet", db.feedback_summary(con) == {"appropriate": 1})
pred5_again = db.save_prediction(con, "p1", "tcn_v2", 5, 0.43)
check("Tahmin güncellemesi alarmı korur", pred5_again == pred5 and len(db.alarm_history(con, "p1")) == 1)
print(f"\nÖzet: {sum(results)} / {len(results)} test geçti")
