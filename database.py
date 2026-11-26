"""
database.py — The panel's SQLite database (follows the ER diagram in interim report 2).

Tables: patient, model, prediction, alarm, explanation
File: panel.db (project root, created on first run)
"""
from pathlib import Path
import sqlite3
from datetime import datetime

DB_PATH = Path(__file__).parent / "panel.db"
ALARM_STATUSES = ("pending", "appropriate", "unnecessary")

SCHEMA = """
CREATE TABLE IF NOT EXISTS patient (
    patient_id TEXT PRIMARY KEY,
    hospital   TEXT,
    age        REAL,
    gender     INTEGER,
    septic     INTEGER                       -- 0/1 (evaluation only, never given to the model)
);
CREATE TABLE IF NOT EXISTS model (
    model_id     TEXT PRIMARY KEY,
    architecture TEXT,
    settings     TEXT,                       -- JSON
    val_auprc    REAL
);
CREATE TABLE IF NOT EXISTS prediction (
    prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id    TEXT NOT NULL REFERENCES patient(patient_id),
    model_id      TEXT NOT NULL REFERENCES model(model_id),
    hour          INTEGER NOT NULL,
    risk_score    REAL NOT NULL,
    UNIQUE (patient_id, model_id, hour)
);
CREATE TABLE IF NOT EXISTS alarm (
    alarm_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id     INTEGER NOT NULL UNIQUE REFERENCES prediction(prediction_id),  -- at most 1 alarm per prediction
    threshold         REAL NOT NULL,
    consecutive_hours INTEGER NOT NULL,
    status            TEXT DEFAULT 'pending' CHECK (status IN ('pending', 'appropriate', 'unnecessary')),
    clinician_note    TEXT,
    created_at        TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS explanation (
    explanation_id INTEGER PRIMARY KEY AUTOINCREMENT,
    alarm_id       INTEGER NOT NULL REFERENCES alarm(alarm_id) ON DELETE CASCADE,
    variable       TEXT NOT NULL,
    shap_value     REAL NOT NULL
);
"""


def connect(db=DB_PATH) -> sqlite3.Connection:
    con = sqlite3.connect(db, check_same_thread=False)
    con.execute("PRAGMA foreign_keys = ON")
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def add_patient(con, patient_id, hospital, age, gender, septic):
    con.execute("INSERT OR IGNORE INTO patient VALUES (?,?,?,?,?)", (patient_id, hospital, age, gender, septic))
    con.commit()


def add_model(con, model_id, architecture, settings_json, val_auprc=None):
    con.execute("INSERT OR IGNORE INTO model VALUES (?,?,?,?)", (model_id, architecture, settings_json, val_auprc))
    con.commit()


def save_prediction(con, patient_id, model_id, hour, risk) -> int:
    # upsert: an existing row only gets its risk updated; prediction_id (and its alarm) is kept
    con.execute("""INSERT INTO prediction (patient_id, model_id, hour, risk_score) VALUES (?,?,?,?)
                   ON CONFLICT(patient_id, model_id, hour) DO UPDATE SET risk_score = excluded.risk_score""",
                (patient_id, model_id, int(hour), float(risk)))
    con.commit()
    return con.execute("SELECT prediction_id FROM prediction WHERE patient_id=? AND model_id=? AND hour=?",
                       (patient_id, model_id, int(hour))).fetchone()[0]


def has_alarm(con, prediction_id) -> bool:
    return con.execute("SELECT 1 FROM alarm WHERE prediction_id=?", (prediction_id,)).fetchone() is not None


def save_alarm(con, prediction_id, threshold, consecutive_hours, explanation_df=None, top_n=8):
    """Stores the alarm and (if given) its top_n SHAP contributions. A prediction never gets a second alarm."""
    cur = con.execute(
        "INSERT OR IGNORE INTO alarm (prediction_id, threshold, consecutive_hours, created_at) VALUES (?,?,?,?)",
        (prediction_id, float(threshold), int(consecutive_hours), datetime.now().isoformat(timespec="seconds")))
    if cur.rowcount == 0:                    # this prediction already has an alarm
        return con.execute("SELECT alarm_id FROM alarm WHERE prediction_id=?", (prediction_id,)).fetchone()[0]
    alarm_id = cur.lastrowid
    if explanation_df is not None:
        for _, r in explanation_df.head(top_n).iterrows():
            con.execute("INSERT INTO explanation (alarm_id, variable, shap_value) VALUES (?,?,?)",
                        (alarm_id, r["variable"], float(r["contribution"])))
    con.commit()
    return alarm_id


def review_alarm(con, alarm_id, status, note=None):
    con.execute("UPDATE alarm SET status=?, clinician_note=? WHERE alarm_id=?", (status, note, alarm_id))
    con.commit()


def alarm_history(con, patient_id=None):
    sql = """SELECT a.alarm_id, p.patient_id, p.hour, p.risk_score, a.threshold, a.status, a.clinician_note, a.created_at
             FROM alarm a JOIN prediction p ON a.prediction_id = p.prediction_id"""
    params = ()
    if patient_id:
        sql += " WHERE p.patient_id = ?"
        params = (patient_id,)
    return [dict(r) for r in con.execute(sql + " ORDER BY a.alarm_id DESC", params)]


def alarm_explanation(con, alarm_id):
    return [dict(r) for r in con.execute(
        "SELECT variable, shap_value FROM explanation WHERE alarm_id=? ORDER BY ABS(shap_value) DESC", (alarm_id,))]


def feedback_summary(con):
    """Clinician feedback counts per alarm status."""
    return {r["status"]: r["n"] for r in con.execute("SELECT status, COUNT(*) n FROM alarm GROUP BY status")}
