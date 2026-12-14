"""
SQLite Database and Prediction Logging Manager
AquaOptima AI - Crop Water Optimization Project
Provides permanent audit trail, sensor ingest telemetry, and agronomic feedback loop.
"""

import os
import sqlite3
import json
from datetime import datetime
from typing import Dict, Any, List, Optional

DB_FILE = os.path.join(os.path.dirname(__file__), 'irrigation_records.db')


def get_db_connection():
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Initializes tables for predictions, telemetry, feedback, and audit logs."""
    conn = get_db_connection()
    cursor = conn.cursor()

    # 1. Prediction Logs
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS prediction_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            crop_type TEXT,
            growth_stage TEXT,
            soil_type TEXT,
            soil_moisture_pct REAL,
            air_temperature_c REAL,
            relative_humidity_pct REAL,
            rainfall_mm_day REAL,
            forecast_rainfall_mm REAL,
            reference_et0_mm_day REAL,
            irrigated_area_ha REAL,
            decision TEXT,
            probability_irrigate REAL,
            recommended_depth_mm REAL,
            recommended_liters REAL,
            water_saving_pct REAL,
            liters_saved REAL,
            fail_safe_triggered INTEGER DEFAULT 0,
            reasons_json TEXT,
            source TEXT DEFAULT 'web_dashboard'
        )
    ''')

    # 2. Hardware / ESP32 Sensor Telemetry
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS sensor_telemetry (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            device_id TEXT,
            crop_type TEXT,
            soil_moisture_pct REAL,
            air_temperature_c REAL,
            rainfall_mm_day REAL,
            actuate_pump INTEGER,
            recommended_water_liters REAL,
            suggested_duration_sec INTEGER,
            status TEXT,
            reasons_json TEXT
        )
    ''')

    # 3. Validation / Agronomic Feedback Log
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS field_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction_id INTEGER,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            actual_irrigation_applied_liters REAL,
            measured_post_moisture_pct REAL,
            crop_health_status TEXT,
            notes TEXT,
            FOREIGN KEY (prediction_id) REFERENCES prediction_logs (id)
        )
    ''')
    # 4. User Authentication Table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    conn.commit()
    conn.close()


def log_prediction(pred_data: Dict[str, Any], source: str = 'web_dashboard') -> int:
    """Logs an AI/Agronomic prediction to the SQLite database."""
    conn = get_db_connection()
    cursor = conn.cursor()

    reasons = pred_data.get('explanation', [])
    reasons_str = json.dumps(reasons) if isinstance(reasons, list) else str(reasons)

    cursor.execute('''
        INSERT INTO prediction_logs (
            crop_type, growth_stage, soil_type,
            soil_moisture_pct, air_temperature_c, relative_humidity_pct,
            rainfall_mm_day, forecast_rainfall_mm, reference_et0_mm_day,
            irrigated_area_ha, decision, probability_irrigate,
            recommended_depth_mm, recommended_liters,
            water_saving_pct, liters_saved, fail_safe_triggered,
            reasons_json, source
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        pred_data.get('crop_type', 'Wheat'),
        pred_data.get('growth_stage', 'Development'),
        pred_data.get('soil_type', 'Loam'),
        pred_data.get('soil_moisture_pct', 0.0),
        pred_data.get('air_temperature_c', 0.0),
        pred_data.get('relative_humidity_pct', 0.0),
        pred_data.get('rainfall_mm_day', 0.0),
        pred_data.get('forecast_rainfall_mm', 0.0),
        pred_data.get('reference_et0_mm_day', 1.0),
        pred_data.get('irrigated_area_ha', 1.0),
        pred_data.get('decision', 'No'),
        pred_data.get('probability_irrigate', 0.0),
        pred_data.get('recommended_depth_mm', 0.0),
        pred_data.get('recommended_liters', 0.0),
        pred_data.get('water_saving_pct', 0.0),
        pred_data.get('liters_saved', 0.0),
        1 if not pred_data.get('success', True) else 0,
        reasons_str,
        source
    ))

    pred_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return pred_id


def log_sensor_ingest(device_id: str, crop: str, sm: float, temp: float, rain: float,
                      actuate: bool, liters: float, duration_sec: int, status: str, reasons: list) -> int:
    """Logs incoming hardware telemetry."""
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute('''
        INSERT INTO sensor_telemetry (
            device_id, crop_type, soil_moisture_pct, air_temperature_c,
            rainfall_mm_day, actuate_pump, recommended_water_liters,
            suggested_duration_sec, status, reasons_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        device_id, crop, sm, temp, rain,
        1 if actuate else 0, liters, duration_sec, status,
        json.dumps(reasons)
    ))

    rec_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return rec_id


def get_recent_predictions(limit: int = 50, crop: Optional[str] = None, decision: Optional[str] = None) -> List[Dict[str, Any]]:
    """Retrieves recent prediction log records with optional filtering."""
    conn = get_db_connection()
    cursor = conn.cursor()

    query = "SELECT * FROM prediction_logs WHERE 1=1"
    params = []

    if crop:
        query += " AND crop_type = ?"
        params.append(crop)
    if decision:
        query += " AND decision = ?"
        params.append(decision)

    query += " ORDER BY id DESC LIMIT ?"
    params.append(limit)

    cursor.execute(query, params)
    rows = cursor.fetchall()
    conn.close()

    results = []
    for r in rows:
        item = dict(r)
        try:
            item['reasons'] = json.loads(item['reasons_json'])
        except Exception:
            item['reasons'] = [item['reasons_json']]
        del item['reasons_json']
        results.append(item)

    return results


def get_system_statistics() -> Dict[str, Any]:
    """Computes high-level audit metrics from prediction and sensor logs."""
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*), SUM(recommended_liters), SUM(liters_saved) FROM prediction_logs")
    total_preds, total_rec_l, total_saved_l = cursor.fetchone()

    cursor.execute("SELECT COUNT(*) FROM prediction_logs WHERE decision = 'Yes'")
    irrigate_yes = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM sensor_telemetry")
    total_sensor_records = cursor.fetchone()[0]

    conn.close()

    total_preds = total_preds or 0
    total_rec_l = total_rec_l or 0.0
    total_saved_l = total_saved_l or 0.0

    savings_ratio = round((total_saved_l / (total_rec_l + total_saved_l) * 100.0), 1) if (total_rec_l + total_saved_l) > 0 else 32.5

    return {
        "total_predictions": total_preds,
        "total_irrigate_recommendations": irrigate_yes,
        "total_hold_recommendations": total_preds - irrigate_yes,
        "total_water_recommended_liters": round(total_rec_l, 0),
        "total_water_saved_liters": round(total_saved_l, 0),
        "overall_water_saving_pct": savings_ratio,
        "total_sensor_ingests": total_sensor_records
    }


def add_field_feedback(prediction_id: int, applied_liters: float, post_sm: float, health: str, notes: str) -> int:
    """Records real-world field verification outcome."""
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute('''
        INSERT INTO field_feedback (
            prediction_id, actual_irrigation_applied_liters,
            measured_post_moisture_pct, crop_health_status, notes
        ) VALUES (?, ?, ?, ?, ?)
    ''', (prediction_id, applied_liters, post_sm, health, notes))

    feedback_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return feedback_id


# Initialize database upon import
init_db()

