"""
AI-Based Crop Water Optimization & Irrigation Decision Support System
Flask Application & Comprehensive REST API Server
Conforms to:
- Minor Project: AI/ML Team Roadmap (Level 0 through Level 9)
- FAO Irrigation & Drainage Paper 56 standards
- Google OR-Tools multi-plot optimization
"""

import os
import json
import csv
import io
import traceback
from datetime import datetime
from flask import (
    Flask, render_template, request, jsonify,
    Response, redirect, url_for, session, flash
)

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)
from flask_cors import CORS

from shared_algorithm import (
    DecisionAlgorithm,
    CROP_METADATA,
    SOIL_PROPERTIES,
    IRRIGATION_EFFICIENCY
)
from water_optimizer import optimize_water_allocation

# Extended Minor Project AI/ML modules
import database
from anomaly_engine import AnomalyEngine
from agronomic_engine import calculate_fao56_penman_monteith, compute_fao_soil_water_balance
from timeseries_forecaster import forecast_soil_moisture_trajectory
from vision_engine import analyze_leaf_image
from rl_simulator import simulate_irrigation_policies
from assistant_engine import answer_agronomic_query, generate_comprehensive_project_report

app = Flask(__name__, template_folder='templates',
            static_folder='static')

secret_key = os.environ.get('FLASK_SECRET_KEY')
if os.environ.get('VERCEL') == '1' and not secret_key:
    raise RuntimeError('FLASK_SECRET_KEY must be configured on Vercel.')
app.secret_key = secret_key or 'local-development-secret-change-this'

app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE='Lax'
)

CORS(app)

# Initialize engines
algo = DecisionAlgorithm(models_dir='models')
anomaly_detector = AnomalyEngine()


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/crops', methods=['GET'])
def get_crops():
    """Returns supported crops, soils, and default parameters."""
    return jsonify({
        "crops": CROP_METADATA,
        "soils": SOIL_PROPERTIES,
        "irrigation_methods": IRRIGATION_EFFICIENCY
    })


@app.route('/api/predict', methods=['POST'])
def predict():
    """Real-time dual prediction endpoint with automated SQLite audit logging."""
    try:
        data = request.get_json(force=True)
        result = algo.predict(data)

        # Merge input data for comprehensive logging
        log_payload = {**data, **result}
        pred_id = database.log_prediction(log_payload, source=data.get('source', 'web_dashboard'))
        result['prediction_id'] = pred_id

        return jsonify(result)
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e),
            "traceback": traceback.format_exc()
        }), 400


@app.route('/api/optimize', methods=['POST'])
def optimize():
    """Google OR-Tools multi-plot water allocation endpoint."""
    try:
        data = request.get_json(force=True)
        plots = data.get('plots', [])
        budget = float(data.get('total_water_budget_liters', 20000.0))
        result = optimize_water_allocation(plots, budget)
        return jsonify(result)
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 400

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'GET':
        if session.get('user_id'):
            return redirect(url_for('index'))
        return render_template('login.html')

    email = request.form.get('email', '').strip().lower()
    password = request.form.get('password', '')

    conn = database.get_db_connection()
    user = database.execute(
        conn,
        'SELECT * FROM users WHERE email = ?',
        (email,)
    ).fetchone()
    conn.close()

    if user and check_password_hash(
        user['password_hash'], password
    ):
        session.clear()
        session['user_id'] = user['id']
        session['user_name'] = user['name']
        session['user_email'] = user['email']

        return redirect(url_for('index'))

    return "Invalid email or password", 401


@app.route('/register', methods=['POST'])
def register():
    name = request.form.get('name', '').strip()
    email = request.form.get('email', '').strip().lower()
    password = request.form.get('password', '')

    if not name or not email or len(password) < 8:
        return "Please enter valid details. Password must have at least 8 characters.", 400

    password_hash = generate_password_hash(password)

    conn = database.get_db_connection()

    try:
        database.execute(
            conn,
            '''INSERT INTO users
               (name, email, password_hash)
               VALUES (?, ?, ?)''',
            (name, email, password_hash)
        )
        conn.commit()

    except Exception:
        conn.close()
        return "This email may already be registered.", 409

    conn.close()

    return redirect(url_for('login'))


@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))


@app.route('/api/metrics', methods=['GET'])
def get_metrics():
    """Returns model benchmark results, confusion matrices, and feature importances."""
    try:
        metadata_path = os.path.join('models', 'metadata.json')
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r', encoding='utf-8') as f:
                metadata = json.load(f)
            return jsonify({
                "success": True,
                "data": metadata
            })
        else:
            return jsonify({
                "success": False,
                "error": "Model metadata not found. Please train models first."
            }), 404
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route('/api/test-cases', methods=['GET'])
def run_test_cases():
    """Executes shared software/hardware test scenarios A through F."""
    try:
        results = algo.run_shared_test_cases()
        return jsonify({
            "success": True,
            "results": results
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.before_request
def require_login():
    public_endpoints = {
        'login',
        'register',
        'static'
    }

    if request.endpoint in public_endpoints:
        return None

    if not session.get('user_id'):
        if request.path.startswith('/api/'):
            return jsonify({
                'success': False,
                'error': 'Authentication required'
            }), 401

        return redirect(url_for('login'))


@app.route('/api/sensor-ingest', methods=['POST'])
def sensor_ingest():
    """
    Hardware integration endpoint for ESP32 / Arduino / LoRaWAN sensors.
    Applies fail-safe filters, logs to database, and returns pump control instruction.
    """
    try:
        data = request.get_json(force=True)
        device_id = data.get('device_id', 'ESP32-UNKNOWN')
        crop = data.get('crop_type', 'Tomato')
        sm = float(data.get('soil_moisture_pct', 0.0))
        temp = float(data.get('air_temperature_c', 0.0))
        rain = float(data.get('rainfall_mm_day', 0.0))

        # 1. Anomaly & Sanity Validation
        valid, msg = algo.validate_inputs(data)
        if not valid:
            database.log_sensor_ingest(
                device_id, crop, sm, temp, rain,
                actuate=False, liters=0.0, duration_sec=0,
                status="REJECTED", reasons=[msg]
            )
            return jsonify({
                "device_id": device_id,
                "status": "REJECTED",
                "actuate_pump": False,
                "fail_safe_triggered": True,
                "error": msg,
                "action": "HALT_PUMP"
            }), 422

        prediction = algo.predict(data)
        actuate = (prediction.get("decision") == "Yes")
        rec_depth = prediction.get("recommended_depth_mm", 0.0)
        rec_liters = prediction.get("recommended_liters", 0.0)

        # Suggested pump duration (assuming 25 L/min flow rate)
        flow_rate_lpm = float(data.get('pump_flow_rate_lpm', 25.0))
        run_duration_sec = int((rec_liters / flow_rate_lpm) * 60) if actuate and flow_rate_lpm > 0 else 0
        run_duration_sec = min(run_duration_sec, 7200)  # Max 2-hour safety cut-off

        database.log_sensor_ingest(
            device_id, crop, sm, temp, rain,
            actuate=actuate, liters=rec_liters, duration_sec=run_duration_sec,
            status="ACCEPTED", reasons=prediction.get("explanation", [])
        )

        return jsonify({
            "device_id": device_id,
            "timestamp": datetime.now().isoformat(),
            "status": "ACCEPTED",
            "fail_safe_triggered": False,
            "decision": prediction.get("decision"),
            "actuate_pump": actuate,
            "recommended_depth_mm": rec_depth,
            "recommended_water_liters": rec_liters,
            "suggested_pump_run_duration_seconds": run_duration_sec,
            "reasons": prediction.get("explanation", [])
        })
    except Exception as e:
        return jsonify({
            "status": "ERROR",
            "actuate_pump": False,
            "error": str(e)
        }), 400


# =========================================================================
# NEW EXTENDED BACKEND ENDPOINTS (LEVELS 0, 3B, 4, 6, 8, 9 & AUDIT LOGS)
# =========================================================================

@app.route('/api/logs', methods=['GET'])
def get_audit_logs():
    """Returns recent prediction logs and high-level system statistics."""
    try:
        limit = int(request.args.get('limit', 50))
        crop = request.args.get('crop')
        decision = request.args.get('decision')

        logs = database.get_recent_predictions(limit=limit, crop=crop, decision=decision)
        stats = database.get_system_statistics()

        return jsonify({
            "success": True,
            "statistics": stats,
            "logs": logs
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/logs/feedback', methods=['POST'])
def submit_feedback():
    """Allows recording field outcomes for the agronomic validation loop."""
    try:
        data = request.get_json(force=True)
        pred_id = int(data['prediction_id'])
        liters = float(data.get('actual_irrigation_applied_liters', 0.0))
        post_sm = float(data.get('measured_post_moisture_pct', 0.0))
        health = data.get('crop_health_status', 'Good')
        notes = data.get('notes', '')

        fb_id = database.add_field_feedback(pred_id, liters, post_sm, health, notes)
        return jsonify({"success": True, "feedback_id": fb_id})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


@app.route('/api/logs/export', methods=['GET'])
def export_logs_csv():
    """Exports prediction history to downloadable CSV."""
    try:
        logs = database.get_recent_predictions(limit=1000)
        output = io.StringIO()
        writer = csv.writer(output)

        writer.writerow([
            "ID", "Timestamp", "Crop", "Growth Stage", "Soil",
            "Moisture (%)", "Temp (°C)", "Rain (mm)", "Forecast (mm)",
            "Decision", "Confidence", "Rec Depth (mm)", "Rec Liters",
            "Saved Liters", "Saving (%)", "Source"
        ])

        for l in logs:
            writer.writerow([
                l.get('id'), l.get('timestamp'), l.get('crop_type'), l.get('growth_stage'),
                l.get('soil_type'), l.get('soil_moisture_pct'), l.get('air_temperature_c'),
                l.get('rainfall_mm_day'), l.get('forecast_rainfall_mm'), l.get('decision'),
                l.get('probability_irrigate'), l.get('recommended_depth_mm'), l.get('recommended_liters'),
                l.get('liters_saved'), l.get('water_saving_pct'), l.get('source')
            ])

        return Response(
            output.getvalue(),
            mimetype="text/csv",
            headers={"Content-disposition": "attachment; filename=AquaOptima_Audit_Logs.csv"}
        )
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/anomaly-check', methods=['POST'])
def check_anomaly():
    """Level 3B: Evaluates sensor telemetry with physical bounds and Isolation Forest."""
    try:
        data = request.get_json(force=True)
        res = anomaly_detector.evaluate_telemetry(data)
        return jsonify({"success": True, **res})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


@app.route('/api/agronomic/et0-calc', methods=['POST'])
def agronomic_et0_calc():
    """Level 0: Standalone FAO-56 Penman-Monteith ET0 Calculator."""
    try:
        data = request.get_json(force=True)
        temp = float(data.get('temperature_c', 28.0))
        rh = float(data.get('relative_humidity_pct', 55.0))
        wind = float(data.get('wind_speed_m_s', 2.0))
        solar = float(data.get('solar_radiation_mj_m2', 18.0))
        elev = float(data.get('elevation_m', 100.0))

        res = calculate_fao56_penman_monteith(temp, rh, wind, solar, elev)
        return jsonify({"success": True, **res})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


@app.route('/api/agronomic/water-balance', methods=['POST'])
def agronomic_water_balance():
    """Level 0 & 1: Full FAO-56 daily soil water balance simulation."""
    try:
        data = request.get_json(force=True)
        res = compute_fao_soil_water_balance(
            crop_type=data.get('crop_type', 'Wheat'),
            growth_stage=data.get('growth_stage', 'Development'),
            soil_type=data.get('soil_type', 'Loam'),
            soil_moisture_pct=float(data.get('soil_moisture_pct', 25.0)),
            irrigation_method=data.get('irrigation_method', 'Sprinkler'),
            area_ha=float(data.get('irrigated_area_ha', 1.0)),
            rainfall_mm=float(data.get('rainfall_mm_day', 0.0)),
            forecast_rain_mm=float(data.get('forecast_rainfall_mm', 0.0)),
            temp_c=float(data.get('air_temperature_c', 28.0)),
            rh_pct=float(data.get('relative_humidity_pct', 55.0)),
            wind_m_s=float(data.get('wind_speed_m_s', 2.0)),
            solar_mj=float(data.get('solar_radiation_MJ_m2_day', 18.0))
        )
        return jsonify({"success": True, **res})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


@app.route('/api/timeseries/forecast', methods=['POST'])
def timeseries_forecast():
    """Level 4: Hourly soil-moisture drying curve projection over 24-48 hours."""
    try:
        data = request.get_json(force=True)
        horizon = int(data.get('horizon_hours', 24))
        res = forecast_soil_moisture_trajectory(data, horizon_hours=horizon)
        return jsonify({"success": True, **res})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


@app.route('/api/vision/analyze', methods=['POST'])
def vision_analyze():
    """Level 6: Crop leaf/canopy health and water-stress computer vision diagnostic."""
    try:
        data = request.get_json(force=True)
        image_input = data.get('image', 'healthy')
        is_preset = bool(data.get('is_preset', False))
        preset_type = data.get('preset_type', 'healthy')

        res = analyze_leaf_image(image_input, is_preset=is_preset, preset_type=preset_type)
        return jsonify(res)
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


@app.route('/api/rl/simulate', methods=['POST'])
def rl_simulate():
    """Level 8: 30-day sequential Reinforcement Learning vs Fixed Policy simulation."""
    try:
        data = request.get_json(force=True) or {}
        crop = data.get('crop_type', 'Tomato')
        soil = data.get('soil_type', 'Loam')
        days = int(data.get('simulation_days', 30))
        init_sm = float(data.get('initial_moisture_pct', 28.0))

        res = simulate_irrigation_policies(crop, soil, days, init_sm)
        return jsonify({"success": True, **res})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


@app.route('/api/assistant/chat', methods=['POST'])
def assistant_chat():
    """Level 9: AI Agronomic Assistant natural language consultation."""
    try:
        data = request.get_json(force=True)
        query = data.get('query', '')
        state = data.get('current_state', {})
        res = answer_agronomic_query(query, state)
        return jsonify(res)
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


@app.route('/api/assistant/report', methods=['POST'])
def assistant_report():
    """Level 9: Generates comprehensive downloadable evaluation report."""
    try:
        data = request.get_json(force=True) or {}
        state = data.get('current_state', {})
        metadata_path = os.path.join('models', 'metadata.json')
        meta = {}
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r', encoding='utf-8') as f:
                meta = json.load(f)

        report_md = generate_comprehensive_project_report(state, meta)
        return jsonify({
            "success": True,
            "report_markdown": report_md
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"Starting Crop Water Optimization Web Server on http://127.0.0.1:{port}")
    app.run(host='0.0.0.0', port=port, debug=False)
