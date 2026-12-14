"""
Level 3B: Anomaly Detection and Sensor Intelligence Engine
AquaOptima AI - Crop Water Optimization Project
Combines deterministic physical boundary rules with an Isolation Forest multivariate detector.
"""

import os
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, List

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'anomaly_detector.joblib')


class AnomalyEngine:
    def __init__(self):
        self.iso_model = None
        self._load_model()

    def _load_model(self):
        try:
            if os.path.exists(MODEL_PATH):
                self.iso_model = joblib.load(MODEL_PATH)
        except Exception as e:
            print(f"Warning: Anomaly detector model failed to load: {e}")

    def evaluate_telemetry(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluates sensor readings using:
        1. Agronomic Physical Range Checks
        2. Thermodynamic Consistency Checks (e.g., Temp vs Humidity vs Radiation)
        3. Scikit-learn Isolation Forest Anomaly Scoring
        """
        violations = []
        warnings = []
        health_score = 100

        # Extract values with safe fallbacks
        sm = float(data.get('soil_moisture_pct', 25.0))
        st = float(data.get('soil_temperature_c', 24.0))
        ph = float(data.get('soil_ph', 7.0))
        ec = float(data.get('soil_ec_dS_m', 1.0))
        at = float(data.get('air_temperature_c', 28.0))
        rh = float(data.get('relative_humidity_pct', 60.0))
        rain = float(data.get('rainfall_mm_day', 0.0))
        solar = float(data.get('solar_radiation_MJ_m2_day', 18.0))
        wind = float(data.get('wind_speed_m_s', 2.0))

        # 1. Deterministic Physical Bounds
        if sm < 0.0 or sm > 100.0:
            violations.append(f"Soil moisture {sm}% is outside physical limits (0-100%).")
            health_score -= 50
        elif sm < 4.0:
            warnings.append(f"Soil moisture {sm}% is near air-dry zero; possible detached probe or dry air gap.")
            health_score -= 20
        elif sm > 70.0:
            warnings.append(f"Soil moisture {sm}% indicates waterlogged saturation or standing water.")
            health_score -= 15

        if at < -10.0 or at > 58.0:
            violations.append(f"Air temperature {at}°C is outside valid sensor limits (-10 to 58°C).")
            health_score -= 40
        elif at > 48.0:
            warnings.append(f"Extreme heat warning: {at}°C may cause severe crop transpiration stress.")
            health_score -= 10

        if st < -5.0 or st > 55.0:
            violations.append(f"Soil temperature {st}°C is outside valid operational limits (-5 to 55°C).")
            health_score -= 30

        if rh < 5.0 or rh > 100.0:
            violations.append(f"Relative humidity {rh}% is invalid.")
            health_score -= 25

        if rain < 0.0 or rain > 350.0:
            violations.append(f"Rainfall reading {rain} mm is physically implausible.")
            health_score -= 35

        if ph < 3.0 or ph > 10.5:
            violations.append(f"Soil pH {ph} is out of realistic agricultural soil range (3.0-10.5).")
            health_score -= 20

        if ec < 0.0 or ec > 20.0:
            violations.append(f"Soil Electrical Conductivity {ec} dS/m indicates faulty sensor probe.")
            health_score -= 20

        # 2. Cross-Sensor Thermodynamic Consistency
        # Example: 95% humidity in peak sunlight with no rain and high temperature
        if rh > 95.0 and at > 38.0 and rain == 0.0 and solar > 24.0:
            warnings.append("Atmospheric inconsistency: High temperature & high radiation with near 100% humidity.")
            health_score -= 15

        # 3. Isolation Forest Evaluation
        ml_anomaly = False
        iso_score = 0.5
        if self.iso_model is not None:
            try:
                feature_row = pd.DataFrame([{
                    'soil_moisture_pct': sm,
                    'soil_temperature_c': st,
                    'soil_ph': ph,
                    'soil_ec_dS_m': ec,
                    'air_temperature_c': at,
                    'relative_humidity_pct': rh,
                    'rainfall_mm_day': rain,
                    'solar_radiation_MJ_m2_day': solar,
                    'wind_speed_m_s': wind
                }])
                pred = self.iso_model.predict(feature_row)[0]  # -1 = anomaly, 1 = normal
                raw_score = float(self.iso_model.decision_function(feature_row)[0])
                # Normalize raw score to [0, 1] scale where 1 = perfectly typical, 0 = severe outlier
                iso_score = round(1.0 / (1.0 + np.exp(-raw_score * 8.0)), 4)

                if pred == -1:
                    ml_anomaly = True
                    warnings.append(f"Multivariate outlier pattern detected by Isolation Forest (Typicality index: {iso_score:.2f}).")
                    health_score -= 25
            except Exception as e:
                print(f"Isolation Forest inference error: {e}")

        health_score = max(0, min(100, health_score))

        # Overall Status
        if len(violations) > 0 or health_score < 40:
            status = "CRITICAL_ANOMALY"
            recommended_action = "HALT_AUTOMATION: Sensor failure detected. Reject automated actuation."
            is_valid = False
        elif len(warnings) > 0 or health_score < 75 or ml_anomaly:
            status = "SUSPICIOUS_TELEMETRY"
            recommended_action = "FLAGGED_FOR_REVIEW: Apply conservative agronomic bounds and alert field operator."
            is_valid = True
        else:
            status = "HEALTHY"
            recommended_action = "NOMINAL: Sensor telemetry verified and consistent with physical bounds."
            is_valid = True

        return {
            "status": status,
            "is_valid": is_valid,
            "sensor_health_score": health_score,
            "isolation_forest_typicality": iso_score,
            "is_multivariate_anomaly": ml_anomaly,
            "violations": violations,
            "warnings": warnings,
            "recommended_action": recommended_action,
            "diagnostics": {
                "soil_moisture": {"value": sm, "unit": "%", "status": "OK" if 0 <= sm <= 100 else "FAIL"},
                "air_temperature": {"value": at, "unit": "°C", "status": "OK" if -10 <= at <= 58 else "FAIL"},
                "humidity": {"value": rh, "unit": "%", "status": "OK" if 5 <= rh <= 100 else "FAIL"},
                "rainfall": {"value": rain, "unit": "mm", "status": "OK" if rain >= 0 else "FAIL"},
                "soil_ph": {"value": ph, "unit": "", "status": "OK" if 3.0 <= ph <= 10.5 else "FAIL"}
            }
        }

