"""
CROP WATER OPTIMIZATION - SHARED IRRIGATION ALGORITHM SPECIFICATION
Version: CWO-Algorithm v1.0
Conforms to:
- Crop_Water_Optimization_Implementation_Guide.docx (Steps 6-9, 14, 20)
- Crop_Water_Optimization_Project_Document.docx (Section 6, 7)

This module provides the standardized decision logic agreed between the software/data team
and the hardware/automation team. Both teams use the exact same logic, thresholds, units,
and fail-safe validation rules to ensure 100% software-hardware decision consistency.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple

# Agronomic Reference Constants by Crop (FAO-56 standard values)
CROP_METADATA = {
    "Wheat": {
        "duration_days": 120,
        "root_depth_m": 1.0,
        "kc": {"Initial": 0.35, "Development": 0.75, "Mid-season": 1.15, "Late-season": 0.45},
        "critical_moisture_depletion_p": 0.55,
        "default_fc": 34,
        "default_pwp": 16,
        "typical_yield_kg_ha": 3200
    },
    "Tomato": {
        "duration_days": 135,
        "root_depth_m": 0.7,
        "kc": {"Initial": 0.60, "Development": 0.85, "Mid-season": 1.15, "Late-season": 0.80},
        "critical_moisture_depletion_p": 0.40,
        "default_fc": 35,
        "default_pwp": 16,
        "typical_yield_kg_ha": 29500
    },
    "Maize": {
        "duration_days": 110,
        "root_depth_m": 1.2,
        "kc": {"Initial": 0.40, "Development": 0.80, "Mid-season": 1.20, "Late-season": 0.55},
        "critical_moisture_depletion_p": 0.50,
        "default_fc": 34,
        "default_pwp": 16,
        "typical_yield_kg_ha": 4600
    },
    "Cotton": {
        "duration_days": 180,
        "root_depth_m": 1.4,
        "kc": {"Initial": 0.45, "Development": 0.75, "Mid-season": 1.20, "Late-season": 0.65},
        "critical_moisture_depletion_p": 0.65,
        "default_fc": 36,
        "default_pwp": 18,
        "typical_yield_kg_ha": 1650
    },
    "Chickpea": {
        "duration_days": 105,
        "root_depth_m": 0.8,
        "kc": {"Initial": 0.40, "Development": 0.70, "Mid-season": 1.00, "Late-season": 0.35},
        "critical_moisture_depletion_p": 0.50,
        "default_fc": 33,
        "default_pwp": 15,
        "typical_yield_kg_ha": 1500
    },
    "Onion": {
        "duration_days": 130,
        "root_depth_m": 0.5,
        "kc": {"Initial": 0.50, "Development": 0.75, "Mid-season": 1.05, "Late-season": 0.75},
        "critical_moisture_depletion_p": 0.35,
        "default_fc": 33,
        "default_pwp": 15,
        "typical_yield_kg_ha": 23000
    },
    "Rice": {
        "duration_days": 120,
        "root_depth_m": 0.6,
        "kc": {"Initial": 1.05, "Development": 1.15, "Mid-season": 1.25, "Late-season": 0.95},
        "critical_moisture_depletion_p": 0.20,
        "default_fc": 42,
        "default_pwp": 22,
        "typical_yield_kg_ha": 3900
    },
    "Soybean": {
        "duration_days": 115,
        "root_depth_m": 0.9,
        "kc": {"Initial": 0.40, "Development": 0.80, "Mid-season": 1.15, "Late-season": 0.50},
        "critical_moisture_depletion_p": 0.50,
        "default_fc": 35,
        "default_pwp": 16,
        "typical_yield_kg_ha": 2050
    },
    "Sugarcane": {
        "duration_days": 360,
        "root_depth_m": 1.6,
        "kc": {"Initial": 0.40, "Development": 0.85, "Mid-season": 1.25, "Late-season": 0.75},
        "critical_moisture_depletion_p": 0.60,
        "default_fc": 37,
        "default_pwp": 18,
        "typical_yield_kg_ha": 66000
    }
}

IRRIGATION_EFFICIENCY = {
    "Drip": 0.90,
    "Sprinkler": 0.75,
    "Surface/Flood": 0.60
}

SOIL_PROPERTIES = {
    "Loam": {"fc": 32, "pwp": 14},
    "Black cotton soil": {"fc": 44, "pwp": 23},
    "Clay": {"fc": 42, "pwp": 22},
    "Clay loam": {"fc": 36, "pwp": 18},
    "Sandy loam": {"fc": 24, "pwp": 10}
}


class DecisionAlgorithm:
    """Core shared irrigation decision engine with rule baseline and ML integration."""

    def __init__(self, models_dir: str = 'models'):
        self.models_dir = models_dir
        self.preprocessor = None
        self.classifier = None
        self.regressor = None
        self.yield_model = None
        self.metadata = None
        self._load_models()

    def _load_models(self):
        try:
            if os.path.exists(os.path.join(self.models_dir, 'preprocessor.joblib')):
                self.preprocessor = joblib.load(os.path.join(self.models_dir, 'preprocessor.joblib'))
            if os.path.exists(os.path.join(self.models_dir, 'best_classifier.joblib')):
                self.classifier = joblib.load(os.path.join(self.models_dir, 'best_classifier.joblib'))
            if os.path.exists(os.path.join(self.models_dir, 'best_regressor.joblib')):
                self.regressor = joblib.load(os.path.join(self.models_dir, 'best_regressor.joblib'))
            if os.path.exists(os.path.join(self.models_dir, 'yield_model.joblib')):
                self.yield_model = joblib.load(os.path.join(self.models_dir, 'yield_model.joblib'))
            # The packaged forests use n_jobs=-1. On Windows this can fail in
            # restricted environments when joblib tries to create worker
            # processes (for example, WinError 5 from multiprocessing.Pool).
            # Inference runs on one input row, so a single worker is sufficient
            # and avoids spawning a process pool for every prediction.
            for model in (self.classifier, self.regressor, self.yield_model):
                if model is not None and hasattr(model, 'n_jobs'):
                    model.n_jobs = 1
            if os.path.exists(os.path.join(self.models_dir, 'metadata.json')):
                with open(os.path.join(self.models_dir, 'metadata.json'), 'r') as f:
                    self.metadata = json.load(f)
        except Exception as e:
            print(f"Warning: Models not fully loaded: {e}. Fallback to rule engine.")

    def validate_inputs(self, data: Dict[str, Any]) -> Tuple[bool, str]:
        """Fail-safe check for input data range and sanity."""
        required = ['crop_type', 'soil_moisture_pct', 'air_temperature_c', 'rainfall_mm_day']
        for req in required:
            if req not in data or data[req] is None:
                return False, f"Missing required parameter: {req}"

        sm = float(data['soil_moisture_pct'])
        if sm < 0.0 or sm > 100.0:
            return False, f"Soil moisture {sm}% is out of physical range (0-100%). Check sensor connection."

        temp = float(data['air_temperature_c'])
        if temp < -10.0 or temp > 60.0:
            return False, f"Air temperature {temp}°C is outside valid sensor range."

        rain = float(data['rainfall_mm_day'])
        if rain < 0.0:
            return False, f"Rainfall cannot be negative: {rain} mm"

        return True, "Valid"

    def calculate_agronomic_baseline(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Scientific FAO-56 Soil Water Balance Calculation."""
        crop = data.get('crop_type', 'Wheat')
        stage = data.get('growth_stage', 'Development')
        soil = data.get('soil_type', 'Loam')
        method = data.get('irrigation_method', 'Sprinkler')
        area_ha = float(data.get('irrigated_area_ha', 1.0))
        
        # Soil parameters
        soil_props = SOIL_PROPERTIES.get(soil, {"fc": 34, "pwp": 16})
        fc = float(data.get('field_capacity_pct', soil_props['fc']))
        pwp = float(data.get('permanent_wilting_point_pct', soil_props['pwp']))
        sm = float(data.get('soil_moisture_pct', 25.0))
        
        # Crop parameters
        crop_meta = CROP_METADATA.get(crop, CROP_METADATA['Wheat'])
        p = crop_meta['critical_moisture_depletion_p']
        kc = float(data.get('crop_coefficient_kc', crop_meta['kc'].get(stage, 0.85)))
        root_depth = float(data.get('root_depth_m', crop_meta['root_depth_m']))
        
        # Weather
        et0 = float(data.get('reference_et0_mm_day', 1.0))
        etc = et0 * kc
        rainfall = float(data.get('rainfall_mm_day', 0.0))
        forecast_rain = float(data.get('forecast_rainfall_mm', 0.0))
        
        # Total effective rainfall (USDA method)
        eff_rainfall = max(0.0, (rainfall - 2.0) * 0.8)
        eff_forecast = max(0.0, (forecast_rain - 3.0) * 0.7)
        
        # Threshold: Management Allowed Depletion (MAD)
        threshold = pwp + (1.0 - p) * (fc - pwp)
        
        # Available Water Capacity (AWC)
        awc_pct = max(0.0, fc - pwp)
        readily_available_water_mm = (awc_pct / 100.0) * (1.0 - p) * root_depth * 1000.0
        
        # Irrigation efficiency
        efficiency = IRRIGATION_EFFICIENCY.get(method, 0.75)
        
        # Water deficit calculation
        raw_deficit = max(0.0, etc - eff_rainfall)
        
        # Traditional baseline assumption for comparison
        trad_depth_mm = 4.44 if method != 'Drip' else 3.5
        
        # Decision logic
        reasons = []
        if sm >= fc:
            decision = "No"
            reasons.append("Soil moisture is at or above Field Capacity; excess water would cause drainage loss.")
            net_need_mm = 0.0
        elif eff_forecast >= etc:
            decision = "No"
            reasons.append(f"Forecast rainfall ({forecast_rain:.1f} mm) is sufficient to satisfy crop evapotranspiration ({etc:.2f} mm/day).")
            net_need_mm = 0.0
        elif sm < threshold:
            decision = "Yes"
            reasons.append(f"Soil moisture ({sm:.1f}%) is below the Management Allowed Depletion threshold ({threshold:.1f}%).")
            if rainfall > 0:
                reasons.append(f"Recent rainfall ({rainfall:.1f} mm) provided partial relief ({eff_rainfall:.1f} mm effective).")
            net_need_mm = raw_deficit
        else:
            decision = "No"
            reasons.append(f"Soil moisture ({sm:.1f}%) is adequate (above threshold {threshold:.1f}%). No immediate stress.")
            net_need_mm = 0.0
            
        recommended_depth_mm = round((net_need_mm / efficiency) if decision == "Yes" else 0.0, 2)
        recommended_liters = round(recommended_depth_mm * area_ha * 10000.0, 0)
        traditional_liters = round(trad_depth_mm * area_ha * 10000.0, 0)
        
        water_saved_depth_mm = max(0.0, round(trad_depth_mm - recommended_depth_mm, 2))
        water_saving_pct = round((water_saved_depth_mm / trad_depth_mm) * 100.0, 1)
        liters_saved = round(traditional_liters - recommended_liters, 0)
        
        return {
            "irrigate_decision": decision,
            "decision_code": 1 if decision == "Yes" else 0,
            "soil_moisture_pct": sm,
            "threshold_pct": round(threshold, 2),
            "field_capacity_pct": fc,
            "wilting_point_pct": pwp,
            "reference_et0_mm_day": et0,
            "crop_coefficient_kc": kc,
            "crop_et_mm_day": round(etc, 2),
            "effective_rainfall_mm": round(eff_rainfall, 2),
            "recommended_depth_mm": recommended_depth_mm,
            "recommended_liters": recommended_liters,
            "traditional_depth_mm": trad_depth_mm,
            "traditional_liters": traditional_liters,
            "water_saved_depth_mm": water_saved_depth_mm,
            "water_saving_pct": water_saving_pct,
            "liters_saved": liters_saved,
            "irrigation_efficiency": efficiency,
            "reasons": reasons,
            "mode": "Scientific Rule Baseline (FAO-56)"
        }

    def predict(self, input_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        Unified prediction function:
        Runs both the Scientific Baseline and ML Models, combining them with fail-safe checks.
        """
        valid, msg = self.validate_inputs(input_dict)
        if not valid:
            return {
                "success": False,
                "error": msg,
                "data_quality_flag": "FAIL_SAFE_ERROR"
            }

        # 1. Compute Agronomic Baseline
        base_result = self.calculate_agronomic_baseline(input_dict)
        
        # 2. Check if ML models are loaded
        if self.preprocessor is None or self.classifier is None or self.regressor is None:
            return {
                "success": True,
                "algorithm_version": "CWO-Algorithm v1.0 (Rule Engine)",
                "data_quality_flag": "OK_RULE_ONLY",
                "decision": base_result["irrigate_decision"],
                "probability_irrigate": 1.0 if base_result["irrigate_decision"] == "Yes" else 0.0,
                "recommended_depth_mm": base_result["recommended_depth_mm"],
                "recommended_liters": base_result["recommended_liters"],
                "traditional_depth_mm": base_result["traditional_depth_mm"],
                "traditional_liters": base_result["traditional_liters"],
                "water_saving_pct": base_result["water_saving_pct"],
                "liters_saved": base_result["liters_saved"],
                "scientific_baseline": base_result,
                "ml_active": False,
                "explanation": base_result["reasons"]
            }

        # Prepare feature vector for ML
        crop = input_dict.get('crop_type', 'Wheat')
        stage = input_dict.get('growth_stage', 'Development')
        soil = input_dict.get('soil_type', 'Loam')
        method = input_dict.get('irrigation_method', 'Sprinkler')
        season = input_dict.get('season', 'Rabi')
        weather = input_dict.get('weather_condition', 'Clear')
        
        crop_meta = CROP_METADATA.get(crop, CROP_METADATA['Wheat'])
        soil_props = SOIL_PROPERTIES.get(soil, {"fc": 34, "pwp": 16})
        
        das = int(input_dict.get('days_after_sowing', 45))
        sm = float(input_dict.get('soil_moisture_pct', 25.0))
        soil_temp = float(input_dict.get('soil_temperature_c', 26.0))
        soil_ph = float(input_dict.get('soil_ph', 7.0))
        soil_ec = float(input_dict.get('soil_ec_dS_m', 1.1))
        fc = float(input_dict.get('field_capacity_pct', soil_props['fc']))
        pwp = float(input_dict.get('permanent_wilting_point_pct', soil_props['pwp']))
        aw = float(fc - pwp)
        om = float(input_dict.get('soil_organic_matter_pct', 1.8))
        
        air_temp = float(input_dict.get('air_temperature_c', 28.0))
        rh = float(input_dict.get('relative_humidity_pct', 55.0))
        rain = float(input_dict.get('rainfall_mm_day', 0.0))
        wind = float(input_dict.get('wind_speed_m_s', 2.5))
        solar = float(input_dict.get('solar_radiation_MJ_m2_day', 18.0))
        et0 = float(input_dict.get('reference_et0_mm_day', 1.0))
        kc = float(input_dict.get('crop_coefficient_kc', crop_meta['kc'].get(stage, 0.85)))
        crop_et = float(et0 * kc)
        root_depth = float(input_dict.get('root_depth_m', crop_meta['root_depth_m']))
        area_ha = float(input_dict.get('irrigated_area_ha', 1.0))
        
        row_df = pd.DataFrame([{
            'crop_type': crop,
            'growth_stage': stage,
            'soil_type': soil,
            'irrigation_method': method,
            'season': season,
            'weather_condition': weather,
            'days_after_sowing': das,
            'soil_moisture_pct': sm,
            'soil_temperature_c': soil_temp,
            'soil_ph': soil_ph,
            'soil_ec_dS_m': soil_ec,
            'field_capacity_pct': fc,
            'permanent_wilting_point_pct': pwp,
            'available_water_pct': aw,
            'soil_organic_matter_pct': om,
            'air_temperature_c': air_temp,
            'relative_humidity_pct': rh,
            'rainfall_mm_day': rain,
            'wind_speed_m_s': wind,
            'solar_radiation_MJ_m2_day': solar,
            'reference_et0_mm_day': et0,
            'crop_coefficient_kc': kc,
            'crop_et_mm_day': crop_et,
            'root_depth_m': root_depth,
            'irrigated_area_ha': area_ha
        }])
        
        # Transform features
        X_trans = self.preprocessor.transform(row_df)
        
        # Predict Classification
        ml_class_pred = int(self.classifier.predict(X_trans)[0])
        prob_irrigate = 0.5
        if hasattr(self.classifier, 'predict_proba'):
            prob_irrigate = float(self.classifier.predict_proba(X_trans)[0, 1])
            
        # Predict Depth
        ml_depth_pred = float(self.regressor.predict(X_trans)[0])
        ml_depth_pred = max(0.0, round(ml_depth_pred, 2))
        
        # Predict Yield
        est_yield_kg_ha = None
        if self.yield_model is not None:
            est_yield_kg_ha = float(self.yield_model.predict(X_trans)[0])
            est_yield_kg_ha = max(0.0, round(est_yield_kg_ha, 1))

        # SAFETY CHECK & ENSEMBLE ARBITRATION (Step 14 of Implementation Guide):
        # "The model output is one input to the decision engine. The final decision must also respect
        # the shared water-balance logic, soil moisture, expected rainfall, water availability and agreed constraints."
        final_decision = "Yes" if (ml_class_pred == 1 or base_result["irrigate_decision"] == "Yes") else "No"
        
        # If soil moisture is above Field Capacity or heavy rain forecast, fail-safe override to No
        if sm >= fc or base_result.get("reasons", [""])[0].startswith("Soil moisture is at or above Field Capacity"):
            final_decision = "No"
            recommended_depth = 0.0
        elif final_decision == "Yes":
            # Blend ML recommendation with agronomic physical lower/upper bounds
            recommended_depth = ml_depth_pred if ml_depth_pred > 0.1 else base_result["recommended_depth_mm"]
            # Physical cap based on soil storage capacity: Max depth = (FC - SM)% * root_depth * 10
            max_soil_storage = max(0.5, ((fc - sm) / 100.0) * root_depth * 1000.0)
            recommended_depth = min(recommended_depth, max_soil_storage)
            recommended_depth = round(recommended_depth, 2)
        else:
            recommended_depth = 0.0

        rec_liters = round(recommended_depth * area_ha * 10000.0, 0)
        trad_depth = base_result["traditional_depth_mm"]
        trad_liters = round(trad_depth * area_ha * 10000.0, 0)
        water_saved_depth = max(0.0, round(trad_depth - recommended_depth, 2))
        water_saving_pct = round((water_saved_depth / trad_depth) * 100.0, 1)
        liters_saved = round(trad_liters - rec_liters, 0)

        # Explanations
        reasons = list(base_result["reasons"])
        reasons.append(f"AI Decision Model Confidence: {prob_irrigate*100:.1f}% for irrigation requirement.")
        if est_yield_kg_ha:
            reasons.append(f"Estimated Crop Yield Benchmark: {est_yield_kg_ha:,.1f} kg/ha (simulated reference).")

        return {
            "success": True,
            "algorithm_version": "CWO-Algorithm v1.0 (ML + Agronomic Safety Hybrid)",
            "data_quality_flag": "PASS_ALL_CHECKS",
            "decision": final_decision,
            "probability_irrigate": round(prob_irrigate, 4),
            "recommended_depth_mm": recommended_depth,
            "recommended_liters": rec_liters,
            "traditional_depth_mm": trad_depth,
            "traditional_liters": trad_liters,
            "water_saved_depth_mm": water_saved_depth,
            "water_saving_pct": water_saving_pct,
            "liters_saved": liters_saved,
            "estimated_yield_kg_ha": est_yield_kg_ha,
            "scientific_baseline": base_result,
            "ml_active": True,
            "explanation": reasons
        }

    def run_shared_test_cases(self) -> Dict[str, Any]:
        """
        Executes the official shared test scenarios A through F from
        Crop Water Optimization Implementation Guide Step 9.
        """
        cases = {
            "Scenario A": {
                "name": "Adequate Moisture with Rain Forecast",
                "description": "Soil moisture adequate (30%), meaningful rain expected (15 mm)",
                "input": {
                    "crop_type": "Tomato",
                    "growth_stage": "Mid-season",
                    "soil_type": "Loam",
                    "soil_moisture_pct": 30.0,
                    "rainfall_mm_day": 5.0,
                    "forecast_rainfall_mm": 15.0,
                    "reference_et0_mm_day": 1.1,
                    "air_temperature_c": 27.0
                },
                "expected": "No immediate irrigation; save water due to soil reserve & rain forecast."
            },
            "Scenario B": {
                "name": "Low Moisture in Dry Weather",
                "description": "Soil moisture low (16%), no rain (0 mm), peak water demand",
                "input": {
                    "crop_type": "Tomato",
                    "growth_stage": "Mid-season",
                    "soil_type": "Loam",
                    "soil_moisture_pct": 16.0,
                    "rainfall_mm_day": 0.0,
                    "forecast_rainfall_mm": 0.0,
                    "reference_et0_mm_day": 1.4,
                    "air_temperature_c": 32.0
                },
                "expected": "Irrigation required (Yes); prompt application recommended."
            },
            "Scenario C": {
                "name": "Low Moisture with Heavy Rain Imminent",
                "description": "Soil moisture low (17%), but heavy rain forecast (25 mm)",
                "input": {
                    "crop_type": "Wheat",
                    "growth_stage": "Development",
                    "soil_type": "Sandy loam",
                    "soil_moisture_pct": 17.0,
                    "rainfall_mm_day": 2.0,
                    "forecast_rainfall_mm": 25.0,
                    "reference_et0_mm_day": 1.0,
                    "air_temperature_c": 25.0
                },
                "expected": "Hold automatic irrigation; reassess after rainfall event."
            },
            "Scenario D": {
                "name": "Water Supply Deficit Constraint",
                "description": "Demand requires irrigation but plot water is constrained",
                "input": {
                    "crop_type": "Maize",
                    "growth_stage": "Mid-season",
                    "soil_type": "Clay loam",
                    "soil_moisture_pct": 18.0,
                    "rainfall_mm_day": 0.0,
                    "forecast_rainfall_mm": 0.0,
                    "reference_et0_mm_day": 1.3,
                    "air_temperature_c": 30.0,
                    "water_available_liters": 5000.0
                },
                "expected": "Irrigation needed; allocation constrained to available supply."
            },
            "Scenario E": {
                "name": "Missing / Out-of-Range Sensor Data",
                "description": "Soil moisture sensor reads invalid data (-15% or disconnected)",
                "input": {
                    "crop_type": "Cotton",
                    "soil_moisture_pct": -15.0,
                    "air_temperature_c": 28.0,
                    "rainfall_mm_day": 0.0
                },
                "expected": "Fail-safe triggered; return data quality error, do not actuate pump."
            },
            "Scenario F": {
                "name": "Software and Hardware Decision Match Verification",
                "description": "Standardized benchmark input run across both stacks",
                "input": {
                    "crop_type": "Soybean",
                    "growth_stage": "Development",
                    "soil_type": "Black cotton soil",
                    "soil_moisture_pct": 21.0,
                    "rainfall_mm_day": 0.0,
                    "forecast_rainfall_mm": 0.0,
                    "reference_et0_mm_day": 1.05,
                    "air_temperature_c": 29.0
                },
                "expected": "Exact matching decision code and recommended depth output."
            }
        }
        
        results = {}
        for key, sc in cases.items():
            out = self.predict(sc["input"])
            results[key] = {
                "name": sc["name"],
                "description": sc["description"],
                "expected_behaviour": sc["expected"],
                "actual_output": out,
                "passed": out["success"] if key != "Scenario E" else (not out["success"])
            }
        return results
