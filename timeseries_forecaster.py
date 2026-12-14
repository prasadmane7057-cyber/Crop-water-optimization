"""
Level 4: Time-Series AI & Multi-Step Soil Moisture Forecaster
AquaOptima AI - Crop Water Optimization Project
Projects hourly soil-moisture drying curves and predicts threshold crossing horizons.
"""

import math
from datetime import datetime, timedelta
from typing import Dict, Any, List
from shared_algorithm import CROP_METADATA, SOIL_PROPERTIES


def forecast_soil_moisture_trajectory(data: Dict[str, Any], horizon_hours: int = 24) -> Dict[str, Any]:
    """
    Generates an hourly time-series forecast of root-zone soil moisture
    over the next 24 to 48 hours considering diurnal transpiration cycles,
    reference ET0, soil hydraulic properties, and forecasted rainfall events.
    """
    crop_type = data.get('crop_type', 'Tomato')
    growth_stage = data.get('growth_stage', 'Mid-season')
    soil_type = data.get('soil_type', 'Loam')
    current_sm = float(data.get('soil_moisture_pct', 22.0))
    air_temp = float(data.get('air_temperature_c', 30.0))
    solar_rad = float(data.get('solar_radiation_MJ_m2_day', 18.0))
    rain_forecast_mm = float(data.get('forecast_rainfall_mm', 0.0))
    rain_arrival_hour = int(data.get('rain_arrival_hour', 12))  # Default: rain in 12 hours

    crop = CROP_METADATA.get(crop_type, CROP_METADATA['Wheat'])
    soil = SOIL_PROPERTIES.get(soil_type, {"fc": 34, "pwp": 16})

    fc = float(soil['fc'])
    pwp = float(soil['pwp'])
    p = float(crop['critical_moisture_depletion_p'])
    kc = float(crop['kc'].get(growth_stage, 0.85))
    root_depth_m = float(crop['root_depth_m'])

    # Critical MAD threshold
    threshold = round(pwp + (1.0 - p) * (fc - pwp), 2)

    # Base daily ETc in mm/day
    base_et0 = max(0.5, float(data.get('reference_et0_mm_day', 1.2)))
    daily_etc_mm = base_et0 * kc

    # Conversion factor: 1 mm depth across root depth Zr = (1.0 / (Zr * 1000)) * 100% soil moisture
    mm_to_sm_pct = (1.0 / (root_depth_m * 1000.0)) * 100.0

    trajectory = []
    now = datetime.now()
    moisture = current_sm
    threshold_crossed_hour = None
    min_moisture = moisture
    stress_hours = 0

    for h in range(horizon_hours + 1):
        step_time = now + timedelta(hours=h)
        hour_of_day = step_time.hour

        # Diurnal radiation and transpiration curve (peaks at 13:00-14:00, near zero at night 21:00-06:00)
        # Solar angle factor:
        if 6 <= hour_of_day <= 19:
            diurnal_weight = math.sin((hour_of_day - 6) / 13.0 * math.pi)
            diurnal_weight = max(0.05, diurnal_weight * 1.8)
        else:
            diurnal_weight = 0.05  # nocturnal plant respiration and minimal soil evaporation

        hourly_etc_mm = (daily_etc_mm / 24.0) * diurnal_weight

        # Check for forecast rainfall event
        rain_in_step_mm = 0.0
        if rain_forecast_mm > 0 and h == rain_arrival_hour:
            rain_in_step_mm = rain_forecast_mm * 0.8  # 80% effective infiltration

        # Update moisture:
        # Subtract hourly transpiration loss (higher when soil is wetter, reduced when in stress)
        stress_coeff = min(1.0, max(0.1, (moisture - pwp) / (threshold - pwp))) if moisture < threshold else 1.0
        actual_loss_mm = hourly_etc_mm * stress_coeff
        moisture_loss_pct = actual_loss_mm * mm_to_sm_pct

        moisture_gain_pct = rain_in_step_mm * mm_to_sm_pct

        moisture = moisture - moisture_loss_pct + moisture_gain_pct
        # Bounds: between PWP - 2% and Field Capacity + 2%
        moisture = max(pwp - 2.0, min(fc + 2.0, round(moisture, 2)))

        if moisture < threshold:
            stress_hours += 1
            if threshold_crossed_hour is None and h > 0:
                threshold_crossed_hour = h

        min_moisture = min(min_moisture, moisture)

        trajectory.append({
            "step": h,
            "hour_of_day": hour_of_day,
            "timestamp": step_time.strftime("%H:00"),
            "soil_moisture_pct": round(moisture, 2),
            "threshold_pct": threshold,
            "field_capacity_pct": fc,
            "pwp_pct": pwp,
            "hourly_transpiration_loss_mm": round(actual_loss_mm, 3),
            "rain_inflow_mm": round(rain_in_step_mm, 1),
            "status": "STRESS_DEPLETED" if moisture < threshold else ("SATURATED" if moisture >= fc else "OPTIMAL")
        })

    # Recommended irrigation timing window
    if threshold_crossed_hour is not None:
        rec_time = now + timedelta(hours=max(0, threshold_crossed_hour - 2))
        timing_recommendation = f"Initiate irrigation at approximately {rec_time.strftime('%H:00')} (+{threshold_crossed_hour}h) to prevent crop moisture stress."
    elif current_sm < threshold:
        timing_recommendation = "Soil moisture is already below the critical threshold. Irrigation is advised immediately."
    else:
        timing_recommendation = f"Soil moisture projected to remain adequate over the next {horizon_hours} hours. Automatic irrigation should hold."

    return {
        "horizon_hours": horizon_hours,
        "current_moisture_pct": current_sm,
        "critical_threshold_pct": threshold,
        "field_capacity_pct": fc,
        "wilting_point_pct": pwp,
        "projected_min_moisture_pct": round(min_moisture, 2),
        "threshold_crossed_in_hours": threshold_crossed_hour,
        "stress_hours_in_window": stress_hours,
        "timing_recommendation": timing_recommendation,
        "trajectory": trajectory
    }

