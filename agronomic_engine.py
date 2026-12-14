"""
Level 0 & 1: Agronomic Reference & FAO-56 Soil Water Balance Intelligence
AquaOptima AI - Crop Water Optimization Project
Scientific ground-truth benchmark implementing FAO Irrigation and Drainage Paper 56 standards.
"""

import math
from typing import Dict, Any
from shared_algorithm import CROP_METADATA, SOIL_PROPERTIES, IRRIGATION_EFFICIENCY


def calculate_fao56_penman_monteith(temp_c: float, rh_pct: float, wind_speed_m_s: float,
                                    solar_rad_mj_m2: float, elevation_m: float = 100.0) -> Dict[str, Any]:
    """
    Computes FAO-56 Penman-Monteith Reference Evapotranspiration (ET0) in mm/day.
    Equation:
        ET0 = [0.408*Delta*(Rn - G) + gamma*(900/(T + 273))*u2*(es - ea)] / [Delta + gamma*(1 + 0.34*u2)]
    """
    T = temp_c
    u2 = max(0.2, wind_speed_m_s)
    Rs = max(0.5, solar_rad_mj_m2)
    RH = max(5.0, min(100.0, rh_pct))
    z = elevation_m

    # Atmospheric pressure (kPa)
    P = 101.3 * math.pow((293.0 - 0.0065 * z) / 293.0, 5.26)

    # Psychrometric constant (kPa/°C)
    gamma = 0.000665 * P

    # Saturation vapour pressure (kPa)
    es = 0.6108 * math.exp((17.27 * T) / (T + 237.3))

    # Actual vapour pressure (kPa)
    ea = es * (RH / 100.0)

    # Slope of saturation vapour pressure curve (kPa/°C)
    delta = (4098.0 * es) / math.pow(T + 237.3, 2)

    # Net radiation Rn (approx. 0.77 * Rs for reference grass surface with albedo 0.23)
    Rn = 0.77 * Rs

    # Soil heat flux G (daily period G ~ 0)
    G = 0.0

    # Numerator & Denominator
    term_rad = 0.408 * delta * (Rn - G)
    term_aero = gamma * (900.0 / (T + 273.0)) * u2 * (es - ea)
    denom = delta + gamma * (1.0 + 0.34 * u2)

    et0 = (term_rad + term_aero) / denom
    et0 = max(0.2, min(14.0, et0))  # Physical bounds for continental agricultural zones

    return {
        "reference_et0_mm_day": round(et0, 2),
        "saturation_vapour_pressure_kpa": round(es, 3),
        "actual_vapour_pressure_kpa": round(ea, 3),
        "vapour_pressure_deficit_kpa": round(es - ea, 3),
        "psychrometric_constant_kpa_c": round(gamma, 4),
        "net_radiation_mj_m2": round(Rn, 2)
    }


def compute_fao_soil_water_balance(crop_type: str, growth_stage: str, soil_type: str,
                                   soil_moisture_pct: float, irrigation_method: str = 'Sprinkler',
                                   area_ha: float = 1.0, rainfall_mm: float = 0.0,
                                   forecast_rain_mm: float = 0.0, temp_c: float = 28.0,
                                   rh_pct: float = 55.0, wind_m_s: float = 2.0,
                                   solar_mj: float = 18.0) -> Dict[str, Any]:
    """
    Executes a complete FAO-56 daily water-budget depletion model.
    Calculates TAW, RAW, critical MAD threshold, root zone depletion Dr, and net irrigation depth.
    """
    crop = CROP_METADATA.get(crop_type, CROP_METADATA['Wheat'])
    soil = SOIL_PROPERTIES.get(soil_type, {"fc": 34, "pwp": 16})
    efficiency = IRRIGATION_EFFICIENCY.get(irrigation_method, 0.75)

    fc = float(soil['fc'])
    pwp = float(soil['pwp'])
    root_depth_m = float(crop['root_depth_m'])
    p = float(crop['critical_moisture_depletion_p'])
    kc = float(crop['kc'].get(growth_stage, 0.85))

    # Reference ET
    et0_calc = calculate_fao56_penman_monteith(temp_c, rh_pct, wind_m_s, solar_mj)
    et0 = et0_calc['reference_et0_mm_day']
    etc = round(et0 * kc, 2)

    # USDA Soil Conservation Service Effective Rainfall
    eff_rain = max(0.0, (rainfall_mm - 2.0) * 0.8)
    eff_forecast = max(0.0, (forecast_rain_mm - 3.0) * 0.7)

    # Total Available Water (TAW) in mm
    taw_mm = round(1000.0 * ((fc - pwp) / 100.0) * root_depth_m, 1)

    # Readily Available Water (RAW) in mm before water stress starts
    raw_mm = round(p * taw_mm, 1)

    # Critical Soil Moisture Threshold (%)
    threshold_moisture_pct = round(pwp + (1.0 - p) * (fc - pwp), 2)

    # Current moisture depth in root zone (mm)
    current_water_mm = max(0.0, 1000.0 * ((soil_moisture_pct - pwp) / 100.0) * root_depth_m)

    # Root Zone Depletion Dr (mm): water deficit from Field Capacity
    root_zone_depletion_dr = max(0.0, round(1000.0 * ((fc - soil_moisture_pct) / 100.0) * root_depth_m, 1))

    # Irrigation requirement
    if soil_moisture_pct >= fc:
        decision = "No"
        status_code = "AT_FIELD_CAPACITY"
        reason = f"Soil moisture ({soil_moisture_pct:.1f}%) is at or above Field Capacity ({fc}%). Pumping would cause deep percolation loss."
        net_irrigation_mm = 0.0
    elif eff_forecast >= etc:
        decision = "No"
        status_code = "RAIN_FORECAST_SUFFICIENT"
        reason = f"Upcoming forecast rain ({forecast_rain_mm:.1f} mm) offsets daily crop evapotranspiration ({etc:.2f} mm/day)."
        net_irrigation_mm = 0.0
    elif soil_moisture_pct < threshold_moisture_pct:
        decision = "Yes"
        status_code = "CRITICAL_DEPLETION_STRESS"
        reason = f"Soil moisture ({soil_moisture_pct:.1f}%) is below Management Allowed Depletion ({threshold_moisture_pct:.1f}%). Root zone water stress active."
        # Water required to bring back to Field Capacity minus incoming rain
        net_irrigation_mm = max(0.0, root_zone_depletion_dr - eff_rain)
    else:
        decision = "No"
        status_code = "OPTIMAL_STORAGE_BUFFER"
        reason = f"Soil moisture ({soil_moisture_pct:.1f}%) is within the safe readily available moisture buffer ({threshold_moisture_pct:.1f}% to {fc}%)."
        net_irrigation_mm = 0.0

    # Gross application depth considering irrigation system efficiency
    gross_depth_mm = round((net_irrigation_mm / efficiency) if decision == "Yes" else 0.0, 2)
    gross_liters = round(gross_depth_mm * area_ha * 10000.0, 0)

    # Baseline comparison (Traditional schedule ~ 4.5 mm per application)
    traditional_depth_mm = 4.5
    traditional_liters = round(traditional_depth_mm * area_ha * 10000.0, 0)
    saved_liters = max(0.0, traditional_liters - gross_liters)
    savings_pct = round((saved_liters / traditional_liters) * 100.0, 1)

    return {
        "crop": crop_type,
        "growth_stage": growth_stage,
        "soil_type": soil_type,
        "irrigation_decision": decision,
        "decision_status": status_code,
        "reason": reason,
        "reference_et0_mm_day": et0,
        "crop_coefficient_kc": kc,
        "crop_evapotranspiration_etc_mm_day": etc,
        "effective_rainfall_mm": round(eff_rain, 2),
        "total_available_water_taw_mm": taw_mm,
        "readily_available_water_raw_mm": raw_mm,
        "mad_depletion_fraction_p": p,
        "critical_moisture_threshold_pct": threshold_moisture_pct,
        "field_capacity_pct": fc,
        "wilting_point_pct": pwp,
        "current_depletion_dr_mm": root_zone_depletion_dr,
        "recommended_gross_depth_mm": gross_depth_mm,
        "recommended_liters": gross_liters,
        "traditional_liters": traditional_liters,
        "liters_saved": saved_liters,
        "water_saving_pct": savings_pct,
        "irrigation_efficiency_pct": round(efficiency * 100.0, 1),
        "et0_penman_details": et0_calc
    }

