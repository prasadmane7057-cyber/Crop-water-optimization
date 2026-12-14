"""
AI-Based Crop Water Optimization and Irrigation Decision Support System
Model Training, Cross-Validation, Benchmarking, and Artifact Export

Conforms to:
- Crop_Water_Optimization_Implementation_Guide.docx (Phases 3, 4, 5, 7)
- Crop_Water_Optimization_Project_Document.docx (Sections 6, 8, 12, 13)
- Smart_Irrigation_Water_Requirement_AI_Tools_and_Results (1).pdf (AI tools & baseline comparisons)
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime

from sklearn.model_selection import train_test_split, cross_val_score, KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report,
    mean_absolute_error, mean_squared_error, r2_score
)

# Models
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier, HistGradientBoostingClassifier,
    RandomForestRegressor, HistGradientBoostingRegressor
)
from sklearn.neural_network import MLPClassifier

import shap

def calculate_mape(y_true, y_pred, eps=1e-5):
    """Mean Absolute Percentage Error safely handling zeros."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    denom = np.where(np.abs(y_true) < eps, eps, np.abs(y_true))
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100)

def run_fao_baseline(df_subset):
    """
    FAO-56 Water Balance / Rule-Based Baseline Engine:
    ETc = ET0 * Kc
    Threshold = PWP + 0.5 * (FC - PWP)
    Effective Rain Pe = max(0, rainfall - 2) * 0.8
    Irrigate = Yes if soil_moisture < Threshold and Pe < ETc else No
    Recommended depth = max(0, ETc - Pe) / efficiency if Irrigate == Yes else 0.0
    """
    decisions = []
    recommended_depths = []
    
    efficiency_map = {
        'Drip': 0.90,
        'Sprinkler': 0.75,
        'Surface/Flood': 0.60
    }
    
    for _, row in df_subset.iterrows():
        pwp = row['permanent_wilting_point_pct']
        fc = row['field_capacity_pct']
        sm = row['soil_moisture_pct']
        threshold = pwp + 0.5 * (fc - pwp)
        
        et0 = row['reference_et0_mm_day']
        kc = row['crop_coefficient_kc']
        etc = et0 * kc
        
        rain = row['rainfall_mm_day']
        pe = max(0.0, (rain - 2.0) * 0.8)
        
        eff = efficiency_map.get(row.get('irrigation_method', 'Sprinkler'), 0.75)
        
        # Rule condition
        if sm < threshold and pe < etc:
            dec = 1  # 'Yes'
            depth = max(0.0, (etc - pe) / eff)
        else:
            dec = 0  # 'No'
            depth = 0.0
            
        decisions.append(dec)
        recommended_depths.append(depth)
        
    return np.array(decisions), np.array(recommended_depths)

def train_and_evaluate():
    print("=" * 70)
    print("STARTING CROP WATER OPTIMIZATION MODEL TRAINING & BENCHMARKING")
    print("=" * 70)
    
    os.makedirs('models', exist_ok=True)
    
    # 1. Load Dataset
    data_path = 'Crop_Water_Optimization_Master_Dataset.csv'
    print(f"Loading dataset from: {data_path}")
    df = pd.read_csv(data_path)
    print(f"Dataset shape: {df.shape[0]} rows, {df.shape[1]} columns")
    
    # Define Decision-Time Features (Avoiding Data Leakage per Project Specs)
    categorical_features = [
        'crop_type', 'growth_stage', 'soil_type', 'irrigation_method',
        'season', 'weather_condition'
    ]
    
    numerical_features = [
        'days_after_sowing', 'soil_moisture_pct', 'soil_temperature_c',
        'soil_ph', 'soil_ec_dS_m', 'field_capacity_pct',
        'permanent_wilting_point_pct', 'available_water_pct',
        'soil_organic_matter_pct', 'air_temperature_c',
        'relative_humidity_pct', 'rainfall_mm_day', 'wind_speed_m_s',
        'solar_radiation_MJ_m2_day', 'reference_et0_mm_day',
        'crop_coefficient_kc', 'crop_et_mm_day', 'root_depth_m',
        'irrigated_area_ha'
    ]
    
    all_feature_cols = categorical_features + numerical_features
    X = df[all_feature_cols].copy()
    
    # Target 1: Classification ('Yes' -> 1, 'No' -> 0)
    y_class = (df['irrigate_decision_sim'] == 'Yes').astype(int)
    
    # Target 2: Recommended Irrigation Depth (mm)
    y_depth = df['recommended_irrigation_depth_mm_sim'].values
    
    # Target 3: Crop Yield (kg/ha)
    y_yield = df['crop_yield_kg_ha_sim'].values
    
    print(f"\nFeature matrix X shape: {X.shape}")
    print(f"Classification target distribution: {np.bincount(y_class)} (0: No, 1: Yes)")
    print(f"Regression target depth mean: {y_depth.mean():.3f} mm, std: {y_depth.std():.3f} mm")
    print(f"Regression target yield mean: {y_yield.mean():.1f} kg/ha, std: {y_yield.std():.1f} kg/ha")
    
    # Train-test split (80/20 stratified by classification target)
    indices = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        indices, test_size=0.20, random_state=42, stratify=y_class
    )
    
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_class_train, y_class_test = y_class.iloc[train_idx], y_class.iloc[test_idx]
    y_depth_train, y_depth_test = y_depth[train_idx], y_depth[test_idx]
    y_yield_train, y_yield_test = y_yield[train_idx], y_yield[test_idx]
    
    # Baseline FAO Engine evaluation on test set
    print("\n--- Evaluating Scientific FAO-56 Water-Balance Baseline ---")
    base_class_pred, base_depth_pred = run_fao_baseline(df.iloc[test_idx])
    
    baseline_class_acc = float(accuracy_score(y_class_test, base_class_pred))
    baseline_class_f1 = float(f1_score(y_class_test, base_class_pred, zero_division=0))
    baseline_depth_mae = float(mean_absolute_error(y_depth_test, base_depth_pred))
    baseline_depth_rmse = float(np.sqrt(mean_squared_error(y_depth_test, base_depth_pred)))
    baseline_depth_r2 = float(r2_score(y_depth_test, base_depth_pred))
    
    print(f"FAO Baseline Classification -> Accuracy: {baseline_class_acc*100:.2f}%, F1: {baseline_class_f1:.4f}")
    print(f"FAO Baseline Regression -> MAE: {baseline_depth_mae:.4f} mm, RMSE: {baseline_depth_rmse:.4f} mm, R²: {baseline_depth_r2:.4f}")
    
    # Preprocessing pipelines
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
        ]
    )
    
    # Fit preprocessor on training data
    preprocessor.fit(X_train)
    joblib.dump(preprocessor, 'models/preprocessor.joblib')
    
    cat_encoder = preprocessor.named_transformers_['cat']
    encoded_cat_names = cat_encoder.get_feature_names_out(categorical_features).tolist()
    all_transformed_feature_names = numerical_features + encoded_cat_names
    
    print(f"Total encoded features: {len(all_transformed_feature_names)}")
    
    X_train_trans = preprocessor.transform(X_train)
    X_test_trans = preprocessor.transform(X_test)
    
    # =========================================================================
    # PART 1: IRRIGATION DECISION CLASSIFICATION
    # =========================================================================
    print("\n" + "=" * 50)
    print("TRAINING CLASSIFICATION MODELS (Target: irrigate_decision)")
    print("=" * 50)
    
    class_models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=150, max_depth=6, random_state=42),
        "Neural Network (MLP)": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42)
    }
    
    classification_results = {
        "Rule-Based (FAO-56)": {
            "accuracy": round(baseline_class_acc * 100, 2),
            "precision": round(float(precision_score(y_class_test, base_class_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_class_test, base_class_pred, zero_division=0)), 4),
            "f1_score": round(baseline_class_f1, 4),
            "roc_auc": round(float(roc_auc_score(y_class_test, base_class_pred)), 4),
            "cv_accuracy_mean": round(baseline_class_acc * 100, 2),
            "cv_accuracy_std": 0.0
        }
    }
    
    best_clf_score = -1
    best_clf_name = None
    best_clf_model = None
    
    cv_strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    for name, model in class_models.items():
        print(f"Training {name} Classifier...")
        # 5-fold CV
        cv_scores = cross_val_score(model, X_train_trans, y_class_train, cv=cv_strat, scoring='accuracy')
        model.fit(X_train_trans, y_class_train)
        
        y_pred = model.predict(X_test_trans)
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test_trans)[:, 1]
            auc = roc_auc_score(y_class_test, y_proba)
        else:
            auc = roc_auc_score(y_class_test, y_pred)
            
        acc = accuracy_score(y_class_test, y_pred)
        prec = precision_score(y_class_test, y_pred, zero_division=0)
        rec = recall_score(y_class_test, y_pred, zero_division=0)
        f1 = f1_score(y_class_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_class_test, y_pred).tolist()
        
        classification_results[name] = {
            "accuracy": round(acc * 100, 2),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "roc_auc": round(auc, 4),
            "cv_accuracy_mean": round(cv_scores.mean() * 100, 2),
            "cv_accuracy_std": round(cv_scores.std() * 100, 2),
            "confusion_matrix": cm
        }
        
        print(f" -> {name}: Test Acc={acc*100:.2f}%, F1={f1:.4f}, AUC={auc:.4f}, CV={cv_scores.mean()*100:.2f}%")
        
        if acc > best_clf_score:
            best_clf_score = acc
            best_clf_name = name
            best_clf_model = model
            
    print(f"\nBest Classifier: {best_clf_name} (Accuracy: {best_clf_score*100:.2f}%)")
    joblib.dump(best_clf_model, 'models/best_classifier.joblib')
    
    # Save Random Forest Classifier specifically for explainability
    rf_clf = class_models["Random Forest"]
    joblib.dump(rf_clf, 'models/rf_classifier.joblib')
    
    # =========================================================================
    # PART 2: RECOMMENDED IRRIGATION DEPTH REGRESSION
    # =========================================================================
    print("\n" + "=" * 50)
    print("TRAINING REGRESSION MODELS (Target: recommended_depth_mm)")
    print("=" * 50)
    
    reg_models = {
        "Ridge Regression": Ridge(alpha=1.0, random_state=42),
        "Decision Tree": DecisionTreeRegressor(max_depth=6, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
        "HistGradientBoosting": HistGradientBoostingRegressor(max_iter=150, max_depth=6, random_state=42)
    }
    
    regression_results = {
        "Rule-Based (FAO-56)": {
            "mae": round(baseline_depth_mae, 4),
            "rmse": round(baseline_depth_rmse, 4),
            "r2_score": round(baseline_depth_r2, 4),
            "mape": round(calculate_mape(y_depth_test, base_depth_pred), 2),
            "cv_r2_mean": round(baseline_depth_r2, 4),
            "cv_r2_std": 0.0
        }
    }
    
    best_reg_score = -999.0
    best_reg_name = None
    best_reg_model = None
    
    cv_kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    
    for name, model in reg_models.items():
        print(f"Training {name} Regressor...")
        cv_r2 = cross_val_score(model, X_train_trans, y_depth_train, cv=cv_kfold, scoring='r2')
        model.fit(X_train_trans, y_depth_train)
        
        y_pred = model.predict(X_test_trans)
        # Irrigation depth cannot be negative in physical reality
        y_pred = np.clip(y_pred, 0.0, None)
        
        mae = mean_absolute_error(y_depth_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_depth_test, y_pred))
        r2 = r2_score(y_depth_test, y_pred)
        mape = calculate_mape(y_depth_test, y_pred)
        
        regression_results[name] = {
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "r2_score": round(r2, 4),
            "mape": round(mape, 2),
            "cv_r2_mean": round(cv_r2.mean(), 4),
            "cv_r2_std": round(cv_r2.std(), 4)
        }
        
        print(f" -> {name}: MAE={mae:.4f} mm, RMSE={rmse:.4f} mm, R²={r2:.4f}, MAPE={mape:.2f}%")
        
        if r2 > best_reg_score:
            best_reg_score = r2
            best_reg_name = name
            best_reg_model = model
            
    print(f"\nBest Regressor: {best_reg_name} (R²: {best_reg_score:.4f})")
    joblib.dump(best_reg_model, 'models/best_regressor.joblib')
    
    rf_reg = reg_models["Random Forest"]
    joblib.dump(rf_reg, 'models/rf_regressor.joblib')
    
    # =========================================================================
    # PART 3: CROP YIELD PREDICTION MODEL
    # =========================================================================
    print("\n" + "=" * 50)
    print("TRAINING CROP YIELD REGRESSOR (Target: crop_yield_kg_ha)")
    print("=" * 50)
    
    yield_model = HistGradientBoostingRegressor(max_iter=150, max_depth=8, random_state=42)
    yield_model.fit(X_train_trans, y_yield_train)
    y_yield_pred = yield_model.predict(X_test_trans)
    
    yield_mae = mean_absolute_error(y_yield_test, y_yield_pred)
    yield_rmse = np.sqrt(mean_squared_error(y_yield_test, y_yield_pred))
    yield_r2 = r2_score(y_yield_test, y_yield_pred)
    yield_mape = calculate_mape(y_yield_test, y_yield_pred)
    
    print(f"Yield Model -> MAE: {yield_mae:.2f} kg/ha, RMSE: {yield_rmse:.2f} kg/ha, R²: {yield_r2:.4f}, MAPE: {yield_mape:.2f}%")
    joblib.dump(yield_model, 'models/yield_model.joblib')
    
    yield_results = {
        "model": "HistGradientBoostingRegressor",
        "mae": round(yield_mae, 2),
        "rmse": round(yield_rmse, 2),
        "r2_score": round(yield_r2, 4),
        "mape": round(yield_mape, 2)
    }
    
    # =========================================================================
    # PART 4: FEATURE IMPORTANCE & SHAP ANALYSIS
    # =========================================================================
    print("\n" + "=" * 50)
    print("COMPUTING FEATURE IMPORTANCE & SHAP VALUES")
    print("=" * 50)
    
    # Random Forest Classification feature importances
    importances_clf = rf_clf.feature_importances_
    top_indices_clf = np.argsort(importances_clf)[::-1][:15]
    top_features_clf = [
        {"feature": all_transformed_feature_names[i], "importance": round(float(importances_clf[i]), 4)}
        for i in top_indices_clf
    ]
    
    # Random Forest Regression feature importances
    importances_reg = rf_reg.feature_importances_
    top_indices_reg = np.argsort(importances_reg)[::-1][:15]
    top_features_reg = [
        {"feature": all_transformed_feature_names[i], "importance": round(float(importances_reg[i]), 4)}
        for i in top_indices_reg
    ]
    
    # SHAP Explainer on sample of 200 test instances
    print("Generating SHAP values on 200 background test samples...")
    sample_indices = np.random.RandomState(42).choice(len(X_test_trans), 200, replace=False)
    X_shap_sample = X_test_trans[sample_indices]
    
    # TreeExplainer on Random Forest
    clf_explainer = shap.TreeExplainer(rf_clf)
    shap_values_clf = clf_explainer.shap_values(X_shap_sample)
    
    # If binary classification, shap_values may be list of 2 arrays or 3D array
    if isinstance(shap_values_clf, list):
        shap_vals_arr = shap_values_clf[1]
    elif len(shap_values_clf.shape) == 3:
        shap_vals_arr = shap_values_clf[:, :, 1]
    else:
        shap_vals_arr = shap_values_clf
        
    mean_abs_shap = np.mean(np.abs(shap_vals_arr), axis=0)
    top_shap_idx = np.argsort(mean_abs_shap)[::-1][:10]
    
    shap_summary = [
        {"feature": all_transformed_feature_names[idx], "mean_abs_shap": round(float(mean_abs_shap[idx]), 4)}
        for idx in top_shap_idx
    ]
    
    # =========================================================================
    # PART 5: TRADITIONAL VS OPTIMIZED WATER USE ANALYSIS
    # =========================================================================
    print("\n" + "=" * 50)
    print("TRADITIONAL VS OPTIMIZED IMPACT ANALYSIS (Dataset-wide)")
    print("=" * 50)
    
    trad_depth_mean = float(df['irrigation_depth_mm'].mean())
    trad_depth_sum = float(df['irrigation_depth_mm'].sum())
    
    rec_depth_mean = float(df['recommended_irrigation_depth_mm_sim'].mean())
    rec_depth_sum = float(df['recommended_irrigation_depth_mm_sim'].sum())
    
    water_saved_depth_mm = trad_depth_mean - rec_depth_mean
    water_saved_pct = (water_saved_depth_mm / trad_depth_mean) * 100
    
    # Volume in Liters (at 1 ha average)
    avg_area_ha = float(df['irrigated_area_ha'].mean())
    trad_liters_per_event = trad_depth_mean * avg_area_ha * 10000
    rec_liters_per_event = rec_depth_mean * avg_area_ha * 10000
    liters_saved_per_event = trad_liters_per_event - rec_liters_per_event
    
    # Crop-wise breakdown
    crop_breakdown = {}
    for crop in df['crop_type'].unique():
        sub = df[df['crop_type'] == crop]
        t_m = sub['irrigation_depth_mm'].mean()
        r_m = sub['recommended_irrigation_depth_mm_sim'].mean()
        y_m = sub['crop_yield_kg_ha_sim'].mean()
        wp_m = sub['water_productivity_kg_m3_est'].mean()
        save_p = ((t_m - r_m) / t_m) * 100
        crop_breakdown[crop] = {
            "records": len(sub),
            "traditional_depth_mm": round(t_m, 2),
            "recommended_depth_mm": round(r_m, 2),
            "depth_saved_mm": round(t_m - r_m, 2),
            "water_saving_pct": round(save_p, 1),
            "mean_yield_kg_ha": round(y_m, 1),
            "water_productivity_kg_m3": round(wp_m, 3)
        }
        
    impact_summary = {
        "traditional_mean_depth_mm": round(trad_depth_mean, 2),
        "recommended_mean_depth_mm": round(rec_depth_mean, 2),
        "water_saved_mm": round(water_saved_depth_mm, 2),
        "water_saved_pct": round(water_saved_pct, 1),
        "average_plot_area_ha": round(avg_area_ha, 2),
        "traditional_liters_per_event": round(trad_liters_per_event, 0),
        "recommended_liters_per_event": round(rec_liters_per_event, 0),
        "liters_saved_per_event": round(liters_saved_per_event, 0),
        "estimated_pumping_kwh_saved_per_ha_event": round((water_saved_depth_mm * 10) * 0.45, 2),
        "crop_breakdown": crop_breakdown
    }
    
    print(f"Traditional Water Depth: {trad_depth_mean:.2f} mm")
    print(f"Recommended Water Depth: {rec_depth_mean:.2f} mm")
    print(f"Water Saved: {water_saved_depth_mm:.2f} mm ({water_saved_pct:.1f}%)")
    print(f"Liters Saved per Event (at avg {avg_area_ha:.2f} ha): {liters_saved_per_event:,.0f} Liters")
    
    # =========================================================================
    # PART 6: EXPORT METADATA & RESULTS TO JSON
    # =========================================================================
    metadata = {
        "timestamp": datetime.now().isoformat(),
        "dataset_rows": len(df),
        "training_rows": len(X_train),
        "testing_rows": len(X_test),
        "categorical_features": categorical_features,
        "numerical_features": numerical_features,
        "all_feature_columns": all_feature_cols,
        "encoded_feature_names": all_transformed_feature_names,
        "best_classifier": best_clf_name,
        "best_regressor": best_reg_name,
        "classification_metrics": classification_results,
        "regression_metrics": regression_results,
        "yield_metrics": yield_results,
        "top_features_classification": top_features_clf,
        "top_features_regression": top_features_reg,
        "shap_summary": shap_summary,
        "impact_summary": impact_summary
    }
    
    with open('models/metadata.json', 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2)
        
    print("\nModel training and artifact generation complete!")
    print("Saved files in 'models/':")
    print("- preprocessor.joblib")
    print("- best_classifier.joblib")
    print("- best_regressor.joblib")
    print("- rf_classifier.joblib")
    print("- rf_regressor.joblib")
    print("- yield_model.joblib")
    print("- metadata.json")
    print("=" * 70)

if __name__ == '__main__':
    train_and_evaluate()
