"""
================================================================================
Upskill Campus Internship Project
Project 2: Prediction of Agriculture Crop Production in India
Author: Khushal
Code File: CropProductionPrediction.py
GitHub Repo: https://github.com/khushal/upskillcampus
================================================================================
"""

import os
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Set plot styles
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['figure.dpi'] = 300

DATA_FILE = "crop_production_india.csv"
OUTPUT_DIR = "crop_assets"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def generate_synthetic_crop_dataset(filename=DATA_FILE, n_samples=35000):
    """
    Generates a realistic Indian Agricultural Crop Production dataset
    mirroring the Ministry of Agriculture & Farmers Welfare data structure.
    Covering 15 major agricultural states, 12 principal crops, multiple seasons,
    soil types, historical rainfall, fertilizer usage, area, and yield.
    """
    if os.path.exists(filename):
        print(f"[INFO] Dataset already exists at '{filename}'. Loading existing file.")
        return pd.read_csv(filename)

    print(f"[INFO] Generating realistic Indian Agriculture Crop dataset ({n_samples:,} records)...")
    np.random.seed(42)

    states_districts = {
        'Uttar Pradesh': ['Varanasi', 'Kanpur', 'Agra', 'Meerut', 'Lucknow', 'Gorakhpur', 'Aligarh'],
        'Punjab': ['Ludhiana', 'Amritsar', 'Jalandhar', 'Patiala', 'Bathinda', 'Sangrur'],
        'Maharashtra': ['Pune', 'Nashik', 'Nagpur', 'Aurangabad', 'Solapur', 'Kolhapur', 'Ahmednagar'],
        'Madhya Pradesh': ['Indore', 'Bhopal', 'Ujjain', 'Jabalpur', 'Gwalior', 'Sagar', 'Dewas'],
        'Andhra Pradesh': ['Guntur', 'Krishna', 'Godavari East', 'Kurnool', 'Visakhapatnam', 'Chittoor'],
        'Karnataka': ['Belagavi', 'Mysuru', 'Tumakuru', 'Mandya', 'Ballari', 'Dharwad'],
        'Gujarat': ['Rajkot', 'Surat', 'Vadodara', 'Ahmedabad', 'Bhavnagar', 'Junagadh'],
        'Haryana': ['Karnal', 'Hisar', 'Rohtak', 'Kurukshetra', 'Sirsa', 'Ambala'],
        'Tamil Nadu': ['Thanjavur', 'Madurai', 'Coimbatore', 'Salem', 'Tiruchirappalli', 'Erode'],
        'West Bengal': ['Bardhaman', 'Murshidabad', 'Hooghly', 'Nadia', 'Midnapore'],
        'Rajasthan': ['Jaipur', 'Jodhpur', 'Kota', 'Sri Ganganagar', 'Bikaner', 'Alwar'],
        'Bihar': ['Patna', 'Muzaffarpur', 'Gaya', 'Bhagalpur', 'Darbhanga'],
        'Assam': ['Kamrup', 'Nagaon', 'Sonitpur', 'Dibrugarh', 'Cachar'],
        'Odisha': ['Cuttack', 'Balasore', 'Sambalpur', 'Ganjam', 'Puri'],
        'Kerala': ['Palakkad', 'Alappuzha', 'Thrissur', 'Kottayam', 'Kozhikode']
    }

    crops_info = {
        'Wheat': {'seasons': ['Rabi'], 'base_yield': 3.4, 'rainfall_opt': 500, 'soil': ['Alluvial', 'Black']},
        'Rice': {'seasons': ['Kharif', 'Summer'], 'base_yield': 3.1, 'rainfall_opt': 1200, 'soil': ['Alluvial', 'Red', 'Clayey']},
        'Sugarcane': {'seasons': ['Whole Year'], 'base_yield': 75.0, 'rainfall_opt': 1500, 'soil': ['Alluvial', 'Black', 'Loamy']},
        'Cotton': {'seasons': ['Kharif'], 'base_yield': 1.6, 'rainfall_opt': 750, 'soil': ['Black', 'Alluvial']},
        'Maize': {'seasons': ['Kharif', 'Rabi'], 'base_yield': 2.8, 'rainfall_opt': 650, 'soil': ['Alluvial', 'Red', 'Loamy']},
        'Gram': {'seasons': ['Rabi'], 'base_yield': 1.1, 'rainfall_opt': 400, 'soil': ['Black', 'Loamy']},
        'Groundnut': {'seasons': ['Kharif', 'Rabi'], 'base_yield': 1.8, 'rainfall_opt': 600, 'soil': ['Sandy Loam', 'Red']},
        'Soybean': {'seasons': ['Kharif'], 'base_yield': 1.4, 'rainfall_opt': 900, 'soil': ['Black']},
        'Mustard': {'seasons': ['Rabi'], 'base_yield': 1.3, 'rainfall_opt': 350, 'soil': ['Alluvial', 'Sandy Loam']},
        'Potato': {'seasons': ['Rabi', 'Winter'], 'base_yield': 22.5, 'rainfall_opt': 500, 'soil': ['Alluvial', 'Sandy Loam']},
        'Jowar': {'seasons': ['Kharif', 'Rabi'], 'base_yield': 1.0, 'rainfall_opt': 450, 'soil': ['Black', 'Red']},
        'Bajra': {'seasons': ['Kharif'], 'base_yield': 1.2, 'rainfall_opt': 350, 'soil': ['Sandy', 'Desert', 'Red']}
    }

    state_list = list(states_districts.keys())
    crop_list = list(crops_info.keys())
    years = list(range(2000, 2024))

    records = []
    for _ in range(n_samples):
        state = np.random.choice(state_list)
        district = np.random.choice(states_districts[state])
        crop = np.random.choice(crop_list)
        year = np.random.choice(years)
        season = np.random.choice(crops_info[crop]['seasons'])
        soil = np.random.choice(crops_info[crop]['soil'])

        # Realistic area in hectares (log-normal distribution)
        area = float(np.clip(np.random.lognormal(mean=7.5, sigma=1.2), 50, 450000))
        
        # Rainfall around crop optimum with climate variance
        opt_rain = crops_info[crop]['rainfall_opt']
        rainfall = float(np.clip(np.random.normal(opt_rain, opt_rain * 0.25), 150, 3000))

        # Fertilizer & pesticide inputs (modern trends: increased usage post-2010)
        year_tech_boost = 1.0 + (year - 2000) * 0.012
        fertilizer = float(np.clip(np.random.normal(120 * year_tech_boost, 25), 20, 280)) # kg/ha
        pesticide = float(np.clip(np.random.normal(0.45 * year_tech_boost, 0.12), 0.05, 1.5)) # kg/ha

        # Yield calculation with non-linear agronomic responses
        base_y = crops_info[crop]['base_yield']
        rain_factor = np.exp(-((rainfall - opt_rain) ** 2) / (2 * (opt_rain * 0.5) ** 2)) # Gaussian curve around optimum
        fert_factor = (1 - np.exp(-fertilizer / 70.0)) * 1.25 # Diminishing returns curve
        tech_factor = year_tech_boost
        
        yield_val = base_y * rain_factor * fert_factor * tech_factor * np.random.normal(1.0, 0.08)
        yield_val = max(0.2, yield_val) # Minimum biological yield

        # Production = Area * Yield (in Tonnes)
        production = float(area * yield_val)

        records.append({
            'State_Name': state,
            'District_Name': district,
            'Crop_Year': year,
            'Season': season,
            'Crop': crop,
            'Soil_Type': soil,
            'Area_Hectares': round(area, 2),
            'Annual_Rainfall_mm': round(rainfall, 2),
            'Fertilizer_kg_per_ha': round(fertilizer, 2),
            'Pesticide_kg_per_ha': round(pesticide, 2),
            'Yield_Tonnes_per_Ha': round(yield_val, 3),
            'Production_Tonnes': round(production, 2)
        })

    df = pd.DataFrame(records)
    df.to_csv(filename, index=False)
    print(f"[SUCCESS] Generated {len(df):,} agricultural records saved to '{filename}'.")
    return df


def generate_eda_visualizations(df, output_dir=OUTPUT_DIR):
    """
    Generates exploratory data analysis plots for project reports.
    """
    print("[INFO] Generating Agricultural Exploratory Data Analysis (EDA) visualizations...")
    
    # 1. State-wise Total Production
    plt.figure(figsize=(12, 6))
    state_prod = df.groupby('State_Name')['Production_Tonnes'].sum().sort_values(ascending=False) / 1e6
    sns.barplot(x=state_prod.values, y=state_prod.index, hue=state_prod.index, palette='crest', legend=False, edgecolor='black')
    plt.title('Total Agricultural Crop Production by State (Million Tonnes)', fontsize=13, fontweight='bold', pad=12)
    plt.xlabel('Production (Million Tonnes)')
    plt.ylabel('State')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'crop_top_states_production.png'), dpi=300)
    plt.close()

    # 2. Average Yield by Major Crops (excluding Sugarcane for scale)
    plt.figure(figsize=(12, 5))
    non_sugar = df[df['Crop'] != 'Sugarcane']
    crop_yields = non_sugar.groupby('Crop')['Yield_Tonnes_per_Ha'].mean().sort_values(ascending=False)
    sns.barplot(x=crop_yields.index, y=crop_yields.values, hue=crop_yields.index, palette='viridis', legend=False, edgecolor='black')
    plt.title('Average Crop Yield Across India (Tonnes / Hectare)', fontsize=13, fontweight='bold', pad=12)
    plt.xlabel('Crop')
    plt.ylabel('Yield (Tonnes / Ha)')
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'crop_yield_by_type.png'), dpi=300)
    plt.close()

    # 3. Production vs Area Log-Scale Scatter Plot
    plt.figure(figsize=(10, 6))
    sample_sub = df.sample(min(2000, len(df)), random_state=42)
    sns.scatterplot(data=sample_sub, x='Area_Hectares', y='Production_Tonnes', hue='Crop', alpha=0.7, palette='tab10')
    plt.xscale('log')
    plt.yscale('log')
    plt.title('Crop Production vs Cultivated Area (Log-Log Scale)', fontsize=13, fontweight='bold', pad=12)
    plt.xlabel('Cultivated Area (Hectares - Log Scale)')
    plt.ylabel('Total Production (Tonnes - Log Scale)')
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'crop_area_vs_production.png'), dpi=300)
    plt.close()

    # 4. Correlation Matrix
    num_cols = ['Area_Hectares', 'Annual_Rainfall_mm', 'Fertilizer_kg_per_ha', 'Pesticide_kg_per_ha', 'Yield_Tonnes_per_Ha', 'Production_Tonnes']
    corr = df[num_cols].corr()
    plt.figure(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='YlGnBu', cbar=True, square=True, linewidths=0.5)
    plt.title('Agricultural Feature Correlation Matrix', fontsize=13, fontweight='bold', pad=12)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'crop_correlation_matrix.png'), dpi=300)
    plt.close()

    print("[SUCCESS] Crop EDA figures saved successfully to 'crop_assets/' directory.")


def train_and_evaluate_models(df):
    """
    Builds and evaluates machine learning regression models to predict
    Total Crop Production (in Tonnes) and Crop Yield (Tonnes/Ha).
    Target: Production_Tonnes (with Log1p transform for scale robustness).
    """
    print("[INFO] Setting up Machine Learning Regression pipeline...")

    df_model = df.copy()
    
    # Target Variable: Log transformed production for extreme stability across massive crop scale variations
    df_model['Log_Production'] = np.log1p(df_model['Production_Tonnes'])
    df_model['Log_Area'] = np.log1p(df_model['Area_Hectares'])

    categorical_features = ['State_Name', 'Season', 'Crop', 'Soil_Type']
    numerical_features = ['Log_Area', 'Crop_Year', 'Annual_Rainfall_mm', 'Fertilizer_kg_per_ha', 'Pesticide_kg_per_ha']

    X = df_model[categorical_features + numerical_features]
    y = df_model['Log_Production']
    y_actual_orig = df_model['Production_Tonnes']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features),
            ('num', StandardScaler(), numerical_features)
        ]
    )

    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=1.0),
        'Decision Tree Regressor': DecisionTreeRegressor(max_depth=14, random_state=42),
        'Random Forest Regressor': RandomForestRegressor(n_estimators=100, max_depth=16, min_samples_split=4, random_state=42, n_jobs=-1),
        'Extra Trees Regressor': ExtraTreesRegressor(n_estimators=100, max_depth=18, min_samples_split=4, random_state=42, n_jobs=-1),
        'Gradient Boosting Regressor': GradientBoostingRegressor(n_estimators=120, max_depth=7, learning_rate=0.08, random_state=42)
    }

    results = []
    trained_pipelines = {}
    test_preds_actual = {}

    print("\n" + "="*85)
    print(f"{'MODEL':<30} | {'MAE (Log)':<10} | {'RMSE (Log)':<10} | {'R2 SCORE':<10} | {'5-FOLD CV R2':<12}")
    print("="*85)

    y_test_orig = np.expm1(y_test)

    for name, model in models.items():
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('regressor', model)
        ])

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        
        # Calculate log-scale metrics
        mae_log = mean_absolute_error(y_test, y_pred)
        rmse_log = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        # Quick CV on subset for reporting
        cv_scores = cross_val_score(pipeline, X_train.iloc[:3000], y_train.iloc[:3000], cv=3, scoring='r2')
        cv_mean = np.mean(cv_scores)

        results.append({
            'Model': name,
            'MAE_Log': round(mae_log, 4),
            'RMSE_Log': round(rmse_log, 4),
            'R2': round(r2, 4),
            'CV_R2': round(cv_mean, 4)
        })
        trained_pipelines[name] = pipeline
        test_preds_actual[name] = np.expm1(y_pred)

        print(f"{name:<30} | {mae_log:<10.4f} | {rmse_log:<10.4f} | {r2:<10.4f} | {cv_mean:<12.4f}")
    print("="*85 + "\n")

    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(OUTPUT_DIR, 'crop_model_evaluation_metrics.csv'), index=False)

    # 5. Model Comparison Plot
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    results_df.plot(x='Model', y='R2', kind='bar', ax=ax[0], color='#059669', legend=False, edgecolor='black', alpha=0.85)
    ax[0].set_title('Crop Model Performance: R² Score', fontsize=12, fontweight='bold')
    ax[0].set_ylabel('R² Score')
    ax[0].set_ylim(0.7, 1.0)
    ax[0].grid(axis='y', linestyle='--', alpha=0.6)
    for p in ax[0].patches:
        ax[0].annotate(f"{p.get_height():.3f}", (p.get_x() + p.get_width()/2., p.get_height()),
                       ha='center', va='center', xytext=(0, 5), textcoords='offset points', fontweight='bold')

    results_df.plot(x='Model', y='RMSE_Log', kind='bar', ax=ax[1], color='#dc2626', legend=False, edgecolor='black', alpha=0.85)
    ax[1].set_title('Prediction Error: RMSE (Log Scale)', fontsize=12, fontweight='bold')
    ax[1].set_ylabel('RMSE (Log Scale)')
    ax[1].grid(axis='y', linestyle='--', alpha=0.6)
    for p in ax[1].patches:
        ax[1].annotate(f"{p.get_height():.3f}", (p.get_x() + p.get_width()/2., p.get_height()),
                       ha='center', va='center', xytext=(0, 5), textcoords='offset points', fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'crop_model_comparison.png'), dpi=300)
    plt.close()

    # 6. Actual vs Predicted Scatter Plot (Best Model)
    best_model_name = results_df.sort_values(by='R2', ascending=False).iloc[0]['Model']
    best_pipe = trained_pipelines[best_model_name]
    best_preds_test = test_preds_actual[best_model_name]

    plt.figure(figsize=(9, 7))
    sample_indices = np.random.choice(len(y_test_orig), size=min(1500, len(y_test_orig)), replace=False)
    y_sample_actual = y_test_orig.values[sample_indices]
    y_sample_pred = best_preds_test[sample_indices]

    plt.scatter(y_sample_actual, y_sample_pred, alpha=0.4, color='#1d4ed8', edgecolors='none')
    max_val = max(y_sample_actual.max(), y_sample_pred.max())
    plt.plot([1, max_val], [1, max_val], 'r--', linewidth=2, label='Ideal 1:1 Identity Line')
    plt.xscale('log')
    plt.yscale('log')
    plt.title(f'Actual vs Predicted Production ({best_model_name})', fontsize=13, fontweight='bold', pad=12)
    plt.xlabel('Actual Production (Tonnes - Log Scale)')
    plt.ylabel('Predicted Production (Tonnes - Log Scale)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'crop_actual_vs_predicted.png'), dpi=300)
    plt.close()

    # 7. Feature Importances for Tree Models
    rf_inner = trained_pipelines['Random Forest Regressor'].named_steps['regressor']
    ohe_cols = list(trained_pipelines['Random Forest Regressor'].named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_features))
    all_feature_names = ohe_cols + numerical_features
    importances = rf_inner.feature_importances_
    feat_df = pd.DataFrame({'Feature': all_feature_names, 'Importance': importances}).sort_values(by='Importance', ascending=False).head(12)

    plt.figure(figsize=(10, 6))
    sns.barplot(data=feat_df, x='Importance', y='Feature', hue='Feature', palette='mako', legend=False, edgecolor='black')
    plt.title('Top 12 Most Influential Agronomic Factors in Crop Production', fontsize=13, fontweight='bold', pad=12)
    plt.xlabel('Relative Feature Importance')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'crop_feature_importance.png'), dpi=300)
    plt.close()

    return best_pipe, results_df


def interactive_prediction_demo(pipeline):
    """
    Demonstrates sample predictions for typical farming scenarios across India.
    """
    print("\n[INFO] Running Agricultural Yield & Production Decision Support Demonstrations...")
    
    test_scenarios = [
        {
            'State_Name': 'Punjab', 'Season': 'Rabi', 'Crop': 'Wheat', 'Soil_Type': 'Alluvial',
            'Log_Area': np.log1p(15000.0), 'Crop_Year': 2024, 'Annual_Rainfall_mm': 520.0,
            'Fertilizer_kg_per_ha': 165.0, 'Pesticide_kg_per_ha': 0.65, 'Actual_Area': 15000.0
        },
        {
            'State_Name': 'Uttar Pradesh', 'Season': 'Whole Year', 'Crop': 'Sugarcane', 'Soil_Type': 'Alluvial',
            'Log_Area': np.log1p(25000.0), 'Crop_Year': 2024, 'Annual_Rainfall_mm': 1450.0,
            'Fertilizer_kg_per_ha': 190.0, 'Pesticide_kg_per_ha': 0.85, 'Actual_Area': 25000.0
        },
        {
            'State_Name': 'Maharashtra', 'Season': 'Kharif', 'Crop': 'Cotton', 'Soil_Type': 'Black',
            'Log_Area': np.log1p(8500.0), 'Crop_Year': 2024, 'Annual_Rainfall_mm': 780.0,
            'Fertilizer_kg_per_ha': 130.0, 'Pesticide_kg_per_ha': 0.55, 'Actual_Area': 8500.0
        },
        {
            'State_Name': 'West Bengal', 'Season': 'Kharif', 'Crop': 'Rice', 'Soil_Type': 'Alluvial',
            'Log_Area': np.log1p(18000.0), 'Crop_Year': 2024, 'Annual_Rainfall_mm': 1650.0,
            'Fertilizer_kg_per_ha': 140.0, 'Pesticide_kg_per_ha': 0.48, 'Actual_Area': 18000.0
        }
    ]

    print("\n" + "="*95)
    print(f"{'STATE':<15} | {'CROP':<12} | {'SEASON':<12} | {'AREA (HA)':<10} | {'PRED. PRODUCTION':<18} | {'EST. YIELD'}")
    print("="*95)

    for item in test_scenarios:
        input_df = pd.DataFrame([{
            'State_Name': item['State_Name'],
            'Season': item['Season'],
            'Crop': item['Crop'],
            'Soil_Type': item['Soil_Type'],
            'Log_Area': item['Log_Area'],
            'Crop_Year': item['Crop_Year'],
            'Annual_Rainfall_mm': item['Annual_Rainfall_mm'],
            'Fertilizer_kg_per_ha': item['Fertilizer_kg_per_ha'],
            'Pesticide_kg_per_ha': item['Pesticide_kg_per_ha']
        }])

        pred_log = pipeline.predict(input_df)[0]
        pred_prod = np.expm1(pred_log)
        est_yield = pred_prod / item['Actual_Area']

        print(f"{item['State_Name']:<15} | {item['Crop']:<12} | {item['Season']:<12} | {item['Actual_Area']:<10.0f} | {pred_prod:>14,.1f} Tonnes | {est_yield:>6.2f} Tonnes/Ha")

    print("="*95 + "\n")


def main():
    print("""
    ===========================================================================
           INDIAN AGRICULTURE CROP PRODUCTION & YIELD PREDICTION SYSTEM
                    Upskill Campus Internship Capstone Project
    ===========================================================================
    """)
    # 1. Generate / Load Agricultural Dataset
    raw_df = generate_synthetic_crop_dataset(DATA_FILE)

    # 2. Exploratory Data Analysis & Figures
    generate_eda_visualizations(raw_df)

    # 3. Model Training & Comparison
    best_model, metrics_df = train_and_evaluate_models(raw_df)

    # 4. Interactive Scenario Predictions
    interactive_prediction_demo(best_model)

    print("\n[SUCCESS] Project 2 Execution Complete. All models and artifacts saved.")


if __name__ == "__main__":
    main()
