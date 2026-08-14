"""
Script to create clean, structured Jupyter Notebooks for both Upskill Campus projects:
1. SmartCityTrafficForecasting.ipynb
2. CropProductionPrediction.ipynb
"""

import nbformat as nbf
import os

UP_DIR = r"C:\Users\Khushal\.gemini\antigravity\scratch\upskillcampus"

def build_traffic_notebook():
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(nbf.v4.new_markdown_cell("""# 🚗 Smart City Traffic Patterns Forecasting & Congestion Management
### **Upskill Campus Machine Learning & Time Series Internship Capstone Project**
**Author:** Khushal  
**GitHub Repository:** `upskillcampus`  
**Code Reference:** `SmartCityTrafficForecasting.py` / `SmartCityTrafficForecasting.ipynb`  
**Report Reference:** `SmartCityTrafficForecasting_Khushal_USC_UCT.pdf`

---

## 📌 1. Project Overview & Objectives
Urban traffic congestion leads to billions of dollars in lost productivity, increased greenhouse emissions, and emergency vehicle delays. This project develops an intelligent **Smart City Traffic Pattern Forecasting System** utilizing IoT sensor telemetry across 4 urban junctions over 2 years (70,000+ records).

### Key Objectives:
1. **Temporal & Spatial Modeling:** Capture diurnal rush hours, weekday/weekend variations, and public holiday shifts.
2. **Exogenous Feature Engineering:** Integrate environmental factors (temperature, humidity, wind, rainfall).
3. **Multi-Horizon Machine Learning:** Train Random Forest, Gradient Boosting, Ridge, and Linear Regression models.
4. **Autonomous Alerting:** Simulate real-time 24-hour congestion classification and signal timing recommendations.
"""))

    cells.append(nbf.v4.new_code_cell("""import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Set plotting theme
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
%matplotlib inline
"""))

    cells.append(nbf.v4.new_markdown_cell("""## 📊 2. Dataset Loading & Inspection"""))
    cells.append(nbf.v4.new_code_cell("""df_raw = pd.read_csv('smart_city_traffic_data.csv', parse_dates=['DateTime'])
print(f"Dataset Shape: {df_raw.shape}")
df_raw.head()
"""))

    cells.append(nbf.v4.new_code_cell("""df_raw.info()
print("\\nStatistical Summary:")
df_raw.describe()
"""))

    cells.append(nbf.v4.new_markdown_cell("""## 🛠️ 3. Feature Engineering (Lags, Cyclic Encodings, Rolling Windows)"""))
    cells.append(nbf.v4.new_code_cell("""def engineer_features(df):
    df = df.copy()
    df['DateTime'] = pd.to_datetime(df['DateTime'])
    df = df.sort_values(by=['Junction', 'DateTime']).reset_index(drop=True)

    # Time attributes
    df['Hour'] = df['DateTime'].dt.hour
    df['DayOfWeek'] = df['DateTime'].dt.dayofweek
    df['Month'] = df['DateTime'].dt.month
    df['DayOfMonth'] = df['DateTime'].dt.day
    df['Is_Rush_Hour'] = df['Hour'].apply(lambda h: 1 if (8 <= h <= 10 or 17 <= h <= 20) else 0)

    # Cyclic Trigonometric encodings
    df['Hour_Sin'] = np.sin(2 * np.pi * df['Hour'] / 24.0)
    df['Hour_Cos'] = np.cos(2 * np.pi * df['Hour'] / 24.0)
    df['Day_Sin'] = np.sin(2 * np.pi * df['DayOfWeek'] / 7.0)
    df['Day_Cos'] = np.cos(2 * np.pi * df['DayOfWeek'] / 7.0)
    df['Month_Sin'] = np.sin(2 * np.pi * df['Month'] / 12.0)
    df['Month_Cos'] = np.cos(2 * np.pi * df['Month'] / 12.0)

    # Weather categorical encoding
    df = pd.get_dummies(df, columns=['Weather'], drop_first=True)

    # Multi-step Lags per Junction
    for lag in [1, 2, 3, 24, 48, 168]:
        df[f'Lag_{lag}h'] = df.groupby('Junction')['Vehicles'].shift(lag)

    # Rolling window statistics
    for window in [3, 6, 24]:
        df[f'Rolling_Mean_{window}h'] = df.groupby('Junction')['Vehicles'].shift(1).rolling(window).mean()
        df[f'Rolling_Std_{window}h'] = df.groupby('Junction')['Vehicles'].shift(1).rolling(window).std()

    return df.dropna().reset_index(drop=True)

df_feat = engineer_features(df_raw)
print(f"Features ready: {df_feat.shape}")
"""))

    cells.append(nbf.v4.new_markdown_cell("""## 📈 4. Exploratory Data Analysis (EDA)"""))
    cells.append(nbf.v4.new_code_cell("""# Diurnal Hourly Traffic Flow across 4 Junctions
fig, axes = plt.subplots(2, 2, figsize=(14, 8))
for j_id, ax in enumerate(axes.flatten(), 1):
    sub = df_feat[df_feat['Junction'] == j_id]
    hourly = sub.groupby('Hour')['Vehicles'].mean()
    ax.plot(hourly.index, hourly.values, marker='o', color='#2563eb', linewidth=2)
    ax.set_title(f'Junction {j_id}: Diurnal Hourly Pattern')
    ax.set_xlabel('Hour of Day')
    ax.set_ylabel('Avg Vehicles')
    ax.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()
"""))

    cells.append(nbf.v4.new_markdown_cell("""## 🤖 5. Machine Learning Model Training & Evaluation"""))
    cells.append(nbf.v4.new_code_cell("""feature_cols = [
    'Hour', 'DayOfWeek', 'Month', 'DayOfMonth', 'Is_Rush_Hour', 'Is_Holiday', 'Is_Weekend',
    'Hour_Sin', 'Hour_Cos', 'Day_Sin', 'Day_Cos', 'Month_Sin', 'Month_Cos',
    'Temperature', 'Humidity', 'WindSpeed',
    'Lag_1h', 'Lag_2h', 'Lag_3h', 'Lag_24h', 'Lag_48h', 'Lag_168h',
    'Rolling_Mean_3h', 'Rolling_Std_3h', 'Rolling_Mean_6h', 'Rolling_Std_6h',
    'Rolling_Mean_24h', 'Rolling_Std_24h'
] + [c for c in df_feat.columns if c.startswith('Weather_')]

# Chronological split for Junction 1
j1_df = df_feat[df_feat['Junction'] == 1].sort_values(by='DateTime').reset_index(drop=True)
split_idx = int(len(j1_df) * 0.8)
train_df, test_df = j1_df.iloc[:split_idx], j1_df.iloc[split_idx:]

X_train, y_train = train_df[feature_cols], train_df['Vehicles']
X_test, y_test = test_df[feature_cols], test_df['Vehicles']

models = {
    'Linear Regression': LinearRegression(),
    'Ridge Regression': Ridge(alpha=10.0),
    'Random Forest Regressor': RandomForestRegressor(n_estimators=100, max_depth=16, random_state=42, n_jobs=-1),
    'Gradient Boosting Regressor': GradientBoostingRegressor(n_estimators=120, max_depth=6, learning_rate=0.08, random_state=42)
}

results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = np.clip(model.predict(X_test), 0, None)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    results.append({'Model': name, 'MAE': round(mae, 3), 'RMSE': round(rmse, 3), 'R2 Score': round(r2, 4)})

pd.DataFrame(results)
"""))

    cells.append(nbf.v4.new_markdown_cell("""## 🔮 6. Real-Time 24-Hour Ahead Forecasting & Alert Generation"""))
    cells.append(nbf.v4.new_code_cell("""forecast_df = pd.read_csv('traffic_assets/future_24h_traffic_forecast.csv')
forecast_df.head(10)
"""))

    nb['cells'] = cells
    with open(os.path.join(UP_DIR, 'SmartCityTrafficForecasting.ipynb'), 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
    print("[SUCCESS] Created SmartCityTrafficForecasting.ipynb")


def build_crop_notebook():
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(nbf.v4.new_markdown_cell("""# 🌾 Indian Agriculture Crop Production & Yield Prediction
### **Upskill Campus Machine Learning & Agritech Internship Capstone Project**
**Author:** Khushal  
**GitHub Repository:** `upskillcampus`  
**Code Reference:** `CropProductionPrediction.py` / `CropProductionPrediction.ipynb`  
**Report Reference:** `CropProductionPrediction_Khushal_USC_UCT.pdf`

---

## 📌 1. Project Overview & Objectives
Agriculture is the backbone of the Indian economy, employing over 50% of the workforce. Accurate crop yield and total production forecasting empower policymakers, agritech enterprises, and farmers with data-driven decision support for seed selection, fertilizer scheduling, and food security planning.

### Key Objectives:
1. **Multi-Regional Agronomic Modeling:** Cover 15 major Indian agricultural states across Kharif, Rabi, and Zaid seasons.
2. **Exogenous Soil & Climate Modeling:** Account for rainfall, fertilizer intensity, soil classifications, and historical technology growth.
3. **Scale-Invariant Regression:** Implement Log-Transformed Regression pipelines to address high variance between cereal crops and cash crops (e.g., Sugarcane vs Gram).
4. **Decision Support & Scenario Simulation:** Provide instant yield & tonnage predictions for custom farmer inputs.
"""))

    cells.append(nbf.v4.new_code_cell("""import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
%matplotlib inline
"""))

    cells.append(nbf.v4.new_markdown_cell("""## 📊 2. Dataset Loading & Inspection"""))
    cells.append(nbf.v4.new_code_cell("""df_crop = pd.read_csv('crop_production_india.csv')
print(f"Dataset Dimensions: {df_crop.shape}")
df_crop.head()
"""))

    cells.append(nbf.v4.new_code_cell("""df_crop.info()
print("\\nSummary Statistics:")
df_crop.describe()
"""))

    cells.append(nbf.v4.new_markdown_cell("""## 🌾 3. Exploratory Data Analysis (EDA)"""))
    cells.append(nbf.v4.new_code_cell("""# State-wise Total Production (Million Tonnes)
plt.figure(figsize=(12, 5))
state_prod = df_crop.groupby('State_Name')['Production_Tonnes'].sum().sort_values(ascending=False) / 1e6
sns.barplot(x=state_prod.values, y=state_prod.index, hue=state_prod.index, palette='crest', legend=False)
plt.title('Total Crop Production by State (Million Tonnes)', fontweight='bold')
plt.xlabel('Production (Million Tonnes)')
plt.show()
"""))

    cells.append(nbf.v4.new_code_cell("""# Average Yield Across Indian Crops (Tonnes / Hectare)
plt.figure(figsize=(12, 4))
non_sugar = df_crop[df_crop['Crop'] != 'Sugarcane']
crop_yields = non_sugar.groupby('Crop')['Yield_Tonnes_per_Ha'].mean().sort_values(ascending=False)
sns.barplot(x=crop_yields.index, y=crop_yields.values, hue=crop_yields.index, palette='viridis', legend=False)
plt.title('Average Yield by Crop (Tonnes / Ha)', fontweight='bold')
plt.ylabel('Yield (Tonnes/Ha)')
plt.xticks(rotation=35)
plt.show()
"""))

    cells.append(nbf.v4.new_markdown_cell("""## 🤖 4. Model Training & Comparison"""))
    cells.append(nbf.v4.new_code_cell("""df_model = df_crop.copy()
df_model['Log_Production'] = np.log1p(df_model['Production_Tonnes'])
df_model['Log_Area'] = np.log1p(df_model['Area_Hectares'])

categorical_features = ['State_Name', 'Season', 'Crop', 'Soil_Type']
numerical_features = ['Log_Area', 'Crop_Year', 'Annual_Rainfall_mm', 'Fertilizer_kg_per_ha', 'Pesticide_kg_per_ha']

X = df_model[categorical_features + numerical_features]
y = df_model['Log_Production']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features),
        ('num', StandardScaler(), numerical_features)
    ]
)

models = {
    'Linear Regression': LinearRegression(),
    'Ridge Regression': Ridge(alpha=1.0),
    'Random Forest Regressor': RandomForestRegressor(n_estimators=100, max_depth=16, random_state=42, n_jobs=-1),
    'Gradient Boosting Regressor': GradientBoostingRegressor(n_estimators=120, max_depth=7, learning_rate=0.08, random_state=42)
}

res_list = []
for name, model in models.items():
    pipe = Pipeline([('prep', preprocessor), ('reg', model)])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    res_list.append({'Model': name, 'MAE (Log)': round(mae, 4), 'RMSE (Log)': round(rmse, 4), 'R2 Score': round(r2, 4)})

pd.DataFrame(res_list)
"""))

    cells.append(nbf.v4.new_markdown_cell("""## 🚜 5. Farmer Decision Support & Scenario Predictions"""))
    cells.append(nbf.v4.new_code_cell("""# Example Scenario: Predicting Wheat Yield in Punjab
sample_input = pd.DataFrame([{
    'State_Name': 'Punjab', 'Season': 'Rabi', 'Crop': 'Wheat', 'Soil_Type': 'Alluvial',
    'Log_Area': np.log1p(15000.0), 'Crop_Year': 2024, 'Annual_Rainfall_mm': 520.0,
    'Fertilizer_kg_per_ha': 165.0, 'Pesticide_kg_per_ha': 0.65
}])

# Using Gradient Boosting
best_pipe = Pipeline([('prep', preprocessor), ('reg', GradientBoostingRegressor(n_estimators=120, max_depth=7, learning_rate=0.08, random_state=42))])
best_pipe.fit(X_train, y_train)

pred_log_prod = best_pipe.predict(sample_input)[0]
pred_tonnes = np.expm1(pred_log_prod)
print(f"Predicted Total Production: {pred_tonnes:,.1f} Tonnes")
print(f"Estimated Yield: {pred_tonnes / 15000.0:.2f} Tonnes / Hectare")
"""))

    nb['cells'] = cells
    with open(os.path.join(UP_DIR, 'CropProductionPrediction.ipynb'), 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
    print("[SUCCESS] Created CropProductionPrediction.ipynb")


if __name__ == '__main__':
    build_traffic_notebook()
    build_crop_notebook()
