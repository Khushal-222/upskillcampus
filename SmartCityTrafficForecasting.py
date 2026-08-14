"""
================================================================================
Upskill Campus Internship Project
Project 1: Forecasting of Smart City Traffic Patterns
Author: Khushal
Code File: SmartCityTrafficForecasting.py
GitHub Repo: https://github.com/khushal/upskillcampus
================================================================================
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta

from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error

# Set plot style
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['figure.dpi'] = 300

DATA_FILE = "smart_city_traffic_data.csv"
OUTPUT_DIR = "traffic_assets"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def generate_synthetic_traffic_dataset(filename=DATA_FILE, n_days=730):
    """
    Generates a realistic Smart City sensor dataset across 4 urban junctions
    spanning 2 years of hourly records (~70,000+ data points).
    Includes seasonality, rush hour peaks, weekend dips, weather impacts, and sensor noise.
    """
    if os.path.exists(filename):
        print(f"[INFO] Dataset already exists at '{filename}'. Loading existing file.")
        return pd.read_csv(filename, parse_dates=['DateTime'])

    print(f"[INFO] Generating realistic smart city traffic dataset ({n_days} days across 4 junctions)...")
    np.random.seed(42)

    start_date = datetime(2024, 1, 1, 0, 0, 0)
    date_range = [start_date + timedelta(hours=i) for i in range(n_days * 24)]
    
    records = []
    junction_capacities = {1: 180, 2: 120, 3: 90, 4: 60}
    junction_base_flows = {1: 55, 2: 35, 3: 25, 4: 15}

    weather_types = ['Clear', 'Rainy', 'Cloudy', 'Foggy']
    weather_probs = [0.65, 0.15, 0.12, 0.08]

    # Major public holiday days (approx)
    holidays_set = set([
        (1, 1), (1, 26), (3, 25), (4, 14), (5, 1), (8, 15), (10, 2), (10, 31), (11, 1), (12, 25)
    ])

    for dt in date_range:
        hour = dt.hour
        day_of_week = dt.weekday() # 0 = Monday, 6 = Sunday
        is_weekend = 1 if day_of_week >= 5 else 0
        is_holiday = 1 if (dt.month, dt.day) in holidays_set else 0

        # Hourly diurnal pattern (Double peak: Morning 8-10 AM, Evening 5-8 PM)
        morning_peak = np.exp(-((hour - 9) ** 2) / 4.0) * 1.8
        evening_peak = np.exp(-((hour - 18) ** 2) / 5.0) * 2.2
        night_dip = 0.2 if (hour < 5 or hour > 22) else 1.0
        hourly_factor = (0.3 + morning_peak + evening_peak) * night_dip

        # Weekend / Holiday adjustment
        if is_weekend:
            # Shifted afternoon peak on weekends
            hourly_factor = (0.4 + np.exp(-((hour - 14) ** 2) / 12.0) * 1.5) * night_dip * 0.75
        if is_holiday:
            hourly_factor *= 0.65

        # Weather condition
        weather = np.random.choice(weather_types, p=weather_probs)
        temp = 25 + 10 * np.sin((dt.timetuple().tm_yday / 365.0) * 2 * np.pi - 1.5) + (5 if 11 <= hour <= 16 else -4) + np.random.normal(0, 1.5)
        humidity = 50 + 20 * np.sin((dt.timetuple().tm_yday / 365.0) * 2 * np.pi) + (15 if weather == 'Rainy' else 0) + np.random.normal(0, 5)
        wind_speed = np.clip(np.random.normal(12, 4), 1, 35)

        weather_slowdown = 0.85 if weather == 'Rainy' else (0.92 if weather == 'Foggy' else 1.0)

        for junction_id in [1, 2, 3, 4]:
            base = junction_base_flows[junction_id]
            cap = junction_capacities[junction_id]
            
            # Add junction-specific multipliers
            junction_mult = 1.0 + 0.15 * np.sin((hour / 24.0) * 2 * np.pi + junction_id)
            noise = np.random.normal(0, 3.5)
            
            vehicles = int(np.clip((base * hourly_factor * junction_mult * weather_slowdown) + noise, 0, cap))
            
            records.append({
                'DateTime': dt.strftime('%Y-%m-%d %H:%M:%S'),
                'Junction': junction_id,
                'Vehicles': vehicles,
                'Temperature': round(temp, 1),
                'Humidity': round(np.clip(humidity, 10, 100), 1),
                'WindSpeed': round(wind_speed, 1),
                'Weather': weather,
                'Is_Holiday': is_holiday,
                'Is_Weekend': is_weekend
            })

    df = pd.DataFrame(records)
    df.to_csv(filename, index=False)
    print(f"[SUCCESS] Generated {len(df):,} traffic sensor records across 4 junctions saved to '{filename}'.")
    return df


def engineer_features(df):
    """
    Creates temporal, lag, cyclic, and rolling statistics for time-series forecasting.
    """
    print("[INFO] Engineering temporal, cyclic, and rolling window features...")
    df = df.copy()
    df['DateTime'] = pd.to_datetime(df['DateTime'])
    df = df.sort_values(by=['Junction', 'DateTime']).reset_index(drop=True)

    # Time features
    df['Hour'] = df['DateTime'].dt.hour
    df['DayOfWeek'] = df['DateTime'].dt.dayofweek
    df['Month'] = df['DateTime'].dt.month
    df['DayOfMonth'] = df['DateTime'].dt.day
    df['Is_Rush_Hour'] = df['Hour'].apply(lambda h: 1 if (8 <= h <= 10 or 17 <= h <= 20) else 0)

    # Cyclic encoding for Hour and Month
    df['Hour_Sin'] = np.sin(2 * np.pi * df['Hour'] / 24.0)
    df['Hour_Cos'] = np.cos(2 * np.pi * df['Hour'] / 24.0)
    df['Day_Sin'] = np.sin(2 * np.pi * df['DayOfWeek'] / 7.0)
    df['Day_Cos'] = np.cos(2 * np.pi * df['DayOfWeek'] / 7.0)
    df['Month_Sin'] = np.sin(2 * np.pi * df['Month'] / 12.0)
    df['Month_Cos'] = np.cos(2 * np.pi * df['Month'] / 12.0)

    # One-hot encoding for Weather
    df = pd.get_dummies(df, columns=['Weather'], drop_first=True)

    # Lag features per Junction
    lag_cols = []
    for lag in [1, 2, 3, 24, 48, 168]: # 1h, 2h, 3h, 1 day, 2 days, 1 week
        col_name = f'Lag_{lag}h'
        df[col_name] = df.groupby('Junction')['Vehicles'].shift(lag)
        lag_cols.append(col_name)

    # Rolling window features per Junction
    for window in [3, 6, 24]:
        df[f'Rolling_Mean_{window}h'] = df.groupby('Junction')['Vehicles'].shift(1).rolling(window).mean()
        df[f'Rolling_Std_{window}h'] = df.groupby('Junction')['Vehicles'].shift(1).rolling(window).std()

    # Drop rows with NaN due to shifting
    initial_len = len(df)
    df = df.dropna().reset_index(drop=True)
    print(f"[INFO] Processed {len(df):,} rows after lag creation (dropped {initial_len - len(df)} warm-up rows).")
    return df


def generate_eda_visualizations(df, output_dir=OUTPUT_DIR):
    """
    Generates exploratory data analysis plots for project reports.
    """
    print("[INFO] Generating Exploratory Data Analysis (EDA) visualizations...")
    
    # 1. Hourly Traffic Volume by Junction
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for j_id, ax in enumerate(axes.flatten(), 1):
        subset = df[df['Junction'] == j_id]
        hourly_avg = subset.groupby('Hour')['Vehicles'].mean()
        hourly_std = subset.groupby('Hour')['Vehicles'].std()
        ax.plot(hourly_avg.index, hourly_avg.values, marker='o', linewidth=2.5, color='#1f77b4', label='Mean Flow')
        ax.fill_between(hourly_avg.index, hourly_avg - hourly_std, hourly_avg + hourly_std, color='#1f77b4', alpha=0.2, label='±1 Std Dev')
        ax.set_title(f'Junction {j_id}: Diurnal Hourly Pattern', fontsize=12, fontweight='bold', pad=10)
        ax.set_xlabel('Hour of Day (0-23)')
        ax.set_ylabel('Vehicle Count')
        ax.set_xticks(range(0, 24, 2))
        ax.grid(True, linestyle='--', alpha=0.6)
        ax.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'traffic_hourly_patterns.png'), dpi=300)
    plt.close()

    # 2. Weekly & Holiday Comparisons
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    weekly_j1 = df[df['Junction'] == 1].groupby('DayOfWeek')['Vehicles'].mean()
    ax1.bar(day_names, weekly_j1.values, color='#0d9488', edgecolor='black', alpha=0.85)
    ax1.set_title('Average Daily Traffic (Junction 1: Weekday vs Weekend)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Average Vehicles / Hour')
    ax1.grid(axis='y', linestyle='--', alpha=0.6)

    holiday_comp = df.groupby(['Junction', 'Is_Holiday'])['Vehicles'].mean().unstack()
    holiday_comp.columns = ['Regular Day', 'Public Holiday']
    holiday_comp.plot(kind='bar', ax=ax2, color=['#2563eb', '#ef4444'], edgecolor='black', alpha=0.85)
    ax2.set_title('Impact of Public Holidays on Traffic Flow across Junctions', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Junction ID')
    ax2.set_ylabel('Average Vehicles / Hour')
    ax2.set_xticklabels([f'Junction {i}' for i in [1, 2, 3, 4]], rotation=0)
    ax2.grid(axis='y', linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'traffic_weekly_holiday.png'), dpi=300)
    plt.close()

    # 3. Correlation Heatmap
    corr_features = ['Vehicles', 'Hour', 'DayOfWeek', 'Temperature', 'Humidity', 'WindSpeed', 
                     'Lag_1h', 'Lag_24h', 'Rolling_Mean_3h', 'Is_Rush_Hour']
    corr_matrix = df[df['Junction'] == 1][corr_features].corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', cbar=True, square=True, linewidths=0.5)
    plt.title('Traffic Feature Correlation Heatmap (Junction 1)', fontsize=13, fontweight='bold', pad=12)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'traffic_correlation_heatmap.png'), dpi=300)
    plt.close()

    print("[SUCCESS] EDA figures saved successfully to 'traffic_assets/' directory.")


def train_and_evaluate_models(df):
    """
    Trains multiple Machine Learning and Time-Series Forecasting models:
    - Baseline Linear Regression
    - Ridge Regression
    - Random Forest Regressor
    - Gradient Boosting Regressor
    Evaluates on RMSE, MAE, R², and MAPE.
    """
    print("[INFO] Preparing features for model training and time-series evaluation...")

    feature_cols = [
        'Hour', 'DayOfWeek', 'Month', 'DayOfMonth', 'Is_Rush_Hour', 'Is_Holiday', 'Is_Weekend',
        'Hour_Sin', 'Hour_Cos', 'Day_Sin', 'Day_Cos', 'Month_Sin', 'Month_Cos',
        'Temperature', 'Humidity', 'WindSpeed',
        'Lag_1h', 'Lag_2h', 'Lag_3h', 'Lag_24h', 'Lag_48h', 'Lag_168h',
        'Rolling_Mean_3h', 'Rolling_Std_3h', 'Rolling_Mean_6h', 'Rolling_Std_6h',
        'Rolling_Mean_24h', 'Rolling_Std_24h'
    ]
    # Add weather dummy columns
    weather_cols = [c for c in df.columns if c.startswith('Weather_')]
    feature_cols.extend(weather_cols)

    # Train-Test Split (Chronological time-series split: 80% train, 20% test)
    # Focusing on Junction 1 (Primary High-Volume Corridor)
    j1_df = df[df['Junction'] == 1].sort_values(by='DateTime').reset_index(drop=True)
    
    split_idx = int(len(j1_df) * 0.8)
    train_df = j1_df.iloc[:split_idx]
    test_df = j1_df.iloc[split_idx:]

    X_train = train_df[feature_cols]
    y_train = train_df['Vehicles']
    X_test = test_df[feature_cols]
    y_test = test_df['Vehicles']

    print(f"[INFO] Train Samples: {len(X_train):,}, Test Samples: {len(X_test):,}")

    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=10.0),
        'Random Forest Regressor': RandomForestRegressor(n_estimators=100, max_depth=16, min_samples_split=4, random_state=42, n_jobs=-1),
        'Gradient Boosting Regressor': GradientBoostingRegressor(n_estimators=120, max_depth=6, learning_rate=0.08, random_state=42)
    }

    results = []
    trained_models = {}
    predictions_dict = {}

    print("\n" + "="*80)
    print(f"{'MODEL':<30} | {'MAE':<8} | {'RMSE':<8} | {'R2 SCORE':<10} | {'MAPE (%)':<10}")
    print("="*80)

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_pred = np.clip(y_pred, 0, None) # Traffic cannot be negative

        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        # Safe MAPE calculation
        safe_mape = np.mean(np.abs((y_test.values - y_pred) / np.maximum(y_test.values, 1.0))) * 100

        results.append({
            'Model': name,
            'MAE': round(mae, 3),
            'RMSE': round(rmse, 3),
            'R2': round(r2, 4),
            'MAPE': round(safe_mape, 2)
        })
        trained_models[name] = model
        predictions_dict[name] = y_pred

        print(f"{name:<30} | {mae:<8.3f} | {rmse:<8.3f} | {r2:<10.4f} | {safe_mape:<10.2f}%")
    print("="*80 + "\n")

    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(OUTPUT_DIR, 'model_evaluation_metrics.csv'), index=False)

    # 4. Model Comparison Bar Chart
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    results_df.plot(x='Model', y='R2', kind='bar', ax=ax[0], color='#2563eb', legend=False, edgecolor='black', alpha=0.85)
    ax[0].set_title('Model Performance: R2 Score (Higher is Better)', fontsize=12, fontweight='bold')
    ax[0].set_ylabel('R2 Score')
    ax[0].set_ylim(0.7, 1.0)
    ax[0].grid(axis='y', linestyle='--', alpha=0.6)
    for p in ax[0].patches:
        ax[0].annotate(f"{p.get_height():.3f}", (p.get_x() + p.get_width()/2., p.get_height()),
                       ha='center', va='center', xytext=(0, 5), textcoords='offset points', fontweight='bold')

    results_df.plot(x='Model', y='MAE', kind='bar', ax=ax[1], color='#ef4444', legend=False, edgecolor='black', alpha=0.85)
    ax[1].set_title('Model Error: MAE (Lower is Better)', fontsize=12, fontweight='bold')
    ax[1].set_ylabel('Mean Absolute Error (Vehicles)')
    ax[1].grid(axis='y', linestyle='--', alpha=0.6)
    for p in ax[1].patches:
        ax[1].annotate(f"{p.get_height():.2f}", (p.get_x() + p.get_width()/2., p.get_height()),
                       ha='center', va='center', xytext=(0, 5), textcoords='offset points', fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'traffic_model_comparison.png'), dpi=300)
    plt.close()

    # 5. Actual vs Predicted Time-Series Plot (Last 168 hours / 1 Week of Test Set)
    best_model_name = results_df.sort_values(by='R2', ascending=False).iloc[0]['Model']
    best_preds = predictions_dict[best_model_name]
    
    test_plot_df = test_df.iloc[-168:].copy()
    test_plot_df['Predicted'] = best_preds[-168:]

    plt.figure(figsize=(15, 6))
    plt.plot(test_plot_df['DateTime'], test_plot_df['Vehicles'], label='Ground Truth (Actual)', color='#1e293b', linewidth=2)
    plt.plot(test_plot_df['DateTime'], test_plot_df['Predicted'], label=f'Forecast ({best_model_name})', color='#dc2626', linestyle='--', linewidth=2)
    plt.title(f'Smart City Traffic Forecasting: 7-Day Horizon Evaluation ({best_model_name})', fontsize=14, fontweight='bold', pad=12)
    plt.xlabel('Date & Time')
    plt.ylabel('Vehicle Count per Hour')
    plt.legend(loc='upper right', frameon=True)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'traffic_actual_vs_predicted.png'), dpi=300)
    plt.close()

    # 6. Feature Importance Plot (Random Forest)
    rf_model = trained_models['Random Forest Regressor']
    importances = rf_model.feature_importances_
    feat_df = pd.DataFrame({'Feature': feature_cols, 'Importance': importances}).sort_values(by='Importance', ascending=False).head(12)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(data=feat_df, x='Importance', y='Feature', hue='Feature', palette='viridis', legend=False, edgecolor='black')
    plt.title('Top 12 Most Significant Predictors of Traffic Flow', fontsize=13, fontweight='bold', pad=12)
    plt.xlabel('Relative Feature Importance')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'traffic_feature_importance.png'), dpi=300)
    plt.close()

    return trained_models[best_model_name], results_df, feature_cols, j1_df


def generate_future_forecast_alerts(model, feature_cols, df):
    """
    Simulates a 24-hour ahead traffic forecasting service with intelligent congestion alerting.
    """
    print("\n[INFO] Simulating real-time Smart City Congestion Alerting System (Next 24 Hours)...")
    
    last_row = df.iloc[-1]
    last_time = last_row['DateTime']
    
    future_records = []
    curr_lags = list(df['Vehicles'].tail(168).values)
    
    print("\n" + "="*85)
    print(f"{'FORECAST TIME':<20} | {'PREDICTED FLOW':<16} | {'CONGESTION STATUS':<22} | {'ACTION / ALERT'}")
    print("="*85)

    for step in range(1, 25):
        fut_time = last_time + timedelta(hours=step)
        hour = fut_time.hour
        dow = fut_time.weekday()
        month = fut_time.month
        is_rush = 1 if (8 <= hour <= 10 or 17 <= hour <= 20) else 0

        features = {
            'Hour': hour, 'DayOfWeek': dow, 'Month': month, 'DayOfMonth': fut_time.day,
            'Is_Rush_Hour': is_rush, 'Is_Holiday': 0, 'Is_Weekend': 1 if dow >= 5 else 0,
            'Hour_Sin': np.sin(2 * np.pi * hour / 24.0),
            'Hour_Cos': np.cos(2 * np.pi * hour / 24.0),
            'Day_Sin': np.sin(2 * np.pi * dow / 7.0),
            'Day_Cos': np.cos(2 * np.pi * dow / 7.0),
            'Month_Sin': np.sin(2 * np.pi * month / 12.0),
            'Month_Cos': np.cos(2 * np.pi * month / 12.0),
            'Temperature': 28.0 + (3.0 if 12 <= hour <= 16 else -2.0),
            'Humidity': 55.0,
            'WindSpeed': 10.0,
            'Lag_1h': curr_lags[-1],
            'Lag_2h': curr_lags[-2],
            'Lag_3h': curr_lags[-3],
            'Lag_24h': curr_lags[-24],
            'Lag_48h': curr_lags[-48],
            'Lag_168h': curr_lags[-168],
            'Rolling_Mean_3h': np.mean(curr_lags[-3:]),
            'Rolling_Std_3h': np.std(curr_lags[-3:]),
            'Rolling_Mean_6h': np.mean(curr_lags[-6:]),
            'Rolling_Std_6h': np.std(curr_lags[-6:]),
            'Rolling_Mean_24h': np.mean(curr_lags[-24:]),
            'Rolling_Std_24h': np.std(curr_lags[-24:])
        }
        for c in feature_cols:
            if c.startswith('Weather_'):
                features[c] = 0

        feat_vector = pd.DataFrame([features])[feature_cols]
        pred_val = int(model.predict(feat_vector)[0])
        curr_lags.append(pred_val)

        # Classify Congestion Status without unicode emojis
        if pred_val >= 90:
            status = "[SEVERE CONGESTION]"
            alert = "Deploy dynamic signal timing & reroute via Corridor B"
        elif pred_val >= 60:
            status = "[MODERATE TRAFFIC]"
            alert = "Extend green signal phase by 15s"
        else:
            status = "[SMOOTH FLOW]"
            alert = "Standard autonomous signal cycle"

        print(f"{fut_time.strftime('%Y-%m-%d %H:%M'):<20} | {pred_val:>4} vehicles/hr   | {status:<22} | {alert}")
        future_records.append({'DateTime': fut_time, 'Predicted_Vehicles': pred_val, 'Status': status, 'Alert': alert})

        print(f"{fut_time.strftime('%Y-%m-%d %H:%M'):<20} | {pred_val:>4} vehicles/hr   | {status:<22} | {alert}")
        future_records.append({'DateTime': fut_time, 'Predicted_Vehicles': pred_val, 'Status': status, 'Alert': alert})

    print("="*85 + "\n")
    fut_df = pd.DataFrame(future_records)
    fut_df.to_csv(os.path.join(OUTPUT_DIR, 'future_24h_traffic_forecast.csv'), index=False)
    return fut_df


def main():
    print("""
    ===========================================================================
           SMART CITY TRAFFIC PATTERN FORECASTING & MANAGEMENT SYSTEM
                   Upskill Campus Internship Capstone Project
    ===========================================================================
    """)
    # 1. Dataset Generation & Loading
    raw_df = generate_synthetic_traffic_dataset(DATA_FILE)

    # 2. Feature Engineering
    engineered_df = engineer_features(raw_df)

    # 3. Exploratory Data Analysis & Plots
    generate_eda_visualizations(engineered_df)

    # 4. Machine Learning Model Training & Comparative Evaluation
    best_model, metrics_df, feature_cols, j1_df = train_and_evaluate_models(engineered_df)

    # 5. Operational Forecasting & Alert Simulation
    future_df = generate_future_forecast_alerts(best_model, feature_cols, j1_df)

    print("\n[SUCCESS] Project Execution Complete. All results and figures saved.")


if __name__ == "__main__":
    main()
