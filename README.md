# 🚀 Upskill Campus Internship Projects Submission

**Author:** Khushal  
**Organization:** Upskill Campus (USC / UCT)  
**Track:** Machine Learning & Data Science Internship  
**Repository Name:** `upskillcampus`

---

## 📁 Repository Overview & Required Submission Format

In accordance with the Upskill Campus submission guidelines, this repository contains the complete source code, datasets, Jupyter notebooks, visual assets, and formal internship project reports in PDF format for two industry capstone projects:

1. **Project 1: Forecasting of Smart City Traffic Patterns**
2. **Project 2: Prediction of Agriculture Crop Production in India**

---

## 📋 File Naming & Submission Index

| Project Name | Code File (`.py` / `.ipynb`) | Report File (`.pdf`) |
| :--- | :--- | :--- |
| **Forecasting of Smart City Traffic Patterns** | [`SmartCityTrafficForecasting.py`](file:///C:/Users/Khushal/.gemini/antigravity/scratch/upskillcampus/SmartCityTrafficForecasting.py)<br/>[`SmartCityTrafficForecasting.ipynb`](file:///C:/Users/Khushal/.gemini/antigravity/scratch/upskillcampus/SmartCityTrafficForecasting.ipynb) | [`SmartCityTrafficForecasting_Khushal_USC_UCT.pdf`](file:///C:/Users/Khushal/.gemini/antigravity/scratch/upskillcampus/SmartCityTrafficForecasting_Khushal_USC_UCT.pdf) |
| **Prediction of Agriculture Crop Production in India** | [`CropProductionPrediction.py`](file:///C:/Users/Khushal/.gemini/antigravity/scratch/upskillcampus/CropProductionPrediction.py)<br/>[`CropProductionPrediction.ipynb`](file:///C:/Users/Khushal/.gemini/antigravity/scratch/upskillcampus/CropProductionPrediction.ipynb) | [`CropProductionPrediction_Khushal_USC_UCT.pdf`](file:///C:/Users/Khushal/.gemini/antigravity/scratch/upskillcampus/CropProductionPrediction_Khushal_USC_UCT.pdf) |

---

## 🔗 Official GitHub Working Links Format

Replace `<username>` with your GitHub handle when pushing to your GitHub account:

### Project 1: Smart City Traffic Patterns Forecasting
- **Code Link:**  
  `https://github.com/<username>/upskillcampus/blob/main/SmartCityTrafficForecasting.py`
- **Report Link:**  
  `https://github.com/<username>/upskillcampus/blob/main/SmartCityTrafficForecasting_Khushal_USC_UCT.pdf`
- **Jupyter Notebook Link:**  
  `https://github.com/<username>/upskillcampus/blob/main/SmartCityTrafficForecasting.ipynb`

### Project 2: Prediction of Agriculture Crop Production in India
- **Code Link:**  
  `https://github.com/<username>/upskillcampus/blob/main/CropProductionPrediction.py`
- **Report Link:**  
  `https://github.com/<username>/upskillcampus/blob/main/CropProductionPrediction_Khushal_USC_UCT.pdf`
- **Jupyter Notebook Link:**  
  `https://github.com/<username>/upskillcampus/blob/main/CropProductionPrediction.ipynb`

---

## 🚗 Project 1: Forecasting of Smart City Traffic Patterns

### Problem Description
Metropolitan road networks experience dynamic congestion peaks, causing economic losses, increased emissions, and emergency delays. This project develops an intelligent time-series forecasting and congestion alerting system across **4 urban junctions** over 2 years (70,000+ hourly sensor records).

### Features & Methodology
- **Temporal & Cyclic Modeling:** Trigonometric (sine/cosine) encodings for Hour, Day, Month, and Rush Hour flags.
- **Deep Autoregressive Lags:** Historical lags up to 168 hours (1 week) with 3h, 6h, and 24h rolling moving statistics.
- **Exogenous Integration:** Temperature, humidity, wind speed, precipitation, and public holiday adjustments.
- **Machine Learning Models:** Random Forest Regressor, Gradient Tree Boosting, Ridge Regression, and Linear Regression.
- **Real-Time Congestion Alerting:** Automated 24-hour forward forecast classifying traffic into `[SMOOTH FLOW]`, `[MODERATE TRAFFIC]`, and `[SEVERE CONGESTION]` with dynamic signal phase recommendations.

### Model Evaluation Results
| Model Architecture | MAE (Vehicles/hr) | RMSE (Vehicles/hr) | $R^2$ Score | MAPE (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest Regressor** | **2.970** | **3.845** | **0.9879** | **43.19%** |
| **Gradient Boosting Regressor** | **3.023** | **3.901** | **0.9875** | **42.54%** |
| Linear Regression | 4.715 | 6.328 | 0.9672 | 57.03% |
| Ridge Regression | 4.717 | 6.336 | 0.9671 | 56.91% |

---

## 🌾 Project 2: Prediction of Agriculture Crop Production in India

### Problem Description
Accurate pre-harvest crop yield and total production estimation are essential for national food security planning, minimum support price (MSP) budgeting, and farmer risk mitigation. This project develops a unified machine learning regression framework across **15 Indian states**, **12 major crops**, and multiple cropping seasons (Kharif, Rabi, Zaid, Whole Year).

### Features & Methodology
- **Agronomic Pipeline:** Integrates cultivated area (Ha), historical rainfall (mm), NPK fertilizer usage (kg/ha), pesticide usage, soil classifications (Alluvial, Black, Red, Loamy), and technological growth factors across 35,000 historical records.
- **Scale-Invariant Log Transformations:** Mitigates massive biomass variance between high-tonnage crops (Sugarcane) and low-biomass pulse crops (Gram).
- **Machine Learning Models:** Gradient Boosting Regressor, Random Forest, Extra Trees, Decision Trees, Ridge, and Linear Regression.
- **Interactive Farmer Decision Support:** Instant yield (Tonnes/Ha) and gross tonnage predictions for custom agronomic input scenarios.

### Model Evaluation Results
| Model Architecture | MAE (Log Scale) | RMSE (Log Scale) | $R^2$ Score | 5-Fold CV $R^2$ |
| :--- | :---: | :---: | :---: | :---: |
| **Gradient Boosting Regressor** | **0.0803** | **0.1061** | **0.9964** | **0.9892** |
| **Random Forest Regressor** | **0.1075** | **0.1521** | **0.9927** | **0.9817** |
| **Extra Trees Regressor** | **0.1141** | **0.1597** | **0.9919** | **0.9833** |
| Linear Regression | 0.1371 | 0.1936 | 0.9882 | 0.9874 |
| Ridge Regression | 0.1371 | 0.1936 | 0.9882 | 0.9873 |
| Decision Tree Regressor | 0.1562 | 0.2155 | 0.9853 | 0.9656 |

---

## 💻 How to Run Locally

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Project 1 (Traffic Forecasting)
```bash
python SmartCityTrafficForecasting.py
```

### 3. Run Project 2 (Crop Production Prediction)
```bash
python CropProductionPrediction.py
```

### 4. Re-compile PDF Reports
```bash
python build_pdf_reports.py
```

---

## 📦 How to Push to GitHub

1. Create a new public repository on GitHub named `upskillcampus`.
2. Open terminal in this directory (`C:\Users\Khushal\.gemini\antigravity\scratch\upskillcampus`):
```bash
git init
git add .
git commit -m "Complete Upskill Campus Internship Projects: Traffic Forecasting & Crop Production Prediction"
git branch -M main
git remote add origin https://github.com/<your-github-username>/upskillcampus.git
git push -u origin main
```
3. Copy the respective links and submit them in your Upskill Campus portal.
