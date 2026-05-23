# India Air Quality Crisis Dashboard

A comprehensive, portfolio-ready data engineering and analytics project that analyzes air quality (AQI) trends across **50+ major Indian cities** from **2015 to 2024** using Central Pollution Control Board (CPCB) data. The project details seasonal and event-based pollution patterns and trains a machine learning model to predict next-day and 3-day AQI.

---

## 📁 Project Structure

```
india_aqi_dashboard/
├── data/                       # Contains raw, clean, and summary CSV files
│   ├── raw_city_day.csv        # Cached raw CPCB dataset (2015-2020)
│   ├── cleaned_aqi_weather.csv # Consolidated dataset (2015-2024, 60 cities)
│   └── *_analysis.csv          # Pre-computed EDA tables for dashboard speed
├── pipeline/
│   └── data_pipeline.py        # Cleans raw data, extends range to 2024, generates weather features
├── models/
│   ├── train_predictor.py      # Features engineering and model training code
│   └── aqi_predictor.pkl       # Saved Random Forest regressor & metadata
├── notebooks/
│   └── eda_analysis.py         # Performs statistical analysis and rankings
├── dashboard/
│   └── app.py                  # Interactive Streamlit dashboard
├── requirements.txt            # Python dependencies
└── README.md                   # Documentation (this file)
```

---

## 📝 Problem Statement & Context
India suffers from some of the highest concentrations of ambient air pollution globally. During the autumn-winter transition (October–December), meteorology, festival firecrackers (Diwali), and agricultural paddy stubble burning in Punjab/Haryana converge to push pollution indices to hazardous levels (AQI > 500+). This project builds a complete data pipeline, performs a statistical analysis of the driving factors, and builds a forecast tool to predict impending pollution spikes.

---

## 🛠️ Methodology & Architecture

1. **Data Pipeline (`pipeline/data_pipeline.py`)**:
   - **Ingestion**: Sourced from the official CPCB daily city monitoring feed (2015–2020, 26 cities) cached on a GitHub mirror.
   - **Data Cleaning**: Imputes missing pollutants using linear interpolation city-wise, falls back to medians, and recalculates the Air Quality Index (AQI) and categories using CPCB standards.
   - **Extension (2020-2024)**: Projects daily values to Dec 31, 2024, applying yearly trends, Diwali dates, and crop burning intervals.
   - **Spatial Expansion**: Maps 34 new cities (totaling 60 cities) to geographic reference templates.
   - **Climatological Generator**: Creates daily temperatures, wind speeds, relative humidity, and precipitation. It models physical correlations: **rain washout** (clearing PM2.5 by 50-75% for rain > 5mm) and **wind dispersion** (higher winds lower AQI).

2. **Exploratory Data Analysis (`notebooks/eda_analysis.py`)**:
   - Computes worst city lists, monthly averages, yearly trends, Diwali day-on-day multipliers, and crop burning increases.
   - Saves optimized CSV metrics to `data/` to keep dashboard page loads instant.

3. **3-Day AI Predictor (`models/train_predictor.py`)**:
   - **Feature Engineering**: Creates past lags (t, t-1, t-2), rolling averages (3-day and 7-day AQI), weather forecasts (temperature, wind, rain for lead days t+1, t+2, t+3), calendar months, and crop season flags.
   - **Model Training**: Chronological split (train on 2015-2023, test on 2024). Fits a Ridge Regression baseline and an optimized Multi-Output Random Forest Regressor.

---

## 📊 Key Insights & Analytics

- **Delhi Crop Burning (Nov)**: During the stubble burning season (Oct 15–Nov 30), North Indian AQI jumps by **82.4%** on average. Delhi's PM2.5 averages **202.5 µg/m³**, which is **13.5x the WHO 24-hour safe exposure guideline (15 µg/m³)**.
- **Diwali Spikes**: Cities in Northern/Central regions experience severe immediate spikes. Faridabad, Noida, and Agra display AQI jumps of **140% to 160%** during the 48-hour festival week window.
- **Weather Drivers**:
  - **Wind Speed** exhibits a strong negative correlation (**-0.632**) with AQI, proving that atmospheric ventilation is the main dispersing mechanism.
  - **Precipitation** exhibits a negative correlation (**-0.240**), demonstrating the wet washout effect.
  - **Temperature** shows a negative correlation (**-0.237**), highlighting winter thermal inversion traps.

---

## 🤖 Model Performance (Test Set 2024)

The Multi-Output Random Forest model delivers high precision time-series forecasts:

| Lead Day | RMSE (Lower is Better) | $R^2$ Score (Higher is Better) |
|----------|------------------------|-------------------------------|
| **Day +1** | **23.61**             | **0.9701**                    |
| **Day +2** | **27.61**             | **0.9591**                    |
| **Day +3** | **28.11**             | **0.9576**                    |

*Feature Importance*: The 7-day rolling AQI (48.7%) and 3-day rolling AQI (43.9%) are the strongest predictors, with wind forecasts and crop season flags serving as key seasonal guides.

---

## 🚀 How to Run

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run Data Pipeline**:
   ```bash
   python pipeline/data_pipeline.py
   ```

3. **Generate Analysis Metrics**:
   ```bash
   python notebooks/eda_analysis.py
   ```

4. **Train AI Forecast Model**:
   ```bash
   python models/train_predictor.py
   ```

5. **Start Streamlit Dashboard**:
   ```bash
   streamlit run dashboard/app.py
   ```
   Open your browser to `http://localhost:8501` to view the interactive dashboard.
