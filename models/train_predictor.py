import os
import pandas as pd
import numpy as np
import time
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
import joblib

CLEANED_DATA_PATH = "data/cleaned_aqi_weather.csv"
MODEL_PATH = "models/aqi_predictor.pkl"

def load_and_engineer_features():
    print("Loading cleaned dataset and engineering lag/weather features...")
    t0 = time.time()
    df = pd.read_csv(CLEANED_DATA_PATH, parse_dates=['Date'])
    
    # Sort values to guarantee order
    df = df.sort_values(['City', 'Date']).reset_index(drop=True)
    
    # Define North Indian cities for crop burning flag
    north_cities = [
        'Delhi', 'Gurugram', 'Amritsar', 'Chandigarh', 'Noida', 'Ghaziabad', 
        'Faridabad', 'Kanpur', 'Varanasi', 'Agra', 'Ludhiana', 'Jalandhar', 
        'Ranchi', 'Raipur', 'Indore', 'Gwalior', 'Jabalpur', 'Jodhpur', 
        'Udaipur', 'Kota', 'Lucknow', 'Patna', 'Bhopal', 'Jaipur', 'Jorapokhar', 'Talcher'
    ]
    
    # Create empty list to store processed data for each city
    processed_dfs = []
    
    for city, city_df in df.groupby('City'):
        city_df = city_df.copy().sort_values('Date')
        
        # 1. Target variables (lead features)
        city_df['AQI_lead1'] = city_df['AQI'].shift(-1)
        city_df['AQI_lead2'] = city_df['AQI'].shift(-2)
        city_df['AQI_lead3'] = city_df['AQI'].shift(-3)
        
        # 2. Lag features of AQI
        city_df['AQI_lag1'] = city_df['AQI'].shift(0)  # today's AQI (t)
        city_df['AQI_lag2'] = city_df['AQI'].shift(1)  # yesterday's AQI (t-1)
        city_df['AQI_lag3'] = city_df['AQI'].shift(2)  # t-2 AQI
        
        # 3. Rolling averages of AQI
        city_df['AQI_roll3'] = city_df['AQI_lag1'].rolling(3).mean()
        city_df['AQI_roll7'] = city_df['AQI_lag1'].rolling(7).mean()
        
        # 4. Forecast weather features (weather of lead days t+1, t+2, t+3)
        city_df['Temp_f1'] = city_df['Temp'].shift(-1)
        city_df['Temp_f2'] = city_df['Temp'].shift(-2)
        city_df['Temp_f3'] = city_df['Temp'].shift(-3)
        
        city_df['Wind_f1'] = city_df['Wind_Speed'].shift(-1)
        city_df['Wind_f2'] = city_df['Wind_Speed'].shift(-2)
        city_df['Wind_f3'] = city_df['Wind_Speed'].shift(-3)
        
        city_df['Precip_f1'] = city_df['Precipitation'].shift(-1)
        city_df['Precip_f2'] = city_df['Precipitation'].shift(-2)
        city_df['Precip_f3'] = city_df['Precipitation'].shift(-3)
        
        # 5. Temporal features
        city_df['Month'] = city_df['Date'].dt.month
        city_df['DayOfWeek'] = city_df['Date'].dt.dayofweek
        
        # 6. Crop burning season flag (Oct 15 to Nov 30 in North Indian cities)
        is_north = city in north_cities
        day = city_df['Date'].dt.day
        month = city_df['Date'].dt.month
        city_df['Is_Crop_Season'] = np.where(
            is_north & (((month == 10) & (day >= 15)) | (month == 11)), 
            1, 
            0
        )
        
        processed_dfs.append(city_df)
        
    df_engineered = pd.concat(processed_dfs, ignore_index=True)
    
    # Drop rows with NaNs resulting from shifts and rolling window
    df_engineered = df_engineered.dropna().reset_index(drop=True)
    
    print(f"Feature engineering completed in {time.time() - t0:.2f} seconds. Cleaned dataset size: {len(df_engineered)} rows.")
    return df_engineered

def train_and_evaluate(df):
    # Features list
    feature_cols = [
        'AQI_lag1', 'AQI_lag2', 'AQI_lag3', 'AQI_roll3', 'AQI_roll7',
        'Temp_f1', 'Temp_f2', 'Temp_f3',
        'Wind_f1', 'Wind_f2', 'Wind_f3',
        'Precip_f1', 'Precip_f2', 'Precip_f3',
        'Month', 'DayOfWeek', 'Is_Crop_Season'
    ]
    
    target_cols = ['AQI_lead1', 'AQI_lead2', 'AQI_lead3']
    
    # Chronological Split (Train: 2015-2023, Test: 2024)
    # This prevents temporal data leakage
    print("Splitting dataset chronologically...")
    train_idx = df['Date'] < '2024-01-01'
    test_idx = df['Date'] >= '2024-01-01'
    
    X_train = df.loc[train_idx, feature_cols]
    y_train = df.loc[train_idx, target_cols]
    X_test = df.loc[test_idx, feature_cols]
    y_test = df.loc[test_idx, target_cols]
    
    print(f"Training set: {len(X_train)} rows | Test set (2024): {len(X_test)} rows")
    
    # 1. Linear model: Ridge Regression (as baseline)
    print("Training Ridge Regression baseline model...")
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train, y_train)
    ridge_pred = ridge.predict(X_test)
    
    print("\n--- Ridge Baseline Metrics ---")
    for i, col in enumerate(target_cols):
        rmse = np.sqrt(mean_squared_error(y_test[col], ridge_pred[:, i]))
        r2 = r2_score(y_test[col], ridge_pred[:, i])
        print(f"Lead Day {i+1} - RMSE: {rmse:.2f} | R2: {r2:.4f}")
        
    # 2. Random Forest Regressor
    print("\nTraining Random Forest Regressor (n_estimators=50)...")
    t0 = time.time()
    # n_estimators=50 and max_depth=12 to keep training fast while capturing non-linearities
    rf = RandomForestRegressor(n_estimators=50, max_depth=12, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    print(f"Random Forest trained in {time.time() - t0:.2f} seconds.")
    
    print("\n--- Random Forest Metrics (Test Set 2024) ---")
    for i, col in enumerate(target_cols):
        rmse = np.sqrt(mean_squared_error(y_test[col], rf_pred[:, i]))
        r2 = r2_score(y_test[col], rf_pred[:, i])
        print(f"Lead Day {i+1} - RMSE: {rmse:.2f} | R2: {r2:.4f}")
        
    # Save the Random Forest model and metadata
    print(f"\nSaving model details to {MODEL_PATH}...")
    model_data = {
        'model': rf,
        'features': feature_cols,
        'targets': target_cols,
        'ridge_baseline': ridge
    }
    joblib.dump(model_data, MODEL_PATH)
    print("Model saved successfully.")
    
    # Print feature importances
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1]
    print("\nTop 5 Feature Importances (Random Forest):")
    for rank in range(5):
        idx = indices[rank]
        print(f"{rank+1}. {feature_cols[idx]}: {importances[idx]:.4f}")

def main():
    print("=== STARTING MODEL TRAINING ===")
    df_engineered = load_and_engineer_features()
    train_and_evaluate(df_engineered)
    print("=== MODEL TRAINING COMPLETE ===")

if __name__ == "__main__":
    main()
