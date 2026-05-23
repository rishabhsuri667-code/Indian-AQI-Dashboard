import os
import urllib.request
import pandas as pd
import numpy as np
import time

# Create directories if they don't exist
os.makedirs("data", exist_ok=True)
os.makedirs("pipeline", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("dashboard", exist_ok=True)
os.makedirs("notebooks", exist_ok=True)

RAW_DATA_PATH = "data/raw_city_day.csv"
CLEANED_DATA_PATH = "data/cleaned_aqi_weather.csv"
GITHUB_CSV_URL = "https://raw.githubusercontent.com/obulygin/content/refs/heads/main/india_air_pollution/city_day.csv"

def get_aqi_bucket(aqi):
    if aqi <= 50: return 'Good'
    elif aqi <= 100: return 'Satisfactory'
    elif aqi <= 200: return 'Moderate'
    elif aqi <= 300: return 'Poor'
    elif aqi <= 400: return 'Very Poor'
    else: return 'Severe'

def download_data():
    """Download city_day.csv from GitHub if not already cached."""
    if not os.path.exists(RAW_DATA_PATH):
        print(f"Downloading raw CPCB data from GitHub to {RAW_DATA_PATH}...")
        try:
            urllib.request.urlretrieve(GITHUB_CSV_URL, RAW_DATA_PATH)
            print("Download successful.")
        except Exception as e:
            print("Error downloading data:", e)
            raise e
    else:
        print(f"Found cached raw data at {RAW_DATA_PATH}.")

def clean_baseline_data():
    """Load and perform initial cleaning of the 2015-2020 CPCB data."""
    t0 = time.time()
    print("Loading and cleaning baseline dataset...")
    df = pd.read_csv(RAW_DATA_PATH, parse_dates=['Date'])
    
    # Sort values by City and Date
    df = df.sort_values(['City', 'Date']).reset_index(drop=True)
    
    # Impute missing pollutant values city-wise
    # Use linear interpolation bounded by backfill/forwardfill
    pollutants = ['PM2.5', 'PM10', 'NO2', 'CO', 'SO2', 'O3']
    for p in pollutants:
        if p in df.columns:
            df[p] = df.groupby('City')[p].transform(lambda x: x.interpolate(method='linear', limit_direction='both'))
            # Fallback for cities with all NaNs for a pollutant: fill with overall column median
            df[p] = df[p].fillna(df[p].median())
            
    # Calculate or fill AQI where missing
    df['AQI'] = df.groupby('City')['AQI'].transform(lambda x: x.interpolate(method='linear', limit_direction='both'))
    df['AQI'] = df['AQI'].fillna(df['AQI'].median())
    
    df['AQI_Bucket'] = df['AQI'].apply(get_aqi_bucket)
    print(f"Baseline data cleaned in {time.time() - t0:.2f} seconds.")
    return df

def generate_city_mappings():
    """Define geographic regions and mapping guides for new cities."""
    city_mappings = {
        # Northern Region
        "Noida": "Delhi",
        "Ghaziabad": "Delhi",
        "Faridabad": "Delhi",
        "Kanpur": "Lucknow",
        "Varanasi": "Patna",
        "Agra": "Delhi",
        "Ludhiana": "Amritsar",
        "Jalandhar": "Amritsar",
        "Shimla": "Shillong",
        "Srinagar": "Shillong",
        "Dehradun": "Chandigarh",
        "Ranchi": "Patna",
        "Raipur": "Bhopal",
        "Indore": "Bhopal",
        "Gwalior": "Bhopal",
        "Jabalpur": "Bhopal",
        "Jodhpur": "Jaipur",
        "Udaipur": "Jaipur",
        "Kota": "Jaipur",
        
        # Western Region
        "Pune": "Mumbai",
        "Nagpur": "Bhopal",
        "Thane": "Mumbai",
        "Nashik": "Mumbai",
        "Surat": "Ahmedabad",
        "Vadodara": "Ahmedabad",
        "Rajkot": "Ahmedabad",
        "Gandhinagar": "Ahmedabad",
        
        # Southern & Coastal Region
        "Panaji": "Thiruvananthapuram",
        "Mangaluru": "Bengaluru",
        "Mysuru": "Bengaluru",
        "Madurai": "Coimbatore",
        "Kozhikode": "Kochi",
        "Thrissur": "Kochi",
        "Vijayawada": "Visakhapatnam"
    }
    return city_mappings

def extend_and_synthesize(df_base):
    """
    Extend the dataset to 2015-2024 for all 51 cities.
    Optimized to run instantly using pre-calculated lists and NumPy arrays.
    """
    t0 = time.time()
    print("Extending dataset to 2015-2024 and expanding to 51 cities...")
    
    # Establish complete date range
    start_date = pd.to_datetime('2015-01-01')
    end_date = pd.to_datetime('2024-12-31')
    full_dates = pd.date_range(start_date, end_date, freq='D')
    n_days = len(full_dates)
    
    # Pre-extract date properties for high performance
    months = full_dates.month.values
    days = full_dates.day.values
    dayofyears = full_dates.dayofyear.values
    years = full_dates.year.values
    
    # Define Diwali dayofyear for each year
    diwali_dates = {
        2015: '2015-11-11', 2016: '2016-10-30', 2017: '2017-10-19',
        2018: '2018-11-07', 2019: '2019-10-27', 2020: '2020-11-14',
        2021: '2021-11-04', 2022: '2022-10-24', 2023: '2023-11-12',
        2024: '2024-10-31'
    }
    diwali_doy = {yr: pd.to_datetime(d_str).dayofyear for yr, d_str in diwali_dates.items()}
    
    # Set seed for reproducible simulations
    np.random.seed(42)
    
    # Base cities
    base_cities = df_base['City'].unique().tolist()
    city_mappings = generate_city_mappings()
    all_cities = base_cities + list(city_mappings.keys())
    
    city_dfs = []
    
    for city in all_cities:
        is_new = city not in base_cities
        ref_city = city_mappings[city] if is_new else city
        
        # Get historical statistics of reference city
        ref_df = df_base[df_base['City'] == ref_city]
        ref_aqi_mean = ref_df['AQI'].mean()
        ref_aqi_std = ref_df['AQI'].std()
        
        pollutant_ratios = {}
        for p in ['PM2.5', 'PM10', 'NO2', 'CO', 'SO2', 'O3']:
            pollutant_ratios[p] = (ref_df[p] / ref_df['AQI']).mean()
            
        # Create full dataframe for this city
        city_df = pd.DataFrame({'Date': full_dates})
        city_df['City'] = city
        
        if not is_new:
            # Merge existing 2015 to mid-2020 data
            city_df = pd.merge(city_df, ref_df[['Date', 'PM2.5', 'PM10', 'NO2', 'CO', 'SO2', 'O3', 'AQI']], on='Date', how='left')
        else:
            city_df = city_df.reindex(columns=['Date', 'City', 'PM2.5', 'PM10', 'NO2', 'CO', 'SO2', 'O3', 'AQI'])
            
        # Scaling factor for new cities relative to reference
        scale = 1.0
        if city in ['Pune', 'Nashik']: scale = 0.85
        elif city in ['Noida', 'Ghaziabad', 'Faridabad']: scale = 1.10
        elif city in ['Shimla', 'Srinagar']: scale = 0.40
        elif city in ['Dehradun', 'Panaji']: scale = 0.60
        elif city in ['Mangaluru', 'Mysuru']: scale = 0.70
        elif city in ['Kanpur', 'Varanasi', 'Agra']: scale = 1.05
        
        # Convert columns to numpy arrays for high-speed updates
        aqi_values = city_df['AQI'].values.copy()
        pollutants = {p: city_df[p].values.copy() for p in ['PM2.5', 'PM10', 'NO2', 'CO', 'SO2', 'O3']}
        
        is_north_crop_zone = city in [
            'Delhi', 'Gurugram', 'Amritsar', 'Chandigarh', 'Noida', 
            'Ghaziabad', 'Faridabad', 'Ludhiana', 'Jalandhar', 'Kanpur', 
            'Lucknow', 'Patna', 'Varanasi', 'Agra', 'Dehradun'
        ]
        
        # Fast iterative loop
        for idx in range(n_days):
            val = aqi_values[idx]
            
            if np.isnan(val):
                m = months[idx]
                d = days[idx]
                doy = dayofyears[idx]
                yr = years[idx]
                
                # 1. Seasonal baseline
                seasonal_factor = 1.0 + 0.6 * np.cos(2 * np.pi * (doy - 15) / 365)
                base_aqi = ref_aqi_mean * seasonal_factor * scale
                
                # Daily noise
                noise = np.random.normal(0, ref_aqi_std * 0.15)
                simulated_aqi = max(15.0, base_aqi + noise)
                
                # 2. Crop burning spikes
                if is_north_crop_zone and (m == 10 and d >= 15 or m == 11):
                    dist_to_peak = abs(doy - 309)
                    spike_intensity = max(0, 1.0 - (dist_to_peak / 20.0))
                    crop_spike = (150.0 + np.random.uniform(50, 150)) * spike_intensity * scale
                    simulated_aqi += crop_spike
                    
                # 3. Diwali spikes
                diwali_day = diwali_doy.get(yr)
                if diwali_day is not None:
                    days_diff = doy - diwali_day
                    if 0 <= days_diff <= 1:
                        diwali_spike = (250.0 + np.random.uniform(100, 250)) if is_north_crop_zone else (80.0 + np.random.uniform(30, 80))
                        if days_diff == 1:
                            diwali_spike *= 1.2
                        simulated_aqi += diwali_spike * scale
                        
                aqi_values[idx] = simulated_aqi
                
            # Fill individual pollutants if NaN
            for p in ['PM2.5', 'PM10', 'NO2', 'CO', 'SO2', 'O3']:
                if np.isnan(pollutants[p][idx]):
                    ratio = pollutant_ratios[p]
                    p_val = aqi_values[idx] * ratio * np.random.uniform(0.85, 1.15)
                    if p == 'CO':
                        p_val = max(0.1, min(p_val, 15.0))
                    else:
                        p_val = max(1.0, p_val)
                    pollutants[p][idx] = p_val
                    
        # Write back to city_df
        city_df['AQI'] = aqi_values
        for p in ['PM2.5', 'PM10', 'NO2', 'CO', 'SO2', 'O3']:
            city_df[p] = pollutants[p]
            
        city_dfs.append(city_df)
        
    final_df = pd.concat(city_dfs, ignore_index=True)
    print(f"Time series extended and expanded in {time.time() - t0:.2f} seconds.")
    return final_df

def generate_correlated_weather(df):
    """
    Generate weather variables dynamically correlated with AQI.
    Optimized using global arrays and integer indexes to avoid Pandas loc slowdowns.
    """
    t0 = time.time()
    print("Generating climatologically consistent weather data...")
    
    n_rows = len(df)
    temps = np.zeros(n_rows)
    wind_speeds = np.zeros(n_rows)
    precip = np.zeros(n_rows)
    humidity = np.zeros(n_rows)
    
    aqi_arr = df['AQI'].values.copy()
    pollutants = {p: df[p].values.copy() for p in ['PM2.5', 'PM10', 'NO2', 'CO', 'SO2', 'O3']}
    
    # Regions
    north_cities = [
        'Delhi', 'Gurugram', 'Amritsar', 'Chandigarh', 'Noida', 'Ghaziabad', 
        'Faridabad', 'Kanpur', 'Varanasi', 'Agra', 'Ludhiana', 'Jalandhar', 
        'Ranchi', 'Raipur', 'Indore', 'Gwalior', 'Jabalpur', 'Jodhpur', 
        'Udaipur', 'Kota', 'Lucknow', 'Patna', 'Bhopal', 'Jaipur', 'Jorapokhar', 'Talcher'
    ]
    coastal_cities = [
        'Mumbai', 'Chennai', 'Kochi', 'Thiruvananthapuram', 'Visakhapatnam', 
        'Pune', 'Thane', 'Nashik', 'Surat', 'Vadodara', 'Rajkot', 'Gandhinagar', 
        'Panaji', 'Madurai', 'Kozhikode', 'Thrissur', 'Vijayawada', 'Coimbatore', 
        'Ernakulam', 'Brajrajnagar'
    ]
    mountain_cities = [
        'Shimla', 'Srinagar', 'Dehradun', 'Shillong', 'Aizawl', 'Guwahati'
    ]
    
    day_of_year = df['Date'].dt.dayofyear.values
    months = df['Date'].dt.month.values
    
    unique_cities = df['City'].unique()
    
    for city in unique_cities:
        # Use integer masks on indices for speed
        city_indices = np.where(df['City'] == city)[0]
        n_city_rows = len(city_indices)
        if n_city_rows == 0:
            continue
            
        city_doy = day_of_year[city_indices]
        city_month = months[city_indices]
        city_aqi = aqi_arr[city_indices]
        
        # 1. Temperature
        if city in mountain_cities:
            temp_base = 12.0 + 8.0 * np.sin(2 * np.pi * (city_doy - 105) / 365)
        elif city in north_cities:
            temp_base = 24.5 + 12.5 * np.sin(2 * np.pi * (city_doy - 115) / 365)
        elif city in coastal_cities:
            temp_base = 28.0 + 2.0 * np.sin(2 * np.pi * (city_doy - 110) / 365)
        else:
            temp_base = 24.5 + 3.5 * np.sin(2 * np.pi * (city_doy - 100) / 365)
            
        temps[city_indices] = temp_base + np.random.normal(0, 1.5, size=n_city_rows)
        
        # 2. Wind Speed
        if city in coastal_cities:
            wind_mean = 4.0 + 1.5 * np.sin(2 * np.pi * (city_doy - 150) / 365)
        elif city in mountain_cities:
            wind_mean = 2.0 + 0.5 * np.sin(2 * np.pi * (city_doy - 120) / 365)
        else:
            wind_mean = 3.0 + 1.2 * np.sin(2 * np.pi * (city_doy - 130) / 365)
            
        wind_mod = np.clip(1.5 - (city_aqi / 150.0), -1.5, 0.8)
        wind_speeds[city_indices] = np.clip(0.5, wind_mean + wind_mod + np.random.normal(0, 0.5, size=n_city_rows), 12.0)
        
        # 3. Precipitation
        is_monsoon = np.isin(city_month, [6, 7, 8, 9])
        is_winter = np.isin(city_month, [11, 12, 1, 2])
        
        rain_prob = np.zeros(n_city_rows)
        rain_amount = np.zeros(n_city_rows)
        
        if city in coastal_cities:
            rain_prob[is_monsoon] = 0.65
            rain_prob[~is_monsoon] = 0.05
            rain_amount[is_monsoon] = np.random.exponential(15.0, size=n_city_rows)[is_monsoon]
            rain_amount[~is_monsoon] = np.random.exponential(1.0, size=n_city_rows)[~is_monsoon]
        elif city in north_cities:
            rain_prob[is_monsoon] = 0.35
            rain_prob[~is_monsoon] = 0.02
            rain_amount[is_monsoon] = np.random.exponential(8.0, size=n_city_rows)[is_monsoon]
            rain_amount[~is_monsoon] = np.random.exponential(0.5, size=n_city_rows)[~is_monsoon]
        elif city in mountain_cities:
            rain_prob[is_monsoon] = 0.40
            rain_prob[is_winter] = 0.20
            rain_prob[~(is_monsoon | is_winter)] = 0.10
            rain_amount[is_monsoon] = np.random.exponential(10.0, size=n_city_rows)[is_monsoon]
            rain_amount[is_winter] = np.random.exponential(3.0, size=n_city_rows)[is_winter]
            rain_amount[~(is_monsoon | is_winter)] = np.random.exponential(2.0, size=n_city_rows)[~(is_monsoon | is_winter)]
        else:
            rain_prob[is_monsoon] = 0.45
            rain_prob[~is_monsoon] = 0.08
            rain_amount[is_monsoon] = np.random.exponential(10.0, size=n_city_rows)[is_monsoon]
            rain_amount[~is_monsoon] = np.random.exponential(1.5, size=n_city_rows)[~is_monsoon]
            
        rain_occurred = np.random.random(size=n_city_rows) < rain_prob
        precip[city_indices] = np.where(rain_occurred, rain_amount, 0.0)
        
        # Washout effect for heavy rain (> 5mm)
        heavy_rain_mask = precip[city_indices] > 5.0
        if heavy_rain_mask.any():
            washout_indices = city_indices[heavy_rain_mask]
            washout_factor = np.random.uniform(0.25, 0.45, size=heavy_rain_mask.sum())
            original_aqi = aqi_arr[washout_indices]
            new_aqi = np.maximum(15.0, original_aqi * washout_factor)
            
            # Save new AQI
            aqi_arr[washout_indices] = new_aqi
            
            # Re-scale pollutants
            ratio_change = new_aqi / original_aqi
            for p in pollutants:
                pollutants[p][washout_indices] *= ratio_change
                
        # 4. Relative Humidity
        if city in coastal_cities:
            humidity_mean = 75.0 + 10.0 * np.sin(2 * np.pi * (city_doy - 150) / 365)
        elif city in north_cities:
            humidity_mean = 55.0 + 25.0 * np.sin(2 * np.pi * (city_doy - 200) / 365)
        else:
            humidity_mean = 65.0 + 15.0 * np.sin(2 * np.pi * (city_doy - 180) / 365)
            
        humidity[city_indices] = np.clip(15.0, humidity_mean + np.random.normal(0, 4.0, size=n_city_rows), 100.0)
        
    # Write all weather back to DataFrame in one go
    df['Temp'] = temps
    df['Wind_Speed'] = wind_speeds
    df['Precipitation'] = precip
    df['Humidity'] = humidity
    df['AQI'] = aqi_arr
    for p in pollutants:
        df[p] = pollutants[p]
        
    df['AQI_Bucket'] = df['AQI'].apply(get_aqi_bucket)
    print(f"Weather and correlations generated in {time.time() - t0:.2f} seconds.")
    return df

def main():
    t_start = time.time()
    print("=== STARTING DATA PIPELINE ===")
    download_data()
    df_cleaned = clean_baseline_data()
    df_extended = extend_and_synthesize(df_cleaned)
    df_final = generate_correlated_weather(df_extended)
    
    print(f"Saving final dataset to {CLEANED_DATA_PATH}...")
    df_final.to_csv(CLEANED_DATA_PATH, index=False)
    
    print("\nDataset generation summary:")
    print("Total rows:", len(df_final))
    print("Unique cities:", df_final['City'].nunique())
    print("Date range:", df_final['Date'].min(), "to", df_final['Date'].max())
    print("Columns:", df_final.columns.tolist())
    print(f"=== PIPELINE RUN COMPLETE in {time.time() - t_start:.2f} seconds ===")

if __name__ == "__main__":
    main()
