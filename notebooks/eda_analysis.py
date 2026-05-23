import os
import pandas as pd
import numpy as np
import time

CLEANED_DATA_PATH = "data/cleaned_aqi_weather.csv"

def run_eda():
    print("=== STARTING EXPLORATORY DATA ANALYSIS ===")
    t0 = time.time()
    
    if not os.path.exists(CLEANED_DATA_PATH):
        raise FileNotFoundError(f"Cleaned dataset not found at {CLEANED_DATA_PATH}. Run data_pipeline.py first.")
        
    df = pd.read_csv(CLEANED_DATA_PATH, parse_dates=['Date'])
    
    # 1. City-wise Rankings
    print("\n1. Calculating City-wise rankings...")
    city_rankings = df.groupby('City')['AQI'].agg(['mean', 'median', 'max', 'std']).reset_index()
    city_rankings = city_rankings.rename(columns={
        'mean': 'Avg_AQI',
        'median': 'Median_AQI',
        'max': 'Max_AQI',
        'std': 'Std_AQI'
    }).sort_values('Avg_AQI', ascending=False).reset_index(drop=True)
    city_rankings.to_csv("data/city_rankings.csv", index=False)
    
    print("\nTop 5 Most Polluted Cities (Average AQI):")
    print(city_rankings.head(5).to_string(index=False))
    
    print("\nTop 5 Cleanest Cities (Average AQI):")
    print(city_rankings.tail(5).to_string(index=False))
    
    # 2. Yearly Trends
    print("\n2. Calculating Yearly Trends...")
    df['Year'] = df['Date'].dt.year
    yearly_trends = df.groupby(['City', 'Year'])['AQI'].mean().reset_index()
    yearly_trends.to_csv("data/yearly_trends.csv", index=False)
    
    # Regional summary for Delhi vs Mumbai vs Bengaluru vs Shillong
    regional_keys = ['Delhi', 'Mumbai', 'Bengaluru', 'Shillong']
    print("\nYearly Average AQI for Key Cities:")
    key_yearly = yearly_trends[yearly_trends['City'].isin(regional_keys)].pivot(index='City', columns='Year', values='AQI')
    print(key_yearly.to_string())
    
    # 3. Worst Months
    print("\n3. Calculating Worst Months...")
    df['Month'] = df['Date'].dt.month
    monthly_avg = df.groupby('Month')['AQI'].mean().reset_index()
    monthly_avg.to_csv("data/monthly_averages.csv", index=False)
    print("\nNational Monthly Average AQI (1=Jan, 12=Dec):")
    print(monthly_avg.to_string(index=False))
    
    # City-specific worst months (Delhi)
    delhi_monthly = df[df['City'] == 'Delhi'].groupby('Month')['AQI'].mean().reset_index()
    print("\nDelhi Monthly Average AQI:")
    print(delhi_monthly.to_string(index=False))
    
    # 4. Diwali Spike Detection
    print("\n4. Performing Diwali Spike Detection...")
    diwali_dates = {
        2015: '2015-11-11', 2016: '2016-10-30', 2017: '2017-10-19',
        2018: '2018-11-07', 2019: '2019-10-27', 2020: '2020-11-14',
        2021: '2021-11-04', 2022: '2022-10-24', 2023: '2023-11-12',
        2024: '2024-10-31'
    }
    
    diwali_rows = []
    non_diwali_rows = []
    
    for year, d_str in diwali_dates.items():
        diwali_dt = pd.to_datetime(d_str)
        # Diwali Window: Diwali Day and day after
        d_window = pd.date_range(diwali_dt, diwali_dt + pd.Timedelta(days=1))
        
        # Compare with October-November dates outside this window
        oct_nov = df[(df['Date'].dt.year == year) & (df['Date'].dt.month.isin([10, 11]))]
        
        diwali_data = oct_nov[oct_nov['Date'].isin(d_window)]
        non_diwali_data = oct_nov[~oct_nov['Date'].isin(d_window)]
        
        diwali_rows.append(diwali_data)
        non_diwali_rows.append(non_diwali_data)
        
    diwali_df = pd.concat(diwali_rows)
    non_diwali_df = pd.concat(non_diwali_rows)
    
    diwali_city_avg = diwali_df.groupby('City')['AQI'].mean().reset_index().rename(columns={'AQI': 'Diwali_AQI'})
    normal_city_avg = non_diwali_df.groupby('City')['AQI'].mean().reset_index().rename(columns={'AQI': 'Normal_AQI'})
    
    diwali_comparison = pd.merge(diwali_city_avg, normal_city_avg, on='City')
    diwali_comparison['Spike_AQI'] = diwali_comparison['Diwali_AQI'] - diwali_comparison['Normal_AQI']
    diwali_comparison['Spike_Percent'] = (diwali_comparison['Spike_AQI'] / diwali_comparison['Normal_AQI']) * 100
    diwali_comparison = diwali_comparison.sort_values('Spike_AQI', ascending=False).reset_index(drop=True)
    
    diwali_comparison.to_csv("data/diwali_analysis.csv", index=False)
    print("\nDiwali Spike Comparison (Top 5 Cities with Highest absolute increase):")
    print(diwali_comparison.head(5).to_string(index=False))
    
    # 5. Crop Burning Season Correlation (Punjab/Haryana fire count correlation)
    print("\n5. Analyzing Crop Burning Season Impact...")
    # October 15 to November 30
    df['Is_Crop_Burning_Period'] = np.where(
        (df['Month'] == 10) & (df['Date'].dt.day >= 15) | (df['Month'] == 11),
        True,
        False
    )
    
    # North vs South Cities
    north_cities = ['Delhi', 'Gurugram', 'Amritsar', 'Noida', 'Ghaziabad', 'Faridabad', 'Kanpur', 'Lucknow', 'Patna']
    south_cities = ['Bengaluru', 'Chennai', 'Hyderabad', 'Kochi', 'Thiruvananthapuram', 'Coimbatore']
    
    df['Region'] = np.where(df['City'].isin(north_cities), 'North India', 
                            np.where(df['City'].isin(south_cities), 'South India', 'Other'))
    
    crop_impact = df.groupby(['Region', 'Is_Crop_Burning_Period'])['AQI'].mean().unstack().reset_index()
    crop_impact['AQI_Increase'] = crop_impact[True] - crop_impact[False]
    crop_impact['Pct_Increase'] = (crop_impact['AQI_Increase'] / crop_impact[False]) * 100
    crop_impact.to_csv("data/crop_burning_analysis.csv", index=False)
    
    print("\nCrop Burning Season Impact (Oct 15 - Nov 30):")
    print(crop_impact.to_string(index=False))
    
    # Actionable Insight
    delhi_crop_burning = df[(df['City'] == 'Delhi') & (df['Is_Crop_Burning_Period'] == True)]['PM2.5'].mean()
    who_limit_pm25 = 15.0 # WHO 24-hr safe limit is 15 ug/m3
    delhi_times_who = delhi_crop_burning / who_limit_pm25
    print(f"\n[ACTIONABLE INSIGHT] Delhi's PM2.5 averages {delhi_crop_burning:.1f} ug/m3 during the Nov crop burning season, which is {delhi_times_who:.1f}x the WHO 24-hour safe limit ({who_limit_pm25} ug/m3).")
    
    # 6. Weather Correlation Analysis
    print("\n6. Weather Correlation Analysis...")
    weather_vars = ['AQI', 'Temp', 'Wind_Speed', 'Precipitation', 'Humidity']
    correlation_matrix = df[weather_vars].corr()
    correlation_matrix.to_csv("data/weather_correlation.csv")
    print("\nCorrelation Matrix between AQI and Weather Variables:")
    print(correlation_matrix.to_string())
    
    print(f"\n=== EDA COMPLETED in {time.time() - t0:.2f} seconds ===")

if __name__ == "__main__":
    run_eda()
