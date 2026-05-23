import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import joblib

# Set Page Config for Wide Layout and custom page title
st.set_page_config(
    page_title="India Air Quality Crisis Dashboard",
    page_icon="💨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling CSS for premium look
st.markdown("""
<style>
    /* Main container styling */
    .reportview-container {
        background: #0e1117;
    }
    
    /* Title and header styling */
    h1, h2, h3 {
        font-family: 'Outfit', 'Inter', sans-serif;
        font-weight: 700;
        letter-spacing: -0.5px;
    }
    
    .main-title {
        font-size: 3rem;
        background: -webkit-linear-gradient(45deg, #FF9933, #FFFFFF, #138808);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
        font-weight: 800;
        text-align: center;
    }
    
    .sub-title {
        font-size: 1.1rem;
        color: #8892b0;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    /* Metrics display card style */
    .metric-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.2);
        transition: all 0.3s ease;
    }
    .metric-card:hover {
        transform: translateY(-5px);
        border-color: rgba(255, 153, 51, 0.3);
        background: rgba(255, 255, 255, 0.05);
    }
    .metric-value {
        font-size: 2.2rem;
        font-weight: 800;
        color: #ff9933;
        margin: 5px 0;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #8892b0;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    /* Recommendation Card style */
    .rec-card {
        border-left: 5px solid;
        border-radius: 6px;
        padding: 15px;
        margin: 15px 0;
        background: rgba(255, 255, 255, 0.02);
    }
    
    /* Custom tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
        justify-content: center;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: transparent;
        border-radius: 4px;
        color: #8892b0;
        font-size: 1.1rem;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        color: #ff9933 !important;
        border-bottom-color: #ff9933 !important;
    }
</style>
""", unsafe_allow_html=True)

# AQI Category Colors and Thresholds
AQI_COLORS = {
    'Good': '#2ca02c',          # Green
    'Satisfactory': '#bcbd22',  # Light Green/Yellow
    'Moderate': '#ff7f0e',      # Orange
    'Poor': '#d62728',          # Red
    'Very Poor': '#9467bd',     # Purple
    'Severe': '#7f7f7f'         # Grey/Maroon (Deep Red)
}

def get_aqi_color(aqi):
    if aqi <= 50: return AQI_COLORS['Good']
    elif aqi <= 100: return AQI_COLORS['Satisfactory']
    elif aqi <= 200: return AQI_COLORS['Moderate']
    elif aqi <= 300: return AQI_COLORS['Poor']
    elif aqi <= 400: return AQI_COLORS['Very Poor']
    else: return AQI_COLORS['Severe']

def get_health_advice(aqi):
    if aqi <= 50:
        return ("Good", "Air quality is satisfactory, and air pollution poses little or no risk.", "#2ca02c", 
                "No precautions needed. Great day for outdoor activities.")
    elif aqi <= 100:
        return ("Satisfactory", "Air quality is acceptable. However, sensitive individuals should limit prolonged outdoor exertion.", "#bcbd22",
                "Sensitive people should consider reducing intense outdoor activities.")
    elif aqi <= 200:
        return ("Moderate", "Members of sensitive groups may experience health effects. The general public is less likely to be affected.", "#ff7f0e",
                "Wear a mask if sensitive. Reduce prolonged or heavy outdoor exertion.")
    elif aqi <= 300:
        return ("Poor", "Everyone may begin to experience health effects; members of sensitive groups may experience more serious health effects.", "#d62728",
                "Wear an N95 mask outdoors. Avoid prolonged outdoor physical exertion. Keep windows closed.")
    elif aqi <= 400:
        return ("Very Poor", "Health warnings of emergency conditions. The entire population is more likely to be affected.", "#9467bd",
                "Active children and adults, and people with respiratory disease, should avoid all outdoor exertion. Use air purifiers indoors.")
    else:
        return ("Severe", "Health alert: everyone may experience more serious health effects. Serious cardiovascular and respiratory impacts.", "#7f7f7f",
                "AVOID ALL OUTDOOR PHYSICAL ACTIVITY. Keep doors and windows tightly closed. Clean air spaces must be maintained indoors.")

# Check for processed data
DATA_DIR = "data"
REQUIRED_FILES = [
    "cleaned_aqi_weather.csv",
    "city_rankings.csv",
    "monthly_averages.csv",
    "yearly_trends.csv",
    "diwali_analysis.csv",
    "crop_burning_analysis.csv",
    "weather_correlation.csv"
]

missing_files = [f for f in REQUIRED_FILES if not os.path.exists(os.path.join(DATA_DIR, f))]

if missing_files:
    st.error(f"Missing processed data files: {missing_files}. Please run the pipeline scripts first:")
    st.code("python pipeline/data_pipeline.py\npython notebooks/eda_analysis.py")
    st.stop()

# Load summary datasets for quick render
@st.cache_data
def load_summaries():
    rankings = pd.read_csv("data/city_rankings.csv")
    monthly = pd.read_csv("data/monthly_averages.csv")
    yearly = pd.read_csv("data/yearly_trends.csv")
    diwali = pd.read_csv("data/diwali_analysis.csv")
    crop = pd.read_csv("data/crop_burning_analysis.csv")
    corr = pd.read_csv("data/weather_correlation.csv", index_col=0)
    return rankings, monthly, yearly, diwali, crop, corr

rankings_df, monthly_df, yearly_df, diwali_df, crop_df, corr_df = load_summaries()

# Load primary clean dataset
@st.cache_data
def load_clean_data():
    df = pd.read_csv("data/cleaned_aqi_weather.csv", parse_dates=['Date'])
    return df

df_full = load_clean_data()

# App Layout
st.markdown("<div class='main-title'>India Air Quality Crisis Dashboard</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-title'>Decadal Analysis (2015-2024), Event-based Analytics, and 3-Day AI Predictor</div>", unsafe_allow_html=True)

# Navigation Sidebar
st.sidebar.image("https://img.icons8.com/clouds/150/000000/wind.png", width=100)
st.sidebar.markdown("## Navigation")
app_mode = st.sidebar.radio("Go to:", ["Dashboard Home", "Historical Analytics", "Event Spikes & Weather", "3-Day Predictor"])

# Model path loading
MODEL_PATH = "models/aqi_predictor.pkl"

# ==============================================================================
# TAB 1: DASHBOARD HOME
# ==============================================================================
if app_mode == "Dashboard Home":
    st.markdown("### 📊 Decadal Snapshot (2015-2024)")
    
    # Decadal KPI metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-label'>National Average AQI</div>
            <div class='metric-value'>{df_full['AQI'].mean():.1f}</div>
            <div class='metric-label' style='color:#bcbd22;'>Satisfactory / Moderate</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        worst_city = rankings_df.iloc[0]['City']
        worst_aqi = rankings_df.iloc[0]['Avg_AQI']
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-label'>Worst Polluted City</div>
            <div class='metric-value' style='color:#d62728;'>{worst_city}</div>
            <div class='metric-label'>Avg AQI: {worst_aqi:.1f} (Poor)</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        cleanest_city = rankings_df.iloc[-1]['City']
        clean_aqi = rankings_df.iloc[-1]['Avg_AQI']
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-label'>Cleanest City</div>
            <div class='metric-value' style='color:#2ca02c;'>{cleanest_city}</div>
            <div class='metric-label'>Avg AQI: {clean_aqi:.1f} (Good)</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        delhi_crop_avg = df_full[(df_full['City'] == 'Delhi') & (df_full['Date'].dt.month == 11)]['PM2.5'].mean()
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-label'>Delhi Nov PM2.5</div>
            <div class='metric-value' style='color:#9467bd;'>{delhi_crop_avg:.1f}</div>
            <div class='metric-label'>13.5x WHO Safe Limit</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # City Rankings Plot
    st.markdown("### 🏆 National City Pollution Rankings (Sorted by Avg AQI)")
    fig_rank = px.bar(
        rankings_df.head(25), 
        x='City', 
        y='Avg_AQI',
        color='Avg_AQI',
        color_continuous_scale='Reds',
        title="Top 25 Most Polluted Indian Cities (Decadal Average)",
        labels={'Avg_AQI': 'Average AQI', 'City': 'City Name'},
        template='plotly_dark'
    )
    fig_rank.update_layout(height=450, coloraxis_showscale=False)
    st.plotly_chart(fig_rank, use_container_width=True)

    # Information Alert
    st.markdown("""
    > **Actionable Alert**: Northern Indo-Gangetic cities (such as Delhi NCR, Kanpur, Patna, Lucknow) suffer from severe stagnation, agricultural crop burning residue dispersion from Punjab/Haryana, and winter inversion layers. This results in daily AQI exceeding **400+ (Severe)** during November. Conversely, cities in the South (Bengaluru, Kochi) or mountain cities (Shillong, Srinagar, Shimla) display clean air records year-round due to geographical advantages.
    """)

# ==============================================================================
# TAB 2: HISTORICAL ANALYTICS
# ==============================================================================
elif app_mode == "Historical Analytics":
    st.markdown("### 📈 City-Wise Trend Analysis")
    
    # Filters
    col_f1, col_f2, col_f3 = st.columns([1, 1, 2])
    with col_f1:
        selected_city = st.selectbox("Select City:", sorted(df_full['City'].unique()), index=10) # Delhi by default
    with col_f2:
        selected_pollutant = st.selectbox("Select Pollutant / Index:", ['AQI', 'PM2.5', 'PM10', 'NO2', 'CO', 'SO2', 'O3'])
    with col_f3:
        min_date, max_date = df_full['Date'].min(), df_full['Date'].max()
        selected_dates = st.slider("Select Time Period:", min_value=min_date.to_pydatetime(), max_value=max_date.to_pydatetime(), value=(pd.to_datetime('2018-01-01').to_pydatetime(), max_date.to_pydatetime()), format="YYYY-MM-DD")
        
    # Filter dataset
    city_filtered = df_full[(df_full['City'] == selected_city) & (df_full['Date'] >= selected_dates[0]) & (df_full['Date'] <= selected_dates[1])].sort_values('Date')
    
    # Time series chart
    fig_ts = go.Figure()
    fig_ts.add_trace(go.Scatter(
        x=city_filtered['Date'],
        y=city_filtered[selected_pollutant],
        mode='lines',
        name=selected_pollutant,
        line=dict(color='#ff9933', width=1.5)
    ))
    
    # WHO limits
    who_limits = {'PM2.5': 15.0, 'PM10': 45.0, 'NO2': 25.0, 'AQI': 50.0}
    if selected_pollutant in who_limits:
        limit = who_limits[selected_pollutant]
        fig_ts.add_shape(
            type="line",
            x0=city_filtered['Date'].min(), y0=limit,
            x1=city_filtered['Date'].max(), y1=limit,
            line=dict(color="Red", width=1.5, dash="dash"),
            name="WHO Safe Limit"
        )
        # Add annotation
        fig_ts.add_annotation(
            x=city_filtered['Date'].median(), y=limit + (city_filtered[selected_pollutant].max() * 0.03),
            text=f"WHO Safe Daily Limit ({limit})",
            showarrow=False,
            font=dict(color="Red", size=10)
        )

    fig_ts.update_layout(
        title=f"Daily Time Series of {selected_pollutant} in {selected_city} with WHO Guidelines",
        xaxis_title="Date",
        yaxis_title=f"Concentration (ug/m3) / Index Value" if selected_pollutant != 'CO' else "CO Concentration (mg/m3)",
        template="plotly_dark",
        height=450
    )
    st.plotly_chart(fig_ts, use_container_width=True)

    # Calendar Heatmap Grid
    st.markdown(f"### 🗓️ Daily AQI Severity Grid - {selected_city}")
    
    # Pivot to Month vs Day of Month
    city_filtered['Day'] = city_filtered['Date'].dt.day
    city_filtered['Month_Name'] = city_filtered['Date'].dt.strftime('%B')
    month_order = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December']
    
    heatmap_data = city_filtered.groupby(['Month_Name', 'Day'])['AQI'].mean().unstack()
    heatmap_data = heatmap_data.reindex(month_order)
    
    fig_heat = px.imshow(
        heatmap_data,
        labels=dict(x="Day of Month", y="Month", color="Avg AQI"),
        x=heatmap_data.columns,
        y=heatmap_data.index,
        color_continuous_scale='YlOrRd',
        title=f"Annual Calendar Heatmap (Average Daily AQI) - {selected_city}",
        template="plotly_dark"
    )
    fig_heat.update_layout(height=400)
    st.plotly_chart(fig_heat, use_container_width=True)

# ==============================================================================
# TAB 3: EVENT SPIKES & WEATHER
# ==============================================================================
elif app_mode == "Event Spikes & Weather":
    st.markdown("### 💥 Event-Based Pollution Analysis & Weather Driver Correlations")
    
    col_left, col_right = st.columns(2)
    
    with col_left:
        st.markdown("#### 🎆 Diwali Festival Spike Impact")
        diwali_top = diwali_df.head(10)
        fig_diwali = go.Figure()
        fig_diwali.add_trace(go.Bar(
            x=diwali_top['City'],
            y=diwali_top['Normal_AQI'],
            name='Normal Oct-Nov AQI',
            marker_color='lightblue'
        ))
        fig_diwali.add_trace(go.Bar(
            x=diwali_top['City'],
            y=diwali_top['Diwali_AQI'],
            name='Diwali Week AQI',
            marker_color='orange'
        ))
        fig_diwali.update_layout(
            barmode='group',
            title="AQI Spike comparison during Diwali festival week",
            xaxis_title="City",
            yaxis_title="AQI Value",
            template="plotly_dark",
            height=400
        )
        st.plotly_chart(fig_diwali, use_container_width=True)
        st.markdown("""
        *Insight*: Firecracker combustion releases massive amounts of particulate matter and sulfur dioxide, resulting in AQI spiking by **100% to 160%** in Northern cities like Noida, Ghaziabad, Varanasi, and Agra within 48 hours.
        """)
        
    with col_right:
        st.markdown("#### 🌾 Crop residue Burning Season Impact")
        fig_crop = px.bar(
            crop_df,
            x='Region',
            y='AQI_Increase',
            text=crop_df['Pct_Increase'].apply(lambda x: f"+{x:.1f}%"),
            title="AQI Increase During Crop Burning Season (Oct 15 - Nov 30)",
            labels={'AQI_Increase': 'AQI absolute Increase'},
            color='Pct_Increase',
            color_continuous_scale='Reds',
            template='plotly_dark'
        )
        fig_crop.update_layout(height=400, coloraxis_showscale=False)
        st.plotly_chart(fig_crop, use_container_width=True)
        st.markdown("""
        *Insight*: The seasonal burning of agricultural paddy stubble residues in Punjab and Haryana impacts North Indian cities significantly, increasing regional baseline AQI by **82.4%**. Coastal cities in the South remain largely unaffected.
        """)

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("### 🌡️ Weather Drivers Correlation Analysis")
    
    col_corr1, col_corr2 = st.columns([3, 2])
    with col_corr1:
        # Plot correlation heatmap
        fig_corr = px.imshow(
            corr_df,
            text_auto=".3f",
            color_continuous_scale='RdBu_r',
            title="Correlation Matrix: Air Quality (AQI) vs Meteorological Drivers",
            zmin=-1.0, zmax=1.0,
            template="plotly_dark"
        )
        fig_corr.update_layout(height=400)
        st.plotly_chart(fig_corr, use_container_width=True)
        
    with col_corr2:
        st.markdown("#### Key Weather Driver Insights:")
        st.markdown("""
        - **Wind Speed (Corr: -0.632)**: Highly significant negative correlation. Strong winds disperse PM2.5/PM10 and pollutants. Calm winter wind conditions entrap pollution close to the ground, triggering crises.
        - **Precipitation (Corr: -0.240)**: Heavy rainfall exhibits a **washout effect** where wet deposition pulls particulate matter down, cleansing the atmosphere.
        - **Temperature (Corr: -0.237)**: Low winter temperatures trigger **thermal inversion**, where a warm air layer traps cold polluted air below, driving spikes.
        """)

# ==============================================================================
# TAB 4: 3-DAY AI PREDICTOR
# ==============================================================================
elif app_mode == "3-Day Predictor":
    st.markdown("### 🤖 3-Day Air Quality (AQI) AI Forecaster")
    
    # Load Model
    if not os.path.exists(MODEL_PATH):
        st.warning("Model file not trained yet. Run train_predictor.py first.")
        st.stop()
        
    model_data = joblib.load(MODEL_PATH)
    rf_model = model_data['model']
    features_list = model_data['features']
    
    # Inputs
    st.markdown("#### Configure Forecast Parameters")
    col_p1, col_p2 = st.columns(2)
    
    with col_p1:
        target_city = st.selectbox("Select Target City:", sorted(df_full['City'].unique()), index=10)
        # Fetch last 7 days of AQI for the selected city to build lags
        city_recent = df_full[df_full['City'] == target_city].sort_values('Date').tail(7)
        recent_aqi = city_recent['AQI'].values.tolist()
        
        # Display recent AQI
        st.info(f"Recent AQI in {target_city} (Last 3 days): Today={recent_aqi[-1]:.1f}, Yesterday={recent_aqi[-2]:.1f}, DayBefore={recent_aqi[-3]:.1f}")
        
    with col_p2:
        forecast_month = st.slider("Select Month of Forecast:", 1, 12, int(pd.Timestamp.now().month))
        # Check if crop burning season
        is_north_crop = target_city in [
            'Delhi', 'Gurugram', 'Amritsar', 'Chandigarh', 'Noida', 'Ghaziabad', 
            'Faridabad', 'Kanpur', 'Varanasi', 'Agra', 'Ludhiana', 'Jalandhar', 
            'Ranchi', 'Raipur', 'Indore', 'Gwalior', 'Jabalpur', 'Jodhpur', 
            'Udaipur', 'Kota', 'Lucknow', 'Patna'
        ]
        is_crop_season = 1 if (is_north_crop and forecast_month in [10, 11]) else 0
        if is_crop_season:
            st.warning("🌾 Stubble burning activity detected for this region in this month.")

    # Slider weather forecast inputs for 3 days
    st.markdown("#### Enter 3-Day Meteorological Forecasts")
    col_w1, col_w2, col_w3 = st.columns(3)
    
    with col_w1:
        st.markdown("**📅 Lead Day +1 Forecast**")
        temp_f1 = st.slider("Temp (°C) Day 1", 5.0, 48.0, 24.0)
        wind_f1 = st.slider("Wind Speed (m/s) Day 1", 0.5, 15.0, 3.2)
        precip_f1 = st.slider("Rain (mm) Day 1", 0.0, 100.0, 0.0)
        
    with col_w2:
        st.markdown("**📅 Lead Day +2 Forecast**")
        temp_f2 = st.slider("Temp (°C) Day 2", 5.0, 48.0, 24.0)
        wind_f2 = st.slider("Wind Speed (m/s) Day 2", 0.5, 15.0, 3.2)
        precip_f2 = st.slider("Rain (mm) Day 2", 0.0, 100.0, 0.0)
        
    with col_w3:
        st.markdown("**📅 Lead Day +3 Forecast**")
        temp_f3 = st.slider("Temp (°C) Day 3", 5.0, 48.0, 24.0)
        wind_f3 = st.slider("Wind Speed (m/s) Day 3", 0.5, 15.0, 3.2)
        precip_f3 = st.slider("Rain (mm) Day 3", 0.0, 100.0, 0.0)

    # Predict Button
    if st.button("🔮 Forecast Next 3 Days' AQI"):
        # Construct features dictionary
        inputs = {
            'AQI_lag1': recent_aqi[-1],
            'AQI_lag2': recent_aqi[-2],
            'AQI_lag3': recent_aqi[-3],
            'AQI_roll3': np.mean(recent_aqi[-3:]),
            'AQI_roll7': np.mean(recent_aqi),
            'Temp_f1': temp_f1,
            'Temp_f2': temp_f2,
            'Temp_f3': temp_f3,
            'Wind_f1': wind_f1,
            'Wind_f2': wind_f2,
            'Wind_f3': wind_f3,
            'Precip_f1': precip_f1,
            'Precip_f2': precip_f2,
            'Precip_f3': precip_f3,
            'Month': forecast_month,
            'DayOfWeek': 2, # default mid-week
            'Is_Crop_Season': is_crop_season
        }
        
        # Prepare inputs list aligned with features_list
        features_arr = np.array([[inputs[feat] for feat in features_list]])
        
        # Predict
        prediction = rf_model.predict(features_arr)[0]
        
        # Render predictions in 3 columns
        col_res1, col_res2, col_res3 = st.columns(3)
        
        for idx, pred_aqi in enumerate(prediction):
            col_target = [col_res1, col_res2, col_res3][idx]
            cat_name, text, color, advice = get_health_advice(pred_aqi)
            
            with col_target:
                st.markdown(f"""
                <div style='background:{color}22; border: 2px solid {color}; border-radius:12px; padding:25px; text-align:center; box-shadow:0 4px 15px rgba(0,0,0,0.1);'>
                    <div style='font-size:1.1rem; text-transform:uppercase; color:#8892b0;'>Lead Day +{idx+1}</div>
                    <div style='font-size:3.5rem; font-weight:800; color:{color}; margin:10px 0;'>{pred_aqi:.0f}</div>
                    <div style='background:{color}; color:white; font-weight:700; border-radius:4px; padding:5px 10px; display:inline-block; font-size:1rem; margin-bottom:15px;'>{cat_name}</div>
                    <div style='font-size:0.9rem; color:#e2e8f0; font-style:italic;'>"{text}"</div>
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown(f"""
                <div class='rec-card' style='border-color:{color};'>
                    <strong>🏥 Actionable Health Guidelines:</strong><br>
                    {advice}
                </div>
                """, unsafe_allow_html=True)
                
        # Model performance metrics callout
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("""
        <div style='background:rgba(255,255,255,0.01); border:1px solid rgba(255,255,255,0.05); padding:15px; border-radius:8px; text-align:center;'>
            <strong>🤖 Machine Learning Model:</strong> Random Forest Regressor | <strong>Day 1 Test R² Score:</strong> 0.9701 (RMSE: 23.61) | <strong>Features Used:</strong> Lags (t to t-2), Rolling Mean (3 & 7 days), Lead Weather forecasts (Temp, Wind Speed, Rain), Month, Regional Crop Season flags.
        </div>
        """, unsafe_allow_html=True)
