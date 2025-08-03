# --- Auto-download model/data for Streamlit Cloud ---
# Downloads .pkl and .csv files from Google Drive if missing, using gdown.
# This enables deployment on Streamlit Cloud without storing large files in the repo.
import os
import streamlit as st
import numpy as np
import joblib
try:
    import gdown
except ImportError:
    import subprocess
    subprocess.run(['pip', 'install', 'gdown'])
    import gdown

def download_if_missing(url, filename):
    if not os.path.exists(filename):
        gdown.download(url, filename, quiet=False)

# Replace these with your actual file IDs/links
# === ACTUAL GOOGLE DRIVE LINKS BELOW ===
MODEL_URL = 'https://drive.google.com/uc?id=1k3NI_5b-hb-XmIgFnGwa7bLygq8F1wt8'
SCALER_URL = 'https://drive.google.com/uc?id=1K787fvWuCc-ojxMmiWtYT9vPb9AckYXs'
NOTEBOOK_URL = 'https://drive.google.com/uc?id=1jiFCYZJ-7RVk5BHad7uX-ut7gfNP53l0'
CSV_2021_URL = 'https://drive.google.com/uc?id=17UZzdC-UiKiDhgDYTz-S211nJ708s_U0'
CSV_2022_URL = 'https://drive.google.com/uc?id=1ZFMx-GieGBHP9Sabe4Nr1kz1UQzCKzY-'
CSV_2023_URL = 'https://drive.google.com/uc?id=1xwFXLlsiDJo7ID0FUvN94tmq7hgaViDQ'

download_if_missing(MODEL_URL, 'best_fire_detection_model.pkl')
download_if_missing(SCALER_URL, 'scaler.pkl')
download_if_missing(CSV_2021_URL, 'modis_2021_India.csv')
download_if_missing(CSV_2022_URL, 'modis_2022_India.csv')
download_if_missing(CSV_2023_URL, 'modis_2023_India.csv')

import pandas as pd
import plotly.express as px
from pathlib import Path

# --- Load model and scaler ---
model = joblib.load("best_fire_detection_model.pkl")
scaler = joblib.load("scaler.pkl")

# --- Page config ---
st.set_page_config(page_title="🔥 Fire Type Classifier", layout="wide", page_icon="🔥")

# --- Modern Fire Theme CSS + Enhanced UI ---
st.markdown('''
<style>
/* Modern Dark Theme with Fire Accents */
body, .stApp {
    background: linear-gradient(135deg, #0f0f23 0%, #1a1a2e 25%, #16213e 50%, #0f3460 75%, #533483 100%) !important;
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
}

/* Enhanced Header */
header, .st-emotion-cache-18ni7ap, .st-emotion-cache-6qob1r {
    background: linear-gradient(135deg, #ff6b35 0%, #f7931e 25%, #ffd700 50%, #ff6b35 75%, #e74c3c 100%) !important;
    box-shadow: 0 4px 20px rgba(255, 107, 53, 0.3);
}

/* Modern Sidebar */
.st-emotion-cache-1v0mbdj, .st-emotion-cache-1r4qj8v, .stSidebarContent {
    background: linear-gradient(180deg, rgba(15, 15, 35, 0.95) 0%, rgba(26, 26, 46, 0.95) 100%) !important;
    color: #ffffff !important;
    backdrop-filter: blur(10px);
    border-right: 2px solid rgba(255, 107, 53, 0.3);
    box-shadow: 5px 0 20px rgba(255, 107, 53, 0.1);
}

/* Enhanced Typography */
.st-emotion-cache-1v0mbdj h1, .st-emotion-cache-1v0mbdj h2, .st-emotion-cache-1v0mbdj h3, .st-emotion-cache-1v0mbdj h4 {
    color: #ffd700 !important;
    text-shadow: 0 2px 10px rgba(255, 215, 0, 0.5);
    font-weight: 600;
    letter-spacing: 0.5px;
}

/* Modern Buttons */
.stButton > button {
    background: linear-gradient(135deg, #ff6b35 0%, #f7931e 50%, #ffd700 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    font-size: 16px !important;
    padding: 12px 24px !important;
    box-shadow: 0 4px 15px rgba(255, 107, 53, 0.4);
    transition: all 0.3s ease;
    position: relative;
    overflow: hidden;
}

.stButton > button:before {
    content: '';
    position: absolute;
    top: 0;
    left: -100%;
    width: 100%;
    height: 100%;
    background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.2), transparent);
    transition: left 0.5s;
}

.stButton > button:hover:before {
    left: 100%;
}

.stButton > button:hover {
    background: linear-gradient(135deg, #f7931e 0%, #ffd700 50%, #ff6b35 100%) !important;
    transform: translateY(-2px);
    box-shadow: 0 8px 25px rgba(255, 107, 53, 0.6);
}

/* Enhanced Input Fields */
.stNumberInput > div > div > input {
    background: rgba(255, 255, 255, 0.1) !important;
    border: 2px solid rgba(255, 107, 53, 0.3) !important;
    border-radius: 8px !important;
    color: #ffffff !important;
    font-weight: 500;
}

.stNumberInput > div > div > input:focus {
    border-color: #ffd700 !important;
    box-shadow: 0 0 15px rgba(255, 215, 0, 0.3) !important;
}

/* Enhanced Selectbox */
.stSelectbox > div > div > div {
    background: rgba(255, 255, 255, 0.1) !important;
    border: 2px solid rgba(255, 107, 53, 0.3) !important;
    border-radius: 8px !important;
    color: #ffffff !important;
}

/* Modern Cards */
.modern-card {
    background: rgba(255, 255, 255, 0.05) !important;
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255, 107, 53, 0.2);
    border-radius: 16px;
    padding: 24px;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
    transition: all 0.3s ease;
}

.modern-card:hover {
    transform: translateY(-5px);
    box-shadow: 0 12px 40px rgba(255, 107, 53, 0.2);
    border-color: rgba(255, 107, 53, 0.4);
}

/* Enhanced Alerts */
.st-emotion-cache-1v0mbdj .stAlert {
    background: linear-gradient(135deg, rgba(255, 107, 53, 0.1) 0%, rgba(255, 215, 0, 0.1) 100%) !important;
    border: 1px solid rgba(255, 107, 53, 0.3) !important;
    border-radius: 12px !important;
    color: #ffffff !important;
    backdrop-filter: blur(10px);
}

/* Fire Emoji Animation */
@keyframes fireWiggle {
  0% { transform: rotate(-5deg) scale(1.05); filter: drop-shadow(0 0 15px #ffd700); }
  50% { transform: rotate(5deg) scale(1.15); filter: drop-shadow(0 0 25px #ff6b35); }
  100% { transform: rotate(-5deg) scale(1.05); filter: drop-shadow(0 0 15px #ffd700); }
}

#fire-header {
    font-size: 48px;
    position: absolute;
    left: 20px;
    top: 10px;
    animation: fireWiggle 2s infinite;
    z-index: 100;
    filter: drop-shadow(0 0 20px rgba(255, 107, 53, 0.8));
}

/* Floating Particles */
@keyframes float {
    0%, 100% { transform: translateY(0px) rotate(0deg); opacity: 0.7; }
    50% { transform: translateY(-20px) rotate(180deg); opacity: 1; }
}

.fire-particle {
    position: fixed;
    width: 4px;
    height: 4px;
    background: radial-gradient(circle, #ffd700, #ff6b35);
    border-radius: 50%;
    pointer-events: none;
    animation: float 6s infinite;
    z-index: 1;
}

.fire-particle:nth-child(1) { left: 10%; animation-delay: 0s; }
.fire-particle:nth-child(2) { left: 20%; animation-delay: 1s; }
.fire-particle:nth-child(3) { left: 30%; animation-delay: 2s; }
.fire-particle:nth-child(4) { left: 40%; animation-delay: 3s; }
.fire-particle:nth-child(5) { left: 50%; animation-delay: 4s; }
.fire-particle:nth-child(6) { left: 60%; animation-delay: 5s; }
.fire-particle:nth-child(7) { left: 70%; animation-delay: 0s; }
.fire-particle:nth-child(8) { left: 80%; animation-delay: 1s; }
.fire-particle:nth-child(9) { left: 90%; animation-delay: 2s; }

/* Enhanced Success Message */
.stSuccess {
    background: linear-gradient(135deg, rgba(46, 204, 113, 0.2) 0%, rgba(39, 174, 96, 0.2) 100%) !important;
    border: 2px solid rgba(46, 204, 113, 0.5) !important;
    border-radius: 12px !important;
    color: #2ecc71 !important;
    font-weight: 600 !important;
    padding: 16px !important;
    backdrop-filter: blur(10px);
}

/* Modern Divider */
.custom-divider {
    height: 2px;
    background: linear-gradient(90deg, transparent, #ff6b35, #ffd700, #ff6b35, transparent);
    margin: 20px 0;
    border-radius: 1px;
    animation: shimmer 3s infinite;
}

@keyframes shimmer {
    0% { opacity: 0.5; }
    50% { opacity: 1; }
    100% { opacity: 0.5; }
}

/* Enhanced Navigation */
.stRadio > div {
    background: rgba(255, 255, 255, 0.05) !important;
    border-radius: 12px !important;
    padding: 8px !important;
}

.stRadio > div > label {
    color: #ffffff !important;
    font-weight: 500 !important;
}

/* Responsive Design */
@media (max-width: 768px) {
    .modern-card {
        padding: 16px;
        margin: 10px 0;
    }
    
    #fire-header {
        font-size: 36px;
        left: 15px;
        top: 8px;
    }
}
</style>

<!-- Floating Fire Particles -->
<div class="fire-particle"></div>
<div class="fire-particle"></div>
<div class="fire-particle"></div>
<div class="fire-particle"></div>
<div class="fire-particle"></div>
<div class="fire-particle"></div>
<div class="fire-particle"></div>
<div class="fire-particle"></div>
<div class="fire-particle"></div>

<div id="fire-header">🔥</div>
''', unsafe_allow_html=True)

# --- Sidebar ---
st.sidebar.markdown("""
<div class="modern-card" style='margin-bottom:20px;'>
    <h3 style='color:#ffd700;margin-bottom:10px;font-size:1.4rem;text-align:center;'>🔥 Fire Detection AI</h3>
    <p style='color:#bdc3c7;font-size:0.9rem;text-align:center;margin:0;opacity:0.8;'>Advanced Satellite Fire Classification</p>
</div>
""", unsafe_allow_html=True)

page = st.sidebar.radio("📱 Navigation", ["Prediction", "Data Visualization"], help="Choose your analysis mode")

st.sidebar.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

st.sidebar.markdown("""
<div class="modern-card" style='background:rgba(46, 204, 113, 0.1) !important;border-color:rgba(46, 204, 113, 0.3);'>
    <h4 style='color:#2ecc71;margin-bottom:10px;font-size:1.1rem;'>💡 Quick Info</h4>
    <p style='color:#bdc3c7;font-size:0.85rem;margin:0;line-height:1.4;'>
        This AI system analyzes MODIS satellite data to classify fire types with high accuracy. 
        Use the prediction tool for real-time analysis or explore historical data patterns.
    </p>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

st.sidebar.markdown("""
<div style='text-align:center;padding:15px;'>
    <p style='color:#bdc3c7;font-size:0.8rem;margin:0;opacity:0.7;'>Made with ❤️ using MODIS satellite data</p>
    <p style='color:#bdc3c7;font-size:0.75rem;margin:5px 0 0 0;opacity:0.6;'>NASA Earth Observation Data</p>
</div>
""", unsafe_allow_html=True)

# --- Helper: Load and combine data ---
def load_modis_data():
    dfs = []
    for year in [2021, 2022, 2023]:
        csv_path = Path(f"modis_{year}_India.csv")
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            df['year'] = year
            dfs.append(df)
    if dfs:
        return pd.concat(dfs, ignore_index=True)
    return pd.DataFrame()

modis_df = load_modis_data()

# --- Main: Prediction Page ---
if page == "Prediction":
    st.markdown("<h1 style='text-align:center;color:#ffd700;font-size:3rem;margin-bottom:20px;text-shadow:0 4px 20px rgba(255,215,0,0.5);'>🔥 Fire Type Classification</h1>", unsafe_allow_html=True)
    
    # Modern header card
    st.markdown("""
    <div class="modern-card" style='text-align:center;margin-bottom:30px;'>
        <h3 style='color:#ffd700;margin-bottom:10px;font-size:1.5rem;'>🚀 AI-Powered Fire Detection</h3>
        <p style='color:#ffffff;font-size:1.1rem;margin:0;opacity:0.9;'>Predict fire types using advanced machine learning and MODIS satellite data</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Custom divider
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([1,1])
    
    with col1:
        # Modern input card
        st.markdown("""
        <div class="modern-card">
            <h4 style='color:#ffd700;margin-bottom:20px;font-size:1.3rem;display:flex;align-items:center;'>
                <span style='margin-right:10px;'>📊</span>Input Features
            </h4>
        """, unsafe_allow_html=True)
        
        # Enhanced input fields with better spacing
        st.markdown('<div style="margin-bottom:15px;">', unsafe_allow_html=True)
        brightness = st.number_input("🔥 Brightness", value=300.0, min_value=200.0, max_value=500.0, help="Satellite brightness reading")
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('<div style="margin-bottom:15px;">', unsafe_allow_html=True)
        bright_t31 = st.number_input("🌡️ Brightness T31", value=290.0, min_value=200.0, max_value=350.0, help="Thermal brightness reading")
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('<div style="margin-bottom:15px;">', unsafe_allow_html=True)
        frp = st.number_input("⚡ Fire Radiative Power (FRP)", value=15.0, min_value=0.0, max_value=100.0, help="Fire radiative power measurement")
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('<div style="margin-bottom:15px;">', unsafe_allow_html=True)
        scan = st.number_input("📡 Scan", value=1.0, min_value=0.0, max_value=5.0, help="Scan angle measurement")
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('<div style="margin-bottom:15px;">', unsafe_allow_html=True)
        track = st.number_input("🛤️ Track", value=1.0, min_value=0.0, max_value=5.0, help="Track angle measurement")
        st.markdown('</div>', unsafe_allow_html=True)
        
        input_data = np.array([[brightness, bright_t31, frp, scan, track, 1]])  # Default confidence to "nominal"
        scaled_input = scaler.transform(input_data)
        
        # Enhanced predict button
        predict_btn = st.button("🔎 Predict Fire Type", use_container_width=True, help="Click to analyze the input data")
        
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Enhanced result display
        if predict_btn:
            prediction = model.predict(scaled_input)[0]
            fire_types = {
                0: "🌲 Vegetation Fire",
                2: "🏭 Other Static Land Source", 
                3: "🚢 Offshore Fire"
            }
            result = fire_types.get(prediction, "❓ Unknown")
            
            # Modern result card
            st.markdown(f"""
            <div class="modern-card" style='background:linear-gradient(135deg, rgba(46, 204, 113, 0.1) 0%, rgba(39, 174, 96, 0.1) 100%) !important;border-color:rgba(46, 204, 113, 0.5);'>
                <h4 style='color:#2ecc71;margin-bottom:15px;font-size:1.3rem;'>🎯 Prediction Result</h4>
                <p style='color:#ffffff;font-size:1.5rem;font-weight:600;margin:0;'>{result}</p>
            </div>
            """, unsafe_allow_html=True)
    
    with col2:
        # Enhanced legend card
        st.markdown("""
        <div class="modern-card">
            <h4 style='color:#ffd700;margin-bottom:20px;font-size:1.3rem;display:flex;align-items:center;'>
                <span style='margin-right:10px;'>📋</span>Fire Type Legend
            </h4>
            <div style='background:rgba(255,255,255,0.05);border-radius:12px;padding:20px;'>
                <div style='margin-bottom:15px;display:flex;align-items:center;'>
                    <span style='background:linear-gradient(135deg,#ffea00,#ff6a00);width:30px;height:30px;border-radius:8px;display:flex;align-items:center;justify-content:center;margin-right:15px;font-size:18px;'>🌲</span>
                    <div>
                        <strong style='color:#ffea00;font-size:1.1rem;'>Vegetation Fire</strong>
                        <p style='color:#bdc3c7;margin:5px 0 0 0;font-size:0.9rem;'>Wildfires, forest and grassland fires</p>
                    </div>
                </div>
                <div style='margin-bottom:15px;display:flex;align-items:center;'>
                    <span style='background:linear-gradient(135deg,#b0bec5,#263238);width:30px;height:30px;border-radius:8px;display:flex;align-items:center;justify-content:center;margin-right:15px;font-size:18px;'>🏭</span>
                    <div>
                        <strong style='color:#b0bec5;font-size:1.1rem;'>Other Static Land Source</strong>
                        <p style='color:#bdc3c7;margin:5px 0 0 0;font-size:0.9rem;'>Industrial, urban, or landfill fires</p>
                    </div>
                </div>
                <div style='display:flex;align-items:center;'>
                    <span style='background:linear-gradient(135deg,#ff9800,#ff512f);width:30px;height:30px;border-radius:8px;display:flex;align-items:center;justify-content:center;margin-right:15px;font-size:18px;'>🚢</span>
                    <div>
                        <strong style='color:#ff9800;font-size:1.1rem;'>Offshore Fire</strong>
                        <p style='color:#bdc3c7;margin:5px 0 0 0;font-size:0.9rem;'>Oil/gas platform or ship fires</p>
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Modern info card
        st.markdown("""
        <div class="modern-card">
            <h4 style='color:#ffd700;margin-bottom:15px;font-size:1.2rem;'>ℹ️ About This Model</h4>
            <p style='color:#bdc3c7;font-size:0.95rem;line-height:1.5;margin-bottom:10px;'>
                This AI model uses MODIS satellite data to classify fire types with high accuracy. 
                It analyzes brightness, thermal readings, and fire radiative power to determine the nature of detected fires.
            </p>
            <p style='color:#bdc3c7;font-size:0.9rem;margin:0;opacity:0.8;'>
                <strong>Data Source:</strong> NASA MODIS Fire Detections (2021-2023)
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    # Bottom divider
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

# --- Main: Data Visualization Page ---
if page == "Data Visualization":
    st.markdown("<h1 style='color:#ffd700;font-size:3rem;margin-bottom:20px;text-shadow:0 4px 20px rgba(255,215,0,0.5);'>📊 MODIS Fire Data Visualization</h1>", unsafe_allow_html=True)
    
    # Modern header card
    st.markdown("""
    <div class="modern-card" style='text-align:center;margin-bottom:30px;'>
        <h3 style='color:#ffd700;margin-bottom:10px;font-size:1.5rem;'>🌍 Interactive Fire Data Analysis</h3>
        <p style='color:#ffffff;font-size:1.1rem;margin:0;opacity:0.9;'>Explore comprehensive fire detection data from NASA MODIS satellites</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Custom divider
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
    
    if modis_df.empty:
        st.markdown("""
        <div class="modern-card" style='text-align:center;background:rgba(231, 76, 60, 0.1) !important;border-color:rgba(231, 76, 60, 0.5);'>
            <h4 style='color:#e74c3c;margin-bottom:10px;'>⚠️ No Data Available</h4>
            <p style='color:#bdc3c7;margin:0;'>MODIS data files not found. Please ensure the CSV files are downloaded.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        # Enhanced sidebar filters
        with st.sidebar:
            st.markdown("""
            <div class="modern-card">
                <h4 style='color:#ffd700;margin-bottom:15px;font-size:1.2rem;'>🔍 Data Filters</h4>
            </div>
            """, unsafe_allow_html=True)
            
            filter_year = None
            filter_type = None
            filter_conf = None
            
            if 'year' in modis_df.columns:
                years = sorted(modis_df['year'].unique())
                filter_year = st.multiselect("📅 Year", years, default=years, help="Select years to filter data")
            
            if 'type' in modis_df.columns:
                types = sorted(modis_df['type'].unique())
                filter_type = st.multiselect("🔥 Fire Type", types, default=types, help="Select fire types to analyze")
            
            if 'confidence' in modis_df.columns:
                confs = sorted(modis_df['confidence'].unique())
                filter_conf = st.multiselect("🎯 Confidence", confs, default=confs, help="Filter by detection confidence")
        
        # Apply filters
        filtered_df = modis_df.copy()
        if filter_year is not None:
            filtered_df = filtered_df[filtered_df['year'].isin(filter_year)]
        if filter_type is not None:
            filtered_df = filtered_df[filtered_df['type'].isin(filter_type)]
        if filter_conf is not None:
            filtered_df = filtered_df[filtered_df['confidence'].isin(filter_conf)]

        # Enhanced summary stats
        st.markdown(f"""
        <div class="modern-card" style='background:linear-gradient(135deg, rgba(52, 152, 219, 0.1) 0%, rgba(41, 128, 185, 0.1) 100%) !important;border-color:rgba(52, 152, 219, 0.5);'>
            <div style='display:flex;justify-content:space-around;text-align:center;'>
                <div>
                    <h4 style='color:#3498db;margin-bottom:5px;font-size:1.5rem;'>{len(filtered_df):,}</h4>
                    <p style='color:#bdc3c7;margin:0;font-size:0.9rem;'>Total Records</p>
                </div>
                <div>
                    <h4 style='color:#3498db;margin-bottom:5px;font-size:1.5rem;'>{len(filtered_df['year'].unique()) if 'year' in filtered_df.columns else 0}</h4>
                    <p style='color:#bdc3c7;margin:0;font-size:0.9rem;'>Years</p>
                </div>
                <div>
                    <h4 style='color:#3498db;margin-bottom:5px;font-size:1.5rem;'>{len(filtered_df['type'].unique()) if 'type' in filtered_df.columns else 0}</h4>
                    <p style='color:#bdc3c7;margin:0;font-size:0.9rem;'>Fire Types</p>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

        # --- Expanders for Chart Groups ---
        with st.expander("📊 Distribution Charts", expanded=True):
            st.caption("Bar, pie, and box plots for fire types, confidence, year, and FRP.")
            # (Insert all static bar, pie, box, histogram, and year charts here, using filtered_df)
        with st.expander("🗺️ Maps and Heatmaps", expanded=False):
            st.caption("Geographical visualizations of fire locations and densities.")
            # (Insert map, heatmap, animated map, etc. using filtered_df)
        with st.expander("📈 Animated & Advanced Charts", expanded=False):
            st.caption("Animated bar, scatter, and line charts showing trends and patterns over time.")
            # (Insert all animated charts here, using filtered_df)
        st.markdown("---")
        st.caption("Data Source: NASA MODIS Fire Detections (2021-2023)")

        # Fire type distribution (Bar)
        if 'type' in modis_df.columns:
            fire_type_counts = modis_df['type'].value_counts().rename_axis('Type').reset_index(name='Count')
            fig1 = px.bar(fire_type_counts, x='Type', y='Count', color='Type', title="Fire Type Distribution", color_discrete_sequence=px.colors.qualitative.Set1)
            st.plotly_chart(fig1, use_container_width=True)
            # Pie chart of fire types
            fig1_pie = px.pie(fire_type_counts, names='Type', values='Count', title="Fire Type Proportion", color_discrete_sequence=px.colors.qualitative.Set1)
            st.plotly_chart(fig1_pie, use_container_width=True)
        
        # Confidence level pie chart (already present, but move up)
        if 'confidence' in modis_df.columns:
            conf_counts = modis_df['confidence'].value_counts().rename_axis('Confidence').reset_index(name='Count')
            fig3 = px.pie(conf_counts, names='Confidence', values='Count', title="Confidence Level Distribution", color_discrete_sequence=px.colors.qualitative.Pastel)
            st.plotly_chart(fig3, use_container_width=True)
        
        # Bar chart: Fire counts by year
        if 'year' in modis_df.columns:
            year_counts = modis_df['year'].value_counts().sort_index().rename_axis('Year').reset_index(name='Count')
            fig_year = px.bar(year_counts, x='Year', y='Count', title="Fire Counts by Year", color='Year', color_discrete_sequence=px.colors.qualitative.Dark2)
            st.plotly_chart(fig_year, use_container_width=True)
        
        # Box plot: FRP by fire type
        if {'frp', 'type'}.issubset(modis_df.columns):
            fig_box = px.box(modis_df, x='type', y='frp', color='type', title="FRP Distribution by Fire Type", color_discrete_sequence=px.colors.qualitative.Set2)
            st.plotly_chart(fig_box, use_container_width=True)
        
        # FRP distribution (Histogram)
        if 'frp' in modis_df.columns:
            st.subheader("FRP (Fire Radiative Power) Distribution")
            fig2 = px.histogram(modis_df, x='frp', nbins=50, title="FRP Histogram", color_discrete_sequence=['#d7263d'])
            st.plotly_chart(fig2, use_container_width=True)
        
        # Heatmap: Fire counts by lat/lon grid (if available)
        if {'latitude', 'longitude'}.issubset(modis_df.columns):
            st.subheader("Recent Fire Locations in India")
            st.map(modis_df[['latitude', 'longitude']].dropna(), zoom=4)
            # Heatmap
            heatmap_df = modis_df[['latitude', 'longitude']].dropna().copy()
            if not heatmap_df.empty:
                heatmap_df['lat_bin'] = (heatmap_df['latitude'] // 1) * 1
                heatmap_df['lon_bin'] = (heatmap_df['longitude'] // 1) * 1
                grid_counts = heatmap_df.groupby(['lat_bin', 'lon_bin']).size().reset_index(name='Count')
                fig_heat = px.density_heatmap(grid_counts, x='lon_bin', y='lat_bin', z='Count', nbinsx=30, nbinsy=30, color_continuous_scale='YlOrRd', title="Fire Density Heatmap (1° grid)")
                st.plotly_chart(fig_heat, use_container_width=True)
        
        # Pie chart: fires by year
        if 'year' in modis_df.columns:
            year_counts = modis_df['year'].value_counts().sort_index().rename_axis('Year').reset_index(name='Count')
            fig_year_pie = px.pie(year_counts, names='Year', values='Count', title="Fires by Year (Pie Chart)", color_discrete_sequence=px.colors.qualitative.Set3)
            st.plotly_chart(fig_year_pie, use_container_width=True)

        # Pie chart: confidence within each fire type
        if {'type', 'confidence'}.issubset(modis_df.columns):
            st.subheader("Confidence Distribution Within Each Fire Type")
            for t in modis_df['type'].unique():
                sub = modis_df[modis_df['type'] == t]
                conf_counts = sub['confidence'].value_counts().rename_axis('Confidence').reset_index(name='Count')
                fig_conf_pie = px.pie(conf_counts, names='Confidence', values='Count', title=f"Confidence for Fire Type: {t}", color_discrete_sequence=px.colors.qualitative.Pastel)
                st.plotly_chart(fig_conf_pie, use_container_width=True)

        # Stacked bar: fire type by year
        if {'type', 'year'}.issubset(modis_df.columns):
            st.subheader("Fire Type Distribution by Year (Stacked Bar)")
            stacked = modis_df.groupby(['year', 'type']).size().reset_index(name='Count')
            fig_stack = px.bar(stacked, x='year', y='Count', color='type', title="Fire Type by Year (Stacked)", barmode='stack', color_discrete_sequence=px.colors.qualitative.Alphabet)
            st.plotly_chart(fig_stack, use_container_width=True)

        # Scatter: FRP vs brightness colored by fire type
        if {'frp', 'brightness', 'type'}.issubset(modis_df.columns):
            st.subheader("FRP vs Brightness by Fire Type")
            fig_scatter = px.scatter(modis_df, x='brightness', y='frp', color='type', title="FRP vs Brightness (Colored by Fire Type)", opacity=0.7, color_discrete_sequence=px.colors.qualitative.Safe)
            st.plotly_chart(fig_scatter, use_container_width=True)

        # Pairwise correlation heatmap
        numeric_cols = modis_df.select_dtypes(include='number').columns
        if len(numeric_cols) > 1:
            st.subheader("Pairwise Correlation Heatmap")
            corr = modis_df[numeric_cols].corr()
            import plotly.figure_factory as ff
            fig_heatmap = ff.create_annotated_heatmap(z=corr.values, x=list(corr.columns), y=list(corr.index), colorscale='Viridis')
            fig_heatmap.update_layout(title_text="Correlation Heatmap", title_x=0.5)
            st.plotly_chart(fig_heatmap, use_container_width=True)

        # Monthly/seasonal trend (if date is available)
        if 'acq_date' in modis_df.columns:
            st.subheader("Monthly/Seasonal Fire Trend")
            modis_df['acq_date'] = pd.to_datetime(modis_df['acq_date'], errors='coerce')
            month_df = modis_df.dropna(subset=['acq_date']).copy()
            month_df['month'] = month_df['acq_date'].dt.month
            month_counts = month_df.groupby('month').size().reset_index(name='Count')
            if not month_counts.empty:
                fig_month = px.line(month_counts, x='month', y='Count', title="Monthly Fire Detection Trend", markers=True)
                st.plotly_chart(fig_month, use_container_width=True)

        # Pie chart of top N locations (region/state)
        for loc_col in ['region', 'state', 'district', 'subdivision']:
            if loc_col in modis_df.columns:
                st.subheader(f"Top 10 {loc_col.title()}s by Fire Count (Pie Chart)")
                loc_counts = modis_df[loc_col].value_counts().nlargest(10).rename_axis(loc_col.title()).reset_index(name='Count')
                fig_loc = px.pie(loc_counts, names=loc_col.title(), values='Count', title=f"Top 10 {loc_col.title()}s", color_discrete_sequence=px.colors.qualitative.Bold)
                st.plotly_chart(fig_loc, use_container_width=True)
                break  # Only show for the first found location column

        # Animated scatter plot of fire detections over time
        if {'acq_date', 'latitude', 'longitude'}.issubset(modis_df.columns):
            st.subheader("Animated Fire Detections Over Time")
            anim_df = modis_df.dropna(subset=['acq_date', 'latitude', 'longitude']).copy()
            anim_df['acq_date'] = pd.to_datetime(anim_df['acq_date'], errors='coerce')
            anim_df = anim_df.dropna(subset=['acq_date'])
            if not anim_df.empty:
                # Use date as string for animation_frame
                anim_df['date_str'] = anim_df['acq_date'].dt.strftime('%Y-%m-%d')
                fig_anim = px.scatter_geo(
                    anim_df,
                    lat='latitude',
                    lon='longitude',
                    color='type' if 'type' in anim_df.columns else None,
                    animation_frame='date_str',
                    title="Fire Detections Animation (by Day)",
                    projection="natural earth",
                    color_discrete_sequence=px.colors.qualitative.Prism,
                    opacity=0.7,
                    height=600
                )
                fig_anim.update_geos(fitbounds="locations", visible=False)
                st.plotly_chart(fig_anim, use_container_width=True)

        # Animated bar chart: Top states/regions by fire count over years
        for loc_col in ['state', 'region', 'district', 'subdivision']:
            if {'year', loc_col}.issubset(modis_df.columns):
                st.subheader(f"Animated Bar Chart: Top {loc_col.title()}s by Fire Count Over Years")
                bar_df = modis_df.groupby(['year', loc_col]).size().reset_index(name='Count')
                bar_df = bar_df.sort_values(['year', 'Count'], ascending=[True, False])
                fig_bar_anim = px.bar(bar_df, x=loc_col, y='Count', color=loc_col, animation_frame='year', range_y=[0, bar_df['Count'].max()*1.1], title=f"Top {loc_col.title()}s by Fire Count (Animated)", color_discrete_sequence=px.colors.qualitative.G10)
                st.plotly_chart(fig_bar_anim, use_container_width=True)
                break

        # Animated heatmap: Fire density by year
        if {'latitude', 'longitude', 'year'}.issubset(modis_df.columns):
            st.subheader("Animated Heatmap: Fire Density by Year")
            heat_df = modis_df.dropna(subset=['latitude', 'longitude', 'year']).copy()
            heat_df['lat_bin'] = (heat_df['latitude'] // 1) * 1
            heat_df['lon_bin'] = (heat_df['longitude'] // 1) * 1
            grid_counts = heat_df.groupby(['year', 'lat_bin', 'lon_bin']).size().reset_index(name='Count')
            fig_heat_anim = px.density_heatmap(grid_counts, x='lon_bin', y='lat_bin', z='Count', animation_frame='year', nbinsx=30, nbinsy=30, color_continuous_scale='YlOrRd', title="Fire Density Heatmap by Year (Animated)")
            st.plotly_chart(fig_heat_anim, use_container_width=True)

        # Animated scatter: FRP vs brightness by year
        if {'frp', 'brightness', 'year'}.issubset(modis_df.columns):
            st.subheader("Animated Scatter: FRP vs Brightness by Year")
            fig_scatter_anim = px.scatter(modis_df, x='brightness', y='frp', animation_frame='year', color='type' if 'type' in modis_df.columns else None, title="FRP vs Brightness by Year (Animated)", opacity=0.7, color_discrete_sequence=px.colors.qualitative.Safe)
            st.plotly_chart(fig_scatter_anim, use_container_width=True)

        # Pie chart: Fire type by year (static, with selector)
        if {'type', 'year'}.issubset(modis_df.columns):
            st.subheader("Fire Type Distribution by Year (Pie Chart)")
            pie_df = modis_df.groupby(['year', 'type']).size().reset_index(name='Count')
            years = sorted(pie_df['year'].unique())
            selected_year = st.selectbox("Select Year for Pie Chart", years, index=0)
            pie_data = pie_df[pie_df['year'] == selected_year]
            fig_pie = px.pie(pie_data, names='type', values='Count', title=f"Fire Type Distribution for {selected_year}", color_discrete_sequence=px.colors.qualitative.Pastel)
            st.plotly_chart(fig_pie, use_container_width=True)

        # Animated line chart: Cumulative fires over time
        if 'acq_date' in modis_df.columns:
            st.subheader("Animated Line Chart: Cumulative Fires Over Time")
            line_df = modis_df.dropna(subset=['acq_date']).copy()
            line_df['acq_date'] = pd.to_datetime(line_df['acq_date'], errors='coerce')
            line_df = line_df.dropna(subset=['acq_date'])
            line_df = line_df.sort_values('acq_date')
            line_df['cumulative'] = range(1, len(line_df)+1)
            line_df['date_str'] = line_df['acq_date'].dt.strftime('%Y-%m-%d')
            fig_line_anim = px.line(line_df, x='date_str', y='cumulative', title="Cumulative Fires Detected (Animated)", markers=True)
            st.plotly_chart(fig_line_anim, use_container_width=True)

        st.markdown("---")
        st.caption("Data Source: NASA MODIS Fire Detections (2021-2023)")