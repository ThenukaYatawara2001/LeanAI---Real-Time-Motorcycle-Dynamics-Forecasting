"""
LeanAI - Professional Motorcycle Lean Angle Analytics Platform
Save as: leanai_app.py
Run with: streamlit run leanai_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import plotly.graph_objects as go
import plotly.express as px
import warnings
import time
from datetime import datetime, timedelta
import re
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="LeanAI - Motorcycle Analytics",
    page_icon="🏍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional look
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Roboto:wght@300;400;500;700&display=swap');
    
    .main {
        padding: 0rem 1rem;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    .app-header {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        padding: 3rem 2rem;
        border-radius: 20px;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 10px 40px rgba(0,0,0,0.3);
        animation: slideDown 0.8s ease-out;
    }
    
    @keyframes slideDown {
        from {
            opacity: 0;
            transform: translateY(-50px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    .app-title {
        font-family: 'Orbitron', sans-serif;
        font-size: 4rem;
        font-weight: 900;
        background: linear-gradient(45deg, #00d4ff, #00ff88);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.5rem;
        text-shadow: 0 0 30px rgba(0, 212, 255, 0.5);
        letter-spacing: 3px;
    }
    
    .app-subtitle {
        font-family: 'Roboto', sans-serif;
        font-size: 1.3rem;
        color: #e0e0e0;
        font-weight: 300;
        margin-top: 0.5rem;
    }
    
    .stMetric {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0 8px 20px rgba(0,0,0,0.2);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .stMetric:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 30px rgba(0,0,0,0.3);
    }
    
    .stMetric label {
        color: #ffffff !important;
        font-weight: 600 !important;
        font-family: 'Roboto', sans-serif;
    }
    
    .stMetric [data-testid="stMetricValue"] {
        color: #00ff88 !important;
        font-size: 2rem !important;
        font-weight: 700 !important;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        padding: 10px;
        border-radius: 15px;
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 60px;
        background-color: rgba(255, 255, 255, 0.1);
        border-radius: 10px;
        color: white;
        font-weight: 600;
        font-size: 1.1rem;
        transition: all 0.3s ease;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        background-color: rgba(255, 255, 255, 0.2);
        transform: scale(1.05);
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #00d4ff, #00ff88) !important;
        color: #000000 !important;
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #00d4ff, #00ff88);
        color: #000000;
        font-weight: 700;
        border: none;
        border-radius: 12px;
        padding: 15px 30px;
        font-size: 1.1rem;
        transition: all 0.3s ease;
        box-shadow: 0 5px 15px rgba(0, 212, 255, 0.4);
    }
    
    .stButton > button:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 25px rgba(0, 212, 255, 0.6);
    }
    
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e3c72 0%, #2a5298 100%);
    }
    
    [data-testid="stSidebar"] * {
        color: white !important;
    }
    
    .stAlert {
        border-radius: 15px;
        border: none;
        box-shadow: 0 5px 15px rgba(0,0,0,0.1);
    }
    
    .streamlit-expanderHeader {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
        color: white !important;
        font-weight: 600;
    }
    
    .feature-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 20px;
        text-align: center;
        box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        transition: all 0.3s ease;
        margin: 1rem 0;
    }
    
    .feature-card:hover {
        transform: translateY(-10px);
        box-shadow: 0 15px 40px rgba(0,0,0,0.3);
    }
    
    .feature-icon {
        font-size: 3rem;
        margin-bottom: 1rem;
    }
    
    .feature-title {
        font-family: 'Orbitron', sans-serif;
        font-size: 1.5rem;
        color: #00ff88;
        margin-bottom: 0.5rem;
        font-weight: 700;
    }
    
    .feature-desc {
        color: #e0e0e0;
        font-size: 1rem;
        font-family: 'Roboto', sans-serif;
    }
    
    .time-display {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        padding: 25px;
        border-radius: 20px;
        margin-bottom: 20px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.3);
        animation: pulse 2s infinite;
    }
    
    @keyframes pulse {
        0%, 100% {
            box-shadow: 0 10px 30px rgba(0,0,0,0.3);
        }
        50% {
            box-shadow: 0 15px 40px rgba(0, 212, 255, 0.4);
        }
    }
    
    .time-display h2 {
        text-align: center;
        color: #00ff88;
        margin: 0;
        font-family: 'Orbitron', sans-serif;
        font-size: 2.5rem;
        text-shadow: 0 0 20px rgba(0, 255, 136, 0.5);
    }
    
    .time-display p {
        text-align: center;
        color: #b0b0b0;
        margin: 10px 0 0 0;
        font-size: 1.1rem;
    }
    
    @keyframes rotate {
        from { transform: rotate(0deg); }
        to { transform: rotate(360deg); }
    }
    
    .bike-icon {
        animation: rotate 2s linear infinite;
        font-size: 3rem;
    }
    </style>
    """, unsafe_allow_html=True)

def extract_time_from_filename(filename):
    """Extract start time from filename"""
    try:
        match = re.search(r'(\d{4}-\d{2}-\d{2})_(\d{2})(\d{2})', filename)
        if match:
            date_str = match.group(1)
            hour = match.group(2)
            minute = match.group(3)
            start_time = datetime.strptime(f"{date_str} {hour}:{minute}", "%Y-%m-%d %H:%M")
            return start_time
    except:
        pass
    return None

def format_time_display(start_time, elapsed_seconds):
    """Format time display"""
    if start_time:
        current_time = start_time + timedelta(seconds=elapsed_seconds)
        return current_time.strftime("%H:%M:%S"), f"+{elapsed_seconds:.1f}s"
    return None, f"{elapsed_seconds:.1f}s"

@st.cache_data
def load_and_process_data(file):
    """Load and process motorcycle sensor data"""
    urban_df = pd.read_csv(file)
    
    if 'id' in urban_df.columns:
        urban_df.drop("id", axis=1, inplace=True)
    
    urban_df['dt'] = urban_df['timestamp'].diff()
    urban_df['lean_angle_accel'] = np.degrees(
        np.arctan2(urban_df['acc_y_rear'], urban_df['acc_z_rear'])
    )
    
    alpha = 0.98
    urban_df['lean_angle_filtered'] = 0.0
    urban_df.loc[0, 'lean_angle_filtered'] = urban_df.loc[0, 'lean_angle_accel']
    
    for i in range(1, len(urban_df)):
        gyro_x_rad = np.deg2rad(urban_df.loc[i, 'gyro_x_rear'])
        gyro_angle_delta = gyro_x_rad * urban_df.loc[i, 'dt']
        angle_from_gyro = urban_df.loc[i-1, 'lean_angle_filtered'] + gyro_angle_delta
        urban_df.loc[i, 'lean_angle_filtered'] = (
            alpha * angle_from_gyro + (1 - alpha) * urban_df.loc[i, 'lean_angle_accel']
        )
    
    urban_df['target_lean_angle'] = urban_df['lean_angle_filtered'].shift(-1)
    urban_df['lean_angle_lag1'] = urban_df['lean_angle_filtered'].shift(1)
    urban_df['lean_angle_lag2'] = urban_df['lean_angle_filtered'].shift(2)
    urban_df['lean_angle_lag3'] = urban_df['lean_angle_filtered'].shift(3)
    
    urban_df_clean = urban_df.dropna().reset_index(drop=True)
    return urban_df_clean

def create_motorcycle_animation(angle, title="Motorcycle Lean"):
    """Create animated motorcycle visualization"""
    fig = go.Figure()
    
    angle_rad = np.radians(angle)
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)
    
    bike_width = 0.8
    seat_height = 1.2
    handlebar_width = 1.0
    wheel_radius = 0.35
    rider_width = 0.6
    rider_height = 0.8
    
    center_x = 0
    center_y = 0
    road_y = -wheel_radius - 0.1
    
    # Road
    fig.add_shape(
        type="rect",
        x0=-5, y0=road_y-0.3, x1=5, y1=road_y,
        fillcolor="rgba(50, 50, 50, 0.9)",
        line=dict(width=0)
    )
    
    # Road markings
    for i in range(-4, 5, 2):
        fig.add_shape(
            type="line",
            x0=i, y0=road_y-0.15, x1=i+0.5, y1=road_y-0.15,
            line=dict(color="#FFD700", width=4)
        )
    
    # Wheel
    theta = np.linspace(0, 2*np.pi, 50)
    wheel_x_base = 0.075 * np.cos(theta)
    wheel_y_base = wheel_radius * np.sin(theta)
    
    wheel_x = wheel_x_base * cos_a - (wheel_y_base + road_y) * sin_a + center_x
    wheel_y = wheel_x_base * sin_a + (wheel_y_base + road_y) * cos_a + center_y
    
    fig.add_trace(go.Scatter(
        x=wheel_x, y=wheel_y,
        fill='toself',
        fillcolor='rgba(30, 30, 30, 0.95)',
        line=dict(color='#00d4ff', width=3),
        showlegend=False, hoverinfo='skip'
    ))
    
    # Frame
    frame_points = [
        [-bike_width/2, road_y],
        [-bike_width/2, road_y + 0.5],
        [-bike_width/3, road_y + seat_height],
        [bike_width/3, road_y + seat_height],
        [bike_width/2, road_y + 0.5],
        [bike_width/2, road_y],
        [-bike_width/2, road_y]
    ]
    
    rotated_frame = []
    for x, y in frame_points:
        new_x = x * cos_a - y * sin_a + center_x
        new_y = x * sin_a + y * cos_a + center_y
        rotated_frame.append([new_x, new_y])
    
    rotated_frame = np.array(rotated_frame)
    
    fig.add_trace(go.Scatter(
        x=rotated_frame[:, 0], y=rotated_frame[:, 1],
        fill='toself',
        fillcolor='rgba(255, 50, 50, 0.9)',
        line=dict(color='#ff0000', width=3),
        showlegend=False, hoverinfo='skip'
    ))
    
    # Seat
    seat_points = [
        [-bike_width/2.5, road_y + seat_height],
        [-bike_width/2.5, road_y + seat_height + 0.2],
        [bike_width/2.5, road_y + seat_height + 0.2],
        [bike_width/2.5, road_y + seat_height],
        [-bike_width/2.5, road_y + seat_height]
    ]
    
    rotated_seat = []
    for x, y in seat_points:
        new_x = x * cos_a - y * sin_a + center_x
        new_y = x * sin_a + y * cos_a + center_y
        rotated_seat.append([new_x, new_y])
    
    rotated_seat = np.array(rotated_seat)
    
    fig.add_trace(go.Scatter(
        x=rotated_seat[:, 0], y=rotated_seat[:, 1],
        fill='toself',
        fillcolor='rgba(40, 40, 40, 0.95)',
        line=dict(color='#00d4ff', width=2),
        showlegend=False, hoverinfo='skip'
    ))
    
    # Rider
    rider_base_y = road_y + seat_height + 0.2
    rider_points = [
        [-rider_width/2, rider_base_y],
        [-rider_width/2, rider_base_y + rider_height],
        [-rider_width/3, rider_base_y + rider_height + 0.3],
        [rider_width/3, rider_base_y + rider_height + 0.3],
        [rider_width/2, rider_base_y + rider_height],
        [rider_width/2, rider_base_y],
        [-rider_width/2, rider_base_y]
    ]
    
    rotated_rider = []
    for x, y in rider_points:
        new_x = x * cos_a - y * sin_a + center_x
        new_y = x * sin_a + y * cos_a + center_y
        rotated_rider.append([new_x, new_y])
    
    rotated_rider = np.array(rotated_rider)
    
    fig.add_trace(go.Scatter(
        x=rotated_rider[:, 0], y=rotated_rider[:, 1],
        fill='toself',
        fillcolor='rgba(0, 150, 255, 0.8)',
        line=dict(color='#00d4ff', width=2),
        showlegend=False, hoverinfo='skip'
    ))
    
    # Handlebars
    handlebar_y = road_y + seat_height + 0.8
    handlebar_left = [-handlebar_width/2 * cos_a - handlebar_y * sin_a + center_x,
                      -handlebar_width/2 * sin_a + handlebar_y * cos_a + center_y]
    handlebar_right = [handlebar_width/2 * cos_a - handlebar_y * sin_a + center_x,
                       handlebar_width/2 * sin_a + handlebar_y * cos_a + center_y]
    
    fig.add_trace(go.Scatter(
        x=[handlebar_left[0], handlebar_right[0]],
        y=[handlebar_left[1], handlebar_right[1]],
        mode='lines',
        line=dict(color='#00ff88', width=10),
        showlegend=False, hoverinfo='skip'
    ))
    
    # Angle indicator
    angle_color = "#00ff88" if abs(angle) < 20 else "#FFD700" if abs(angle) < 35 else "#ff0000"
    
    fig.add_annotation(
        x=0, y=3.5,
        text=f"<b>{angle:.1f}°</b>",
        showarrow=False,
        font=dict(size=32, color=angle_color, family="Orbitron"),
        bgcolor="rgba(30, 30, 30, 0.95)",
        bordercolor=angle_color,
        borderwidth=4,
        borderpad=20
    )
    
    direction = "LEFT" if angle < -2 else "RIGHT" if angle > 2 else "UPRIGHT"
    fig.add_annotation(
        x=0, y=3,
        text=f"{direction}",
        showarrow=False,
        font=dict(size=18, color=angle_color, family="Orbitron"),
        bgcolor="rgba(30, 30, 30, 0.9)",
        bordercolor=angle_color,
        borderwidth=3,
        borderpad=12
    )
    
    fig.update_layout(
        title=dict(text=title, font=dict(size=24, family="Orbitron", color="white")),
        xaxis=dict(range=[-3, 3], showgrid=False, zeroline=False, visible=False),
        yaxis=dict(range=[-1, 4], showgrid=False, zeroline=False, visible=False),
        height=550,
        showlegend=False,
        plot_bgcolor='rgba(20, 20, 40, 0.95)',
        paper_bgcolor='rgba(20, 20, 40, 0.95)',
        margin=dict(l=20, r=20, t=80, b=20)
    )
    
    return fig

def show_landing_page():
    """Display professional landing page"""
    st.markdown("""
    <div class="app-header">
        <div class="app-title">🏍️ LeanAI</div>
        <div class="app-subtitle">Advanced Motorcycle Lean Angle Analytics & Prediction Platform</div>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("""
        <div style='text-align: center; padding: 2rem;'>
            <div style='font-size: 5rem; margin-bottom: 1rem;'>🏍️</div>
            <h2 style='color: #00ff88; font-family: Orbitron;'>
                Real-Time Lean Angle Monitoring & AI-Powered Forecasting
            </h2>
            <p style='color: #e0e0e0; font-size: 1.2rem; margin-top: 1rem;'>
                Harness the power of machine learning to predict motorcycle lean angles with precision
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("<h2 style='text-align: center; color: #00ff88; font-family: Orbitron; margin: 2rem 0;'>🚀 Platform Features</h2>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">🧠</div>
            <div class="feature-title">AI-Powered Prediction</div>
            <div class="feature-desc">
                XGBoost machine learning model provides accurate 1-step ahead lean angle forecasts
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">📊</div>
            <div class="feature-title">Real-Time Analytics</div>
            <div class="feature-desc">
                Live visualization with interactive gauges and animated motorcycle displays
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">🎯</div>
            <div class="feature-title">Sensor Fusion</div>
            <div class="feature-desc">
                Complementary filter combines gyroscope and accelerometer data for precision
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">⚡</div>
            <div class="feature-title">Auto-Play Mode</div>
            <div class="feature-desc">
                Continuous monitoring with adjustable playback speed for real-time simulation
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">🔮</div>
            <div class="feature-title">Forecast Mode</div>
            <div class="feature-desc">
                Upload new data for instant predictions without retraining the model
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">📈</div>
            <div class="feature-title">Performance Metrics</div>
            <div class="feature-desc">
                Comprehensive model evaluation with MSE, RMSE, MAE, and R² score analysis
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("<h2 style='text-align: center; color: #00ff88; font-family: Orbitron; margin: 2rem 0;'>🎬 Getting Started</h2>", unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("""
        <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 2rem; border-radius: 20px; height: 100%;'>
            <h3 style='color: #00ff88; font-family: Orbitron;'>📤 Upload Your Data</h3>
            <ol style='color: #e0e0e0; font-size: 1.1rem; line-height: 2;'>
                <li>Prepare CSV file with sensor data</li>
                <li>Upload training dataset in sidebar</li>
                <li>System automatically processes data</li>
                <li>Review dataset overview</li>
            </ol>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 2rem; border-radius: 20px; height: 100%;'>
            <h3 style='color: #00ff88; font-family: Orbitron;'>🤖 Train & Analyze</h3>
            <ol style='color: #e0e0e0; font-size: 1.1rem; line-height: 2;'>
                <li>Configure train/test split ratio</li>
                <li>Train XGBoost prediction model</li>
                <li>Evaluate model performance</li>
                <li>Explore real-time visualizations</li>
            </ol>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    with st.expander("🔧 Technical Specifications", expanded=False):
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            **Data Requirements:**
            - `timestamp`: Time in seconds
            - `gyro_x_rear, gyro_y_rear, gyro_z_rear`: Gyroscope
            - `acc_x_rear, acc_y_rear, acc_z_rear`: Accelerometer
            - Additional sensor columns (optional)
            """)
        
        with col2:
            st.markdown("""
            **Model Features:**
            - Algorithm: XGBoost Regression
            - Prediction: 1-step ahead forecasting
            - Filter: Complementary (α=0.98)
            - Lag features: 1, 2, 3 timesteps
            """)
    
    st.markdown("---")
    
    st.markdown("""
    <div style='text-align: center; padding: 3rem 2rem; background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%); border-radius: 20px; margin: 2rem 0;'>
        <h2 style='color: #00ff88; font-family: Orbitron; margin-bottom: 1rem;'>
            Ready to Start?
        </h2>
        <p style='color: #e0e0e0; font-size: 1.2rem; margin-bottom: 2rem;'>
            Upload your motorcycle sensor data using the sidebar to begin your analysis
        </p>
        <div style='font-size: 3rem;'>👈</div>
    </div>
    """, unsafe_allow_html=True)

# Initialize session state
if 'show_landing' not in st.session_state:
    st.session_state['show_landing'] = True

# Sidebar
st.sidebar.markdown("""
<div style='text-align: center; padding: 1rem; background: linear-gradient(135deg, #00d4ff, #00ff88); border-radius: 15px; margin-bottom: 1rem;'>
    <h2 style='color: #000000; margin: 0; font-family: Orbitron;'>🏍️ LeanAI</h2>
    <p style='color: #000000; margin: 5px 0 0 0; font-size: 0.9rem;'>Control Panel</p>
</div>
""", unsafe_allow_html=True)

st.sidebar.header("📊 Data Upload")

uploaded_file = st.sidebar.file_uploader("Training Dataset", type=['csv'], key="training_file")
new_data_file = st.sidebar.file_uploader("New Data (Forecasting)", type=['csv'], key="new_data_file")

if uploaded_file is not None:
    st.session_state['show_landing'] = False

# Show landing page or main app
if st.session_state['show_landing']:
    show_landing_page()
else:
    # Main application
    filename = uploaded_file.name
    start_time = extract_time_from_filename(filename)
    
    if start_time:
        st.sidebar.success(f"🕐 Start: {start_time.strftime('%Y-%m-%d %H:%M')}")
        scenario = filename.split('_')[-1].replace('.csv', '').upper()
        st.sidebar.info(f"📍 {scenario}")
    
    with st.spinner('🔄 Loading data...'):
        urban_df = load_and_process_data(uploaded_file)
    
    st.success(f"✅ Loaded {len(urban_df):,} records")
    
    # Configuration
    st.sidebar.markdown("---")
    st.sidebar.header("⚙️ Configuration")
    train_size = st.sidebar.slider("Training Split (%)", 50, 90, 80, 5)
    train_ratio = train_size / 100
    
    # Dataset overview
    with st.expander("📋 Dataset Overview", expanded=False):
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Records", f"{len(urban_df):,}")
        with col2:
            st.metric("Features", len(urban_df.columns))
        with col3:
            duration = urban_df['timestamp'].iloc[-1] - urban_df['timestamp'].iloc[0]
            st.metric("Duration", f"{duration:.1f}s")
        with col4:
            st.metric("Sampling Rate", f"{len(urban_df)/duration:.1f} Hz")
        
        st.dataframe(urban_df.head(10), use_container_width=True)
    
    # Split data
    n = len(urban_df)
    train_idx = int(n * train_ratio)
    train = urban_df.iloc[:train_idx].copy()
    test = urban_df.iloc[train_idx:].copy()
    
    # Tabs
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📈 Visualization",
        "🤖 Model Training",
        "🎯 Predictions",
        "📊 Live Dashboard",
        "🏍️ Animation",
        "🔮 Forecast Mode"
    ])
    
    # TAB 1: Visualization
    with tab1:
        st.header("📈 Data Visualization")
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=train['timestamp'],
            y=train['lean_angle_filtered'],
            mode='lines',
            name='Training Data',
            line=dict(color='#00d4ff', width=2)
        ))
        
        fig.add_trace(go.Scatter(
            x=test['timestamp'],
            y=test['lean_angle_filtered'],
            mode='lines',
            name='Test Data',
            line=dict(color='#ff6b6b', width=2)
        ))
        
        fig.update_layout(
            title='Lean Angle Time Series - Training vs Testing',
            xaxis_title='Time (seconds)',
            yaxis_title='Lean Angle (degrees)',
            hovermode='x unified',
            height=500,
            plot_bgcolor='rgba(20, 20, 40, 0.95)',
            paper_bgcolor='rgba(20, 20, 40, 0.95)',
            font=dict(color='white', family='Roboto'),
            title_font=dict(size=20, family='Orbitron')
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Max Lean", f"{urban_df['lean_angle_filtered'].max():.2f}°")
        with col2:
            st.metric("Min Lean", f"{urban_df['lean_angle_filtered'].min():.2f}°")
        with col3:
            st.metric("Mean", f"{urban_df['lean_angle_filtered'].mean():.2f}°")
        with col4:
            st.metric("Std Dev", f"{urban_df['lean_angle_filtered'].std():.2f}°")
    
    # TAB 2: Model Training
    with tab2:
        st.header("🤖 XGBoost Model Training")
        
        excluded_features = ['timestamp', 'lean_angle_accel', 'lean_angle_filtered',
                            'dt', 'target_lean_angle', 'gyro_x_rear', 'acc_y_rear', 'acc_z_rear']
        
        feature_columns = [col for col in train.columns if col not in excluded_features]
        
        X_train = train[feature_columns]
        y_train = train['target_lean_angle']
        X_test = test[feature_columns]
        y_test = test['target_lean_angle']
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Training Samples", f"{len(X_train):,}")
            st.metric("Features Used", len(feature_columns))
        with col2:
            st.metric("Test Samples", f"{len(X_test):,}")
            st.metric("Test Split", f"{100-train_size}%")
        
        with st.expander("🔍 Feature Details"):
            st.write("**Features used for prediction:**")
            st.code(", ".join(feature_columns))
            st.info("ℹ️ Excluded: gyro_x_rear, acc_y_rear, acc_z_rear (used in lean angle calculation)")
        
        col1, col2, col3 = st.columns([1, 1, 1])
        with col2:
            if st.button("🚀 Train Model", type="primary", use_container_width=True):
                with st.spinner('🔄 Training XGBoost model...'):
                    progress_bar = st.progress(0)
                    
                    xgb_regressor = XGBRegressor(
                        random_state=42,
                        n_estimators=100,
                        max_depth=6,
                        learning_rate=0.1,
                        n_jobs=-1
                    )
                    
                    progress_bar.progress(30)
                    xgb_regressor.fit(X_train, y_train)
                    progress_bar.progress(100)
                    
                    st.session_state['model'] = xgb_regressor
                    st.session_state['X_train'] = X_train
                    st.session_state['X_test'] = X_test
                    st.session_state['y_train'] = y_train
                    st.session_state['y_test'] = y_test
                    st.session_state['test_data'] = test
                    st.session_state['train_data'] = train
                    st.session_state['feature_columns'] = feature_columns
                    
                    time.sleep(0.5)
                    st.success("✅ Model trained successfully!")
                    st.balloons()
    
    # TAB 3: Predictions
    with tab3:
        st.header("🎯 Model Performance & Predictions")
        
        if 'model' in st.session_state:
            model = st.session_state['model']
            X_test = st.session_state['X_test']
            y_test = st.session_state['y_test']
            test_data = st.session_state['test_data']
            
            y_pred = model.predict(X_test)
            
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("MSE", f"{mse:.4f}")
            with col2:
                st.metric("RMSE", f"{rmse:.4f}")
            with col3:
                st.metric("MAE", f"{mae:.4f}")
            with col4:
                st.metric("R² Score", f"{r2:.4f}")
            
            fig = go.Figure()
            
            fig.add_trace(go.Scatter(
                x=test_data['timestamp'],
                y=y_test.values,
                mode='lines',
                name='Actual',
                line=dict(color='#00d4ff', width=3)
            ))
            
            fig.add_trace(go.Scatter(
                x=test_data['timestamp'],
                y=y_pred,
                mode='lines',
                name='Predicted',
                line=dict(color='#ff6b6b', width=3, dash='dash')
            ))
            
            fig.update_layout(
                title='Actual vs Predicted Lean Angle',
                xaxis_title='Time (seconds)',
                yaxis_title='Lean Angle (degrees)',
                hovermode='x unified',
                height=500,
                plot_bgcolor='rgba(20, 20, 40, 0.95)',
                paper_bgcolor='rgba(20, 20, 40, 0.95)',
                font=dict(color='white', family='Roboto'),
                title_font=dict(size=20, family='Orbitron')
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            residuals = y_test.values - y_pred
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig_residual = go.Figure()
                fig_residual.add_trace(go.Histogram(
                    x=residuals,
                    nbinsx=50,
                    marker_color='#00ff88',
                    opacity=0.8
                ))
                fig_residual.add_vline(x=0, line_dash="dash", line_color="#ff6b6b", line_width=3)
                fig_residual.update_layout(
                    title='Error Distribution',
                    xaxis_title='Prediction Error (degrees)',
                    yaxis_title='Frequency',
                    height=400,
                    plot_bgcolor='rgba(20, 20, 40, 0.95)',
                    paper_bgcolor='rgba(20, 20, 40, 0.95)',
                    font=dict(color='white')
                )
                st.plotly_chart(fig_residual, use_container_width=True)
            
            with col2:
                fig_scatter = go.Figure()
                fig_scatter.add_trace(go.Scatter(
                    x=y_test.values,
                    y=y_pred,
                    mode='markers',
                    marker=dict(color='#00ff88', size=6, opacity=0.6)
                ))
                fig_scatter.add_trace(go.Scatter(
                    x=[y_test.min(), y_test.max()],
                    y=[y_test.min(), y_test.max()],
                    mode='lines',
                    line=dict(color='#ff6b6b', dash='dash', width=3),
                    name='Perfect Prediction'
                ))
                fig_scatter.update_layout(
                    title='Actual vs Predicted',
                    xaxis_title='Actual (degrees)',
                    yaxis_title='Predicted (degrees)',
                    height=400,
                    plot_bgcolor='rgba(20, 20, 40, 0.95)',
                    paper_bgcolor='rgba(20, 20, 40, 0.95)',
                    font=dict(color='white')
                )
                st.plotly_chart(fig_scatter, use_container_width=True)
        
        else:
            st.warning("⚠️ Train the model first in the 'Model Training' tab")
    
    # TAB 4: Live Dashboard
    with tab4:
        st.header("📊 Real-Time Forecasting Dashboard")
        
        if 'model' in st.session_state:
            test_data = st.session_state['test_data']
            y_test = st.session_state['y_test']
            X_test = st.session_state['X_test']
            model = st.session_state['model']
            
            col1, col2, col3 = st.columns([2, 1, 1])
            
            with col1:
                auto_play = st.checkbox("🎬 Auto Play", value=False, key="auto_play_tab4")
            
            with col2:
                play_speed = st.selectbox("Speed", ["0.5x", "1x", "2x", "5x"], index=1)
                speed_multiplier = float(play_speed.replace('x', ''))
            
            with col3:
                if st.button("🔄 Reset"):
                    st.session_state['play_index'] = 0
            
            if 'play_index' not in st.session_state:
                st.session_state['play_index'] = 0
            
            if not auto_play:
                time_idx = st.slider(
                    "Select Time Point",
                    0,
                    len(y_test) - 1,
                    st.session_state['play_index'],
                    key="time_slider_tab4"
                )
                st.session_state['play_index'] = time_idx
            else:
                time_idx = st.session_state['play_index']
            
            actual_angle = y_test.iloc[time_idx]
            forecasted_angle = model.predict(X_test.iloc[[time_idx]])[0]
            
            current_timestamp = test_data['timestamp'].iloc[time_idx]
            elapsed_time = current_timestamp
            time_display, elapsed_display = format_time_display(start_time, elapsed_time)
            
            st.markdown(f"""
            <div class="time-display">
                <h2>{'🕐 ' + time_display if time_display else '⏱️'} {elapsed_display}</h2>
                <p>Timestamp: {current_timestamp:.2f}s | Frame: {time_idx + 1}/{len(y_test)}</p>
            </div>
            """, unsafe_allow_html=True)
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig_actual = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=actual_angle,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Current Actual Angle", 'font': {'size': 24, 'family': 'Orbitron'}},
                    delta={'reference': 0, 'increasing': {'color': "#ff6b6b"}},
                    gauge={
                        'axis': {'range': [-60, 60], 'tickwidth': 2, 'tickcolor': "#00d4ff"},
                        'bar': {'color': "#00d4ff", 'thickness': 0.8},
                        'bgcolor': "rgba(20, 20, 40, 0.95)",
                        'borderwidth': 3,
                        'bordercolor': "#00d4ff",
                        'steps': [
                            {'range': [-60, -30], 'color': 'rgba(255, 107, 107, 0.3)'},
                            {'range': [-30, -10], 'color': 'rgba(255, 217, 61, 0.3)'},
                            {'range': [-10, 10], 'color': 'rgba(0, 255, 136, 0.3)'},
                            {'range': [10, 30], 'color': 'rgba(255, 217, 61, 0.3)'},
                            {'range': [30, 60], 'color': 'rgba(255, 107, 107, 0.3)'}
                        ],
                        'threshold': {
                            'line': {'color': "#ff0000", 'width': 5},
                            'thickness': 0.8,
                            'value': 45
                        }
                    }
                ))
                
                fig_actual.update_layout(
                    height=450,
                    font={'size': 18, 'color': 'white'},
                    paper_bgcolor='rgba(20, 20, 40, 0.95)'
                )
                st.plotly_chart(fig_actual, use_container_width=True)
            
            with col2:
                fig_forecast = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=forecasted_angle,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Forecasted Angle", 'font': {'size': 24, 'family': 'Orbitron'}},
                    delta={'reference': actual_angle, 'increasing': {'color': "orange"}},
                    gauge={
                        'axis': {'range': [-60, 60], 'tickwidth': 2, 'tickcolor': "#00ff88"},
                        'bar': {'color': "#00ff88", 'thickness': 0.8},
                        'bgcolor': "rgba(20, 20, 40, 0.95)",
                        'borderwidth': 3,
                        'bordercolor': "#00ff88",
                        'steps': [
                            {'range': [-60, -30], 'color': 'rgba(255, 107, 107, 0.3)'},
                            {'range': [-30, -10], 'color': 'rgba(255, 217, 61, 0.3)'},
                            {'range': [-10, 10], 'color': 'rgba(0, 255, 136, 0.3)'},
                            {'range': [10, 30], 'color': 'rgba(255, 217, 61, 0.3)'},
                            {'range': [30, 60], 'color': 'rgba(255, 107, 107, 0.3)'}
                        ],
                        'threshold': {
                            'line': {'color': "#ff0000", 'width': 5},
                            'thickness': 0.8,
                            'value': 45
                        }
                    }
                ))
                
                fig_forecast.update_layout(
                    height=450,
                    font={'size': 18, 'color': 'white'},
                    paper_bgcolor='rgba(20, 20, 40, 0.95)'
                )
                st.plotly_chart(fig_forecast, use_container_width=True)
            
            st.markdown("---")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Actual", f"{actual_angle:.2f}°")
            with col2:
                st.metric("Forecast", f"{forecasted_angle:.2f}°")
            with col3:
                st.metric("Error", f"{abs(actual_angle - forecasted_angle):.2f}°")
            with col4:
                direction = "LEFT" if forecasted_angle < -2 else "RIGHT" if forecasted_angle > 2 else "UPRIGHT"
                st.metric("Direction", direction)
            
            if auto_play:
                time.sleep(0.1 / speed_multiplier)
                st.session_state['play_index'] = (st.session_state['play_index'] + 1) % len(y_test)
                st.rerun()
        
        else:
            st.warning("⚠️ Train the model first")
    
    # TAB 5: Animation
    with tab5:
        st.header("🏍️ Motorcycle Lean Animation")
        
        if 'model' in st.session_state:
            test_data = st.session_state['test_data']
            y_test = st.session_state['y_test']
            X_test = st.session_state['X_test']
            model = st.session_state['model']
            
            col1, col2, col3 = st.columns([2, 1, 1])
            
            with col1:
                auto_play_anim = st.checkbox("🎬 Auto Play", value=False, key="auto_play_anim")
            
            with col2:
                play_speed_anim = st.selectbox("Speed", ["0.5x", "1x", "2x", "5x"], index=1, key="speed_anim")
                speed_multiplier_anim = float(play_speed_anim.replace('x', ''))
            
            with col3:
                if st.button("🔄 Reset", key="reset_anim"):
                    st.session_state['play_index_anim'] = 0
            
            if 'play_index_anim' not in st.session_state:
                st.session_state['play_index_anim'] = 0
            
            if not auto_play_anim:
                time_idx = st.slider(
                    "Select Time",
                    0,
                    len(y_test) - 1,
                    st.session_state['play_index_anim'],
                    key="animation_slider"
                )
                st.session_state['play_index_anim'] = time_idx
            else:
                time_idx = st.session_state['play_index_anim']
            
            actual_angle = y_test.iloc[time_idx]
            forecasted_angle = model.predict(X_test.iloc[[time_idx]])[0]
            
            current_timestamp = test_data['timestamp'].iloc[time_idx]
            time_display, elapsed_display = format_time_display(start_time, current_timestamp)
            
            st.markdown(f"""
            <div class="time-display">
                <h2>{'🕐 ' + time_display if time_display else '⏱️'} {elapsed_display}</h2>
                <p>Frame: {time_idx + 1}/{len(y_test)}</p>
            </div>
            """, unsafe_allow_html=True)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Actual Lean")
                fig_actual_bike = create_motorcycle_animation(actual_angle, "Actual Lean")
                st.plotly_chart(fig_actual_bike, use_container_width=True)
                
                col_m1, col_m2 = st.columns(2)
                with col_m1:
                    st.metric("Angle", f"{actual_angle:.2f}°")
                with col_m2:
                    direction = "LEFT" if actual_angle < -2 else "RIGHT" if actual_angle > 2 else "UPRIGHT"
                    st.metric("Direction", direction)
            
            with col2:
                st.subheader("Forecasted Lean")
                fig_forecast_bike = create_motorcycle_animation(forecasted_angle, "Forecasted Lean")
                st.plotly_chart(fig_forecast_bike, use_container_width=True)
                
                col_m3, col_m4 = st.columns(2)
                with col_m3:
                    st.metric("Angle", f"{forecasted_angle:.2f}°")
                with col_m4:
                    st.metric("Error", f"{abs(actual_angle - forecasted_angle):.2f}°")
            
            if auto_play_anim:
                time.sleep(0.1 / speed_multiplier_anim)
                st.session_state['play_index_anim'] = (st.session_state['play_index_anim'] + 1) % len(y_test)
                st.rerun()
        
        else:
            st.warning("⚠️ Train the model first")
    
    # TAB 6: Forecast Mode
    with tab6:
        st.header("🔮 Real-Time Forecast Mode")
        
        if 'model' not in st.session_state:
            st.warning("⚠️ Train the model first")
        else:
            st.info("📤 Upload new data for instant predictions")
            
            if new_data_file is not None:
                new_filename = new_data_file.name
                new_start_time = extract_time_from_filename(new_filename)
                
                if new_start_time:
                    st.success(f"🕐 {new_start_time.strftime('%Y-%m-%d %H:%M')}")
                
                with st.spinner('Processing...'):
                    new_df = load_and_process_data(new_data_file)
                
                st.success(f"✅ {len(new_df):,} records loaded")
                
                model = st.session_state['model']
                feature_columns = st.session_state['feature_columns']
                
                missing_features = [f for f in feature_columns if f not in new_df.columns]
                if missing_features:
                    st.error(f"❌ Missing: {', '.join(missing_features)}")
                else:
                    X_new = new_df[feature_columns]
                    y_new_forecast = model.predict(X_new)
                    
                    col1, col2, col3 = st.columns([2, 1, 1])
                    
                    with col1:
                        auto_play_new = st.checkbox("🎬 Auto Play", value=False, key="auto_play_new")
                    
                    with col2:
                        play_speed_new = st.selectbox("Speed", ["0.5x", "1x", "2x", "5x"], index=1, key="speed_new")
                        speed_multiplier_new = float(play_speed_new.replace('x', ''))
                    
                    with col3:
                        if st.button("🔄 Reset", key="reset_new"):
                            st.session_state['play_index_new'] = 0
                    
                    if 'play_index_new' not in st.session_state:
                        st.session_state['play_index_new'] = 0
                    
                    if not auto_play_new:
                        time_idx_new = st.slider(
                            "Select Time",
                            0,
                            len(y_new_forecast) - 1,
                            st.session_state['play_index_new'],
                            key="time_slider_new"
                        )
                        st.session_state['play_index_new'] = time_idx_new
                    else:
                        time_idx_new = st.session_state['play_index_new']
                    
                    forecasted_angle_new = y_new_forecast[time_idx_new]
                    
                    current_timestamp_new = new_df['timestamp'].iloc[time_idx_new]
                    time_display_new, elapsed_display_new = format_time_display(new_start_time, current_timestamp_new)
                    
                    st.markdown(f"""
                    <div class="time-display">
                        <h2>{'🕐 ' + time_display_new if time_display_new else '⏱️'} {elapsed_display_new}</h2>
                        <p>Frame: {time_idx_new + 1}/{len(y_new_forecast)}</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    fig_forecast_new = go.Figure(go.Indicator(
                        mode="gauge+number+delta",
                        value=forecasted_angle_new,
                        domain={'x': [0, 1], 'y': [0, 1]},
                        title={'text': "Live Forecast", 'font': {'size': 28, 'family': 'Orbitron'}},
                        delta={'reference': 0},
                        gauge={
                            'axis': {'range': [-60, 60], 'tickwidth': 2},
                            'bar': {'color': "#00ff88", 'thickness': 0.9},
                            'bgcolor': "rgba(20, 20, 40, 0.95)",
                            'borderwidth': 4,
                            'bordercolor': "#00ff88",
                            'steps': [
                                {'range': [-60, -30], 'color': 'rgba(255, 107, 107, 0.3)'},
                                {'range': [-30, -10], 'color': 'rgba(255, 217, 61, 0.3)'},
                                {'range': [-10, 10], 'color': 'rgba(0, 255, 136, 0.3)'},
                                {'range': [10, 30], 'color': 'rgba(255, 217, 61, 0.3)'},
                                {'range': [30, 60], 'color': 'rgba(255, 107, 107, 0.3)'}
                            ]
                        }
                    ))
                    
                    fig_forecast_new.update_layout(
                        height=500,
                        font={'size': 20, 'color': 'white'},
                        paper_bgcolor='rgba(20, 20, 40, 0.95)'
                    )
                    st.plotly_chart(fig_forecast_new, use_container_width=True)
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Forecast", f"{forecasted_angle_new:.2f}°")
                    with col2:
                        direction = "LEFT" if forecasted_angle_new < -2 else "RIGHT" if forecasted_angle_new > 2 else "UPRIGHT"
                        st.metric("Direction", direction)
                    with col3:
                        risk = "🔴 HIGH" if abs(forecasted_angle_new) > 40 else "🟡 MODERATE" if abs(forecasted_angle_new) > 25 else "🟢 SAFE"
                        st.metric("Risk", risk)
                    
                    st.markdown("---")
                    
                    fig_bike_new = create_motorcycle_animation(forecasted_angle_new, "Live Forecast")
                    st.plotly_chart(fig_bike_new, use_container_width=True)
                    
                    forecast_df = pd.DataFrame({
                        'timestamp': new_df['timestamp'],
                        'forecasted_lean_angle': y_new_forecast
                    })
                    
                    csv = forecast_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Results",
                        data=csv,
                        file_name=f"forecast_{new_filename}",
                        mime="text/csv",
                        use_container_width=True
                    )
                    
                    if auto_play_new:
                        time.sleep(0.1 / speed_multiplier_new)
                        st.session_state['play_index_new'] = (st.session_state['play_index_new'] + 1) % len(y_new_forecast)
                        st.rerun()
            
            else:
                st.info("📤 Upload new data in sidebar")

# Sidebar footer
st.sidebar.markdown("---")
st.sidebar.markdown("""
<div style='text-align: center; padding: 1rem; background: rgba(255, 255, 255, 0.1); border-radius: 10px;'>
    <h4 style='margin: 0; color: #00ff88; font-family: Orbitron;'>About LeanAI</h4>
    <p style='font-size: 0.85rem; margin: 10px 0 0 0; line-height: 1.6;'>
        Advanced motorcycle lean angle analytics powered by XGBoost machine learning.
        Real-time sensor fusion with complementary filtering for precise predictions.
    </p>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("<br>", unsafe_allow_html=True)

st.sidebar.markdown("""
<div style='text-align: center; padding: 0.5rem;'>
    <p style='font-size: 0.75rem; color: rgba(255, 255, 255, 0.6); margin: 0;'>
        © 2024 LeanAI Platform<br>
        Version 1.0.0
    </p>
</div>
""", unsafe_allow_html=True)