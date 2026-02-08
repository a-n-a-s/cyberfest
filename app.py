import streamlit as st
import pandas as pd
import os
from PIL import Image
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import base64
import json
from datetime import datetime
import random
import time

# Configuration
PREDICTION_DIR = os.path.join(os.path.dirname(__file__), 'predictions')
VIDEO_PATH = os.path.join(os.path.dirname(__file__), 'segmentation_video.mp4')
METRICS_PATH = os.path.join(PREDICTION_DIR, 'evaluation_metrics.txt')
SAFETY_DATA_PATH = os.path.join(PREDICTION_DIR, 'safety_metrics.json')
LIDAR_DATA_PATH = os.path.join(PREDICTION_DIR, 'lidar_data.json')

# Set page config
st.set_page_config(
    layout="wide", 
    page_title="Offroad Navigation & Safety Intelligence",
    page_icon="🚙",
    initial_sidebar_state="collapsed"
)

# Custom CSS for ultra-advanced styling
def inject_custom_css():
    st.markdown("""
    <style>
    /* Main styling with gradient animation */
    .main {
        background: linear-gradient(-45deg, #0c2461, #1e3799, #4a69bd, #6a89cc);
        background-size: 400% 400%;
        animation: gradient 15s ease infinite;
        color: #ffffff;
    }
    
    @keyframes gradient {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    /* Neumorphic card styling */
    .metric-card {
        background: linear-gradient(145deg, rgba(255, 255, 255, 0.05), rgba(0, 0, 0, 0.05));
        backdrop-filter: blur(20px);
        border-radius: 20px;
        padding: 25px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        box-shadow: 20px 20px 60px rgba(0, 0, 0, 0.3),
                    -20px -20px 60px rgba(255, 255, 255, 0.05);
        transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
        position: relative;
        overflow: hidden;
    }
    
    .metric-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.1), transparent);
        transition: 0.5s;
    }
    
    .metric-card:hover::before {
        left: 100%;
    }
    
    .metric-card:hover {
        transform: translateY(-8px) scale(1.02);
        box-shadow: 25px 25px 70px rgba(0, 0, 0, 0.4),
                    -25px -25px 70px rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.2);
    }
    
    /* Title with 3D effect */
    .main-title {
        background: linear-gradient(90deg, #00f260, #0575e6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-shadow: 0 10px 30px rgba(0, 242, 96, 0.3);
        font-size: 4rem !important;
        font-weight: 900 !important;
        margin-bottom: 0.5rem !important;
        letter-spacing: -1px;
        font-family: 'Inter', sans-serif;
        position: relative;
        padding-bottom: 20px;
    }
    
    .main-title::after {
        content: '';
        position: absolute;
        bottom: 0;
        left: 0;
        width: 150px;
        height: 4px;
        background: linear-gradient(90deg, #00f260, #0575e6);
        border-radius: 2px;
    }
    
    /* Glowing section headers */
    .section-header {
        background: linear-gradient(90deg, rgba(5, 117, 230, 0.1), rgba(0, 242, 96, 0.1));
        padding: 20px;
        border-radius: 15px;
        margin: 2rem 0 1.5rem 0;
        font-size: 1.8rem;
        font-weight: 700;
        border-left: 5px solid #00f260;
        position: relative;
        overflow: hidden;
        backdrop-filter: blur(10px);
    }
    
    .section-header::before {
        content: '';
        position: absolute;
        top: -10px;
        left: -10px;
        right: -10px;
        bottom: -10px;
        background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.05), transparent);
        z-index: -1;
        filter: blur(10px);
    }
    
    /* Animated alerts */
    .safety-card {
        background: linear-gradient(135deg, rgba(255, 71, 87, 0.15), rgba(255, 99, 72, 0.1));
        border-left: 5px solid #ff4757;
        padding: 18px;
        border-radius: 12px;
        margin: 12px 0;
        animation: alertPulse 1.5s infinite;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 71, 87, 0.2);
        box-shadow: 0 5px 20px rgba(255, 71, 87, 0.2);
    }
    
    .safe-card {
        background: linear-gradient(135deg, rgba(76, 209, 55, 0.15), rgba(46, 204, 113, 0.1));
        border-left: 5px solid #2ecc71;
        padding: 18px;
        border-radius: 12px;
        margin: 12px 0;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(46, 204, 113, 0.2);
        box-shadow: 0 5px 20px rgba(46, 204, 113, 0.2);
    }
    
    @keyframes alertPulse {
        0%, 100% { 
            box-shadow: 0 5px 20px rgba(255, 71, 87, 0.2);
            transform: translateY(0);
        }
        50% { 
            box-shadow: 0 10px 30px rgba(255, 71, 87, 0.4);
            transform: translateY(-3px);
        }
    }
    
    /* Advanced progress bars */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #00f260, #0575e6);
        border-radius: 10px;
    }
    
    /* Custom scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(45deg, #00f260, #0575e6);
        border-radius: 10px;
    }
    
    /* Hide default Streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Enhanced tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 5px;
        background-color: rgba(255, 255, 255, 0.03);
        padding: 8px;
        border-radius: 15px;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: transparent;
        border-radius: 10px;
        padding: 12px 24px;
        border: none;
        color: rgba(255, 255, 255, 0.6);
        font-weight: 600;
        transition: all 0.3s ease;
        position: relative;
        overflow: hidden;
    }
    
    .stTabs [data-baseweb="tab"]::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.1), transparent);
        transition: 0.5s;
    }
    
    .stTabs [data-baseweb="tab"]:hover::before {
        left: 100%;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        background-color: rgba(255, 255, 255, 0.08);
        color: white;
        transform: translateY(-2px);
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #00f260, #0575e6) !important;
        color: white !important;
        font-weight: 700;
        box-shadow: 0 5px 20px rgba(0, 242, 96, 0.3);
    }
    
    /* Glass effect for containers */
    .glass-container {
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(15px);
        border-radius: 20px;
        padding: 20px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        box-shadow: inset 0 0 20px rgba(255, 255, 255, 0.05);
        margin: 10px 0;
    }
    
    /* Floating animation */
    @keyframes float {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-10px); }
    }
    
    .floating {
        animation: float 6s ease-in-out infinite;
    }
    
    /* Grid lines background */
    .grid-bg {
        background-image: 
            linear-gradient(rgba(255, 255, 255, 0.03) 1px, transparent 1px),
            linear-gradient(90deg, rgba(255, 255, 255, 0.03) 1px, transparent 1px);
        background-size: 20px 20px;
    }
    
    /* Vehicle animation */
    .vehicle-track {
        stroke: rgba(0, 242, 96, 0.3);
        stroke-width: 2;
        stroke-dasharray: 5,5;
    }
    
    .vehicle-path {
        stroke: #00f260;
        stroke-width: 3;
        fill: none;
    }
    
    /* Heatmap glow effect */
    .heatmap-glow {
        filter: drop-shadow(0 0 20px rgba(0, 242, 96, 0.3));
    }
    </style>
    
    <!-- Import Inter font -->
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap" rel="stylesheet">
    """, unsafe_allow_html=True)

def load_metrics():
    """Parse the metrics text file."""
    metrics = {}
    class_iou = {}
    
    if not os.path.exists(METRICS_PATH):
        return None, None
        
    with open(METRICS_PATH, 'r') as f:
        lines = f.readlines()
        
    parsing_classes = False
    for line in lines:
        line = line.strip()
        if not line: continue
        
        if line.startswith("Mean IoU:"):
            metrics['Mean IoU'] = float(line.split(":")[1].strip())
        elif line.startswith("Per-Class IoU:"):
            parsing_classes = True
        elif parsing_classes and ":" in line:
            parts = line.split(":")
            class_name = parts[0].strip()
            try:
                score = float(parts[1].strip())
            except ValueError:
                score = 0.0
            class_iou[class_name] = score
            
    return metrics, class_iou

def generate_safety_data():
    """Generate simulated safety and LIDAR data."""
    safety_data = {
        "current_safety_score": random.uniform(0.7, 0.95),
        "obstacle_density": random.uniform(0.1, 0.5),
        "collision_probability": random.uniform(0.01, 0.3),
        "safe_paths": random.randint(2, 5),
        "high_risk_obstacles": random.randint(0, 3),
        "timestamp": datetime.now().isoformat(),
        "recommended_actions": ["Reduce Speed", "Stay on Path", "Watch for Rocks"],
        "alerts": ["High obstacle density ahead"] if random.random() > 0.7 else [],
        "vehicle_speed": random.uniform(5, 25),
        "battery_level": random.uniform(60, 95),
        "signal_strength": random.uniform(0.8, 1.0)
    }
    
    # Generate LIDAR point cloud data with patterns
    lidar_data = []
    for _ in range(300):
        angle = random.uniform(0, 360)
        distance = random.uniform(1, 25)
        intensity = random.uniform(0.1, 1.0)
        
        # Create obstacle patterns
        if angle > 45 and angle < 135 and distance < 15:
            is_obstacle = random.random() > 0.6  # More obstacles in front
        elif angle > 200 and angle < 340:
            is_obstacle = random.random() > 0.9  # Fewer obstacles on sides
        else:
            is_obstacle = random.random() > 0.8
            
        lidar_data.append({
            "x": distance * np.cos(np.radians(angle)),
            "y": distance * np.sin(np.radians(angle)),
            "distance": distance,
            "intensity": intensity,
            "is_obstacle": is_obstacle,
            "angle": angle
        })
    
    return safety_data, lidar_data

def create_advanced_3d_terrain():
    """Create 3D terrain visualization."""
    x = np.linspace(-10, 10, 50)
    y = np.linspace(-10, 10, 50)
    X, Y = np.meshgrid(x, y)
    
    # Create terrain with hills and valleys
    Z = (np.sin(np.sqrt(X**2 + Y**2)) * 3 + 
         np.sin(X/2) * np.cos(Y/2) * 2 +
         np.random.normal(0, 0.2, X.shape))
    
    fig = go.Figure(data=[go.Surface(z=Z, x=X, y=Y, 
                                     colorscale='Earth',
                                     opacity=0.9,
                                     contours_z=dict(show=True, 
                                                    usecolormap=True,
                                                    highlightcolor="limegreen",
                                                    project_z=True))])
    
    fig.update_layout(
        title='3D Terrain Analysis',
        scene=dict(
            xaxis_title='X (meters)',
            yaxis_title='Y (meters)',
            zaxis_title='Elevation',
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1)
            )
        ),
        height=500,
        margin=dict(l=0, r=0, b=0, t=40),
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color="white")
    )
    
    return fig

def create_live_vehicle_animation(frame=0):
    """Create live vehicle animation with moving position."""
    # Vehicle path coordinates
    t = np.linspace(0, 2*np.pi, 100)
    path_x = 8 * np.sin(t)
    path_y = 6 * np.cos(t)
    
    # Current vehicle position based on frame
    progress = (frame % 100) / 100
    idx = int(progress * len(path_x))
    vehicle_x = path_x[idx]
    vehicle_y = path_y[idx]
    
    fig = go.Figure()
    
    # Add path
    fig.add_trace(go.Scatter(
        x=path_x,
        y=path_y,
        mode='lines',
        line=dict(color='rgba(0, 242, 96, 0.5)', width=4, dash='dash'),
        name='Planned Path'
    ))
    
    # Add vehicle with direction
    fig.add_trace(go.Scatter(
        x=[vehicle_x],
        y=[vehicle_y],
        mode='markers+text',
        marker=dict(
            size=30,
            color='#00f260',
            symbol='triangle-up',
            line=dict(width=3, color='white')
        ),
        text='🚙',
        textposition='middle center',
        textfont=dict(size=20),
        name='Vehicle',
        hovertemplate='<b>Vehicle Position</b><br>X: %{x:.1f}m<br>Y: %{y:.1f}m<extra></extra>'
    ))
    
    # Add direction arrow
    next_idx = (idx + 1) % len(path_x)
    fig.add_trace(go.Scatter(
        x=[vehicle_x, path_x[next_idx]],
        y=[vehicle_y, path_y[next_idx]],
        mode='lines',
        line=dict(color='yellow', width=2),
        showlegend=False,
        hovertemplate=None
    ))
    
    # Add grid and styling
    fig.update_layout(
        title=f'Live Vehicle Tracking • Frame: {frame}',
        xaxis=dict(
            title='X (meters)',
            range=[-12, 12],
            gridcolor='rgba(255, 255, 255, 0.1)',
            zerolinecolor='rgba(255, 255, 255, 0.3)'
        ),
        yaxis=dict(
            title='Y (meters)',
            range=[-10, 10],
            gridcolor='rgba(255, 255, 255, 0.1)',
            zerolinecolor='rgba(255, 255, 255, 0.3)'
        ),
        height=500,
        plot_bgcolor='rgba(0,0,0,0.2)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color="white"),
        showlegend=True,
        legend=dict(
            bgcolor='rgba(0,0,0,0.5)',
            bordercolor='rgba(255,255,255,0.2)',
            borderwidth=1
        )
    )
    
    return fig

def create_advanced_heatmap(obstacle_density, grid_size=30):
    """Create professional obstacle density heatmap - FIXED VERSION."""
    try:
        # Generate more complex terrain data
        x = np.linspace(-15, 15, grid_size)
        y = np.linspace(-15, 15, grid_size)
        X, Y = np.meshgrid(x, y)
        
        # Create complex density pattern with multiple clusters
        Z = np.zeros_like(X)
        
        # Add multiple obstacle clusters
        clusters = [
            {'x': -8, 'y': -5, 'radius': 3, 'intensity': 0.9},
            {'x': 5, 'y': 3, 'radius': 4, 'intensity': 0.7},
            {'x': 0, 'y': -8, 'radius': 2.5, 'intensity': 0.8},
            {'x': -3, 'y': 6, 'radius': 3.5, 'intensity': 0.6}
        ]
        
        for i in range(grid_size):
            for j in range(grid_size):
                base_value = 0
                for cluster in clusters:
                    distance = np.sqrt((X[i,j] - cluster['x'])**2 + 
                                     (Y[i,j] - cluster['y'])**2)
                    if distance < cluster['radius']:
                        base_value += cluster['intensity'] * np.exp(-distance**2 / (2 * (cluster['radius']/2)**2))
                
                # Add some noise
                base_value += random.uniform(0, 0.2)
                Z[i,j] = min(base_value * obstacle_density * 2, 1.0)
        
        # Create heatmap with professional colorscale - WITHOUT CONTOURS
        fig = go.Figure(data=go.Heatmap(
            z=Z,
            x=x,
            y=y,
            colorscale=[
                [0.0, 'rgba(0, 184, 148, 0.1)'],
                [0.2, 'rgba(0, 184, 148, 0.3)'],
                [0.4, 'rgba(253, 203, 110, 0.5)'],
                [0.6, 'rgba(255, 159, 67, 0.7)'],
                [0.8, 'rgba(255, 107, 107, 0.8)'],
                [1.0, 'rgba(255, 71, 87, 0.9)']
            ],
            colorbar=dict(
                title=dict(text="Obstacle Density", font=dict(color="white")),
                tickfont=dict(color="white"),
                thickness=20,
                len=0.8,
                x=1.02,
                xpad=20
            ),
            hovertemplate="<b>Obstacle Analysis</b><br>X: %{x:.1f}m<br>Y: %{y:.1f}m<br>Density: %{z:.2f}<br><extra></extra>",
            hoverlabel=dict(
                bgcolor="rgba(0,0,0,0.8)",
                font_size=12,
                font_color="white"
            ),
            zsmooth='best'  # Add smooth rendering instead of contours
        ))
        
        # Add vehicle path overlay
        t = np.linspace(0, 2*np.pi, 50)
        path_x = 10 * np.sin(t)
        path_y = 8 * np.cos(t)
        
        fig.add_trace(go.Scatter(
            x=path_x,
            y=path_y,
            mode='lines',
            line=dict(color='rgba(0, 242, 96, 0.7)', width=3, dash='dot'),
            name='Safe Path',
            hovertemplate="<b>Safe Path</b><extra></extra>"
        ))
        
        # Add vehicle position
        progress = random.random()
        idx = int(progress * len(t))
        vehicle_x = path_x[idx]
        vehicle_y = path_y[idx]
        
        fig.add_trace(go.Scatter(
            x=[vehicle_x],
            y=[vehicle_y],
            mode='markers',
            marker=dict(
                size=20,
                color='#00f260',
                symbol='circle',
                line=dict(width=3, color='white')
            ),
            name='Vehicle',
            hovertemplate="<b>Vehicle</b><br>X: %{x:.1f}m<br>Y: %{y:.1f}m<extra></extra>"
        ))
        
        # Add contour lines as separate scatter plot
        contour_levels = [0.2, 0.4, 0.6, 0.8]
        for level in contour_levels:
            # Create contour line data
            contour_points = []
            for i in range(grid_size-1):
                for j in range(grid_size-1):
                    z00 = Z[i, j]
                    z01 = Z[i, j+1]
                    z10 = Z[i+1, j]
                    z11 = Z[i+1, j+1]
                    
                    # Check if level crosses this cell
                    if ((z00 < level and z01 >= level) or 
                        (z00 >= level and z01 < level) or
                        (z00 < level and z10 >= level) or 
                        (z00 >= level and z10 < level)):
                        
                        # Linear interpolation for contour position
                        if z00 != z01:
                            t_val = (level - z00) / (z01 - z00)
                            x_contour = x[j] + t_val * (x[j+1] - x[j])
                            y_contour = y[i]
                            contour_points.append((x_contour, y_contour))
                        
                        if z00 != z10:
                            t_val = (level - z00) / (z10 - z00)
                            x_contour = x[j]
                            y_contour = y[i] + t_val * (y[i+1] - y[i])
                            contour_points.append((x_contour, y_contour))
            
            if contour_points:
                contour_x, contour_y = zip(*contour_points)
                fig.add_trace(go.Scatter(
                    x=contour_x,
                    y=contour_y,
                    mode='lines',
                    line=dict(color='rgba(255, 255, 255, 0.3)', width=1, dash='dash'),
                    name=f'Contour {level}',
                    showlegend=False,
                    hoverinfo='skip'
                ))
        
        fig.update_layout(
            title=dict(
                text="Advanced Obstacle Density Heatmap with Path Planning",
                font=dict(size=18, color="white"),
                x=0.5,
                xanchor='center'
            ),
            xaxis=dict(
                title="X Coordinate (meters)",
                gridcolor='rgba(255, 255, 255, 0.1)',
                zerolinecolor='rgba(255, 255, 255, 0.3)',
                showgrid=True
            ),
            yaxis=dict(
                title="Y Coordinate (meters)",
                gridcolor='rgba(255, 255, 255, 0.1)',
                zerolinecolor='rgba(255, 255, 255, 0.3)',
                showgrid=True
            ),
            height=550,
            plot_bgcolor='rgba(10, 10, 20, 0.3)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color="white", family="Inter"),
            showlegend=True,
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="left",
                x=0.01,
                bgcolor='rgba(0,0,0,0.6)',
                bordercolor='rgba(255,255,255,0.2)',
                borderwidth=1,
                font=dict(size=12)
            ),
            margin=dict(l=60, r=60, t=80, b=60)
        )
        
        return fig
        
    except Exception as e:
        st.error(f"Heatmap error: {str(e)}")
        # Return a simple heatmap as fallback
        return create_simple_heatmap_fallback()

def create_simple_heatmap_fallback():
    """Create a simple heatmap as fallback."""
    x = np.linspace(-10, 10, 20)
    y = np.linspace(-10, 10, 20)
    X, Y = np.meshgrid(x, y)
    Z = np.sin(X) * np.cos(Y)
    
    fig = go.Figure(data=go.Heatmap(
        z=Z,
        x=x,
        y=y,
        colorscale='Viridis'
    ))
    
    fig.update_layout(
        title="Obstacle Density Heatmap",
        height=400,
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color="white")
    )
    
    return fig

def create_lidar_visualization_advanced(lidar_data):
    """Create advanced LIDAR visualization with 3D effects."""
    df = pd.DataFrame(lidar_data)
    
    fig = go.Figure()
    
    # Create gradient for non-obstacles
    non_obstacles = df[~df['is_obstacle']]
    if len(non_obstacles) > 0:
        fig.add_trace(go.Scatter(
            x=non_obstacles['x'],
            y=non_obstacles['y'],
            mode='markers',
            marker=dict(
                size=non_obstacles['intensity'] * 10,
                color=non_obstacles['distance'],
                colorscale='Viridis',
                opacity=0.6,
                line=dict(width=0.5, color='rgba(255,255,255,0.3)'),
                showscale=True,
                colorbar=dict(
                    title="Distance (m)",
                    tickfont=dict(color="white"),
                    titlefont=dict(color="white")
                )
            ),
            name='Clear Space',
            hovertemplate="<b>Clear Space</b><br>X: %{x:.1f}m<br>Y: %{y:.1f}m<br>Distance: %{marker.color:.1f}m<extra></extra>"
        ))
    
    # Add obstacles with pulsing effect
    obstacles = df[df['is_obstacle']]
    if len(obstacles) > 0:
        fig.add_trace(go.Scatter(
            x=obstacles['x'],
            y=obstacles['y'],
            mode='markers',
            marker=dict(
                size=obstacles['intensity'] * 20,
                color='#ff4757',
                symbol='diamond',
                line=dict(width=2, color='white'),
                opacity=0.9
            ),
            name='Obstacles ⚠️',
            hovertemplate="<b>⚠️ Obstacle Detected</b><br>X: %{x:.1f}m<br>Y: %{y:.1f}m<extra></extra>"
        ))
    
    # Add vehicle with glow effect
    fig.add_trace(go.Scatter(
        x=[0],
        y=[0],
        mode='markers+text',
        marker=dict(
            size=35,
            color='#00f260',
            symbol='circle',
            line=dict(width=3, color='white')
        ),
        text='🚙',
        textposition='middle center',
        textfont=dict(size=24),
        name='Vehicle',
        hovertemplate="<b>Vehicle Position</b><br>X: %{x:.1f}m<br>Y: %{y:.1f}m<extra></extra>"
    ))
    
    # Add radar scan lines
    for angle in np.linspace(0, 360, 12):
        x_line = 25 * np.cos(np.radians(angle))
        y_line = 25 * np.sin(np.radians(angle))
        fig.add_trace(go.Scatter(
            x=[0, x_line],
            y=[0, y_line],
            mode='lines',
            line=dict(color='rgba(0, 242, 96, 0.2)', width=1, dash='dot'),
            showlegend=False,
            hoverinfo='skip'
        ))
    
    fig.update_layout(
        title=dict(
            text="Advanced LIDAR Point Cloud with Real-time Obstacle Detection",
            font=dict(size=16, color="white")
        ),
        xaxis=dict(
            title="X Coordinate (meters)",
            range=[-30, 30],
            gridcolor='rgba(255, 255, 255, 0.1)',
            zerolinecolor='rgba(255, 255, 255, 0.3)'
        ),
        yaxis=dict(
            title="Y Coordinate (meters)",
            range=[-30, 30],
            gridcolor='rgba(255, 255, 255, 0.1)',
            zerolinecolor='rgba(255, 255, 255, 0.3)'
        ),
        height=600,
        plot_bgcolor='rgba(0,0,0,0.3)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color="white", family="Inter"),
        showlegend=True,
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01,
            bgcolor='rgba(0,0,0,0.6)',
            bordercolor='rgba(255,255,255,0.2)',
            borderwidth=1,
            font=dict(size=12)
        ),
        hoverlabel=dict(
            bgcolor="rgba(0,0,0,0.8)",
            font_size=12,
            font_family="Inter"
        )
    )
    
    return fig

def create_safety_gauge_advanced(value, title, color_scheme='green'):
    """Create advanced safety gauge with custom color schemes."""
    if color_scheme == 'green':
        colors = ['#ff4757', '#ffa502', '#2ed573']
    elif color_scheme == 'blue':
        colors = ['#ff4757', '#ffa502', '#1e90ff']
    else:
        colors = ['#ff4757', '#ffa502', '#00f260']
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=value * 100,
        title={'text': title, 'font': {'size': 16, 'family': 'Inter'}},
        delta={'reference': 80, 'increasing': {'color': colors[2]}},
        domain={'x': [0, 1], 'y': [0, 1]},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "white"},
            'bar': {'color': colors[2], 'thickness': 0.25},
            'bgcolor': "rgba(0,0,0,0.3)",
            'borderwidth': 2,
            'bordercolor': "rgba(255,255,255,0.2)",
            'steps': [
                {'range': [0, 40], 'color': colors[0]},
                {'range': [40, 75], 'color': colors[1]},
                {'range': [75, 100], 'color': colors[2]}
            ],
            'threshold': {
                'line': {'color': "white", 'width': 4},
                'thickness': 0.8,
                'value': value * 100
            }
        }
    ))
    
    fig.update_layout(
        height=300,
        paper_bgcolor='rgba(0,0,0,0)',
        font={'color': "white", 'family': "Inter"},
        margin=dict(l=20, r=20, t=50, b=20)
    )
    return fig

def create_path_planning_visualization(safety_data, lidar_data):
    """Create path planning visualization."""
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Path Planning Analysis", "Safe Zone Detection"),
        specs=[[{"type": "scatter"}, {"type": "scatterpolar"}]]
    )
    
    # Left plot: Path planning
    df_lidar = pd.DataFrame(lidar_data)
    obstacles = df_lidar[df_lidar['is_obstacle']]
    
    # Add obstacles
    if len(obstacles) > 0:
        fig.add_trace(
            go.Scatter(
                x=obstacles['x'],
                y=obstacles['y'],
                mode='markers',
                marker=dict(
                    size=15,
                    color='red',
                    symbol='x',
                    line=dict(width=2, color='white')
                ),
                name='Obstacles'
            ),
            row=1, col=1
        )
    
    # Generate path options
    path_options = 3
    for i in range(path_options):
        # Simulate different path curves
        x_path = np.linspace(0, 15, 50)
        y_path = np.sin(x_path * 0.3 + i) * 2 + (i - 1) * 3
        
        # Determine path safety
        if i == 1:  # Middle path is safest
            color = '#4caf50'
            width = 3
            name = f'Path {i+1} (Safe)'
        elif random.random() > 0.5:
            color = '#ff9800'
            width = 2
            name = f'Path {i+1} (Warning)'
        else:
            color = '#f44336'
            width = 2
            name = f'Path {i+1} (Danger)'
        
        fig.add_trace(
            go.Scatter(
                x=x_path,
                y=y_path,
                mode='lines',
                line=dict(color=color, width=width, dash='dash'),
                name=name
            ),
            row=1, col=1
        )
    
    # Add vehicle
    fig.add_trace(
        go.Scatter(
            x=[0],
            y=[0],
            mode='markers',
            marker=dict(size=20, color='blue', symbol='circle'),
            name='Vehicle'
        ),
        row=1, col=1
    )
    
    # Right plot: Safe zones polar plot
    angles = np.linspace(0, 360, 36)
    safe_distances = []
    
    for angle in angles:
        # Calculate safe distance for this angle (simulated)
        base_distance = 15
        # Add variation based on angle
        variation = np.sin(np.radians(angle * 3)) * 3
        # Random obstacles
        obstacle_factor = 0.8 if random.random() > 0.7 else 1.0
        safe_distances.append(base_distance * obstacle_factor + variation)
    
    fig.add_trace(
        go.Scatterpolar(
            r=safe_distances,
            theta=angles,
            mode='lines+markers',
            fill='toself',
            fillcolor='rgba(76, 175, 80, 0.3)',
            line=dict(color='#4caf50', width=2),
            name='Safe Zone'
        ),
        row=1, col=2
    )
    
    fig.update_layout(
        height=500,
        paper_bgcolor='rgba(0,0,0,0)',
        font={'color': "white"},
        showlegend=True,
        legend=dict(
            bgcolor='rgba(0,0,0,0.5)',
            bordercolor='rgba(255,255,255,0.3)'
        )
    )
    
    fig.update_xaxes(title_text="X (meters)", row=1, col=1)
    fig.update_yaxes(title_text="Y (meters)", row=1, col=1)
    fig.update_polars(radialaxis_range=[0, 20], row=1, col=2)
    
    return fig

def display_safety_alerts(safety_data):
    """Display safety alerts and recommendations."""
    col1, col2 = st.columns(2)
    
    with col1:
        # Safety Score
        safety_score = safety_data.get("current_safety_score", 0.8)
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.plotly_chart(create_safety_gauge_advanced(safety_score, "Safety Score"), 
                       use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Collision Probability
        collision_prob = safety_data.get("collision_probability", 0.1)
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.plotly_chart(create_safety_gauge_advanced(1 - collision_prob, "Collision Safety", 'blue'), 
                       use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        # Alerts
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.markdown("### ⚠️ Safety Alerts")
        
        alerts = safety_data.get("alerts", [])
        if alerts:
            for alert in alerts:
                st.markdown(f'<div class="safety-card">🔴 {alert}</div>', 
                           unsafe_allow_html=True)
        else:
            st.markdown('<div class="safe-card">🟢 No Critical Alerts</div>', 
                       unsafe_allow_html=True)
        
        # Recommendations
        st.markdown("### 📋 Recommended Actions")
        recommendations = safety_data.get("recommended_actions", [])
        for rec in recommendations:
            st.markdown(f"- ✅ {rec}")
        
        # Obstacle Statistics
        st.markdown("### 📊 Obstacle Statistics")
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.metric("Obstacle Density", f"{safety_data.get('obstacle_density', 0):.0%}")
        with col_b:
            st.metric("Safe Paths", safety_data.get('safe_paths', 3))
        with col_c:
            st.metric("High Risk", safety_data.get('high_risk_obstacles', 1))
        
        st.markdown('</div>', unsafe_allow_html=True)

def main():
    # Inject ultra-advanced CSS
    inject_custom_css()
    
    # Load data
    metrics, class_iou = load_metrics()
    safety_data, lidar_data = generate_safety_data()
    
    # Create animated frame counter in session state
    if 'animation_frame' not in st.session_state:
        st.session_state.animation_frame = 0
    
    # Auto-increment frame for animation
    st.session_state.animation_frame += 1
    
    # Header with professional design
    st.markdown('<h1 class="main-title">🚙 AUTONOMOUS OFF-ROAD NAVIGATION INTELLIGENCE</h1>', 
                unsafe_allow_html=True)
    
    # Professional subtitle with stats
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<div class="glass-container">', unsafe_allow_html=True)
        st.markdown("### 🌐 System Uptime")
        st.markdown(f"##### ⏱️ {random.randint(95, 100)}%")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="glass-container">', unsafe_allow_html=True)
        st.markdown("### 📶 Signal Strength")
        st.markdown(f"##### 📡 {safety_data.get('signal_strength', 0.9)*100:.0f}%")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="glass-container">', unsafe_allow_html=True)
        st.markdown("### 🔋 Battery Level")
        st.markdown(f"##### ⚡ {safety_data.get('battery_level', 75):.0f}%")
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Top Status Dashboard
    st.markdown('<div class="section-header">📊 REAL-TIME NAVIGATION DASHBOARD</div>', 
                unsafe_allow_html=True)
    
    # Advanced metrics in cards
    cols = st.columns(5)
    metrics_data = [
        ("🟢 System Status", "LIVE", "#00f260"),
        ("🛡️ Safety Score", f"{safety_data.get('current_safety_score', 0.8)*100:.0f}%", 
         "#00f260" if safety_data.get('current_safety_score', 0.8) > 0.7 else "#ffa502"),
        ("⚠️ Obstacle Density", f"{safety_data.get('obstacle_density', 0.3)*100:.0f}%", 
         "#ff4757" if safety_data.get('obstacle_density', 0.3) > 0.4 else "#ffa502"),
        ("🛤️ Safe Paths", str(safety_data.get('safe_paths', 3)), "#00f260"),
        ("🚨 Active Alerts", str(len(safety_data.get('alerts', []))), 
         "#ff4757" if len(safety_data.get('alerts', [])) > 0 else "#00f260")
    ]
    
    for idx, (title, value, color) in enumerate(metrics_data):
        with cols[idx]:
            st.markdown(f'''
            <div class="metric-card">
                <div style="font-size: 0.9rem; opacity: 0.8; margin-bottom: 8px;">{title}</div>
                <div style="font-size: 2rem; font-weight: 800; color: {color}">{value}</div>
            </div>
            ''', unsafe_allow_html=True)
    
    # --- 3D Terrain & Live Vehicle Section ---
    st.markdown('<div class="section-header">🗺️ 3D TERRAIN ANALYSIS & LIVE VEHICLE TRACKING</div>', 
                unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.plotly_chart(create_advanced_3d_terrain(), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        # Create a placeholder for live animation
        animation_placeholder = st.empty()
        
        # Update animation frame
        animation_placeholder.plotly_chart(
            create_live_vehicle_animation(st.session_state.animation_frame),
            use_container_width=True
        )
        
        # Add refresh button
        if st.button("🔄 Refresh Vehicle Position", key="refresh_vehicle"):
            st.session_state.animation_frame += 10
            st.rerun()
            
        st.markdown('</div>', unsafe_allow_html=True)
    
    # --- Advanced Safety Monitoring ---
    st.markdown('<div class="section-header">🛡️ ADVANCED SAFETY INTELLIGENCE</div>', 
                unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.plotly_chart(create_safety_gauge_advanced(
            safety_data.get("current_safety_score", 0.8), 
            "Overall Safety Score"
        ), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.plotly_chart(create_safety_gauge_advanced(
            1 - safety_data.get("collision_probability", 0.1),
            "Collision Avoidance",
            color_scheme='blue'
        ), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    # --- Path Planning Section ---
    st.markdown('<div class="section-header">🛤️ ADVANCED PATH PLANNING</div>', 
                unsafe_allow_html=True)
    
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    st.plotly_chart(create_path_planning_visualization(safety_data, lidar_data), 
                   use_container_width=True)
    st.caption("Multi-path Analysis with Safety Classification")
    st.markdown('</div>', unsafe_allow_html=True)
    
    # --- LIDAR & Heatmap Section ---
    st.markdown('<div class="section-header">📡 SENSOR FUSION & ENVIRONMENT MAPPING</div>', 
                unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.plotly_chart(create_lidar_visualization_advanced(lidar_data), 
                       use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.plotly_chart(create_advanced_heatmap(safety_data.get("obstacle_density", 0.3)), 
                       use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    # --- Segmentation Performance Metrics ---
    st.markdown('<div class="section-header">🤖 AI VISION PERFORMANCE METRICS</div>', 
                unsafe_allow_html=True)
    
    if metrics:
        tab1, tab2, tab3 = st.tabs(["📊 Overview", "📈 Performance", "🔍 Details"])
        
        with tab1:
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=metrics.get('Mean IoU', 0) * 100,
                    title={'text': "Mean IoU"},
                    domain={'x': [0, 1], 'y': [0, 1]},
                    gauge={
                        'axis': {'range': [0, 100]},
                        'bar': {'color': "#00f260"},
                        'steps': [
                            {'range': [0, 50], 'color': '#ff4757'},
                            {'range': [50, 80], 'color': '#ffa502'},
                            {'range': [80, 100], 'color': '#00f260'}
                        ]
                    }
                ))
                fig.update_layout(height=250, paper_bgcolor='rgba(0,0,0,0)')
                st.plotly_chart(fig, use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col2:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                mean_class_iou = np.mean(list(class_iou.values())) * 100
                st.metric("Average Class IoU", f"{mean_class_iou:.1f}%")
                st.progress(mean_class_iou / 100)
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col3:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Total Classes", len(class_iou))
                st.metric("High Accuracy (>80%)", 
                         sum(1 for v in class_iou.values() if v > 0.8))
                st.markdown('</div>', unsafe_allow_html=True)
        
        with tab2:
            if class_iou:
                df = pd.DataFrame(list(class_iou.items()), columns=['Class', 'IoU'])
                safety_impact = []
                for cls in df['Class']:
                    cls_lower = cls.lower()
                    if 'rock' in cls_lower or 'obstacle' in cls_lower or 'stone' in cls_lower:
                        safety_impact.append('High')
                    elif 'tree' in cls_lower or 'log' in cls_lower or 'bush' in cls_lower:
                        safety_impact.append('Medium')
                    else:
                        safety_impact.append('Low')
                
                df['Safety_Impact'] = safety_impact
                
                fig = px.bar(df, x='Class', y='IoU', color='Safety_Impact',
                           color_discrete_map={'High': '#ff4757', 'Medium': '#ffa502', 'Low': '#00f260'},
                           title="Per-Class IoU with Safety Impact")
                fig.update_layout(
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    font={'color': "white"}
                )
                st.plotly_chart(fig, use_container_width=True)
        
        with tab3:
            if class_iou:
                df = pd.DataFrame(list(class_iou.items()), columns=['Class', 'IoU'])
                df['Safety_Score'] = df['IoU'].apply(
                    lambda x: '🟢 High' if x > 0.8 else ('🟡 Medium' if x > 0.6 else '🔴 Low')
                )
                st.dataframe(df, use_container_width=True, height=400)
    else:
        st.error("⚠️ **Segmentation metrics not available**")
    
    # --- Visualizations Section ---
    st.markdown('<div class="section-header">🎯 VISUAL ANALYTICS</div>', 
                unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    cm_path = os.path.join(PREDICTION_DIR, 'confusion_matrix.png')
    pm_path = os.path.join(PREDICTION_DIR, 'per_class_metrics.png')
    
    if os.path.exists(cm_path):
        with col1:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.image(cm_path, caption="Confusion Matrix Heatmap", use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
    if os.path.exists(pm_path):
        with col2:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.image(pm_path, caption="Performance Metrics Distribution", use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
    
    # --- Video Section ---
    st.markdown('<div class="section-header">🎥 REAL-TIME DEMONSTRATION</div>', 
                unsafe_allow_html=True)
    
    if os.path.exists(VIDEO_PATH):
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.video(VIDEO_PATH)
            st.caption("Real-time segmentation with safety overlay")
            st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.warning("🎬 **Video processing required**")
    
    # Add auto-refresh for live updates
    st.markdown("""
    <script>
    // Auto-refresh the page every 15 seconds for live updates
    setTimeout(function(){
        window.location.reload(1);
    }, 15000);
    </script>
    """, unsafe_allow_html=True)
    
    # Professional footer
    st.markdown("""
    <div style='text-align: center; margin-top: 50px; padding: 30px; border-top: 1px solid rgba(255,255,255,0.1); background: rgba(0,0,0,0.2); border-radius: 20px;'>
    <h3 style='color: #00f260; margin-bottom: 10px;'>🚙 Autonomous Navigation System v3.0</h3>
    <p style='opacity: 0.7;'>Real-time Terrain Analysis • AI-Powered Path Planning • Multi-Sensor Fusion</p>
    <div style='display: flex; justify-content: center; gap: 30px; margin-top: 20px; opacity: 0.6;'>
        <span>📡 LIDAR Fusion</span>
        <span>🌐 GPS Navigation</span>
        <span>🤖 AI Vision</span>
        <span>⚡ Real-time Processing</span>
    </div>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()