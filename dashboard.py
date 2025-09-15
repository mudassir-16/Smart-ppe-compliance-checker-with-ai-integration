
"""
Smart PPE Compliance Checker - Web Dashboard
"""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import os
import time
import json
from pathlib import Path
import cv2
import numpy as np
from ppe_detector import PPEDetector
from config import *


from worker_reports import WorkerReportGenerator
from realtime_dashboard_updater import RealtimeDashboardUpdater

# Import AI Risk Prediction
try:
    from ai_risk_predictor import AIRiskPredictor
    from analytics_engine import AnalyticsEngine
    AI_RISK_AVAILABLE = True
except ImportError:
    AI_RISK_AVAILABLE = False
    st.warning("⚠️ AI Risk Prediction not available - install required dependencies")

# Page configuration
st.set_page_config(
    page_title="Smart PPE Compliance Checker",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .compliant {
        color: #28a745;
        font-weight: bold;
    }
    .non-compliant {
        color: #dc3545;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_compliance_data():
    """Load compliance data from CSV"""
    csv_path = LOG_SETTINGS['csv_file']
    if not os.path.exists(csv_path):
        return pd.DataFrame()
    try:
        # Try reading with error handling for malformed lines
        df = pd.read_csv(csv_path, on_bad_lines='skip')
        
        # If the expected columns are missing (legacy files without header), re-read with names
        if 'timestamp' not in df.columns:
            expected_cols = [
                'timestamp', 'compliant', 'score', 'missing_items',
                'violations', 'detected_items', 'num_detections', 'frame_path'
            ]
            df = pd.read_csv(csv_path, header=None, names=expected_cols, on_bad_lines='skip')
        
        # Parse and coerce types
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        if 'compliant' in df.columns:
            df['compliant'] = (
                df['compliant'].astype(str).str.strip().str.lower().map({'true': True, 'false': False})
            )
        if 'score' in df.columns:
            df['score'] = pd.to_numeric(df['score'], errors='coerce').fillna(0)
        
        # Remove rows with invalid timestamps
        df = df.dropna(subset=['timestamp'])
        
        return df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return pd.DataFrame()

def calculate_metrics(df):
    """Calculate key metrics from compliance data"""
    if df.empty:
        return {
            'total_detections': 0,
            'compliance_rate': 0,
            'avg_score': 0,
            'violations_today': 0
        }
    
    total_detections = len(df)
    compliant_detections = len(df[df['compliant'] == True])
    compliance_rate = (compliant_detections / total_detections * 100) if total_detections > 0 else 0
    avg_score = df['score'].mean() if 'score' in df.columns else 0
    
    # Today's violations
    today = datetime.now().date()
    today_data = df[df['timestamp'].dt.date == today]
    violations_today = len(today_data[today_data['compliant'] == False])
    
    return {
        'total_detections': total_detections,
        'compliance_rate': compliance_rate,
        'avg_score': avg_score,
        'violations_today': violations_today
    }

def create_compliance_trend_chart(df):
    """Create compliance trend chart"""
    if df.empty:
        return go.Figure()
    
    # Group by hour for trend analysis
    df_hourly = df.groupby(df['timestamp'].dt.floor('h')).agg({
        'compliant': 'mean',
        'score': 'mean'
    }).reset_index()
    
    fig = go.Figure()
    
    # Add compliance rate line
    fig.add_trace(go.Scatter(
        x=df_hourly['timestamp'],
        y=df_hourly['compliant'] * 100,
        mode='lines+markers',
        name='Compliance Rate (%)',
        line=dict(color='#28a745', width=3)
    ))
    
    # Add score line
    fig.add_trace(go.Scatter(
        x=df_hourly['timestamp'],
        y=df_hourly['score'],
        mode='lines+markers',
        name='Average Score',
        yaxis='y2',
        line=dict(color='#1f77b4', width=2)
    ))
    
    fig.update_layout(
        title='PPE Compliance Trends',
        xaxis_title='Time',
        yaxis=dict(title='Compliance Rate (%)', side='left'),
        yaxis2=dict(title='Average Score', side='right', overlaying='y'),
        hovermode='x unified'
    )
    
    return fig

def create_violation_analysis(df):
    """Create violation analysis chart"""
    if df.empty or 'missing_items' not in df.columns:
        return go.Figure()
    
    # Count missing items
    missing_items = []
    for items in df['missing_items'].dropna():
        if items and items != '':
            missing_items.extend([item.strip() for item in items.split(',')])
    
    if not missing_items:
        return go.Figure()
    
    missing_df = pd.DataFrame({'item': missing_items})
    item_counts = missing_df['item'].value_counts()
    
    fig = px.pie(
        values=item_counts.values,
        names=item_counts.index,
        title='Most Frequently Missing PPE Items'
    )
    
    return fig

def display_ai_risk_prediction():
    """Display AI risk prediction results"""
    if not AI_RISK_AVAILABLE:
        st.warning("⚠️ AI Risk Prediction not available. Please install required dependencies.")
        return
    
    st.header("🤖 AI Risk Prediction & Analysis")
    
    # Initialize AI components
    if 'ai_risk_predictor' not in st.session_state:
        with st.spinner("Loading AI models..."):
            try:
                st.session_state.ai_risk_predictor = AIRiskPredictor()
                st.session_state.analytics_engine = AnalyticsEngine()
                st.success("✅ AI models loaded successfully!")
            except Exception as e:
                st.error(f"❌ Error loading AI models: {e}")
                return
    
    # Risk prediction controls
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("🔮 Predict Current Risk", key="predict_current"):
            with st.spinner("Analyzing current risk..."):
                try:
                    current_data = load_compliance_data()
                    if not current_data.empty:
                        risk_prediction = st.session_state.ai_risk_predictor.predict_compliance_risk(current_data.tail(10))
                        st.session_state.current_risk = risk_prediction
                        st.success("✅ Risk prediction completed!")
                    else:
                        st.warning("⚠️ No data available for risk prediction")
                except Exception as e:
                    st.error(f"❌ Error predicting risk: {e}")
    
    with col2:
        if st.button("📊 Generate Risk Report", key="generate_report"):
            with st.spinner("Generating comprehensive risk report..."):
                try:
                    risk_report = st.session_state.ai_risk_predictor.generate_risk_report()
                    st.session_state.risk_report = risk_report
                    st.success("✅ Risk report generated!")
                except Exception as e:
                    st.error(f"❌ Error generating report: {e}")
    
    with col3:
        if st.button("🔍 Analyze Text Report", key="analyze_text"):
            text_input = st.text_area("Enter incident report or safety text to analyze:", key="text_input")
            if text_input:
                with st.spinner("Analyzing text..."):
                    try:
                        text_analysis = st.session_state.ai_risk_predictor.analyze_text_report(text_input)
                        st.session_state.text_analysis = text_analysis
                        st.success("✅ Text analysis completed!")
                    except Exception as e:
                        st.error(f"❌ Error analyzing text: {e}")
    
    # Display current risk prediction
    if 'current_risk' in st.session_state:
        st.subheader("🎯 Current Risk Assessment")
        risk = st.session_state.current_risk
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            risk_level = risk.get('risk_level', 'Unknown')
            risk_color = {'Low': 'green', 'Medium': 'orange', 'High': 'red'}.get(risk_level, 'gray')
            st.metric("Risk Level", risk_level, delta=None)
        
        with col2:
            st.metric("Compliance Risk", f"{risk.get('compliance_risk', 0):.1f}%")
        
        with col3:
            st.metric("Incident Probability", f"{risk.get('incident_probability', 0):.1f}%")
        
        with col4:
            st.metric("Behavioral Risk", f"{risk.get('behavioral_risk', 0):.1f}%")
        
        # Risk factors
        if 'risk_factors' in risk:
            st.subheader("⚠️ Key Risk Factors")
            for factor in risk['risk_factors'][:5]:  # Show top 5
                st.write(f"• {factor}")
    
    # Display risk report
    if 'risk_report' in st.session_state:
        st.subheader("📋 Comprehensive Risk Report")
        report = st.session_state.risk_report
        
        # Summary metrics
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📊 Risk Summary")
            st.write(f"**Overall Risk Score:** {report.get('overall_risk_score', 0):.1f}/100")
            st.write(f"**Risk Level:** {report.get('risk_level', 'Unknown')}")
            st.write(f"**Confidence:** {report.get('confidence', 0):.1f}%")
        
        with col2:
            st.markdown("### 🎯 Predictions")
            st.write(f"**Next 7 days incident risk:** {report.get('next_7_days_risk', 0):.1f}%")
            st.write(f"**Next 30 days incident risk:** {report.get('next_30_days_risk', 0):.1f}%")
            st.write(f"**Compliance trend:** {report.get('compliance_trend', 'Unknown')}")
        
        # Risk insights
        if 'insights' in report:
            st.markdown("### 💡 AI Insights")
            for insight in report['insights'][:5]:  # Show top 5 insights
                st.write(f"• {insight}")
        
        # Recommendations
        if 'recommendations' in report:
            st.markdown("### 🎯 Recommendations")
            for i, rec in enumerate(report['recommendations'][:5], 1):  # Show top 5
                st.write(f"{i}. {rec}")
    
    # Display text analysis
    if 'text_analysis' in st.session_state:
        st.subheader("📝 Text Analysis Results")
        analysis = st.session_state.text_analysis
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 🎭 Sentiment Analysis")
            sentiment = analysis.get('sentiment', {})
            st.write(f"**Sentiment:** {sentiment.get('label', 'Unknown')}")
            st.write(f"**Confidence:** {sentiment.get('confidence', 0):.1f}%")
        
        with col2:
            st.markdown("### 🏷️ Classification")
            classification = analysis.get('classification', {})
            st.write(f"**Category:** {classification.get('label', 'Unknown')}")
            st.write(f"**Confidence:** {classification.get('confidence', 0):.1f}%")
        
        # Risk indicators
        if 'risk_indicators' in analysis:
            st.markdown("### ⚠️ Risk Indicators")
            for indicator in analysis['risk_indicators']:
                st.write(f"• {indicator}")

def display_realtime_updates():
    """Display real-time detection updates"""
    st.markdown("---")
    st.header("🔄 Real-time Detection Updates")
    
    # Initialize dashboard updater
    if 'dashboard_updater' not in st.session_state:
        st.session_state.dashboard_updater = RealtimeDashboardUpdater()
    
    # Auto-refresh every 5 seconds
    if st.button("🔄 Refresh Updates", key="refresh_updates"):
        st.rerun()
    
    # Get latest updates
    try:
        updates = st.session_state.dashboard_updater.get_latest_updates(10)
        
        if updates:
            st.success(f"📊 {len(updates)} recent updates available")
            
            # Display latest updates
            for i, update in enumerate(updates[-5:], 1):  # Show last 5 updates
                update_time = update.get('timestamp', 'Unknown time')
                update_type = update.get('type', 'unknown')
                data = update.get('data', {})
                
                if update_type == 'compliance_update':
                    compliant = data.get('compliant', False)
                    score = data.get('score', 0)
                    frame_num = data.get('frame_number', 0)
                    
                    status_icon = "✅" if compliant else "❌"
                    status_text = "COMPLIANT" if compliant else "NON-COMPLIANT"
                    status_color = "green" if compliant else "red"
                    
                    st.markdown(f"""
                    <div style="border-left: 4px solid {status_color}; padding: 10px; margin: 5px 0; background-color: #f8f9fa;">
                        <strong>{status_icon} Detection #{frame_num} - {status_text}</strong><br>
                        <small>Score: {score:.1f}% | Time: {update_time}</small>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.info(f"📋 {update_type.replace('_', ' ').title()}: {update_time}")
        else:
            st.info("📭 No recent updates available. Start live detection to see real-time updates.")
            
    except Exception as e:
        st.error(f"❌ Error loading updates: {e}")
    
    # Get dashboard stats
    try:
        stats = st.session_state.dashboard_updater.get_dashboard_stats()
        if stats:
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Detections", stats.get('total_detections', 0))
            with col2:
                st.metric("Compliant", stats.get('compliant_detections', 0))
            with col3:
                st.metric("Non-Compliant", stats.get('non_compliant_detections', 0))
            with col4:
                st.metric("Avg Score", f"{stats.get('avg_score', 0):.1f}%")
                
    except Exception as e:
        st.warning(f"⚠️ Could not load dashboard stats: {e}")

def main():
    """Main dashboard function"""
    # Header
    st.markdown('<h1 class="main-header">🛡️ Smart PPE Compliance Checker</h1>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("📊 Dashboard Controls")
    
    # Load data
    df = load_compliance_data()
    metrics = calculate_metrics(df)
    
    # Sidebar metrics
    st.sidebar.markdown("### 📈 Quick Stats")
    st.sidebar.metric("Total Detections", metrics['total_detections'])
    st.sidebar.metric("Compliance Rate", f"{metrics['compliance_rate']:.1f}%")
    st.sidebar.metric("Average Score", f"{metrics['avg_score']:.1f}%")
    st.sidebar.metric("Violations Today", metrics['violations_today'])
    
    # Real-time updates section
    display_realtime_updates()
    
    # Main content tabs
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["📊 Overview", "📈 Analytics", "🤖 AI Risk Prediction", "🎥 Live Detection", "👷 Worker Reports", "⚙️ Settings"])
    
    with tab1:
        st.header("📊 Compliance Overview")
        
        if df.empty:
            st.warning("No compliance data available. Start the real-time monitoring to collect data.")
        else:
            # Key metrics cards
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Total Detections", metrics['total_detections'])
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col2:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                compliance_class = "compliant" if metrics['compliance_rate'] >= 80 else "non-compliant"
                st.markdown(f'<div class="{compliance_class}">Compliance Rate: {metrics["compliance_rate"]:.1f}%</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col3:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Average Score", f"{metrics['avg_score']:.1f}%")
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col4:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Violations Today", metrics['violations_today'])
                st.markdown('</div>', unsafe_allow_html=True)
            
            # Recent detections table
            st.subheader("📋 Recent Detections")
            if not df.empty:
                recent_df = df.tail(10)[['timestamp', 'compliant', 'score', 'missing_items', 'violations']]
                st.dataframe(recent_df, use_container_width=True)
    
    with tab2:
        st.header("📈 Analytics & Trends")
        
        if df.empty:
            st.warning("No data available for analytics.")
        else:
            # Compliance trend
            st.subheader("📈 Compliance Trends")
            trend_fig = create_compliance_trend_chart(df)
            st.plotly_chart(trend_fig, use_container_width=True)
            
            # Violation analysis
            st.subheader("🔍 Violation Analysis")
            violation_fig = create_violation_analysis(df)
            if violation_fig.data:
                st.plotly_chart(violation_fig, use_container_width=True)
            else:
                st.info("No violation data available.")
            
            # Time-based analysis
            st.subheader("⏰ Time-based Analysis")
            if 'timestamp' in df.columns:
                df['hour'] = df['timestamp'].dt.hour
                hourly_compliance = df.groupby('hour')['compliant'].mean() * 100
                
                fig_hourly = px.bar(
                    x=hourly_compliance.index,
                    y=hourly_compliance.values,
                    title='Compliance Rate by Hour of Day',
                    labels={'x': 'Hour', 'y': 'Compliance Rate (%)'}
                )
                st.plotly_chart(fig_hourly, use_container_width=True)
    
    with tab3:
        display_ai_risk_prediction()
    
    with tab4:
        st.header("🎥 Live Detection")
        
        # Live camera detection
        st.subheader("📹 Live Camera Feed")
        
        # Camera selection
        col1, col2 = st.columns(2)
        with col1:
            camera_id = st.selectbox("Select Camera", [0, 1, 2], index=0)
        with col2:
            worker_role = st.selectbox("Worker Role", list(COMPLIANCE_RULES.keys()), index=0)
        
        # Worker ID input
        worker_id_input = st.text_input("Worker ID (optional)", key="worker_id_input", help="Tag detections with a worker identifier for per-worker reports")
        
        # Start/Stop camera button
        if 'camera_running' not in st.session_state:
            st.session_state.camera_running = False
        
        if st.button("🎥 Start Live Detection" if not st.session_state.camera_running else "⏹️ Stop Detection"):
            st.session_state.camera_running = not st.session_state.camera_running
            st.rerun()
        
        # Live camera feed
        if st.session_state.camera_running:
            st.info("🎥 Live detection is running... Press 'Stop Detection' to stop.")
            
            # Create placeholder for live feed
            live_placeholder = st.empty()
            
            # Use top-level imports (avoid inner import that shadows module scope)
            
            # Initialize detector
            detector = PPEDetector()
            
            # Initialize camera
            cap = cv2.VideoCapture(camera_id)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            
            if cap.isOpened():
                # Create columns for live feed and info
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.subheader("📹 Live Camera Feed")
                    live_feed_placeholder = st.empty()
                
                with col2:
                    st.subheader("📊 Live Stats")
                    stats_placeholder = st.empty()
                
                # Live detection loop
                frame_count = 0
                start_time = time.time()
                
                # Ensure camera stays open
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer for real-time
                
                while st.session_state.camera_running and cap.isOpened():
                    try:
                        ret, frame = cap.read()
                        if not ret:
                            st.warning("⚠️ Failed to read frame, retrying...")
                            time.sleep(0.1)
                            continue
                        
                        frame_count += 1
                        
                        # Detect PPE
                        detections = detector.detect_ppe(frame)
                        compliance_result = detector.check_compliance(detections, worker_role)
                        
                        # Draw detections
                        annotated_frame = detector.draw_detections(frame, detections, compliance_result)
                        
                        # Convert BGR to RGB for Streamlit
                        annotated_frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                        
                        # Display live feed
                        live_feed_placeholder.image(annotated_frame_rgb, caption="Live PPE Detection", use_column_width=True)
                        
                        # Display stats
                        elapsed = time.time() - start_time
                        fps = frame_count / elapsed if elapsed > 0 else 0
                        
                        stats_data = {
                            "FPS": f"{fps:.1f}",
                            "Frame Count": frame_count,
                            "Compliance": "✅ COMPLIANT" if compliance_result['compliant'] else "❌ NON-COMPLIANT",
                            "Score": f"{compliance_result['score']:.1f}%",
                            "Detections": len(detections),
                            "Missing Items": len(compliance_result['missing_items']),
                            "Violations": len(compliance_result['violations'])
                        }
                        
                        stats_placeholder.json(stats_data)
                        
                        # Log detection
                        if frame_count % 30 == 0:  # Log every 30 frames
                            detector.log_detection(
                                detections,
                                compliance_result,
                                worker_id=(worker_id_input.strip() if worker_id_input else None),
                                worker_role=worker_role
                            )
                        
                        # Small delay to prevent overwhelming the UI
                        time.sleep(0.1)
                        
                    except Exception as e:
                        st.error(f"❌ Detection error: {e}")
                        time.sleep(0.1)
                        continue
                
                # Only release camera when stopping
                if not st.session_state.camera_running:
                    cap.release()
            else:
                st.error("❌ Could not open camera. Please check your camera connection.")
        else:
            st.info("👆 Click 'Start Live Detection' to begin real-time PPE monitoring")
        
        # Image upload for testing
        st.subheader("📸 Test Detection")
        uploaded_file = st.file_uploader("Upload an image to test PPE detection", type=['jpg', 'jpeg', 'png'])
        
        if uploaded_file is not None:
            # Load image
            image_bytes = np.frombuffer(uploaded_file.read(), dtype=np.uint8)
            image = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
            if image is None:
                st.error("Could not decode the uploaded image.")
                return
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Initialize detector
            detector = PPEDetector()
            
            # Process image
            with st.spinner("Processing image..."):
                detections = detector.detect_ppe(image)
                compliance = detector.check_compliance(detections)
                annotated_image = detector.draw_detections(image, detections, compliance)
            
            # Display results
            col1, col2 = st.columns(2)
            
            with col1:
                st.image(annotated_image, caption="Detection Results", use_column_width=True)
            
            with col2:
                st.subheader("Detection Results")
                st.write(f"**Status:** {'✅ Compliant' if compliance['compliant'] else '❌ Non-Compliant'}")
                st.write(f"**Score:** {compliance['score']:.1f}%")
                
                if detections:
                    st.write("**Detected Items:**")
                    for det in detections:
                        st.write(f"- {det['class']}: {det['confidence']:.2f}")
                
                if compliance['missing_items']:
                    st.write("**Missing Items:**")
                    for item in compliance['missing_items']:
                        st.write(f"- ❌ {item}")
                
                if compliance['violations']:
                    st.write("**Violations:**")
                    for violation in compliance['violations']:
                        st.write(f"- ⚠️ {violation}")
    
    with tab5:
        st.header("👷 Worker Reports")
        
        # Initialize report generator
        if 'report_generator' not in st.session_state:
            st.session_state.report_generator = WorkerReportGenerator()
        
        # Worker selection
        available_workers = st.session_state.report_generator.get_available_workers()
        
        if available_workers:
            col1, col2 = st.columns([2, 1])
            
            with col1:
                selected_worker = st.selectbox("Select Worker", available_workers, key="main_worker_select")
            
            with col2:
                report_days = st.slider("Report Period (days)", 1, 90, 30, key="main_report_days")
            
            # Generate and display summary
            if st.button("📊 Generate Worker Summary", key="main_summary"):
                with st.spinner("Generating summary..."):
                    try:
                        worker_arg = None if selected_worker == "All data" else selected_worker
                        summary = st.session_state.report_generator.generate_worker_summary(
                            worker_arg, report_days
                        )
                        
                        # Display metrics
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Compliance Rate", f"{summary['compliance_rate']:.1f}%")
                        with col2:
                            st.metric("Total Frames", summary['total_frames'])
                        with col3:
                            st.metric("Total Sessions", summary['total_sessions'])
                        with col4:
                            st.metric("Violations", summary['violations_count'])
                        
                        # Streaks
                        st.subheader("🔥 Streaks")
                        st.write(f"Current streak: {summary['trends'].get('current_streak_days', 0)} days")
                        st.write(f"Best streak: {summary['trends'].get('best_streak_days', 0)} days")

                        # Detailed analysis
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.subheader("📈 Performance Trends")
                            if summary['daily_performance']:
                                daily_df = pd.DataFrame(summary['daily_performance'])
                                fig = px.line(daily_df, x='date', y='compliance_rate', 
                                            title=f'Daily Compliance Rate - {selected_worker}')
                                st.plotly_chart(fig, use_container_width=True)
                            else:
                                st.info("No daily performance data available")
                        
                        with col2:
                            st.subheader("⚠️ Missing PPE Items")
                            if summary['missing_items']:
                                items_df = pd.DataFrame(list(summary['missing_items'].items()), 
                                                      columns=['Item', 'Count'])
                                fig = px.bar(items_df, x='Item', y='Count', 
                                           title=f'Missing Items - {selected_worker}')
                                st.plotly_chart(fig, use_container_width=True)
                            else:
                                st.success("No missing PPE items!")
                        
                        # Violations analysis
                        if summary['violations']:
                            st.subheader("🚨 Violations Analysis")
                            violations_df = pd.DataFrame(list(summary['violations'].items()), 
                                                        columns=['Violation', 'Count'])
                            fig = px.bar(violations_df, x='Violation', y='Count', 
                                       title=f'Violations - {selected_worker}')
                            st.plotly_chart(fig, use_container_width=True)
                        
                        # Heatmap
                        st.subheader("🗓️ Compliance Heatmap")
                        heatmap_img = st.session_state.report_generator.create_time_heatmap(None if selected_worker == "All data" else selected_worker, report_days)
                        if heatmap_img:
                            st.image(f"data:image/png;base64,{heatmap_img}")
                        else:
                            st.info("Not enough timestamp data for heatmap")

                        # Recommendations
                        st.subheader("💡 Recommendations")
                        recommendations = []
                        
                        if summary['compliance_rate'] < 90:
                            recommendations.append("Focus on improving overall compliance rate")
                        
                        if summary['missing_items']:
                            most_missing = max(summary['missing_items'].items(), key=lambda x: x[1])
                            recommendations.append(f"Address missing {most_missing[0]} (most frequent)")
                        
                        if summary['violations']:
                            most_violation = max(summary['violations'].items(), key=lambda x: x[1])
                            recommendations.append(f"Reduce {most_violation[0]} violations")
                        
                        if summary['trends'].get('improvement', 0) < 0:
                            recommendations.append("Performance is declining - review safety protocols")
                        
                        if recommendations:
                            for i, rec in enumerate(recommendations, 1):
                                st.write(f"{i}. {rec}")
                        else:
                            st.success("Excellent performance! Keep up the good work!")
                        
                    except Exception as e:
                        st.error(f"Error generating summary: {e}")
            
            # Download reports
            st.subheader("📥 Download Reports")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if st.button("📄 Download HTML Report", key="main_html"):
                    with st.spinner("Generating HTML report..."):
                        try:
                            filepath = st.session_state.report_generator.save_worker_report(
                                selected_worker, report_days, 'html'
                            )
                            if filepath:
                                with open(filepath, 'rb') as f:
                                    st.download_button(
                                        label="📥 Download HTML Report",
                                        data=f.read(),
                                        file_name=f"worker_report_{selected_worker}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html",
                                        mime="text/html"
                                    )
                        except Exception as e:
                            st.error(f"Error generating HTML report: {e}")
            
            with col2:
                if st.button("📊 Download JSON Report", key="main_json"):
                    with st.spinner("Generating JSON report..."):
                        try:
                            filepath = st.session_state.report_generator.save_worker_report(
                                selected_worker, report_days, 'json'
                            )
                            if filepath:
                                with open(filepath, 'rb') as f:
                                    st.download_button(
                                        label="📥 Download JSON Report",
                                        data=f.read(),
                                        file_name=f"worker_report_{selected_worker}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                                        mime="application/json"
                                    )
                        except Exception as e:
                            st.error(f"Error generating JSON report: {e}")

            with col3:
                if st.button("📄 Download CSV (raw)", key="main_csv"):
                    df = st.session_state.report_generator.load_worker_data(selected_worker, report_days)
                    if not df.empty:
                        csv_bytes = df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="📥 Download CSV",
                            data=csv_bytes,
                            file_name=f"worker_logs_{selected_worker}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv"
                        )
                    else:
                        st.info("No data to download for the selected period")
            
            # All workers summary
            st.subheader("📊 All Workers Summary")
            if st.button("📈 Generate All Workers Report", key="all_workers"):
                with st.spinner("Generating all workers summary..."):
                    try:
                        all_summary = st.session_state.report_generator.generate_all_workers_summary(report_days)
                        
                        # Create summary table
                        workers_data = []
                        for worker in all_summary['workers']:
                            workers_data.append({
                                'Worker ID': worker['worker_id'],
                                'Compliance Rate': f"{worker['compliance_rate']:.1f}%",
                                'Total Frames': worker['total_frames'],
                                'Violations': worker['violations_count'],
                                'Sessions': worker['total_sessions']
                            })
                        
                        if workers_data:
                            workers_df = pd.DataFrame(workers_data)
                            st.dataframe(workers_df, use_container_width=True)
                            
                            # Download all workers summary
                            summary_json = json.dumps(all_summary, indent=2, default=str)
                            st.download_button(
                                label="📥 Download All Workers Summary",
                                data=summary_json,
                                file_name=f"all_workers_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                                mime="application/json"
                            )
                        else:
                            st.info("No worker data available")
                            
                    except Exception as e:
                        st.error(f"Error generating all workers summary: {e}")
        
        else:
            st.info("No worker data available. Start the live detection to collect worker data.")
    
    with tab6:
        st.header("⚙️ Settings")
        
        st.subheader("🔧 Compliance Rules")
        for role, rules in COMPLIANCE_RULES.items():
            with st.expander(f"Role: {role}"):
                st.write("**Required Items:**")
                for item in rules['required']:
                    st.write(f"- ✅ {item}")
                st.write("**Forbidden Items:**")
                for item in rules['forbidden']:
                    st.write(f"- ❌ {item}")
        
        st.subheader("📊 Model Information")
        st.write(f"**Model Path:** {MODEL_PATH}")
        st.write(f"**Confidence Threshold:** {MODEL_CONFIDENCE}")
        st.write(f"**Available Classes:** {len(PPE_CLASSES)}")
        
        st.subheader("📁 File Locations")
        st.write(f"**Logs Directory:** {LOGS_DIR}")
        st.write(f"**Output Directory:** {OUTPUT_DIR}")
        st.write(f"**CSV Log File:** {LOG_SETTINGS['csv_file']}")

if __name__ == "__main__":
    main()
