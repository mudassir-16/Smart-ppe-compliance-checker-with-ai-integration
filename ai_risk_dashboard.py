"""
AI Risk Prediction Dashboard
Streamlit dashboard for AI-powered risk prediction and accident forecasting
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import json
from pathlib import Path

# Import our modules
try:
    from ai_risk_predictor import AIRiskPredictor
    from analytics_engine import AnalyticsEngine
    from config import *
    AI_AVAILABLE = True
except ImportError as e:
    st.error(f"Import error: {e}")
    AI_AVAILABLE = False

def main():
    st.set_page_config(
        page_title="AI Risk Prediction Dashboard",
        page_icon="🤖",
        layout="wide"
    )
    
    st.title("🤖 AI Risk Prediction Dashboard")
    st.markdown("Advanced accident forecasting using Hugging Face models and historical data analysis")
    
    if not AI_AVAILABLE:
        st.error("❌ AI Risk Predictor not available. Please install required dependencies.")
        return
    
    # Initialize components
    if 'ai_predictor' not in st.session_state:
        with st.spinner("🤖 Initializing AI Risk Predictor..."):
            try:
                st.session_state.ai_predictor = AIRiskPredictor()
                st.session_state.analytics = AnalyticsEngine()
                st.success("✅ AI Risk Predictor initialized successfully!")
            except Exception as e:
                st.error(f"❌ Failed to initialize AI Risk Predictor: {e}")
                return
    
    # Sidebar controls
    st.sidebar.header("🎛️ Controls")
    
    # Risk prediction options
    prediction_horizon = st.sidebar.slider(
        "Prediction Horizon (hours)", 
        min_value=1, 
        max_value=72, 
        value=24,
        help="How far ahead to predict risk"
    )
    
    risk_threshold = st.sidebar.slider(
        "Risk Alert Threshold", 
        min_value=0.1, 
        max_value=1.0, 
        value=0.6,
        help="Threshold for triggering risk alerts"
    )
    
    # Main tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Current Risk Assessment", 
        "📈 Incident Forecast", 
        "🔍 Historical Analysis", 
        "⚙️ Model Status"
    ])
    
    with tab1:
        display_current_risk_assessment(st.session_state.ai_predictor, risk_threshold)
    
    with tab2:
        display_incident_forecast(st.session_state.ai_predictor, prediction_horizon)
    
    with tab3:
        display_historical_analysis(st.session_state.analytics)
    
    with tab4:
        display_model_status(st.session_state.ai_predictor)

def display_current_risk_assessment(predictor, risk_threshold):
    """Display current risk assessment"""
    st.header("📊 Current Risk Assessment")
    
    # Get current risk prediction
    with st.spinner("🤖 Analyzing current risk..."):
        try:
            current_data = {
                'timestamp': datetime.now(),
                'score': 75,  # This would come from live data
                'compliant': True,
                'missing_items': [],
                'violations': []
            }
            
            risk_result = predictor.predict_compliance_risk(current_data)
            
            if 'error' in risk_result:
                st.error(f"❌ Risk prediction failed: {risk_result['error']}")
                return
            
            # Display risk level
            risk_level = risk_result.get('risk_level', 'unknown')
            overall_risk = risk_result.get('overall_risk', 0)
            
            # Risk level indicator
            risk_colors = {
                'low': '🟢',
                'medium': '🟡', 
                'high': '🟠',
                'critical': '🔴'
            }
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric(
                    "Risk Level",
                    f"{risk_colors.get(risk_level, '❓')} {risk_level.upper()}",
                    delta=None
                )
            
            with col2:
                st.metric(
                    "Risk Score",
                    f"{overall_risk:.3f}",
                    delta=f"{overall_risk - risk_threshold:.3f}" if overall_risk > risk_threshold else None
                )
            
            with col3:
                # Risk trend indicator
                if overall_risk > risk_threshold:
                    st.metric("Status", "⚠️ HIGH RISK", delta="Above threshold")
                else:
                    st.metric("Status", "✅ NORMAL", delta="Within threshold")
            
            # Risk breakdown
            st.subheader("🔍 Risk Breakdown")
            predictions = risk_result.get('predictions', {})
            
            if predictions:
                risk_data = []
                for model_name, pred in predictions.items():
                    risk_data.append({
                        'Model': model_name.replace('_', ' ').title(),
                        'Risk Score': pred.get('confidence', 0),
                        'Predicted Class': pred.get('predicted_class', 0)
                    })
                
                risk_df = pd.DataFrame(risk_data)
                st.dataframe(risk_df, use_container_width=True)
                
                # Risk visualization
                fig = px.bar(
                    risk_df, 
                    x='Model', 
                    y='Risk Score',
                    title="Risk Scores by Model",
                    color='Risk Score',
                    color_continuous_scale='RdYlGn_r'
                )
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
            
            # Recommendations
            recommendations = risk_result.get('recommendations', [])
            if recommendations:
                st.subheader("💡 AI Recommendations")
                for i, rec in enumerate(recommendations, 1):
                    st.info(f"{i}. {rec}")
            
        except Exception as e:
            st.error(f"❌ Error in risk assessment: {e}")

def display_incident_forecast(predictor, horizon_hours):
    """Display incident forecast"""
    st.header("📈 Incident Forecast")
    
    with st.spinner("🔮 Generating incident forecast..."):
        try:
            forecast = predictor.predict_incident_forecast(horizon_hours)
            
            if 'error' in forecast:
                st.error(f"❌ Forecast failed: {forecast['error']}")
                return
            
            forecast_points = forecast.get('forecast_points', [])
            if not forecast_points:
                st.warning("⚠️ No forecast data available")
                return
            
            # Create forecast dataframe
            forecast_df = pd.DataFrame(forecast_points)
            forecast_df['timestamp'] = pd.to_datetime(forecast_df['timestamp'])
            
            # Display key metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                overall_risk = forecast.get('overall_risk', 0)
                st.metric("Overall Risk", f"{overall_risk:.3f}")
            
            with col2:
                trend = forecast.get('trend', 0)
                st.metric("Trend", f"{trend:.3f}", delta="Increasing" if trend > 0 else "Decreasing")
            
            with col3:
                peak_risk = max(forecast_points, key=lambda x: x['incident_probability'])
                st.metric("Peak Risk", f"{peak_risk['incident_probability']:.3f}")
            
            with col4:
                peak_time = forecast.get('peak_risk_time', 'Unknown')
                st.metric("Peak Time", peak_time.split('T')[1][:5] if 'T' in peak_time else 'Unknown')
            
            # Forecast chart
            st.subheader("📊 Risk Forecast Over Time")
            
            fig = go.Figure()
            
            fig.add_trace(go.Scatter(
                x=forecast_df['timestamp'],
                y=forecast_df['incident_probability'],
                mode='lines+markers',
                name='Incident Probability',
                line=dict(color='red', width=2),
                marker=dict(size=6)
            ))
            
            # Add risk threshold line
            fig.add_hline(
                y=0.6, 
                line_dash="dash", 
                line_color="orange",
                annotation_text="High Risk Threshold"
            )
            
            fig.update_layout(
                title="Incident Probability Forecast",
                xaxis_title="Time",
                yaxis_title="Incident Probability",
                height=500,
                showlegend=True
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Risk level distribution
            st.subheader("🎯 Risk Level Distribution")
            
            risk_levels = forecast_df['risk_level'].value_counts()
            
            fig_pie = px.pie(
                values=risk_levels.values,
                names=risk_levels.index,
                title="Risk Level Distribution",
                color_discrete_map={
                    'low': 'green',
                    'medium': 'yellow', 
                    'high': 'orange',
                    'critical': 'red'
                }
            )
            
            st.plotly_chart(fig_pie, use_container_width=True)
            
            # Detailed forecast table
            st.subheader("📋 Detailed Forecast")
            forecast_display = forecast_df.copy()
            forecast_display['timestamp'] = forecast_display['timestamp'].dt.strftime('%Y-%m-%d %H:%M')
            forecast_display['incident_probability'] = forecast_display['incident_probability'].round(3)
            
            st.dataframe(
                forecast_display,
                use_container_width=True,
                column_config={
                    "timestamp": "Time",
                    "incident_probability": "Risk Score",
                    "risk_level": "Risk Level"
                }
            )
            
        except Exception as e:
            st.error(f"❌ Error in forecast: {e}")

def display_historical_analysis(analytics):
    """Display historical analysis"""
    st.header("🔍 Historical Analysis")
    
    # Get analytics data
    compliance_data = analytics.compliance_data
    
    if compliance_data.empty:
        st.warning("⚠️ No historical data available")
        return
    
    # Convert timestamp
    compliance_data['timestamp'] = pd.to_datetime(compliance_data['timestamp'])
    
    # Time range selector
    col1, col2 = st.columns(2)
    
    with col1:
        start_date = st.date_input(
            "Start Date",
            value=compliance_data['timestamp'].min().date(),
            min_value=compliance_data['timestamp'].min().date(),
            max_value=compliance_data['timestamp'].max().date()
        )
    
    with col2:
        end_date = st.date_input(
            "End Date", 
            value=compliance_data['timestamp'].max().date(),
            min_value=compliance_data['timestamp'].min().date(),
            max_value=compliance_data['timestamp'].max().date()
        )
    
    # Filter data
    filtered_data = compliance_data[
        (compliance_data['timestamp'].dt.date >= start_date) &
        (compliance_data['timestamp'].dt.date <= end_date)
    ]
    
    if filtered_data.empty:
        st.warning("⚠️ No data in selected date range")
        return
    
    # Key metrics
    st.subheader("📊 Key Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_detections = len(filtered_data)
        st.metric("Total Detections", total_detections)
    
    with col2:
        compliance_rate = filtered_data['compliant'].mean()
        st.metric("Compliance Rate", f"{compliance_rate:.1%}")
    
    with col3:
        avg_score = filtered_data['score'].mean()
        st.metric("Average Score", f"{avg_score:.1f}")
    
    with col4:
        violations = (~filtered_data['compliant']).sum()
        st.metric("Violations", violations)
    
    # Compliance trend
    st.subheader("📈 Compliance Trend")
    
    # Group by hour for trend
    hourly_data = filtered_data.copy()
    hourly_data['hour'] = hourly_data['timestamp'].dt.floor('H')
    hourly_stats = hourly_data.groupby('hour').agg({
        'compliant': ['count', 'mean'],
        'score': 'mean'
    }).round(3)
    
    hourly_stats.columns = ['detections', 'compliance_rate', 'avg_score']
    hourly_stats = hourly_stats.reset_index()
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=hourly_stats['hour'],
        y=hourly_stats['compliance_rate'],
        mode='lines+markers',
        name='Compliance Rate',
        line=dict(color='blue', width=2)
    ))
    
    fig.add_trace(go.Scatter(
        x=hourly_stats['hour'],
        y=hourly_stats['avg_score'] / 100,
        mode='lines+markers',
        name='Average Score (normalized)',
        line=dict(color='green', width=2),
        yaxis='y2'
    ))
    
    fig.update_layout(
        title="Compliance Rate and Score Over Time",
        xaxis_title="Time",
        yaxis_title="Compliance Rate",
        yaxis2=dict(title="Average Score", overlaying="y", side="right"),
        height=500
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Risk analysis
    st.subheader("⚠️ Risk Analysis")
    
    # Calculate risk indicators
    risk_indicators = {
        'High Risk Hours': hourly_stats[hourly_stats['compliance_rate'] < 0.7]['hour'].tolist(),
        'Low Score Periods': hourly_stats[hourly_stats['avg_score'] < 50]['hour'].tolist(),
        'Peak Violation Times': hourly_stats[hourly_stats['detections'] > hourly_stats['detections'].quantile(0.8)]['hour'].tolist()
    }
    
    for indicator, values in risk_indicators.items():
        if values:
            st.warning(f"**{indicator}**: {len(values)} periods identified")
            if len(values) <= 10:  # Show details if not too many
                st.write(f"Times: {[str(t)[:16] for t in values]}")
        else:
            st.success(f"**{indicator}**: No concerning periods found")

def display_model_status(predictor):
    """Display model status and information"""
    st.header("⚙️ Model Status")
    
    # Get model status
    try:
        report = predictor.generate_risk_report()
        
        if 'error' in report:
            st.error(f"❌ Error generating report: {report['error']}")
            return
        
        # Model availability
        st.subheader("🤖 Model Availability")
        
        model_status = report.get('model_status', {})
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            hf_status = model_status.get('hf_models_loaded', False)
            st.metric(
                "Hugging Face Models",
                "✅ Loaded" if hf_status else "❌ Not Available",
                delta=None
            )
        
        with col2:
            structured_models = model_status.get('structured_models_loaded', 0)
            st.metric(
                "Structured Models",
                f"{structured_models} Loaded",
                delta=None
            )
        
        with col3:
            scalers = model_status.get('scalers_loaded', 0)
            st.metric(
                "Data Scalers",
                f"{scalers} Loaded",
                delta=None
            )
        
        # Model performance (if available)
        st.subheader("📊 Model Performance")
        
        if 'current_risk_assessment' in report:
            risk_assessment = report['current_risk_assessment']
            predictions = risk_assessment.get('predictions', {})
            
            if predictions:
                performance_data = []
                for model_name, pred in predictions.items():
                    performance_data.append({
                        'Model': model_name.replace('_', ' ').title(),
                        'Confidence': pred.get('confidence', 0),
                        'Predicted Class': pred.get('predicted_class', 0)
                    })
                
                perf_df = pd.DataFrame(performance_data)
                st.dataframe(perf_df, use_container_width=True)
        
        # Model configuration
        st.subheader("⚙️ Configuration")
        
        config_info = {
            "Prediction Horizon": f"{predictor.risk_settings['prediction_horizon_hours']} hours",
            "Min Training Samples": predictor.risk_settings['min_training_samples'],
            "Model Retrain Frequency": f"{predictor.risk_settings['model_retrain_frequency']} days",
            "Risk Thresholds": predictor.risk_settings['risk_thresholds']
        }
        
        for key, value in config_info.items():
            st.write(f"**{key}**: {value}")
        
        # Data summary
        st.subheader("📈 Data Summary")
        
        if hasattr(predictor, 'analytics'):
            analytics = predictor.analytics
            data_summary = {
                "Compliance Records": len(analytics.compliance_data),
                "Behavior Records": len(analytics.behavior_data),
                "Role Records": len(analytics.role_data),
                "Condition Records": len(analytics.condition_data)
            }
            
            for key, value in data_summary.items():
                st.write(f"**{key}**: {value}")
        
    except Exception as e:
        st.error(f"❌ Error displaying model status: {e}")

if __name__ == "__main__":
    main()
