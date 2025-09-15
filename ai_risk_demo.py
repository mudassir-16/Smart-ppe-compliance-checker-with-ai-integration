"""
AI Risk Prediction Demo
Comprehensive demonstration of AI-powered accident forecasting
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
from pathlib import Path

# Import our modules
try:
    from ai_risk_predictor import AIRiskPredictor
    from analytics_engine import AnalyticsEngine
    from config import *
    print("✅ All modules imported successfully")
except ImportError as e:
    print(f"❌ Import error: {e}")
    exit(1)

def create_sample_data():
    """Create sample historical data for demonstration"""
    print("📊 Creating sample historical data...")
    
    # Generate sample compliance data
    np.random.seed(42)
    dates = pd.date_range(start='2024-01-01', end='2024-12-31', freq='H')
    
    sample_data = []
    for i, date in enumerate(dates[:1000]):  # Limit to 1000 records for demo
        # Simulate realistic patterns
        hour = date.hour
        day_of_week = date.weekday()
        is_weekend = day_of_week >= 5
        
        # Base compliance rate (lower on weekends and night shifts)
        base_compliance = 0.85
        if is_weekend:
            base_compliance -= 0.1
        if hour < 6 or hour > 22:
            base_compliance -= 0.05
        
        # Add some noise and trends
        compliance_rate = base_compliance + np.random.normal(0, 0.1)
        compliance_rate = max(0.1, min(0.95, compliance_rate))
        
        compliant = np.random.random() < compliance_rate
        score = np.random.normal(75, 15) if compliant else np.random.normal(45, 10)
        score = max(0, min(100, score))
        
        # Generate violations based on compliance
        missing_items = []
        violations = []
        
        if not compliant:
            all_items = ['Hardhat', 'Safety Vest', 'Mask', 'Gloves', 'Safety Boots']
            missing_count = np.random.randint(1, 4)
            missing_items = np.random.choice(all_items, missing_count, replace=False).tolist()
            
            if score < 30:
                violations = ['NO-Hardhat', 'NO-Safety Vest']
        
        # Ensure some variety in risk levels for better model training
        if i % 100 == 0:  # Every 100th record, force some variety
            if i % 200 == 0:
                compliant = False
                score = np.random.uniform(20, 40)
                missing_items = ['Hardhat', 'Safety Vest']
                violations = ['NO-Mask']
            elif i % 300 == 0:
                compliant = True
                score = np.random.uniform(80, 95)
        
        sample_data.append({
            'timestamp': date,
            'compliant': compliant,
            'score': score,
            'missing_items': ', '.join(missing_items),
            'violations': ', '.join(violations)
        })
    
    # Save sample data
    sample_df = pd.DataFrame(sample_data)
    sample_df.to_csv(LOGS_DIR / "compliance_log.csv", index=False)
    print(f"✅ Created {len(sample_data)} sample compliance records")
    
    return sample_df

def demonstrate_ai_risk_prediction():
    """Demonstrate AI risk prediction capabilities"""
    print("\n🤖 AI Risk Prediction Demonstration")
    print("=" * 50)
    
    # Initialize AI Risk Predictor
    print("🔄 Initializing AI Risk Predictor...")
    predictor = AIRiskPredictor()
    
    # Test current risk assessment
    print("\n📊 Current Risk Assessment:")
    current_data = {
        'timestamp': datetime.now(),
        'score': 65,  # Medium risk scenario
        'compliant': False,
        'missing_items': ['Hardhat', 'Safety Vest'],
        'violations': ['NO-Mask']
    }
    
    risk_result = predictor.predict_compliance_risk(current_data)
    
    if 'error' not in risk_result:
        print(f"   Risk Level: {risk_result.get('risk_level', 'unknown').upper()}")
        print(f"   Risk Score: {risk_result.get('overall_risk', 0):.3f}")
        
        recommendations = risk_result.get('recommendations', [])
        if recommendations:
            print(f"\n💡 AI Recommendations:")
            for i, rec in enumerate(recommendations[:3], 1):
                print(f"   {i}. {rec}")
    else:
        print(f"   Error: {risk_result['error']}")
    
    # Test incident forecast
    print("\n🔮 Incident Forecast (24 hours):")
    forecast = predictor.predict_incident_forecast(24)
    
    if 'error' not in forecast:
        forecast_points = forecast.get('forecast_points', [])
        if forecast_points:
            print(f"   Forecast Points: {len(forecast_points)}")
            print(f"   Overall Risk: {forecast.get('overall_risk', 0):.3f}")
            print(f"   Trend: {forecast.get('trend', 0):.3f}")
            
            # Show peak risk time
            peak_risk = max(forecast_points, key=lambda x: x['incident_probability'])
            print(f"   Peak Risk Time: {peak_risk['timestamp']}")
            print(f"   Peak Risk Score: {peak_risk['incident_probability']:.3f}")
        else:
            print("   No forecast data available")
    else:
        print(f"   Error: {forecast['error']}")
    
    # Test text analysis
    print("\n📝 Text Risk Analysis:")
    sample_texts = [
        "Worker compliance is excellent, no safety violations detected",
        "Critical safety violation: worker without hardhat in construction zone",
        "Minor PPE issue: safety vest not properly fastened",
        "Emergency situation: multiple workers without required safety equipment"
    ]
    
    for text in sample_texts:
        text_analysis = predictor.analyze_text_risk(text)
        if 'error' not in text_analysis:
            sentiment = text_analysis.get('overall_sentiment', 'unknown')
            confidence = text_analysis.get('confidence', 0)
            keywords = text_analysis.get('safety_keywords', [])
            print(f"   Text: '{text[:50]}...'")
            print(f"   Sentiment: {sentiment} (confidence: {confidence:.3f})")
            print(f"   Safety Keywords: {keywords}")
            print()

def demonstrate_analytics_integration():
    """Demonstrate analytics integration with AI"""
    print("\n📈 Analytics Integration Demonstration")
    print("=" * 50)
    
    # Initialize analytics engine
    print("🔄 Initializing Analytics Engine...")
    analytics = AnalyticsEngine()
    
    # Generate AI insights
    print("\n🤖 AI-Powered Analytics:")
    ai_insights = analytics.generate_ai_insights()
    
    if 'error' not in ai_insights:
        insights = ai_insights.get('insights', [])
        if insights:
            print(f"   Generated {len(insights)} AI insights:")
            for i, insight in enumerate(insights, 1):
                print(f"   {i}. [{insight.get('severity', 'unknown').upper()}] {insight.get('message', 'No message')}")
                print(f"      Action: {insight.get('action', 'No action')}")
        else:
            print("   No significant AI insights generated")
    else:
        print(f"   Error: {ai_insights['error']}")
    
    # Test AI risk prediction through analytics
    print("\n🔍 AI Risk Prediction through Analytics:")
    ai_risk = analytics.predict_ai_risk()
    
    if 'error' not in ai_risk:
        risk_pred = ai_risk.get('risk_prediction', {})
        print(f"   Risk Level: {risk_pred.get('risk_level', 'unknown')}")
        print(f"   Risk Score: {risk_pred.get('overall_risk', 0):.3f}")
        
        forecast = ai_risk.get('incident_forecast', {})
        if 'error' not in forecast:
            print(f"   Forecast Risk: {forecast.get('overall_risk', 0):.3f}")
            print(f"   Trend: {forecast.get('trend', 0):.3f}")
    else:
        print(f"   Error: {ai_risk['error']}")

def demonstrate_model_capabilities():
    """Demonstrate model capabilities and status"""
    print("\n⚙️ Model Capabilities Demonstration")
    print("=" * 50)
    
    predictor = AIRiskPredictor()
    
    # Generate comprehensive report
    print("🔄 Generating comprehensive AI risk report...")
    report = predictor.generate_risk_report()
    
    if 'error' not in report:
        print("✅ AI Risk Report Generated Successfully")
        
        # Model status
        model_status = report.get('model_status', {})
        print(f"\n🤖 Model Status:")
        print(f"   Hugging Face Models: {'✅ Loaded' if model_status.get('hf_models_loaded') else '❌ Not Available'}")
        print(f"   Structured Models: {model_status.get('structured_models_loaded', 0)} loaded")
        print(f"   Data Scalers: {model_status.get('scalers_loaded', 0)} loaded")
        
        # Current risk assessment
        current_risk = report.get('current_risk_assessment', {})
        if current_risk:
            print(f"\n📊 Current Risk Assessment:")
            print(f"   Risk Level: {current_risk.get('risk_level', 'unknown')}")
            print(f"   Overall Risk: {current_risk.get('overall_risk', 0):.3f}")
            
            predictions = current_risk.get('predictions', {})
            if predictions:
                print(f"   Model Predictions:")
                for model_name, pred in predictions.items():
                    print(f"     {model_name}: {pred.get('predicted_class', 0)} (confidence: {pred.get('confidence', 0):.3f})")
        
        # Incident forecast
        incident_forecast = report.get('incident_forecast', {})
        if 'error' not in incident_forecast:
            print(f"\n🔮 Incident Forecast:")
            print(f"   Overall Risk: {incident_forecast.get('overall_risk', 0):.3f}")
            print(f"   Trend: {incident_forecast.get('trend', 0):.3f}")
            print(f"   Forecast Points: {len(incident_forecast.get('forecast_points', []))}")
        
        # Save report
        report_path = predictor.save_risk_report(report)
        print(f"\n💾 Report saved to: {report_path}")
        
    else:
        print(f"❌ Error generating report: {report['error']}")

def main():
    """Main demonstration function"""
    print("🚀 AI Risk Prediction System Demonstration")
    print("=" * 60)
    print("Advanced accident forecasting using Hugging Face models")
    print("and historical compliance data analysis")
    print("=" * 60)
    
    # Create sample data
    sample_data = create_sample_data()
    
    # Demonstrate AI risk prediction
    demonstrate_ai_risk_prediction()
    
    # Demonstrate analytics integration
    demonstrate_analytics_integration()
    
    # Demonstrate model capabilities
    demonstrate_model_capabilities()
    
    print("\n🎉 Demonstration Complete!")
    print("\n📋 Summary of AI Risk Prediction Features:")
    print("   ✅ Hugging Face model integration (DistilBERT, RoBERTa)")
    print("   ✅ Traditional ML models (Random Forest, Gradient Boosting)")
    print("   ✅ Real-time risk assessment")
    print("   ✅ Incident forecasting (24-72 hours)")
    print("   ✅ Text analysis for safety reports")
    print("   ✅ Historical data analysis")
    print("   ✅ Multi-model ensemble predictions")
    print("   ✅ Automated recommendations")
    print("   ✅ Risk trend analysis")
    print("   ✅ Integration with existing analytics engine")
    
    print("\n🌐 Access Points:")
    print("   • Main Dashboard: http://localhost:8501")
    print("   • AI Risk Dashboard: http://localhost:8502")
    print("   • Live Camera: python main_app.py --basic")
    print("   • Advanced Mode: python main_app.py")

if __name__ == "__main__":
    main()
