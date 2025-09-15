"""
AI Risk Prediction System using Hugging Face Models
Advanced accident forecasting based on historical compliance and incident data
"""
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import torch
# Ensure Transformers does not try to import TensorFlow (prevents TF DLL errors on Windows)
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification
)
from llm_client import GeminiClient
from datasets import Dataset
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import json
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from config import *
from analytics_engine import AnalyticsEngine

class AIRiskPredictor:
    def __init__(self):
        """
        Initialize AI Risk Prediction System
        """
        self.logs_dir = LOGS_DIR
        self.output_dir = OUTPUT_DIR
        self.models_dir = self.output_dir / "ai_models"
        self.models_dir.mkdir(exist_ok=True)
        
        # Initialize analytics engine for data
        self.analytics = AnalyticsEngine()
        
        # Risk prediction settings
        self.risk_settings = {
            'prediction_horizon_hours': 24,
            'risk_thresholds': {
                'low': 0.3,
                'medium': 0.6,
                'high': 0.8,
                'critical': 0.9
            },
            'min_training_samples': 100,
            'model_retrain_frequency': 7  # days
        }
        
        # Hugging Face models for different tasks
        self.hf_models = {
            'text_classifier': 'distilbert-base-uncased',
            'sequence_classifier': 'microsoft/DialoGPT-medium',
            'risk_analyzer': 'cardiffnlp/twitter-roberta-base-sentiment-latest'
        }
        
        # Initialize models
        self.text_tokenizer = None
        self.text_model = None
        self.risk_classifier = None
        self.sequence_analyzer = None
        
        # Traditional ML models for structured data
        self.structured_models = {
            'compliance_risk': RandomForestClassifier(n_estimators=100, random_state=42),
            'incident_risk': GradientBoostingClassifier(n_estimators=100, random_state=42),
            'behavioral_risk': LogisticRegression(random_state=42, max_iter=1000)
        }
        
        # Data scalers
        self.scalers = {}
        
        # Load or initialize models
        self.load_or_initialize_models()
    
    def load_or_initialize_models(self):
        """
        Load existing models or initialize new ones
        """
        try:
            # Load Hugging Face models (PyTorch-only, no TF)
            print("🤖 Loading Hugging Face models (PyTorch-only)...")
            self.text_tokenizer = AutoTokenizer.from_pretrained(self.hf_models['text_classifier'])
            self.text_model = AutoModelForSequenceClassification.from_pretrained(
                self.hf_models['text_classifier'], 
                num_labels=4  # low, medium, high, critical
            )
            
            # Disable transformers pipelines that may import TensorFlow
            self.risk_analyzer = None
            
            print("✅ HF models loaded (pipelines disabled to avoid TF)")
            
        except Exception as e:
            print(f"⚠️ Error loading HF models: {e}")
            print("🔄 Using fallback models...")
            self._initialize_fallback_models()
        
        # Load or train structured models
        self._load_or_train_structured_models()
    
    def _initialize_fallback_models(self):
        """
        Initialize fallback models if HF models fail
        """
        self.text_tokenizer = None
        self.text_model = None
        self.risk_analyzer = None
        print("📊 Using traditional ML models only")
    
    def _load_or_train_structured_models(self):
        """
        Load existing structured models or train new ones
        """
        for model_name, model in self.structured_models.items():
            model_path = self.models_dir / f"{model_name}_model.pkl"
            scaler_path = self.models_dir / f"{model_name}_scaler.pkl"
            
            if model_path.exists() and scaler_path.exists():
                try:
                    self.structured_models[model_name] = joblib.load(model_path)
                    self.scalers[model_name] = joblib.load(scaler_path)
                    print(f"✅ Loaded {model_name} model")
                except Exception as e:
                    print(f"⚠️ Error loading {model_name}: {e}")
                    self._train_structured_model(model_name)
            else:
                self._train_structured_model(model_name)
    
    def _train_structured_model(self, model_name):
        """
        Train a structured ML model
        """
        print(f"🔄 Training {model_name} model...")
        
        # Prepare training data
        X, y = self._prepare_training_data(model_name)
        
        if len(X) < self.risk_settings['min_training_samples']:
            print(f"⚠️ Insufficient data for {model_name}, using default model")
            return
        
        # Split data (without stratification if insufficient data)
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
        except ValueError:
            # Fallback to non-stratified split if stratification fails
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train model
        model = self.structured_models[model_name]
        model.fit(X_train_scaled, y_train)
        
        # Evaluate
        y_pred = model.predict(X_test_scaled)
        accuracy = model.score(X_test_scaled, y_test)
        
        print(f"✅ {model_name} trained - Accuracy: {accuracy:.3f}")
        
        # Save model and scaler
        joblib.dump(model, self.models_dir / f"{model_name}_model.pkl")
        joblib.dump(scaler, self.models_dir / f"{model_name}_scaler.pkl")
        
        self.structured_models[model_name] = model
        self.scalers[model_name] = scaler
    
    def _prepare_training_data(self, model_name):
        """
        Prepare training data for specific model
        """
        # Load all available data
        compliance_data = self.analytics.compliance_data
        behavior_data = self.analytics.behavior_data
        role_data = self.analytics.role_data
        condition_data = self.analytics.condition_data
        
        if compliance_data.empty:
            return np.array([]), np.array([])
        
        # Create features based on model type
        features = []
        labels = []
        
        for idx, row in compliance_data.iterrows():
            feature_vector = []
            
            # Basic compliance features
            feature_vector.extend([
                row.get('score', 0),
                int(row.get('compliant', False)),
                len(row.get('missing_items', '').split(',')) if pd.notna(row.get('missing_items')) else 0,
                len(row.get('violations', '').split(',')) if pd.notna(row.get('violations')) else 0
            ])
            
            # Time-based features
            timestamp = pd.to_datetime(row['timestamp'])
            feature_vector.extend([
                timestamp.hour,
                timestamp.weekday(),  # Use weekday() instead of dayofweek
                int(timestamp.weekday() >= 5),  # weekend
                timestamp.month
            ])
            
            # Add model-specific features
            if model_name == 'compliance_risk':
                # Historical compliance trend
                recent_data = compliance_data[
                    (compliance_data['timestamp'] >= timestamp - timedelta(hours=24)) &
                    (compliance_data['timestamp'] < timestamp)
                ]
                if not recent_data.empty:
                    feature_vector.extend([
                        recent_data['compliant'].mean(),
                        recent_data['score'].mean(),
                        recent_data['compliant'].std() if len(recent_data) > 1 else 0
                    ])
                else:
                    feature_vector.extend([0.5, 50, 0])
            
            elif model_name == 'incident_risk':
                # Emergency/incident related features
                emergency_score = self._calculate_emergency_score(row)
                feature_vector.extend([
                    emergency_score,
                    int(emergency_score > 5),
                    int(emergency_score > 10)
                ])
            
            elif model_name == 'behavioral_risk':
                # Behavioral features (if available)
                if not behavior_data.empty:
                    behavior_row = behavior_data[behavior_data['timestamp'] == timestamp]
                    if not behavior_row.empty:
                        feature_vector.extend([
                            behavior_row.iloc[0].get('behavior_score', 50),
                            int(behavior_row.iloc[0].get('pose_detected', False)),
                            len(behavior_row.iloc[0].get('violations', '').split(',')) if pd.notna(behavior_row.iloc[0].get('violations')) else 0
                        ])
                    else:
                        feature_vector.extend([50, 0, 0])
                else:
                    feature_vector.extend([50, 0, 0])
            
            features.append(feature_vector)
            
            # Create risk labels based on future incidents
            risk_level = self._calculate_risk_label(row, compliance_data, timestamp)
            labels.append(risk_level)
        
        return np.array(features), np.array(labels)
    
    def _calculate_emergency_score(self, row):
        """
        Calculate emergency score for a compliance record
        """
        score = 0
        if not row.get('compliant', True):
            missing_items = row.get('missing_items', '')
            if isinstance(missing_items, str) and missing_items:
                score += len(missing_items.split(',')) * 2
            elif isinstance(missing_items, list):
                score += len(missing_items) * 2
            
            violations = row.get('violations', '')
            if isinstance(violations, str) and violations:
                score += len(violations.split(',')) * 3
            elif isinstance(violations, list):
                score += len(violations) * 3
        return score
    
    def _calculate_risk_label(self, current_row, all_data, current_time):
        """
        Calculate risk label based on future incidents
        """
        # Look ahead 24 hours for incidents
        future_window = current_time + timedelta(hours=self.risk_settings['prediction_horizon_hours'])
        future_data = all_data[
            (all_data['timestamp'] > current_time) &
            (all_data['timestamp'] <= future_window)
        ]
        
        if future_data.empty:
            return 0  # low risk
        
        # Calculate risk based on future violations
        future_violations = future_data['compliant'].apply(lambda x: 1 - int(x)).sum()
        future_avg_score = future_data['score'].mean()
        
        if future_violations >= 5 or future_avg_score < 30:
            return 3  # critical
        elif future_violations >= 3 or future_avg_score < 50:
            return 2  # high
        elif future_violations >= 1 or future_avg_score < 70:
            return 1  # medium
        else:
            return 0  # low
    
    def analyze_text_risk(self, text_data):
        """
        Analyze risk from text data using Hugging Face models
        """
        if not self.risk_analyzer:
            return {"error": "Text analysis model not available"}
        
        try:
            # Analyze sentiment and risk indicators
            results = self.risk_analyzer(text_data)
            
            # Extract risk indicators
            risk_indicators = {
                'sentiment_scores': results,
                'overall_sentiment': max(results, key=lambda x: x['score'])['label'],
                'confidence': max(results, key=lambda x: x['score'])['score']
            }
            
            # Look for safety-related keywords
            safety_keywords = [
                'accident', 'injury', 'unsafe', 'danger', 'hazard', 'violation',
                'emergency', 'critical', 'missing', 'broken', 'damaged'
            ]
            
            text_lower = text_data.lower()
            keyword_matches = [word for word in safety_keywords if word in text_lower]
            
            risk_indicators['safety_keywords'] = keyword_matches
            risk_indicators['keyword_risk_score'] = len(keyword_matches) / len(safety_keywords)
            
            return risk_indicators
            
        except Exception as e:
            return {"error": f"Text analysis failed: {e}"}

    def analyze_text_report(self, text_data):
        """
        Compatibility wrapper used by the dashboard.
        - Prefer HF-based analyzer when available
        - Fallback to Gemini for a lightweight summary and keyword extraction
        - Final fallback returns a simple heuristic-based response
        """
        # 1) Try HF analyzer if set up
        if self.risk_analyzer:
            return self.analyze_text_risk(text_data)

        # 2) Try Gemini as a graceful fallback
        try:
            gemini = GeminiClient()
            if gemini.is_available():
                prompt = (
                    "You are a safety analyst. Analyze the following incident/safety text and return a concise "
                    "JSON with keys: sentiment.label, sentiment.confidence (0-1), risk_indicators (array of strings), "
                    "and classification.label. Text:\n\n" + text_data
                )
                result = gemini.generate_text(prompt)
                if 'text' in result and result['text']:
                    # Best-effort parse; if not valid JSON, return raw text
                    import json as _json
                    try:
                        parsed = _json.loads(result['text'])
                        return parsed
                    except Exception:
                        return {"analysis_text": result['text']}
        except Exception:
            pass

        # 3) Final heuristic fallback
        text_lower = (text_data or "").lower()
        safety_keywords = [
            'accident', 'injury', 'unsafe', 'danger', 'hazard', 'violation',
            'emergency', 'critical', 'missing', 'broken', 'damaged'
        ]
        keyword_matches = [w for w in safety_keywords if w in text_lower]
        return {
            'sentiment': {'label': 'unknown', 'confidence': 0.0},
            'classification': {'label': 'safety_report'},
            'risk_indicators': keyword_matches
        }
    
    def predict_compliance_risk(self, current_data):
        """
        Predict compliance risk for current situation
        """
        try:
            # Prepare current features
            features = self._prepare_current_features(current_data)
            
            if features is None or len(features) == 0:
                return {"error": "Insufficient data for prediction"}
            
            # Scale features
            if 'compliance_risk' in self.scalers:
                features_scaled = self.scalers['compliance_risk'].transform([features])
            else:
                features_scaled = [features]
            
            # Get predictions from all models
            predictions = {}
            
            for model_name, model in self.structured_models.items():
                if hasattr(model, 'predict_proba'):
                    proba = model.predict_proba(features_scaled)[0]
                    predictions[model_name] = {
                        'probabilities': proba.tolist(),
                        'predicted_class': int(model.predict(features_scaled)[0]),
                        'confidence': float(max(proba))
                    }
                else:
                    pred = model.predict(features_scaled)[0]
                    predictions[model_name] = {
                        'predicted_class': int(pred),
                        'confidence': 1.0
                    }
            
            # Calculate overall risk score
            overall_risk = self._calculate_overall_risk(predictions)
            
            return {
                'predictions': predictions,
                'overall_risk': overall_risk,
                'risk_level': self._classify_risk_level(overall_risk),
                'recommendations': self._generate_recommendations(overall_risk, predictions)
            }
            
        except Exception as e:
            return {"error": f"Prediction failed: {e}"}
    
    def _prepare_current_features(self, current_data):
        """
        Prepare features for current data point
        """
        try:
            features = []
            
            # Basic compliance features
            features.extend([
                current_data.get('score', 0),
                int(current_data.get('compliant', False)),
                len(current_data.get('missing_items', [])) if isinstance(current_data.get('missing_items'), list) else 0,
                len(current_data.get('violations', [])) if isinstance(current_data.get('violations'), list) else 0
            ])
            
            # Time-based features
            timestamp = current_data.get('timestamp', datetime.now())
            if isinstance(timestamp, str):
                timestamp = pd.to_datetime(timestamp)
            
            features.extend([
                timestamp.hour,
                timestamp.weekday(),  # Use weekday() instead of dayofweek
                int(timestamp.weekday() >= 5),  # weekend
                timestamp.month
            ])
            
            # Historical context
            recent_data = self.analytics.compliance_data
            if not recent_data.empty:
                recent_24h = recent_data[
                    recent_data['timestamp'] >= timestamp - timedelta(hours=24)
                ]
                if not recent_24h.empty:
                    features.extend([
                        recent_24h['compliant'].mean(),
                        recent_24h['score'].mean(),
                        recent_24h['compliant'].std() if len(recent_24h) > 1 else 0
                    ])
                else:
                    features.extend([0.5, 50, 0])
            else:
                features.extend([0.5, 50, 0])
            
            return features
            
        except Exception as e:
            print(f"Error preparing features: {e}")
            return None
    
    def _calculate_overall_risk(self, predictions):
        """
        Calculate overall risk score from all model predictions
        """
        risk_scores = []
        
        for model_name, pred in predictions.items():
            if 'probabilities' in pred:
                # Use probability of high-risk classes (2, 3)
                high_risk_prob = sum(pred['probabilities'][2:]) if len(pred['probabilities']) > 2 else pred['probabilities'][-1]
                risk_scores.append(high_risk_prob)
            else:
                # Use predicted class as risk score
                risk_scores.append(pred['predicted_class'] / 3.0)  # Normalize to 0-1
        
        return np.mean(risk_scores) if risk_scores else 0.5
    
    def _classify_risk_level(self, risk_score):
        """
        Classify risk level based on score
        """
        if risk_score >= self.risk_settings['risk_thresholds']['critical']:
            return 'critical'
        elif risk_score >= self.risk_settings['risk_thresholds']['high']:
            return 'high'
        elif risk_score >= self.risk_settings['risk_thresholds']['medium']:
            return 'medium'
        else:
            return 'low'
    
    def _generate_recommendations(self, risk_score, predictions):
        """
        Generate recommendations based on risk assessment
        """
        recommendations = []
        
        if risk_score >= 0.8:
            recommendations.extend([
                "🚨 IMMEDIATE ACTION REQUIRED: Stop work and evacuate area",
                "📞 Contact emergency services immediately",
                "🔒 Implement lockout/tagout procedures",
                "👥 Conduct emergency safety briefing"
            ])
        elif risk_score >= 0.6:
            recommendations.extend([
                "⚠️ HIGH RISK: Increase supervision immediately",
                "🛡️ Provide additional safety equipment",
                "📋 Conduct safety inspection",
                "👨‍🏫 Schedule additional training"
            ])
        elif risk_score >= 0.3:
            recommendations.extend([
                "⚠️ MEDIUM RISK: Monitor closely",
                "📝 Review safety protocols",
                "🔍 Conduct spot checks",
                "💬 Provide safety reminders"
            ])
        else:
            recommendations.extend([
                "✅ LOW RISK: Continue normal operations",
                "📊 Maintain current monitoring levels",
                "🎯 Focus on continuous improvement"
            ])
        
        return recommendations
    
    def predict_incident_forecast(self, horizon_hours=24):
        """
        Predict incident probability over time horizon
        """
        try:
            # Get recent data
            recent_data = self.analytics.compliance_data
            if recent_data.empty:
                return {"error": "No data available for forecasting"}
            
            # Create time series features
            current_time = datetime.now()
            forecast_points = []
            
            for hour in range(0, horizon_hours, 2):  # Every 2 hours
                forecast_time = current_time + timedelta(hours=hour)
                
                # Prepare features for this time point
                features = self._prepare_forecast_features(forecast_time, recent_data)
                
                if features is not None:
                    # Scale features
                    if 'compliance_risk' in self.scalers:
                        features_scaled = self.scalers['compliance_risk'].transform([features])
                    else:
                        features_scaled = [features]
                    
                    # Get risk prediction
                    risk_pred = self.structured_models['compliance_risk'].predict_proba(features_scaled)[0]
                    incident_prob = sum(risk_pred[2:]) if len(risk_pred) > 2 else risk_pred[-1]
                    
                    forecast_points.append({
                        'timestamp': forecast_time.isoformat(),
                        'incident_probability': float(incident_prob),
                        'risk_level': self._classify_risk_level(incident_prob)
                    })
            
            # Calculate trend
            if len(forecast_points) > 1:
                probs = [p['incident_probability'] for p in forecast_points]
                trend = np.polyfit(range(len(probs)), probs, 1)[0]
            else:
                trend = 0
            
            return {
                'forecast_points': forecast_points,
                'trend': float(trend),
                'peak_risk_time': max(forecast_points, key=lambda x: x['incident_probability'])['timestamp'],
                'overall_risk': float(np.mean([p['incident_probability'] for p in forecast_points]))
            }
            
        except Exception as e:
            return {"error": f"Forecasting failed: {e}"}
    
    def _prepare_forecast_features(self, forecast_time, historical_data):
        """
        Prepare features for forecast time point
        """
        try:
            features = []
            
            # Time-based features
            features.extend([
                forecast_time.hour,
                forecast_time.weekday(),  # Use weekday() instead of dayofweek
                int(forecast_time.weekday() >= 5),  # weekend
                forecast_time.month
            ])
            
            # Historical patterns
            recent_24h = historical_data[
                historical_data['timestamp'] >= forecast_time - timedelta(hours=24)
            ]
            
            if not recent_24h.empty:
                features.extend([
                    recent_24h['compliant'].mean(),
                    recent_24h['score'].mean(),
                    recent_24h['compliant'].std() if len(recent_24h) > 1 else 0,
                    len(recent_24h)
                ])
            else:
                features.extend([0.5, 50, 0, 0])
            
            # Weekly patterns
            same_hour_week = historical_data[
                (historical_data['timestamp'].dt.hour == forecast_time.hour) &
                (historical_data['timestamp'].dt.weekday == forecast_time.weekday())
            ]
            
            if not same_hour_week.empty:
                features.extend([
                    same_hour_week['compliant'].mean(),
                    same_hour_week['score'].mean()
                ])
            else:
                features.extend([0.5, 50])
            
            return features
            
        except Exception as e:
            print(f"Error preparing forecast features: {e}")
            return None
    
    def generate_risk_report(self):
        """
        Generate comprehensive risk assessment report
        """
        try:
            # Get current risk prediction
            current_data = {
                'timestamp': datetime.now(),
                'score': 75,  # Default values for demo
                'compliant': True,
                'missing_items': [],
                'violations': []
            }
            
            current_risk = self.predict_compliance_risk(current_data)
            
            # Get incident forecast
            forecast = self.predict_incident_forecast()
            
            # Generate text analysis (if available)
            text_analysis = None
            if self.risk_analyzer:
                sample_text = "Worker compliance is good, no safety violations detected"
                text_analysis = self.analyze_text_risk(sample_text)
            
            # Create comprehensive report
            report = {
                'timestamp': datetime.now().isoformat(),
                'current_risk_assessment': current_risk,
                'incident_forecast': forecast,
                'text_analysis': text_analysis,
                'model_status': {
                    'hf_models_loaded': self.text_model is not None,
                    'structured_models_loaded': len(self.structured_models),
                    'scalers_loaded': len(self.scalers)
                },
                'recommendations': current_risk.get('recommendations', [])
            }
            
            return report
            
        except Exception as e:
            return {"error": f"Report generation failed: {e}"}
    
    def save_risk_report(self, report):
        """
        Save risk report to file
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_path = self.output_dir / f"ai_risk_report_{timestamp}.json"
        
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        return report_path

def test_ai_risk_predictor():
    """Test the AI Risk Predictor"""
    predictor = AIRiskPredictor()
    
    print("🧪 Testing AI Risk Predictor...")
    
    # Generate risk report
    report = predictor.generate_risk_report()
    
    if 'error' in report:
        print(f"❌ Error: {report['error']}")
        return
    
    print("✅ AI Risk Report Generated:")
    print(f"   Current Risk Level: {report['current_risk_assessment'].get('risk_level', 'unknown')}")
    print(f"   Overall Risk Score: {report['current_risk_assessment'].get('overall_risk', 0):.3f}")
    
    if 'incident_forecast' in report and 'error' not in report['incident_forecast']:
        forecast = report['incident_forecast']
        print(f"   Forecast Trend: {forecast.get('trend', 0):.3f}")
        print(f"   Peak Risk Time: {forecast.get('peak_risk_time', 'unknown')}")
    
    # Save report
    report_path = predictor.save_risk_report(report)
    print(f"💾 Risk report saved to {report_path}")
    
    # Show recommendations
    recommendations = report.get('recommendations', [])
    if recommendations:
        print(f"\n📋 Recommendations:")
        for i, rec in enumerate(recommendations[:3], 1):
            print(f"   {i}. {rec}")
    
    print("✅ AI Risk Predictor test completed")

if __name__ == "__main__":
    test_ai_risk_predictor()
