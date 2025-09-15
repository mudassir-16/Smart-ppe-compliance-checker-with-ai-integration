"""
Real-time Dashboard Updater
Automatically refreshes dashboard when new detection records are saved
"""
import time
import os
import pandas as pd
from pathlib import Path
from datetime import datetime
import threading
import json

from config import LOGS_DIR

class RealtimeDashboardUpdater:
    def __init__(self, dashboard_refresh_interval=5):
        """
        Initialize real-time dashboard updater
        """
        self.dashboard_refresh_interval = dashboard_refresh_interval
        self.last_update_time = None
        self.running = False
        self.update_thread = None
        
        # Track file modification times
        self.file_times = {}
        
    def start(self):
        """
        Start the real-time updater
        """
        self.running = True
        self.update_thread = threading.Thread(target=self._update_loop, daemon=True)
        self.update_thread.start()
        print("🔄 Real-time dashboard updater started")
    
    def stop(self):
        """
        Stop the real-time updater
        """
        self.running = False
        if self.update_thread:
            self.update_thread.join()
        print("⏹️ Real-time dashboard updater stopped")
    
    def _update_loop(self):
        """
        Main update loop
        """
        while self.running:
            try:
                self._check_for_updates()
                time.sleep(self.dashboard_refresh_interval)
            except Exception as e:
                print(f"⚠️ Dashboard updater error: {e}")
                time.sleep(5)  # Wait before retrying
    
    def _check_for_updates(self):
        """
        Check for new data and update dashboard
        """
        try:
            # Check compliance log
            compliance_csv = LOGS_DIR / "compliance_log.csv"
            if compliance_csv.exists():
                current_time = os.path.getmtime(compliance_csv)
                if compliance_csv not in self.file_times or current_time > self.file_times[compliance_csv]:
                    self.file_times[compliance_csv] = current_time
                    self._process_new_compliance_data(compliance_csv)
            
            # Check other log files
            log_files = [
                "behavior_analysis.csv",
                "role_compliance.csv", 
                "condition_assessment.csv",
                "emergency_alerts.csv"
            ]
            
            for log_file in log_files:
                log_path = LOGS_DIR / log_file
                if log_path.exists():
                    current_time = os.path.getmtime(log_path)
                    if log_path not in self.file_times or current_time > self.file_times[log_path]:
                        self.file_times[log_path] = current_time
                        self._process_new_log_data(log_path)
                        
        except Exception as e:
            print(f"⚠️ Error checking for updates: {e}")
    
    def _process_new_compliance_data(self, csv_path):
        """
        Process new compliance data
        """
        try:
            # Read the latest data with error handling
            try:
                df = pd.read_csv(csv_path)
            except pd.errors.ParserError:
                # If there's a parsing error, try to read with different parameters
                df = pd.read_csv(csv_path, on_bad_lines='skip')
            
            if df.empty:
                return
            
            # Get the latest record
            latest_record = df.iloc[-1]
            
            # Create update summary
            update_summary = {
                'timestamp': datetime.now().isoformat(),
                'type': 'compliance_update',
                'data': {
                    'compliant': bool(latest_record.get('compliant', False)),
                    'score': float(latest_record.get('score', 0)),
                    'missing_items': str(latest_record.get('missing_items', '')),
                    'violations': str(latest_record.get('violations', '')),
                    'frame_number': int(latest_record.get('frame_number', 0))
                }
            }
            
            # Save update to a status file that dashboard can read
            self._save_dashboard_update(update_summary)
            
            # Print update notification
            status = "✅ COMPLIANT" if latest_record.get('compliant', False) else "❌ NON-COMPLIANT"
            print(f"📊 Dashboard Update: {status} detection recorded (Score: {latest_record.get('score', 0):.1f}%)")
            
        except Exception as e:
            print(f"⚠️ Error processing compliance data: {e}")
    
    def _process_new_log_data(self, log_path):
        """
        Process new log data
        """
        try:
            # Read the latest data
            df = pd.read_csv(log_path)
            if df.empty:
                return
            
            # Get the latest record
            latest_record = df.iloc[-1]
            
            # Determine log type
            log_type = log_path.stem
            
            # Create update summary
            update_summary = {
                'timestamp': datetime.now().isoformat(),
                'type': f'{log_type}_update',
                'data': {k: str(v) for k, v in latest_record.to_dict().items()}
            }
            
            # Save update
            self._save_dashboard_update(update_summary)
            
            print(f"📊 Dashboard Update: New {log_type} data recorded")
            
        except Exception as e:
            print(f"⚠️ Error processing {log_path.name}: {e}")
    
    def _save_dashboard_update(self, update_summary):
        """
        Save dashboard update to a status file
        """
        try:
            status_file = LOGS_DIR / "dashboard_status.json"
            
            # Load existing status or create new
            if status_file.exists():
                with open(status_file, 'r') as f:
                    status_data = json.load(f)
            else:
                status_data = {'updates': []}
            
            # Add new update
            status_data['updates'].append(update_summary)
            
            # Keep only last 100 updates
            if len(status_data['updates']) > 100:
                status_data['updates'] = status_data['updates'][-100:]
            
            # Update last update time
            status_data['last_update'] = datetime.now().isoformat()
            
            # Save status
            with open(status_file, 'w') as f:
                json.dump(status_data, f, indent=2)
                
        except Exception as e:
            print(f"⚠️ Error saving dashboard update: {e}")
    
    def get_latest_updates(self, limit=10):
        """
        Get latest dashboard updates
        """
        try:
            status_file = LOGS_DIR / "dashboard_status.json"
            if not status_file.exists():
                return []
            
            with open(status_file, 'r') as f:
                status_data = json.load(f)
            
            return status_data.get('updates', [])[-limit:]
            
        except Exception as e:
            print(f"⚠️ Error getting latest updates: {e}")
            return []
    
    def get_dashboard_stats(self):
        """
        Get current dashboard statistics
        """
        try:
            stats = {
                'last_update': None,
                'total_detections': 0,
                'compliant_detections': 0,
                'non_compliant_detections': 0,
                'avg_score': 0,
                'recent_violations': []
            }
            
            # Read compliance data
            compliance_csv = LOGS_DIR / "compliance_log.csv"
            if compliance_csv.exists():
                try:
                    df = pd.read_csv(compliance_csv)
                except pd.errors.ParserError:
                    df = pd.read_csv(compliance_csv, on_bad_lines='skip')
                
                if not df.empty:
                    stats['total_detections'] = len(df)
                    stats['compliant_detections'] = df['compliant'].sum()
                    stats['non_compliant_detections'] = (~df['compliant']).sum()
                    stats['avg_score'] = df['score'].mean()
                    
                    # Get recent violations
                    recent_violations = df[~df['compliant']].tail(5)
                    stats['recent_violations'] = recent_violations[['timestamp', 'missing_items', 'violations']].to_dict('records')
            
            # Read status file
            status_file = LOGS_DIR / "dashboard_status.json"
            if status_file.exists():
                with open(status_file, 'r') as f:
                    status_data = json.load(f)
                stats['last_update'] = status_data.get('last_update')
            
            return stats
            
        except Exception as e:
            print(f"⚠️ Error getting dashboard stats: {e}")
            return {}

def test_realtime_updater():
    """Test the real-time updater"""
    updater = RealtimeDashboardUpdater()
    
    print("🧪 Testing real-time dashboard updater...")
    
    # Start updater
    updater.start()
    
    # Let it run for a bit
    time.sleep(10)
    
    # Get stats
    stats = updater.get_dashboard_stats()
    print(f"📊 Dashboard Stats: {stats}")
    
    # Get latest updates
    updates = updater.get_latest_updates(5)
    print(f"📋 Latest Updates: {len(updates)} updates")
    
    # Stop updater
    updater.stop()
    
    print("✅ Real-time updater test completed")

if __name__ == "__main__":
    test_realtime_updater()
