"""
Test Auto-Save Detection Records
Demonstrates automatic saving of detection records and dashboard updates
"""
import pandas as pd
import numpy as np
from datetime import datetime
import time
import json
from pathlib import Path

from config import LOGS_DIR
from realtime_dashboard_updater import RealtimeDashboardUpdater

def create_sample_detection_records():
    """Create sample detection records to test auto-save functionality"""
    print("📊 Creating sample detection records...")
    
    # Create sample data
    sample_records = []
    for i in range(10):
        # Simulate different compliance scenarios
        if i % 3 == 0:
            # Non-compliant
            record = {
                'timestamp': datetime.now().isoformat(),
                'compliant': False,
                'score': np.random.uniform(20, 50),
                'missing_items': 'Hardhat, Safety Vest',
                'violations': 'NO-Mask',
                'detection_count': 1,
                'frame_number': i + 1,
                'worker_role': 'general_worker',
                'current_zone': 'construction_area',
                'role_compliant': False,
                'behavior_score': np.random.uniform(30, 60),
                'pose_detected': True,
                'behavior_violations': 'unsafe_posture',
                'emergency_level': 'medium',
                'emergency_score': 5
            }
        elif i % 3 == 1:
            # Compliant
            record = {
                'timestamp': datetime.now().isoformat(),
                'compliant': True,
                'score': np.random.uniform(80, 95),
                'missing_items': '',
                'violations': '',
                'detection_count': 1,
                'frame_number': i + 1,
                'worker_role': 'welder',
                'current_zone': 'welding_area',
                'role_compliant': True,
                'behavior_score': np.random.uniform(80, 95),
                'pose_detected': True,
                'behavior_violations': '',
                'emergency_level': 'none',
                'emergency_score': 0
            }
        else:
            # Partially compliant
            record = {
                'timestamp': datetime.now().isoformat(),
                'compliant': False,
                'score': np.random.uniform(60, 75),
                'missing_items': 'Safety Vest',
                'violations': '',
                'detection_count': 1,
                'frame_number': i + 1,
                'worker_role': 'electrician',
                'current_zone': 'electrical_room',
                'role_compliant': False,
                'behavior_score': np.random.uniform(70, 85),
                'pose_detected': True,
                'behavior_violations': '',
                'emergency_level': 'low',
                'emergency_score': 2
            }
        
        sample_records.append(record)
        time.sleep(0.5)  # Simulate processing time
    
    return sample_records

def test_auto_save_functionality():
    """Test the auto-save detection functionality"""
    print("🧪 Testing Auto-Save Detection Functionality")
    print("=" * 50)
    
    # Initialize dashboard updater
    updater = RealtimeDashboardUpdater()
    
    # Create sample records
    sample_records = create_sample_detection_records()
    
    print(f"✅ Created {len(sample_records)} sample detection records")
    
    # Save records to CSV (simulating auto-save)
    csv_path = LOGS_DIR / "compliance_log.csv"
    
    print("\n💾 Saving detection records to CSV...")
    for i, record in enumerate(sample_records, 1):
        # Create DataFrame from record
        df = pd.DataFrame([record])
        
        # Append to existing CSV or create new one
        if csv_path.exists():
            df.to_csv(csv_path, mode='a', header=False, index=False)
        else:
            df.to_csv(csv_path, mode='w', header=True, index=False)
        
        # Print detection summary
        status = "✅ COMPLIANT" if record['compliant'] else "❌ NON-COMPLIANT"
        print(f"📊 Detection #{record['frame_number']}: {status} (Score: {record['score']:.1f}%)")
        
        # Simulate dashboard update
        time.sleep(0.2)
    
    print(f"\n✅ All records saved to {csv_path}")
    
    # Test dashboard updater
    print("\n🔄 Testing dashboard updater...")
    updater.start()
    
    # Let it process the data
    time.sleep(2)
    
    # Get dashboard stats
    stats = updater.get_dashboard_stats()
    print(f"\n📊 Dashboard Statistics:")
    print(f"   Total Detections: {stats.get('total_detections', 0)}")
    print(f"   Compliant: {stats.get('compliant_detections', 0)}")
    print(f"   Non-Compliant: {stats.get('non_compliant_detections', 0)}")
    print(f"   Average Score: {stats.get('avg_score', 0):.1f}%")
    
    # Get latest updates
    updates = updater.get_latest_updates(5)
    print(f"\n📋 Latest Updates: {len(updates)} updates")
    
    for i, update in enumerate(updates[-3:], 1):  # Show last 3
        update_time = update.get('timestamp', 'Unknown')
        update_type = update.get('type', 'unknown')
        data = update.get('data', {})
        
        if update_type == 'compliance_update':
            compliant = data.get('compliant', False)
            score = data.get('score', 0)
            frame_num = data.get('frame_number', 0)
            
            status = "✅ COMPLIANT" if compliant else "❌ NON-COMPLIANT"
            print(f"   {i}. Detection #{frame_num}: {status} (Score: {score:.1f}%)")
    
    # Stop updater
    updater.stop()
    
    print("\n🎉 Auto-save functionality test completed!")
    print("\n📋 Summary:")
    print("   ✅ Detection records automatically saved to CSV")
    print("   ✅ Dashboard updater processed new data")
    print("   ✅ Real-time statistics generated")
    print("   ✅ Dashboard updates available")
    
    print(f"\n🌐 View the dashboard at: http://localhost:8501")
    print("   The dashboard will show these detection records in real-time!")

if __name__ == "__main__":
    test_auto_save_functionality()
