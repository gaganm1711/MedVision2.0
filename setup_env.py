"""
Environment Setup and Verification Script
"""

import subprocess
import sys
import os

print("\n" + "="*70)
print("Environment Setup & Verification")
print("="*70 + "\n")

def run_command(cmd, desc):
    """Run a command and report status"""
    print(f"Running: {desc}...")
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
        if result.returncode == 0:
            print(f"[OK] {desc}\n")
            return True
        else:
            print(f"[FAILED] {desc}")
            print(f"  Error: {result.stderr[:200]}\n")
            return False
    except subprocess.TimeoutExpired:
        print(f"[TIMEOUT] {desc}\n")
        return False
    except Exception as e:
        print(f"[ERROR] {desc}: {e}\n")
        return False

# Check Python version
print("Environment Info:\n")
print(f"Python version: {sys.version}")
print(f"Python executable: {sys.executable}\n")

# Upgrade pip
print("Upgrading pip...")
run_command(f"{sys.executable} -m pip install --upgrade pip", "pip upgrade")

# Reinstall TensorFlow with exact version
print("Installing TensorFlow 2.14.1...")
run_command(
    f"{sys.executable} -m pip install --upgrade tensorflow==2.14.1 --no-cache-dir",
    "TensorFlow installation"
)

# Install other requirements
print("Installing requirements...")
requirements = [
    "numpy==1.24.4",
    "opencv-python==4.8.1",
    "scikit-learn==1.3.2",
    "matplotlib==3.7.3",
    "Pillow==10.1.0",
    "seaborn==0.13.0",
    "scipy==1.11.4",
    "Flask==2.3.3",
    "flask-cors==4.0.0",
    "pandas==2.0.4"
]

for req in requirements:
    run_command(f"{sys.executable} -m pip install {req}", f"Installing {req.split('==')[0]}")

print("="*70)
print("\nTesting imports...\n")
print("="*70 + "\n")

try:
    import tensorflow as tf
    print(f"[OK] TensorFlow {tf.__version__} loaded")
    
    import numpy as np
    print(f"[OK] NumPy {np.__version__} loaded")
    
    import cv2
    print(f"[OK] OpenCV {cv2.__version__} loaded")
    
    from config import CHEST_XRAY_DISEASES, MODEL_CONFIG
    print("[OK] Config loaded")
    
    from preprocessing import XRayPreprocessor
    print("[OK] Preprocessing loaded")
    
    from model import ChestXRayModel
    print("[OK] Model loaded")
    
    from inference import XRayDiagnosisInference
    print("[OK] Inference loaded")
    
    print("\n" + "="*70)
    print("[SUCCESS] All components loaded successfully!")
    print("="*70)
    print("\nNext steps:")
    print("   1. Train the model: python run_training.py")
    print("   2. Launch GUI app: python gui_app.py")
    print("   3. Start API server: python app.py\n")
    
except Exception as e:
    print(f"\n[ERROR] Import failed: {e}")
    import traceback
    traceback.print_exc()
    print("\nPlease resolve the issues above and try again")
    sys.exit(1)
