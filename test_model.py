#!/usr/bin/env python
"""
Quick test script to verify model training and predict on test images
Run: python test_model.py
"""

import os
import torch
import numpy as np
from pathlib import Path
from config import PATHS, CHEST_XRAY_DISEASES
from inference import XRayDiagnosisInference
from preprocessing import XRayPreprocessor

def test_model():
    """Test the trained model on sample images"""
    
    model_path = PATHS["chest_model"]
    
    print("\n" + "="*70)
    print("🧪 Model Testing & Verification")
    print("="*70 + "\n")
    
    # Check if model exists
    if not os.path.exists(model_path):
        print(f"❌ Model not found at: {model_path}")
        print("Please train the model first: python run_training.py\n")
        return False
    
    print(f"✓ Model found: {model_path}")
    print(f"✓ File size: {os.path.getsize(model_path) / 1024 / 1024:.1f} MB")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"✓ Device: {device.type.upper()}\n")
    
    # Load model
    print("Loading model...")
    try:
        inference = XRayDiagnosisInference(model_path, xray_type="chest", backbone="efficientnet_b3")
        print("✓ Model loaded successfully\n")
    except Exception as e:
        print(f"❌ Failed to load model: {e}\n")
        return False
    
    # Get test images
    test_path = PATHS["test_data"]
    test_images = []
    
    for disease_idx, disease_name in CHEST_XRAY_DISEASES.items():
        disease_path = os.path.join(test_path, disease_name)
        if os.path.exists(disease_path):
            images = [f for f in os.listdir(disease_path) 
                     if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            # Take first 2 images from each disease
            test_images.extend([
                (os.path.join(disease_path, img), disease_idx, disease_name) 
                for img in images[:2]
            ])
    
    if not test_images:
        print("❌ No test images found\n")
        return False
    
    print(f"Found {len(test_images)} test images\n")
    print("-" * 70)
    print("Running predictions on test images:\n")
    
    correct = 0
    total = 0
    
    for img_path, true_label, true_disease in test_images:
        try:
            result = inference.predict(img_path)
            
            predicted_disease = result["primary_diagnosis"]
            confidence = result["primary_confidence"]
            
            is_correct = (predicted_disease == true_disease)
            correct += is_correct
            total += 1
            
            status = "✓" if is_correct else "✗"
            print(f"{status} {os.path.basename(img_path)}")
            print(f"   True: {true_disease}")
            print(f"   Predicted: {predicted_disease} ({confidence:.2%} confidence)")
            print()
            
        except Exception as e:
            print(f"❌ Error on {img_path}: {e}\n")
    
    print("-" * 70)
    accuracy = (correct / total * 100) if total > 0 else 0
    print(f"\nTest Accuracy: {correct}/{total} ({accuracy:.1f}%)")
    print(f"Model Status: {'✅ READY FOR USE' if accuracy > 50 else '⚠️  NEEDS IMPROVEMENT'}\n")
    
    # Show diseases
    print("Trained diseases:")
    for idx, disease in CHEST_XRAY_DISEASES.items():
        print(f"  {idx} → {disease}")
    print()
    
    return True

if __name__ == "__main__":
    test_model()
