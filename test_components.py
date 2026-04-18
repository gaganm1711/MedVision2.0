"""
Test Script - Verify all components work correctly
"""

import os
import sys
import traceback

print("\n" + "="*60)
print("🔍 X-Ray Diagnosis Model - Component Test")
print("="*60 + "\n")

tests_passed = 0
tests_failed = 0

def test(name, func):
    global tests_passed, tests_failed
    try:
        print(f"✓ Testing {name}...", end=" ")
        func()
        print("✓ PASSED")
        tests_passed += 1
    except Exception as e:
        print(f"✗ FAILED")
        print(f"  Error: {str(e)}")
        traceback.print_exc()
        tests_failed += 1

# Test 1: Import modules
def test_imports():
    import config
    import preprocessing
    import model
    import inference
    print("\n", end="")

test("Imports", test_imports)

# Test 2: Config
def test_config():
    from config import CHEST_XRAY_DISEASES, MODEL_CONFIG, PATHS
    assert len(CHEST_XRAY_DISEASES) == 2
    assert MODEL_CONFIG["num_classes_chest"] == 2
    print("\n", end="")

test("Configuration", test_config)

# Test 3: Paths exist
def test_paths():
    from config import PATHS
    assert os.path.exists(PATHS["train_data"]), f"Train data missing: {PATHS['train_data']}"
    assert os.path.exists(PATHS["test_data"]), f"Test data missing: {PATHS['test_data']}"
    os.makedirs(PATHS["model_dir"], exist_ok=True)
    print("\n", end="")

test("Data Paths", test_paths)

# Test 4: Preprocessing
def test_preprocessing():
    from preprocessing import XRayPreprocessor
    import numpy as np
    
    processor = XRayPreprocessor(target_size=(256, 256))
    
    # Test with dummy image
    test_img = np.random.randint(0, 255, (300, 300), dtype=np.uint8)
    import tempfile
    import cv2
    
    with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
        cv2.imwrite(f.name, test_img)
        processed = processor.preprocess(f.name, apply_clahe=True)
        assert processed.shape == (256, 256, 3), f"Wrong shape: {processed.shape}"
        assert processed.dtype == np.float32
        os.unlink(f.name)
    
    print("\n", end="")

test("Preprocessing", test_preprocessing)

# Test 5: Model Building
def test_model_building():
    from model import ChestXRayModel
    
    model_builder = ChestXRayModel(backbone="efficientnet_b2")
    model = model_builder.compile_model()
    
    assert model is not None
    assert len(model.layers) > 0
    print("\n", end="")

test("Model Building", test_model_building)

# Test 6: Data Loading
def test_data_loading():
    from train import CovidXRayTrainer
    
    trainer = CovidXRayTrainer()
    X_train, y_train, X_test, y_test = trainer.load_data_from_folders()
    
    assert len(X_train) > 0, "No training data loaded"
    assert len(X_test) > 0, "No test data loaded"
    print("\n", end="")

test("Data Loading", test_data_loading)

# Test 7: Data Preparation
def test_data_prep():
    from train import CovidXRayTrainer
    from config import MODEL_CONFIG
    import numpy as np
    
    trainer = CovidXRayTrainer()
    X_train, y_train, X_test, y_test = trainer.load_data_from_folders()
    
    X_tr, X_val, y_tr, y_val, X_te, y_te = trainer.prepare_data(
        X_train, y_train, X_test, y_test
    )
    
    assert X_tr.shape[0] > 0
    assert X_val.shape[0] > 0
    assert y_tr.shape[1] == MODEL_CONFIG["num_classes_chest"]
    print("\n", end="")

test("Data Preparation", test_data_prep)

# Test 8: Inference initialization (without model)
def test_inference_error():
    from inference import XRayDiagnosisInference
    
    try:
        inf = XRayDiagnosisInference("nonexistent_model.h5")
        raise AssertionError("Should have raised FileNotFoundError")
    except FileNotFoundError:
        pass  # Expected
    
    print("\n", end="")

test("Inference Error Handling", test_inference_error)

# Test 9: Flask app structure
def test_flask_app():
    from app import app
    
    assert app is not None
    print("\n", end="")

test("Flask App Structure", test_flask_app)

# Test 10: Directory structure
def test_directories():
    from config import PATHS
    
    os.makedirs(PATHS["model_dir"], exist_ok=True)
    assert os.path.exists(PATHS["model_dir"])
    print("\n", end="")

test("Directory Creation", test_directories)

print("\n" + "="*60)
print(f"Test Results: {tests_passed} passed, {tests_failed} failed")
print("="*60 + "\n")

if tests_failed == 0:
    print("✅ All tests passed! Ready to train.\n")
    sys.exit(0)
else:
    print(f"❌ {tests_failed} test(s) failed. Please fix issues before training.\n")
    sys.exit(1)
