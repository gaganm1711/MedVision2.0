"""
Quick start training script - Run this to train the model on any X-ray disease dataset
"""

import os
import sys

print("\n" + "="*70)
print("🚀 Generic X-Ray Diagnosis Model - Training Launcher")
print("="*70 + "\n")

# Check if data exists
data_path = "data/train"
if not os.path.exists(data_path):
    print("❌ ERROR: Training data not found at:", data_path)
    print("\nPlease ensure your data structure is:")
    print("  data/")
    print("  ├── train/")
    print("  │   ├── disease_1/")
    print("  │   ├── disease_2/")
    print("  │   └── disease_N/")
    print("  └── test/")
    print("      ├── disease_1/")
    print("      ├── disease_2/")
    print("      └── disease_N/")
    sys.exit(1)

print("✓ Data directory found")
print("✓ Starting model training...\n")

try:
    from train import XRayTrainer
    
    # Create trainer (auto-detects diseases from data folders)
    trainer = XRayTrainer()
    
    # Load data
    print("📂 Loading training and test data...")
    X_train, y_train, X_test, y_test = trainer.load_data_from_folders()
    
    if len(X_train) == 0 or len(X_test) == 0:
        print("❌ ERROR: No images found in data folders")
        sys.exit(1)
    
    print(f"✓ Training samples: {len(X_train)}")
    print(f"✓ Test samples: {len(X_test)}")
    print(f"✓ Diseases: {list(trainer.disease_classes.values())}\n")
    
    # Prepare data
    print("🔧 Preparing data...")
    X_train_split, X_val, y_train_split, y_val, X_test, y_test = trainer.prepare_data(
        X_train, y_train, X_test, y_test
    )
    print("✓ Data prepared\n")
    
    # Build model
    print("🏗️  Building model (EfficientNetB3 - Best accuracy)...")
    trainer.build_model(backbone="efficientnet_b3")
    print("✓ Model built\n")
    
    # Train
    print("🚀 Starting training...")
    print("   (This may take several minutes...)\n")
    trainer.train(X_train_split, X_val, y_train_split, y_val)
    
    # Evaluate
    print("\n📊 Evaluating model...")
    test_acc, cm, y_true, y_pred, y_pred_proba = trainer.evaluate(X_test, y_test)
    
    # Plot results
    print("📈 Generating plots...")
    trainer.plot_results(cm, y_true, y_pred)
    
    # Save model
    trainer.save_model()
    
    print("\n" + "="*70)
    print("✅ TRAINING COMPLETED SUCCESSFULLY!")
    print(f"   Final Test Accuracy: {test_acc*100:.2f}%")
    print("="*70)
    print("\n📊 Generated files:")
    print("   • training_history.png - Training/validation accuracy and loss plots")
    print("   • confusion_matrix.png - Confusion matrix for test predictions")
    print("   • models/covid_xray_model.h5 - Final trained model")
    print("   • models/covid_xray_best.h5 - Best model checkpoint\n")
    
    print("🎯 Next steps:")
    print("   1. To use GUI: python gui_app.py")
    print("   2. To run Flask API: python app.py")
    print("   3. To test predictions: python test_prediction.py\n")
    
except Exception as e:
    print(f"\n❌ ERROR during training: {str(e)}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
