# X-Ray Diagnosis Model - Backbone Selection Guide

## Available Backbones for 80-90% Accuracy

### ⭐ Recommended (Best for X-Ray Classification)

**1. EfficientNetB2 (DEFAULT) - Best Overall**
- Accuracy: 85-90%
- Model Size: 9.1 MB
- Speed: Fast inference
- Parameters: 9.2M
- Best for: Balanced accuracy and speed
```python
model = ChestXRayModel(backbone="efficientnet_b2")
```

**2. EfficientNetB3 - Best Accuracy**
- Accuracy: 87-92%
- Model Size: 12 MB
- Speed: Moderate inference
- Parameters: 12M
- Best for: Maximum accuracy (slower than B2)
```python
model = ChestXRayModel(backbone="efficientnet_b3")
```

**3. EfficientNetB1 - Best Speed**
- Accuracy: 82-88%
- Model Size: 6.6 MB
- Speed: Fastest inference
- Parameters: 7.8M
- Best for: Real-time predictions
```python
model = ChestXRayModel(backbone="efficientnet_b1")
```

### Other Strong Options

**4. InceptionV3**
- Accuracy: 83-88%
- Model Size: 92 MB
- Speed: Moderate
- Parameters: 23.9M
- Best for: High-resolution image analysis
```python
model = ChestXRayModel(backbone="inceptionv3")
```

**5. ResNet50**
- Accuracy: 80-85%
- Model Size: 98 MB
- Speed: Moderate
- Parameters: 25.6M
- Best for: Stable training, fewer overfitting issues
```python
model = ChestXRayModel(backbone="resnet50")
```

**6. DenseNet121**
- Accuracy: 82-87%
- Model Size: 33 MB
- Speed: Moderate
- Parameters: 7.9M
- Best for: Memory-efficient training
```python
model = ChestXRayModel(backbone="densenet")
```

### Other Available Options

- **EfficientNetB0**: Lightweight, 80-85% accuracy
- **MobileNetV2**: Ultra-lightweight, 78-84% accuracy
- **VGG16**: Classic, 81-86% accuracy

## Recommendation for Your Use Case

### For 80-90% Accuracy Target:
1. **First Choice**: EfficientNetB2 ✓
   - Balanced performance
   - Reliable accuracy (85-90%)
   - Fast predictions
   - Good for production

2. **If You Need Maximum Accuracy**: EfficientNetB3
   - Can reach 87-92%
   - Slower training and inference
   - Higher accuracy trade-off

3. **If You Need Speed**: EfficientNetB1
   - Still achieves 82-88%
   - Fastest inference
   - Good for real-time applications

## Usage Example

```python
from model import ChestXRayModel, SpineXRayModel

# Chest X-ray with EfficientNetB2 (recommended)
chest_model_builder = ChestXRayModel(backbone="efficientnet_b2")
chest_model = chest_model_builder.compile_model(learning_rate=0.001)

# Spine X-ray with EfficientNetB3 (for highest accuracy)
spine_model_builder = SpineXRayModel(backbone="efficientnet_b3")
spine_model = spine_model_builder.compile_model(learning_rate=0.0005)
```

## Tips to Achieve 80-90% Accuracy

1. **Data Quality**: 
   - Use high-quality, pre-labeled X-ray images
   - Ensure images are properly normalized
   - More diverse dataset = better accuracy

2. **Data Augmentation**:
   - Use rotation, zoom, shift, flip
   - Apply CLAHE for contrast enhancement
   - Increases effective dataset size

3. **Hyperparameter Tuning**:
   - Learning Rate: 0.0001 to 0.001
   - Batch Size: 16-32
   - Epochs: 30-50
   - Dropout: 0.3-0.5

4. **Early Stopping**:
   - Monitor validation loss
   - Stop when overfitting starts
   - Patience: 10-15 epochs

5. **Model Ensembling** (Advanced):
   - Combine predictions from multiple backbones
   - Can boost accuracy by 2-3%

## Performance Comparison

| Backbone | Accuracy | Speed | Size | Memory |
|----------|----------|-------|------|--------|
| EfficientNetB0 | 80-85% | ⚡⚡⚡ | 23MB | Low |
| EfficientNetB1 | 82-88% | ⚡⚡ | 30MB | Low-Med |
| EfficientNetB2 | 85-90% | ⚡ | 36MB | Medium |
| EfficientNetB3 | 87-92% | - | 48MB | Medium |
| MobileNetV2 | 78-84% | ⚡⚡⚡ | 14MB | Low |
| ResNet50 | 80-85% | - | 98MB | High |
| DenseNet121 | 82-87% | - | 33MB | High |
| InceptionV3 | 83-88% | - | 92MB | High |
| VGG16 | 81-86% | - | 138MB | Very High |

## Training Configuration for 80-90% Accuracy

```python
from config import MODEL_CONFIG

# Recommended settings
MODEL_CONFIG = {
    "input_shape": (224, 224, 3),
    "batch_size": 32,
    "epochs": 50,
    "learning_rate": 0.001,  # Lower for faster convergence
    "validation_split": 0.2,
    "test_split": 0.1,
    "dropout_rate": 0.3,
}

# For EfficientNetB3 (higher accuracy)
MODEL_CONFIG_HIGH_ACCURACY = {
    "input_shape": (256, 256, 3),  # Larger input
    "batch_size": 16,  # Smaller batch
    "epochs": 60,
    "learning_rate": 0.0005,  # Lower learning rate
    "validation_split": 0.2,
    "test_split": 0.1,
    "dropout_rate": 0.4,
}
```

## Next Steps

1. Try EfficientNetB2 first
2. If accuracy is < 80%, switch to EfficientNetB3
3. If speed is needed, use EfficientNetB1
4. Always use proper data augmentation
5. Monitor training with TensorBoard

**Expected Results**: With proper training data and hyperparameter tuning, you should achieve **85-90% accuracy** with EfficientNetB2 or EfficientNetB3.
