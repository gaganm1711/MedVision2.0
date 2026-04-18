"""Configuration for X-ray Diagnosis Model"""

# Disease classes for Chest X-ray (COVID/Pneumonia Classification)
CHEST_XRAY_DISEASES = {
    0: "covid_without_PNEUMONIA",
    1: "covid_with_PNEUMONIA"
}

# Disease classes for Spine X-ray (kept for compatibility)
SPINE_XRAY_DISEASES = {
    0: "Normal",
    1: "Scoliosis",
    2: "Fracture",
    3: "Vertebral Compression",
    4: "Degenerative Disc Disease"
}

# Model configurations
MODEL_CONFIG = {
    "input_shape": (256, 256, 3),
    "num_classes_chest": len(CHEST_XRAY_DISEASES),
    "num_classes_spine": len(SPINE_XRAY_DISEASES),
    "batch_size": 16,
    "epochs": 100,
    "learning_rate": 0.0001,
    "validation_split": 0.2,
    "test_split": 0.0
}

# Paths
PATHS = {
    "data_dir": "data/",
    "train_data": "data/train/",
    "test_data": "data/test/",
    "model_dir": "models/",
    "chest_model": "models/covid_xray_model.pt",
    "chest_model_best": "models/covid_xray_best.pt"
}

# Confidence threshold for predictions
CONFIDENCE_THRESHOLD = 0.3

# Model flags
BINARY_CLASSIFICATION = True
