import os
import sys
import warnings
warnings.filterwarnings('ignore')

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.optim.lr_scheduler import ReduceLROnPlateau
    import torchvision.models as models
    from collections import OrderedDict
except ImportError as e:
    print(f"Error importing PyTorch: {e}")
    sys.exit(1)

from config import MODEL_CONFIG

class EarlyStopping:
    """Early stopping callback for PyTorch"""
    def __init__(self, patience=10, delta=0, restore_best_weights=True):
        self.patience = patience
        self.delta = delta
        self.restore_best_weights = restore_best_weights
        self.counter = 0
        self.best_loss = None
        self.best_weights = None
        self.early_stop = False
    
    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.best_loss = val_loss
            if self.restore_best_weights:
                self.best_weights = {k: v.cpu() for k, v in model.state_dict().items()}
        elif val_loss < self.best_loss - self.delta:
            self.best_loss = val_loss
            self.counter = 0
            if self.restore_best_weights:
                self.best_weights = {k: v.cpu() for k, v in model.state_dict().items()}
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                print(f"EarlyStopping triggered after {self.patience} epochs")
                if self.restore_best_weights and self.best_weights:
                    model.load_state_dict(self.best_weights)
        
        return self.early_stop


class XRayDiagnosisModel(nn.Module):
    """X-ray Diagnosis Model using Transfer Learning with PyTorch"""
    
    def __init__(self, model_type="chest", backbone="efficientnet_b3", device=None):
        """
        Initialize model
        
        Args:
            model_type: "chest" or "spine"
            backbone: "efficientnet_b0", "efficientnet_b1", "efficientnet_b2", "efficientnet_b3",
                     "densenet121", "resnet50", "resnet101", "inceptionv3", "mobilenetv2", "vgg16"
            device: torch device (cuda or cpu), defaults to auto-detect
        """
        super().__init__()
        self.model_type = model_type
        self.backbone = backbone.lower()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        num_classes = (MODEL_CONFIG["num_classes_chest"] if model_type == "chest" 
                      else MODEL_CONFIG["num_classes_spine"])
        self.num_classes = num_classes
        
        # Load backbone
        self.base_model = self._load_backbone()
        
        # Get feature dimension from backbone
        feature_dim = self._get_feature_dim()
        
        # Custom classification head
        self.head = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )
    
    def _load_backbone(self):
        """Load pretrained backbone model"""
        weights = models.EfficientNet_B3_Weights.IMAGENET1K_V1 if self.backbone == "efficientnet_b3" else "DEFAULT"
        
        if self.backbone == "efficientnet_b0":
            model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        elif self.backbone == "efficientnet_b1":
            model = models.efficientnet_b1(weights=models.EfficientNet_B1_Weights.IMAGENET1K_V1)
        elif self.backbone == "efficientnet_b2":
            model = models.efficientnet_b2(weights=models.EfficientNet_B2_Weights.IMAGENET1K_V1)
        elif self.backbone == "efficientnet_b3":
            model = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.IMAGENET1K_V1)
        elif self.backbone == "densenet121":
            model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        elif self.backbone == "resnet50":
            model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        elif self.backbone == "resnet101":
            model = models.resnet101(weights=models.ResNet101_Weights.IMAGENET1K_V1)
        elif self.backbone == "inceptionv3":
            model = models.inception_v3(weights=models.Inception_V3_Weights.IMAGENET1K_V1)
        elif self.backbone == "mobilenetv2":
            model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        elif self.backbone == "vgg16":
            model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        else:
            model = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.IMAGENET1K_V1)
        
        return model
    
    def _get_feature_dim(self):
        """Get feature dimension from backbone"""
        if "efficientnet" in self.backbone:
            return self.base_model.classifier[1].in_features
        elif "densenet" in self.backbone:
            return self.base_model.classifier.in_features
        elif "resnet" in self.backbone:
            return self.base_model.fc.in_features
        elif "inception" in self.backbone:
            return self.base_model.fc.in_features
        elif "mobilenet" in self.backbone:
            return self.base_model.classifier[1].in_features
        elif "vgg" in self.backbone:
            return self.base_model.classifier[6].in_features
        else:
            return 1280  # Default for EfficientNetB3
    
    def _remove_classification_head(self):
        """Remove the original classification head from backbone"""
        if "efficientnet" in self.backbone:
            self.base_model = nn.Sequential(*list(self.base_model.children())[:-1])
            self.base_model.add_module("avgpool", nn.AdaptiveAvgPool2d(1))
            self.base_model.add_module("flatten", nn.Flatten())
        elif "densenet" in self.backbone:
            self.base_model = nn.Sequential(*list(self.base_model.children())[:-1])
            self.base_model.add_module("relu", nn.ReLU(inplace=True))
            self.base_model.add_module("avgpool", nn.AdaptiveAvgPool2d(1))
            self.base_model.add_module("flatten", nn.Flatten())
        elif "resnet" in self.backbone:
            self.base_model = nn.Sequential(*list(self.base_model.children())[:-1])
            self.base_model.add_module("flatten", nn.Flatten())
        elif "inception" in self.backbone:
            self.base_model = nn.Sequential(*list(self.base_model.children())[:-2])
            self.base_model.add_module("avgpool", nn.AdaptiveAvgPool2d(1))
            self.base_model.add_module("flatten", nn.Flatten())
        elif "mobilenet" in self.backbone:
            self.base_model = nn.Sequential(*list(self.base_model.children())[:-1])
            self.base_model.add_module("avgpool", nn.AdaptiveAvgPool2d(1))
            self.base_model.add_module("flatten", nn.Flatten())
        elif "vgg" in self.backbone:
            self.base_model.classifier = nn.Sequential(*list(self.base_model.classifier.children())[:-3])
            self.base_model = nn.Sequential(
                self.base_model.features,
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                self.base_model.classifier
            )
    
    def freeze_backbone(self):
        """Freeze backbone weights"""
        for param in self.base_model.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self):
        """Unfreeze backbone weights"""
        for param in self.base_model.parameters():
            param.requires_grad = True
    
    def build_model(self):
        """Build the model (remove original head and add custom head)"""
        self._remove_classification_head()
        self.freeze_backbone()
        return self
    
    def forward(self, x):
        """Forward pass"""
        x = self.base_model(x)
        x = self.head(x)
        return x
    
    def compile_model(self, learning_rate=0.0001):
        """Setup optimizer and loss function"""
        self.optimizer = optim.Adam(self.parameters(), lr=learning_rate)
        self.loss_fn = nn.CrossEntropyLoss()
        self.scheduler = ReduceLROnPlateau(self.optimizer, mode='min', factor=0.2, patience=5)
        return self
    
    def get_callbacks(self, model_name="model"):
        """Get training callbacks"""
        early_stopping = EarlyStopping(patience=15, restore_best_weights=True)
        return {"early_stopping": early_stopping}


class ChestXRayModel(XRayDiagnosisModel):
    """Specialized model for Chest X-ray diagnosis"""
    
    def __init__(self, backbone="efficientnet_b3", device=None):
        super().__init__(model_type="chest", backbone=backbone, device=device)


class SpineXRayModel(XRayDiagnosisModel):
    """Specialized model for Spine X-ray diagnosis"""
    
    def __init__(self, backbone="efficientnet_b3", device=None):
        super().__init__(model_type="spine", backbone=backbone, device=device)
