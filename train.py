"""
Optimized COVID X-ray Diagnosis Model Training with PyTorch
Handles binary classification: COVID without Pneumonia vs COVID with Pneumonia
"""

import os
import sys
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from tqdm import tqdm

warnings.filterwarnings('ignore')

# Set random seeds
np.random.seed(42)
torch.manual_seed(42)

from config import CHEST_XRAY_DISEASES, MODEL_CONFIG, PATHS
from preprocessing import XRayPreprocessor
from model import ChestXRayModel

print("=" * 60)
print("Generic X-Ray Diagnosis Model - PyTorch Training")
print("=" * 60)


class CovidXRayDataset(Dataset):
    """PyTorch Dataset for X-ray images (Generic for any disease)"""
    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img = self.images[idx]  # numpy array (H, W, C)
        label = self.labels[idx]
        
        # Convert numpy to PIL Image for torchvision transforms
        if isinstance(img, np.ndarray):
            img = Image.fromarray((img * 255).astype(np.uint8))
        
        if self.transform:
            img = self.transform(img)
        else:
            # Default: convert to tensor
            img = transforms.ToTensor()(img)
        
        return img, torch.LongTensor([label])[0]


class XRayTrainer:
    """Generic Trainer class for X-ray disease classification (Any disease, any number of classes)"""
    
    def __init__(self, disease_classes=None):
        """
        Initialize trainer
        
        Args:
            disease_classes: Dict with label indices as keys and disease names as values
                            If None, uses CHEST_XRAY_DISEASES from config
        """
        self.preprocessor = XRayPreprocessor(target_size=MODEL_CONFIG["input_shape"][:2])
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
        self.disease_classes = disease_classes or CHEST_XRAY_DISEASES
        
    def load_data_from_folders(self):
        """Load images directly from train/test folders"""
        print("\n📂 Loading data from folders...")
        
        train_path = PATHS["train_data"]
        test_path = PATHS["test_data"]
        
        X_train, y_train = self._load_folder_data(train_path, "train")
        X_test, y_test = self._load_folder_data(test_path, "test")
        
        print(f"\n✓ Training data: {X_train.shape}")
        print(f"✓ Testing data: {X_test.shape}")
        
        return X_train, y_train, X_test, y_test
    
    def _load_folder_data(self, folder_path, dataset_type):
        """Load images from disease subfolders"""
        images = []
        labels = []
        
        for label_idx, disease_name in CHEST_XRAY_DISEASES.items():
            disease_path = os.path.join(folder_path, disease_name)
            
            if not os.path.exists(disease_path):
                print(f"⚠️  Warning: {disease_path} not found")
                continue
            
            # Get all image files
            image_files = [f for f in os.listdir(disease_path) 
                         if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
            
            print(f"  Loading {len(image_files)} images from {disease_name}...")
            
            for img_file in image_files:
                try:
                    img_path = os.path.join(disease_path, img_file)
                    img = self.preprocessor.preprocess(img_path, apply_clahe=True)
                    images.append(img)
                    labels.append(label_idx)
                except Exception as e:
                    print(f"    ⚠️  Error loading {img_file}: {e}")
        
        return np.array(images), np.array(labels)
    
    def prepare_data(self, X_train, y_train, X_test, y_test):
        """Prepare data for training"""
        print("\n🔧 Preparing data...")
        
        # Split training data (stratified)
        X_train_split, X_val, y_train_split, y_val = train_test_split(
            X_train, y_train,
            test_size=MODEL_CONFIG["validation_split"],
            random_state=42,
            stratify=y_train
        )
        
        print(f"  Train: {X_train_split.shape}")
        print(f"  Validation: {X_val.shape}")
        print(f"  Test: {X_test.shape}")
        
        return X_train_split, X_val, y_train_split, y_val, X_test, y_test
    
    def build_model(self, backbone="efficientnet_b3"):
        """Build the model"""
        print(f"\n🏗️  Building model with {backbone}...")
        
        model_builder = ChestXRayModel(backbone=backbone, device=self.device)
        self.model = model_builder.build_model()
        self.model.compile_model(learning_rate=MODEL_CONFIG["learning_rate"])
        self.model.to(self.device)
        
        # Count parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"\n✓ Model built successfully")
        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")
        return self.model
    
    def get_augmentation_transforms(self):
        """Get data augmentation transforms (works for any disease)"""
        train_transform = transforms.Compose([
            transforms.RandomRotation(20),
            transforms.RandomAffine(degrees=0, translate=(0.2, 0.2)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                std=[0.229, 0.224, 0.225])
        ])
        
        val_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                std=[0.229, 0.224, 0.225])
        ])
        
        return train_transform, val_transform
    
    def train(self, X_train, X_val, y_train, y_val):
        """Train the model"""
        print("\n🚀 Starting training...")
        
        train_transform, val_transform = self.get_augmentation_transforms()
        
        # Create datasets and dataloaders
        train_dataset = CovidXRayDataset(X_train, y_train, transform=train_transform)
        val_dataset = CovidXRayDataset(X_val, y_val, transform=val_transform)
        
        train_loader = DataLoader(train_dataset, batch_size=MODEL_CONFIG["batch_size"], 
                                 shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=MODEL_CONFIG["batch_size"], 
                               shuffle=False, num_workers=0)
        
        # Training loop
        early_stopping = self.model.get_callbacks()["early_stopping"]
        
        for epoch in range(MODEL_CONFIG["epochs"]):
            # Training phase
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{MODEL_CONFIG['epochs']} [Train]", 
                       leave=False)
            for images, labels in pbar:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                loss = self.model.loss_fn(outputs, labels)
                
                # Backward pass
                self.model.optimizer.zero_grad()
                loss.backward()
                self.model.optimizer.step()
                
                # Statistics
                train_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                train_total += labels.size(0)
                train_correct += (predicted == labels).sum().item()
                
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            train_loss /= len(train_loader)
            train_acc = train_correct / train_total
            
            # Validation phase
            self.model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{MODEL_CONFIG['epochs']} [Val]", 
                           leave=False)
                for images, labels in pbar:
                    images = images.to(self.device)
                    labels = labels.to(self.device)
                    
                    outputs = self.model(images)
                    loss = self.model.loss_fn(outputs, labels)
                    
                    val_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    val_total += labels.size(0)
                    val_correct += (predicted == labels).sum().item()
            
            val_loss /= len(val_loader)
            val_acc = val_correct / val_total
            
            # Store history
            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)
            
            print(f"Epoch {epoch+1}/{MODEL_CONFIG['epochs']} - "
                  f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} - "
                  f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            
            # Learning rate scheduling
            self.model.scheduler.step(val_loss)
            
            # Early stopping
            if early_stopping(val_loss, self.model):
                print(f"Early stopping at epoch {epoch+1}")
                break
        
        print("\n✓ Training completed")
        return self.history
    
    def evaluate(self, X_test, y_test):
        """Evaluate model on test set"""
        print("\n📊 Evaluating model...")
        
        # Use empty transform - just convert to tensor
        val_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                std=[0.229, 0.224, 0.225])
        ])
        
        test_dataset = CovidXRayDataset(X_test, y_test, transform=val_transform)
        test_loader = DataLoader(test_dataset, batch_size=MODEL_CONFIG["batch_size"], 
                                shuffle=False, num_workers=0)
        
        self.model.eval()
        y_true = []
        y_pred = []
        y_pred_proba = []
        test_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(images)
                loss = self.model.loss_fn(outputs, labels)
                
                test_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                y_true.extend(labels.cpu().numpy())
                y_pred.extend(predicted.cpu().numpy())
                
                # Softmax for probabilities
                probs = nn.functional.softmax(outputs, dim=1)
                y_pred_proba.extend(probs.cpu().numpy())
        
        test_loss /= len(test_loader)
        test_acc = correct / total
        
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        y_pred_proba = np.array(y_pred_proba)
        
        print(f"\n  Test Loss: {test_loss:.4f}")
        print(f"  Test Accuracy: {test_acc:.4f}")
        
        # Classification report
        print("\n📋 Classification Report:")
        print(classification_report(y_true, y_pred, 
                                   target_names=list(self.disease_classes.values())))
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        # ROC-AUC for binary classification
        if MODEL_CONFIG["num_classes_chest"] == 2:
            roc_auc = roc_auc_score(y_true, y_pred_proba[:, 1])
            print(f"\n  ROC-AUC Score: {roc_auc:.4f}")
        
        return test_acc, cm, y_true, y_pred, y_pred_proba
    
    def plot_results(self, cm, y_true, y_pred):
        """Plot training and evaluation results"""
        print("\n📈 Plotting results...")
        
        # Plot 1: Training history
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        axes[0].plot(self.history['train_acc'], label='Train Accuracy', linewidth=2)
        axes[0].plot(self.history['val_acc'], label='Val Accuracy', linewidth=2)
        axes[0].set_title('Model Accuracy', fontsize=12, fontweight='bold')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        axes[1].plot(self.history['train_loss'], label='Train Loss', linewidth=2)
        axes[1].plot(self.history['val_loss'], label='Val Loss', linewidth=2)
        axes[1].set_title('Model Loss', fontsize=12, fontweight='bold')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=150, bbox_inches='tight')
        print("  ✓ Saved: training_history.png")
        plt.close()
        
        # Plot 2: Confusion Matrix
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=list(self.disease_classes.values()),
                   yticklabels=list(self.disease_classes.values()),
                   cbar_kws={'label': 'Count'})
        plt.title('Confusion Matrix', fontsize=12, fontweight='bold')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
        print("  ✓ Saved: confusion_matrix.png")
        plt.close()
    
    def save_model(self):
        """Save the model"""
        print(f"\n💾 Saving model...")
        os.makedirs(PATHS["model_dir"], exist_ok=True)
        model_path = PATHS["model_dir"] + "/covid_xray_model.pt"
        torch.save(self.model.state_dict(), model_path)
        print(f"  ✓ Model saved to: {model_path}")


def main():
    """Main training function - supports any X-ray disease dataset"""
    
    # Create trainer (auto-detects disease classes from config)
    trainer = XRayTrainer()
    
    # Load data
    X_train, y_train, X_test, y_test = trainer.load_data_from_folders()
    
    # Prepare data
    X_train_split, X_val, y_train_split, y_val, X_test, y_test = trainer.prepare_data(
        X_train, y_train, X_test, y_test
    )
    
    # Build model (EfficientNetB3 for best accuracy)
    trainer.build_model(backbone="efficientnet_b3")
    
    # Train
    trainer.train(X_train_split, X_val, y_train_split, y_val)
    
    # Evaluate
    test_acc, cm, y_true, y_pred, y_pred_proba = trainer.evaluate(X_test, y_test)
    
    # Plot results
    trainer.plot_results(cm, y_true, y_pred)
    
    # Save model
    trainer.save_model()
    
    print("\n" + "=" * 60)
    print(f"✅ Training completed! Final Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"   Diseases: {list(trainer.disease_classes.values())}")
    print("=" * 60)


if __name__ == "__main__":
    os.makedirs(PATHS["model_dir"], exist_ok=True)
    main()
    main()
    main()
