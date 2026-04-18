import cv2
import numpy as np
from PIL import Image
import os

class XRayPreprocessor:
    """Preprocess X-ray images for the ML model"""
    
    def __init__(self, target_size=(224, 224)):
        self.target_size = target_size
    
    def load_image(self, image_path):
        """Load image from file path"""
        if isinstance(image_path, str):
            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError(f"Could not load image from {image_path}")
        else:
            image = image_path
        return image
    
    def resize_image(self, image):
        """Resize image to target size"""
        resized = cv2.resize(image, self.target_size, interpolation=cv2.INTER_AREA)
        return resized
    
    def normalize_image(self, image):
        """Normalize image to 0-1 range"""
        if image.dtype == np.uint8:
            normalized = image.astype(np.float32) / 255.0
        else:
            normalized = image.astype(np.float32)
        return normalized
    
    def apply_clahe(self, image):
        """Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)"""
        if image.dtype == np.float32 and image.max() <= 1.0:
            uint_image = (image * 255).astype(np.uint8)
        else:
            uint_image = image.astype(np.uint8)
        
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(uint_image)
        return enhanced.astype(np.float32) / 255.0
    
    def imagenet_normalize(self, image):
        """Apply ImageNet normalization (same as training)"""
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image = (image - mean) / std
        return image
    
    def preprocess(self, image_path, apply_clahe=True):
        """Complete preprocessing pipeline"""
        image = self.load_image(image_path)
        image = self.resize_image(image)
        
        if apply_clahe:
            image = self.apply_clahe(image)
        else:
            image = self.normalize_image(image)
        
        # Convert to 3 channels (RGB equivalent for grayscale)
        image = np.stack([image] * 3, axis=-1)
        
        # Apply ImageNet normalization (same as training)
        image = self.imagenet_normalize(image)
        
        return image
    
    def batch_preprocess(self, image_paths, apply_clahe=True):
        """Preprocess multiple images"""
        images = []
        for img_path in image_paths:
            img = self.preprocess(img_path, apply_clahe)
            images.append(img)
        return np.array(images)
