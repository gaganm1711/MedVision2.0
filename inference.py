"""
inference.py — X-Ray Diagnosis Inference Engine (Medical-grade Grad-CAM++ Edition)
====================================================================================
Loads a trained ChestXRayModel / SpineXRayModel and exposes:

    predict()           – class probabilities
    generate_gradcam()  – full pipeline:
                            1. generate_gradcam_pp()  (true gradient hooks)
                            2. apply_lung_mask()       (Otsu segmentation)
                            3. calibrate_heatmap()     (confidence-aware)
                            4. overlay_heatmap()       (minimal/no blur)
                            5. evaluate_heatmap()      (IoU, Dice, energy…)
"""

import os
import numpy as np
import cv2
import torch
import torch.nn as nn

from preprocessing import XRayPreprocessor
from config import CHEST_XRAY_DISEASES, SPINE_XRAY_DISEASES, CONFIDENCE_THRESHOLD
from model import ChestXRayModel, SpineXRayModel
from gradcam import (
    get_last_conv_layer,
    normalize_heatmap,
    apply_lung_mask,
    calibrate_heatmap,
    generate_gradcam_pp,
    overlay_heatmap,
    evaluate_heatmap,
    save_gradcam_result,
    GradCAMPlusPlus,
    SmoothGradCAMPlusPlus,
)


class XRayDiagnosisInference:
    """Inference engine for X-ray diagnosis with medical-grade Grad-CAM++."""

    def __init__(
        self,
        model_path: str,
        xray_type: str = "chest",
        backbone: str = "efficientnet_b3",
    ):
        """
        Parameters
        ----------
        model_path : str   Path to trained .pt state-dict file.
        xray_type  : str   "chest" or "spine".
        backbone   : str   Architecture name (must match trained weights).
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")

        self.device        = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.xray_type     = xray_type
        self.preprocessor  = XRayPreprocessor()
        self.disease_labels = (
            CHEST_XRAY_DISEASES if xray_type == "chest" else SPINE_XRAY_DISEASES
        )

        # Build & load model
        ModelCls = ChestXRayModel if xray_type == "chest" else SpineXRayModel
        self.model = ModelCls(backbone=backbone, device=self.device)
        self.model.build_model()
        self.model.load_state_dict(
            torch.load(model_path, map_location=self.device)
        )
        self.model.to(self.device)
        self.model.eval()

        # Cache the last conv layer so hooks are stable across calls
        self._last_conv = get_last_conv_layer(self.model)
        print(f"[GradCAM] Target layer: {type(self._last_conv).__name__} "
              f"(out_channels={self._last_conv.out_channels})")

    # ──────────────────────────────────────────────────────────────────
    # Internal helpers
    # ──────────────────────────────────────────────────────────────────

    def _preprocess_to_tensor(self, image_path: str) -> torch.Tensor:
        """Preprocess image file → [1, C, H, W] tensor on device."""
        image = self.preprocessor.preprocess(image_path)    # [H, W, C]
        image = np.expand_dims(image, 0)                    # [1, H, W, C]
        image = np.transpose(image, (0, 3, 1, 2))           # [1, C, H, W]
        return torch.FloatTensor(image).to(self.device)

    def _load_original_rgb(self, image_path: str) -> np.ndarray:
        """Load image file as uint8 RGB."""
        img_bgr = cv2.imread(image_path)
        if img_bgr is None:
            raise ValueError(f"Cannot read image: {image_path}")
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # ──────────────────────────────────────────────────────────────────
    # Public: Prediction
    # ──────────────────────────────────────────────────────────────────

    def predict(
        self,
        image_path: str,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
    ) -> dict:
        """
        Predict disease probabilities from an X-ray image.

        Returns
        -------
        dict:
            primary_diagnosis    : str
            primary_confidence   : float  (0–1)
            all_predictions      : list of { disease, confidence, percentage }
            xray_type            : str
        """
        tensor = self._preprocess_to_tensor(image_path)

        with torch.no_grad():
            output = self.model(tensor)
            probs  = nn.functional.softmax(output, dim=1)[0].cpu().numpy()

        results = [
            {
                "disease":    self.disease_labels[i],
                "confidence": float(p),
                "percentage": float(p * 100),
            }
            for i, p in enumerate(probs)
            if p >= confidence_threshold
        ]
        results.sort(key=lambda x: x["confidence"], reverse=True)

        return {
            "primary_diagnosis":  self.disease_labels[int(np.argmax(probs))],
            "primary_confidence": float(np.max(probs)),
            "all_predictions":    results,
            "xray_type":          self.xray_type,
        }

    # ──────────────────────────────────────────────────────────────────
    # Public: Grad-CAM++ full pipeline
    # ──────────────────────────────────────────────────────────────────

    def generate_gradcam(
        self,
        image_path: str,
        target_class: int = None,
        use_smooth: bool = False,        # False = single-pass Grad-CAM++ (preferred)
        n_samples: int = 10,             # only used when use_smooth=True
        noise_level: float = 0.07,       # keep low to avoid attribution drift
        alpha: float = 0.45,             # heatmap blend weight
        apply_mask: bool = True,         # restrict to lung region
        gt_mask: np.ndarray = None,      # optional ground-truth for IoU/Dice
        bbox: tuple = None,              # optional for Pointing Game
        save_path: str = None,           # save side-by-side PNG if provided
    ) -> dict:
        """
        Full medical-grade Grad-CAM++ pipeline.

        Pipeline
        --------
        1.  generate_gradcam_pp()  — true gradient hooks, class-specific CAM
        2.  apply_lung_mask()      — Otsu segmentation, suppress non-lung regions
        3.  calibrate_heatmap()    — redistribute attention by prediction confidence
        4.  overlay_heatmap()      — colorize + blend with NO blur by default
        5.  evaluate_heatmap()     — quantitative XAI metrics

        Parameters
        ----------
        image_path   : str    path to the X-ray image file
        target_class : int    class to explain (None → model's top prediction)
        use_smooth   : bool   True = SmoothGrad-CAM++ (slower, less noisy)
                              False = single-pass Grad-CAM++ (recommended for medical)
        n_samples    : int    SmoothGrad sample count (ignored when use_smooth=False)
        noise_level  : float  SmoothGrad noise fraction (ignored when use_smooth=False)
        alpha        : float  heatmap opacity over the original image (0–1)
        apply_mask   : bool   apply Otsu lung segmentation mask
        gt_mask      : ndarray  [H, W] binary ground-truth mask (optional)
        bbox         : tuple    (x1, y1, x2, y2) for Pointing Game metric (optional)
        save_path    : str    if given, save side-by-side PNG to this path

        Returns
        -------
        dict:
            overlay_rgb     : [H, W, 3] uint8   blended heatmap + X-ray
            heatmap_rgb     : [H, W, 3] uint8   pure colorized heatmap
            cam             : [H, W]    float32  final CAM at full resolution
            original_rgb    : [H, W, 3] uint8   untouched original image
            lung_mask       : [H, W]    float32  lung segmentation mask
            target_class    : int
            predicted_label : str
            confidence      : float     model confidence for predicted class
            metrics         : dict      quantitative XAI metrics
        """
        tensor       = self._preprocess_to_tensor(image_path)
        original_rgb = self._load_original_rgb(image_path)

        # ── Step 1: Grad-CAM++ ─────────────────────────────────────────
        if use_smooth:
            gen = SmoothGradCAMPlusPlus(
                self.model,
                target_layer=self._last_conv,
                n_samples=n_samples,
                noise_level=noise_level,
            )
            cam, target_class = gen.generate(tensor.clone(), target_class)
            # Get model output for confidence (rerun without grad)
            with torch.no_grad():
                logits = self.model(tensor)
        else:
            cam, target_class, logits = generate_gradcam_pp(
                self.model,
                tensor.clone(),
                target_layer=self._last_conv,
                target_class=target_class,
            )

        # Softmax → confidence
        probs      = nn.functional.softmax(logits, dim=1)[0].cpu().numpy()
        confidence = float(probs[target_class])

        # ── Step 2: Lung mask ──────────────────────────────────────────
        # Resize CAM to image resolution first, then apply mask
        h, w = original_rgb.shape[:2]
        cam_full = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)
        cam_full = normalize_heatmap(cam_full)

        if apply_mask:
            cam_full, lung_mask = apply_lung_mask(original_rgb, cam_full)
        else:
            lung_mask = np.ones((h, w), dtype=np.float32)

        # ── Step 3: Confidence calibration ────────────────────────────
        cam_full = calibrate_heatmap(cam_full, confidence)

        # ── Step 4: Overlay (no blur — preserve natural activation) ───
        overlay, heatmap_rgb, cam_final = overlay_heatmap(
            original_rgb,
            cam_full,
            alpha=alpha,
            blur_sigma=0.0,     # No smoothing — preserve realistic texture
        )

        # ── Step 5: Evaluation metrics ─────────────────────────────────
        metrics = evaluate_heatmap(
            cam_final,
            lung_mask=lung_mask,
            gt_mask=gt_mask,
            bbox=bbox,
        )

        predicted_label = self.disease_labels[target_class]

        # ── Optional: save side-by-side figure ────────────────────────
        if save_path:
            save_gradcam_result(
                original_rgb, overlay, heatmap_rgb,
                predicted_label, confidence, save_path,
                lung_mask=lung_mask,
            )

        return {
            "overlay_rgb":     overlay,
            "heatmap_rgb":     heatmap_rgb,
            "cam":             cam_final,
            "original_rgb":    original_rgb,
            "lung_mask":       lung_mask,
            "target_class":    target_class,
            "predicted_label": predicted_label,
            "confidence":      confidence,
            "metrics":         metrics,
        }

    # ──────────────────────────────────────────────────────────────────
    # Batch
    # ──────────────────────────────────────────────────────────────────

    def batch_predict(
        self,
        image_paths: list,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
    ) -> list:
        """Predict diseases for a list of image paths."""
        return [self.predict(p, confidence_threshold) for p in image_paths]

    def predict_from_array(
        self,
        image_array: np.ndarray,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
    ) -> dict:
        """Predict from a raw numpy [H, W] grayscale array."""
        image_resized   = self.preprocessor.resize_image(image_array)
        image_normalized = self.preprocessor.normalize_image(image_resized)
        image_rgb       = np.stack([image_normalized] * 3, axis=-1)
        batch           = np.transpose(np.expand_dims(image_rgb, 0), (0, 3, 1, 2))
        tensor          = torch.FloatTensor(batch).to(self.device)

        with torch.no_grad():
            output = self.model(tensor)
            probs  = nn.functional.softmax(output, dim=1)[0].cpu().numpy()

        results = [
            {
                "disease":    self.disease_labels[i],
                "confidence": float(p),
                "percentage": float(p * 100),
            }
            for i, p in enumerate(probs)
            if p >= confidence_threshold
        ]
        results.sort(key=lambda x: x["confidence"], reverse=True)

        return {
            "primary_diagnosis":  self.disease_labels[int(np.argmax(probs))],
            "primary_confidence": float(np.max(probs)),
            "all_predictions":    results,
            "xray_type":          self.xray_type,
        }
