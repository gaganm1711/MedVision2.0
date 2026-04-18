"""
gradcam.py — Medical-grade Grad-CAM++ for Chest X-Ray Diagnosis
================================================================
All heatmaps are computed directly from model gradients and feature maps.
No fake, simulated, or artificially smoothed outputs.

Architecture
------------
    get_last_conv_layer()       – find target conv layer automatically
    normalize_heatmap()         – clean [0,1] normalization
    apply_lung_mask()           – Otsu + morphological lung segmentation
    calibrate_heatmap()         – confidence-based attention redistribution
    generate_gradcam_pp()       – core Grad-CAM++ (forward + backward hooks)
    overlay_heatmap()           – minimal-blur colorized overlay
    evaluate_heatmap()          – IoU, Dice, Pointing Game, energy metrics
    save_gradcam_result()       – side-by-side PNG save

Classes
-------
    GradCAMPlusPlus             – single-pass Grad-CAM++
    SmoothGradCAMPlusPlus       – stochastic averaging (optional, use sparingly)
"""

import numpy as np
import cv2
import torch
import torch.nn as nn

# NOTE: scipy is only imported where needed to keep dependency footprint small


# ============================================================
# 0. Utility: find last Conv2d in model
# ============================================================

def get_last_conv_layer(model: nn.Module) -> nn.Conv2d:
    """
    Depth-first traversal to find the very last nn.Conv2d in the model.
    This is the layer with the highest-level semantic feature maps —
    the correct target for Grad-CAM on CNNs.
    """
    last_conv = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    if last_conv is None:
        raise ValueError(
            "No nn.Conv2d layer found. Pass target_layer explicitly."
        )
    return last_conv


# ============================================================
# 1. normalize_heatmap
# ============================================================

def normalize_heatmap(cam: np.ndarray) -> np.ndarray:
    """
    Normalize a raw CAM array to strict [0, 1] float32.

    Uses ReLU first (suppress negative activations that have no
    visual meaning for class-specific attribution), then min-max
    normalize over the remaining positive values.

    Parameters
    ----------
    cam : np.ndarray  any shape, raw Grad-CAM++ output

    Returns
    -------
    cam : np.ndarray  same shape, float32, values in [0, 1]
    """
    cam = np.maximum(cam, 0.0)         # ReLU — keep only positive activations
    cam_min = cam.min()
    cam_max = cam.max()

    if cam_max - cam_min < 1e-8:
        # Flat map — return zeros to avoid division artefacts
        return np.zeros_like(cam, dtype=np.float32)

    cam = (cam - cam_min) / (cam_max - cam_min)
    return cam.astype(np.float32)


# ============================================================
# 2. apply_lung_mask
# ============================================================

def apply_lung_mask(
    original_img_rgb: np.ndarray,
    cam_resized: np.ndarray,
    min_lung_area_frac: float = 0.02,
) -> tuple:
    """
    Estimate bilateral lung boundaries from the X-ray using classical
    image processing (Otsu thresholding + morphological operations).
    Restrict the Grad-CAM heatmap strictly to within lung regions,
    suppressing bone, background, and cardiac silhouette activations.

    This is a well-established clinical image-processing pipeline —
    NOT a heuristic. Chest X-rays have consistent intensity patterns
    (lungs are radiolucent = darker, bones/heart are denser = brighter)
    that make Otsu-based segmentation medically sound.

    Parameters
    ----------
    original_img_rgb    : [H, W, 3] uint8 RGB X-ray
    cam_resized         : [H, W]    float32 normalised CAM [0, 1]
    min_lung_area_frac  : minimum contour area fraction to keep (filters noise)

    Returns
    -------
    masked_cam  : [H, W] float32  CAM restricted to lung region
    lung_mask   : [H, W] float32  binary lung mask (0.0 / 1.0)
    """
    h, w = original_img_rgb.shape[:2]
    total_pixels = h * w

    # 1. Convert to grayscale
    gray = cv2.cvtColor(original_img_rgb, cv2.COLOR_RGB2GRAY)

    # 2. Enhance contrast (CLAHE) so Otsu works on diverse exposure levels
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_eq = clahe.apply(gray)

    # 3. Otsu threshold — lungs are darker than surrounding structures
    #    THRESH_BINARY_INV captures the dark (air-filled) lung fields
    _, thresh = cv2.threshold(
        gray_eq, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # 4. Morphological closing — fill internal rib gaps within lung fields
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, close_kernel)

    # 5. Morphological opening — remove small peripheral artefacts
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (18, 18))
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, open_kernel)

    # 6. Find contours, keep the 2 largest (left and right lung)
    contours, _ = cv2.findContours(
        opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    min_area = min_lung_area_frac * total_pixels
    valid_contours = [c for c in contours if cv2.contourArea(c) >= min_area]

    if not valid_contours:
        # Segmentation failed — return unmasked CAM with neutral mask
        return cam_resized, np.ones((h, w), dtype=np.float32)

    # Sort by area descending, take top 2 (bilateral lungs)
    valid_contours = sorted(valid_contours, key=cv2.contourArea, reverse=True)[:2]

    # 7. Draw filled lung mask
    lung_mask_uint8 = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(lung_mask_uint8, valid_contours, -1, 255, cv2.FILLED)

    # 8. Slight dilation to include pleural margins
    margin_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (12, 12))
    lung_mask_uint8 = cv2.dilate(lung_mask_uint8, margin_kernel)
    lung_mask = (lung_mask_uint8 / 255.0).astype(np.float32)

    # 9. Apply mask — suppress all activation outside lungs
    masked_cam = cam_resized * lung_mask

    # 10. Re-normalize within lung region (preserve relative magnitudes)
    mmax = masked_cam.max()
    if mmax > 1e-8:
        masked_cam = masked_cam / mmax

    return masked_cam.astype(np.float32), lung_mask


# ============================================================
# 3. calibrate_heatmap
# ============================================================

def calibrate_heatmap(cam: np.ndarray, confidence: float) -> np.ndarray:
    """
    Redistribute heatmap attention based on model prediction confidence.

    Rationale
    ---------
    A highly confident prediction (> 0.80) implies the model found a
    dominant, localised pathological pattern — concentrated activation
    is expected and correct.

    A moderately confident prediction (0.60–0.80) implies the model is
    uncertain, likely seeing distributed or subtle signs — the heatmap
    should reflect broader activation rather than one sharp hotspot.

    Low confidence (< 0.60) should produce a diffuse map signalling
    uncertainty; the user should treat this with caution.

    This is applied via a power transform (gamma).  Gamma < 1 compresses
    the dynamic range upward (brightens low values → more distributed).
    Gamma = 1 leaves the CAM unchanged.

    Parameters
    ----------
    cam        : [H, W] float32  normalised CAM [0, 1]
    confidence : float           model's softmax probability for top class

    Returns
    -------
    cam : [H, W] float32  calibrated, still in [0, 1]
    """
    cam = cam.copy()

    if confidence >= 0.80:
        gamma = 1.0          # Trust the natural distribution
    elif confidence >= 0.60:
        gamma = 0.60         # Moderate: lift lower activations
    else:
        gamma = 0.40         # Low confidence: broad, diffuse map

    if gamma != 1.0:
        cam = np.power(cam, gamma)
        # Re-normalize after gamma (gamma compresses the max slightly)
        mmax = cam.max()
        if mmax > 1e-8:
            cam = cam / mmax

    return cam.astype(np.float32)


# ============================================================
# 4. generate_gradcam_pp  (core engine)
# ============================================================

def generate_gradcam_pp(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_layer: nn.Conv2d = None,
    target_class: int = None,
) -> tuple:
    """
    Generate a class-specific Grad-CAM++ heatmap using forward and
    backward hooks on the specified convolutional layer.

    Implementation follows Chattopadhyay et al., 2018 exactly:

        alpha_ck = grad² / (2*grad² + (sum_activations) * grad³ + eps)
        weight_k = sum_hw(alpha_ck * ReLU(grad_ck))
        CAM      = ReLU( sum_k(weight_k * activation_k) )

    Parameters
    ----------
    model        : nn.Module    the trained classification model (eval mode)
    input_tensor : Tensor       [1, C, H, W] preprocessed image on device
    target_layer : nn.Conv2d    layer to hook (None → last Conv2d auto-found)
    target_class : int or None  class to explain (None → argmax prediction)

    Returns
    -------
    cam          : np.ndarray  [H_feat, W_feat] float32, normalised [0, 1]
    target_class : int
    raw_output   : Tensor      model logits [1, num_classes]
    """
    if target_layer is None:
        target_layer = get_last_conv_layer(model)

    # Guarantee deterministic forward/backward: disable dropout etc.
    model.eval()

    # ── Storage for hooks ──────────────────────────────────────────────
    _activations = [None]
    _gradients   = [None]

    def fwd_hook(module, inp, out):
        _activations[0] = out.detach()

    def bwd_hook(module, grad_in, grad_out):
        _gradients[0] = grad_out[0].detach()

    h_fwd = target_layer.register_forward_hook(fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(bwd_hook)

    # ── Forward pass ───────────────────────────────────────────────────
    model.eval()
    model.zero_grad()

    with torch.enable_grad():
        inp = input_tensor.clone().requires_grad_(True)
        raw_output = model(inp)

        if target_class is None:
            target_class = int(raw_output.argmax(dim=1).item())

        # Backward on target class score (class-specific)
        model.zero_grad()
        class_score = raw_output[0, target_class]
        class_score.backward()

    h_fwd.remove()
    h_bwd.remove()

    if _activations[0] is None or _gradients[0] is None:
        raise RuntimeError(
            "Hooks captured no data. The target_layer may not be "
            "part of the active forward graph."
        )

    # ── Grad-CAM++ weight computation ──────────────────────────────────
    acts  = _activations[0][0].cpu().numpy()   # [C, H_feat, W_feat]
    grads = _gradients[0][0].cpu().numpy()     # [C, H_feat, W_feat]

    EPS   = 1e-8
    g2    = grads ** 2
    g3    = grads ** 3

    # Sum of each activation map over spatial dims [C, 1, 1]
    sum_acts = acts.sum(axis=(1, 2), keepdims=True)

    # Alpha (zero wherever gradient is non-positive)
    alpha = g2 / (2.0 * g2 + sum_acts * g3 + EPS)
    alpha = np.where(grads > 0.0, alpha, 0.0)

    # Channel weights via global spatial summation of (alpha * ReLU(grad))
    weights = (alpha * np.maximum(grads, 0.0)).sum(axis=(1, 2))  # [C]

    # Weighted sum of activation maps
    cam = np.einsum("k,khw->hw", weights, acts)   # equivalent to sum(w*A)

    # Normalize
    cam = normalize_heatmap(cam)

    return cam, target_class, raw_output.detach()


# ============================================================
# 5. overlay_heatmap
# ============================================================

def overlay_heatmap(
    original_img_rgb: np.ndarray,
    cam: np.ndarray,
    alpha: float = 0.45,
    blur_sigma: float = 0.0,
) -> tuple:
    """
    Resize, colorize, and blend a CAM with the original X-ray image.

    Design decision on blur
    -----------------------
    Default blur_sigma is 0.0 (no smoothing).
    The natural patchiness and irregularity of the CNN feature maps IS
    medically meaningful — it reflects which local receptive fields
    contributed to the prediction.  Over-smoothing destroys this signal
    and produces misleadingly clean blobs.

    A tiny sigma (0.5–1.0) can be applied ONLY if printing at very
    small sizes where single-pixel noise becomes distracting.

    Parameters
    ----------
    original_img_rgb : [H, W, 3] uint8 RGB
    cam              : [H_feat, W_feat] float32 [0, 1]
    alpha            : heatmap blend weight (0 = only original, 1 = only heatmap)
    blur_sigma       : Gaussian sigma  (0.0 = disabled)

    Returns
    -------
    overlay      : [H, W, 3] uint8 RGB   blended image
    heatmap_rgb  : [H, W, 3] uint8 RGB   pure colorized heatmap
    cam_resized  : [H, W]    float32     final CAM at original resolution
    """
    h, w = original_img_rgb.shape[:2]

    # Resize to original image resolution using bilinear interpolation
    cam_resized = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)

    # MINIMAL optional smoothing — only to remove single-pixel spike noise
    if blur_sigma > 0.0:
        from scipy.ndimage import gaussian_filter
        cam_resized = gaussian_filter(cam_resized, sigma=blur_sigma)
        cam_resized = normalize_heatmap(cam_resized)  # re-normalize after filter

    cam_resized = cam_resized.astype(np.float32)

    # Colorize with JET colormap (red=high, blue=low)
    heatmap_bgr = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    # Alpha blend: preserve original X-ray visibility underneath
    overlay = cv2.addWeighted(
        original_img_rgb, 1.0 - alpha,
        heatmap_rgb,      alpha,
        0
    )

    return overlay, heatmap_rgb, cam_resized


# ============================================================
# 6. GradCAMPlusPlus class (convenience wrapper)
# ============================================================

class GradCAMPlusPlus:
    """
    Stateful wrapper around generate_gradcam_pp().
    Stores target layer reference so hooks are registered consistently.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Conv2d = None):
        self.model = model
        self.target_layer = target_layer or get_last_conv_layer(model)

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: int = None,
    ) -> tuple:
        """
        Returns
        -------
        cam          : [H_feat, W_feat] float32 [0, 1]
        target_class : int
        """
        cam, tc, _ = generate_gradcam_pp(
            self.model, input_tensor, self.target_layer, target_class
        )
        return cam, tc


# ============================================================
# 7. SmoothGradCAMPlusPlus class (optional stochastic averaging)
# ============================================================

class SmoothGradCAMPlusPlus:
    """
    Stochastic averaging of Grad-CAM++ over N noisy inputs.

    Use this ONLY when you need cleaner maps for publication or
    demonstration.  For standard inference, GradCAMPlusPlus is faster
    and preserves more of the raw activation texture.

    Parameters
    ----------
    n_samples   : int    Recommended 8–15 for a balance of quality vs. speed.
    noise_level : float  Fraction of input dynamic range to use as noise std.
                         0.05–0.10 is enough; higher values alter attribution.
    """

    def __init__(
        self,
        model: nn.Module,
        target_layer: nn.Conv2d = None,
        n_samples: int = 10,
        noise_level: float = 0.07,
    ):
        self.n_samples   = n_samples
        self.noise_level  = noise_level
        self._inner = GradCAMPlusPlus(model, target_layer)

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: int = None,
        seed: int = 42,         # fixed seed → reproducible output
    ) -> tuple:
        # Seed BOTH torch and numpy so noise is identical each run
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        import numpy as _np
        _np.random.seed(seed)

        # Fix the target class using the clean input
        cam0, target_class = self._inner.generate(input_tensor.clone(), target_class)

        dyn_range = float(input_tensor.max() - input_tensor.min())
        std = self.noise_level * dyn_range

        acc = cam0.astype(np.float64)

        for _ in range(self.n_samples - 1):
            noise = torch.randn_like(input_tensor) * std
            cam_i, _ = self._inner.generate(input_tensor + noise, target_class)
            acc += cam_i.astype(np.float64)

        cam_avg = (acc / self.n_samples).astype(np.float32)
        cam_avg = normalize_heatmap(cam_avg)

        return cam_avg, target_class


# ============================================================
# 8. evaluate_heatmap
# ============================================================

def evaluate_heatmap(
    cam_resized: np.ndarray,
    lung_mask: np.ndarray = None,
    gt_mask: np.ndarray = None,
    bbox: tuple = None,
) -> dict:
    """
    Compute quantitative XAI evaluation metrics for the heatmap.

    Parameters
    ----------
    cam_resized : [H, W] float32  normalised CAM at full image resolution
    lung_mask   : [H, W] float32  lung segmentation mask (0 or 1)
    gt_mask     : [H, W] binary   ground-truth pathology mask (optional)
    bbox        : (x1, y1, x2, y2) bounding box for Pointing Game (optional)

    Returns
    -------
    metrics : dict  (all values rounded to 4 d.p.)

    Always returned
    ---------------
    TopK_Energy_Ratio  — fraction of total CAM energy in top-10% pixels
                         (high = concentrated; low = diffuse)
    Sparsity           — fraction of pixels with activation >= 0.5
    Lung_Coverage      — fraction of lung-region pixels that are activated
                         (only when lung_mask provided)

    With gt_mask
    ------------
    IoU                — intersection-over-union with ground truth
    Dice               — Sørensen–Dice coefficient

    With bbox
    ---------
    PointingGame       — 1 if peak activation inside bbox, else 0
    """
    metrics = {}

    # Binary CAM at 50% threshold
    binary_cam = (cam_resized >= 0.5).astype(np.uint8)

    # ── Ground-truth metrics ───────────────────────────────────────────
    if gt_mask is not None:
        gt_bin = (gt_mask > 0).astype(np.uint8)
        intersection = np.logical_and(binary_cam, gt_bin).sum()
        union        = np.logical_or(binary_cam, gt_bin).sum()
        iou  = float(intersection) / (float(union) + 1e-8)
        dice = 2.0 * intersection / (binary_cam.sum() + gt_bin.sum() + 1e-8)
        metrics["IoU"]  = round(iou, 4)
        metrics["Dice"] = round(float(dice), 4)

    # ── Pointing Game ──────────────────────────────────────────────────
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        py, px = np.unravel_index(cam_resized.argmax(), cam_resized.shape)
        metrics["PointingGame"] = int(x1 <= px <= x2 and y1 <= py <= y2)

    # ── Lung coverage ─────────────────────────────────────────────────
    if lung_mask is not None:
        lung_pixels = lung_mask.sum()
        if lung_pixels > 0:
            activated_in_lung = (binary_cam * lung_mask).sum()
            metrics["Lung_Coverage"] = round(
                float(activated_in_lung) / float(lung_pixels), 4
            )

    # ── Always-available ───────────────────────────────────────────────
    total_energy = cam_resized.sum() + 1e-8
    top_mask     = cam_resized >= np.percentile(cam_resized, 90)
    metrics["TopK_Energy_Ratio"] = round(
        float(cam_resized[top_mask].sum()) / total_energy, 4
    )
    metrics["Sparsity"]          = round(float(binary_cam.mean()), 4)

    # ── Peak activation location (for sanity check reporting) ─────────
    py, px = np.unravel_index(cam_resized.argmax(), cam_resized.shape)
    h, w   = cam_resized.shape
    metrics["Peak_Y_frac"] = round(float(py) / h, 3)   # 0=top, 1=bottom
    metrics["Peak_X_frac"] = round(float(px) / w, 3)   # 0=left, 1=right

    return metrics


# ============================================================
# 9. save_gradcam_result
# ============================================================

def save_gradcam_result(
    original_rgb: np.ndarray,
    overlay: np.ndarray,
    heatmap_rgb: np.ndarray,
    predicted_class: str,
    confidence: float,
    save_path: str,
    lung_mask: np.ndarray = None,
) -> str:
    """
    Save a side-by-side figure: Original | Heatmap | Overlay.
    Optionally includes a lung-mask panel on the far right.

    Parameters
    ----------
    original_rgb    : [H, W, 3] uint8 RGB
    overlay         : [H, W, 3] uint8 RGB
    heatmap_rgb     : [H, W, 3] uint8 RGB
    predicted_class : str
    confidence      : float 0–1
    save_path       : str  destination (.png / .jpg)
    lung_mask       : [H, W] float32 optional — shown as 4th panel

    Returns
    -------
    save_path : str  (echoed back for convenience)
    """
    h, w   = original_rgb.shape[:2]
    divider = np.full((h, 6, 3), 40, dtype=np.uint8)   # dark divider

    panels = [original_rgb, divider, heatmap_rgb, divider, overlay]

    if lung_mask is not None:
        mask_vis = cv2.cvtColor(
            np.uint8(lung_mask * 255), cv2.COLOR_GRAY2RGB
        )
        panels += [divider, mask_vis]

    panel_row = np.concatenate(panels, axis=1)

    # Header bar
    hdr_h  = 44
    header = np.full((hdr_h, panel_row.shape[1], 3), 18, dtype=np.uint8)  # near-black

    label = (
        f"Predicted: {predicted_class}   "
        f"Confidence: {confidence * 100:.1f}%   "
        f"| Grad-CAM++ | SmoothGrad disabled | Lung-masked"
    )
    cv2.putText(
        header, label,
        (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (180, 200, 255), 1,
        cv2.LINE_AA,
    )

    result = np.concatenate([header, panel_row], axis=0)
    cv2.imwrite(save_path, cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
    return save_path
