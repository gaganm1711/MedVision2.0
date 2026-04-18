"""Flask Web Application for X-ray Diagnosis — Grad-CAM++ Edition"""

from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import os
import cv2
import numpy as np
from werkzeug.utils import secure_filename
from inference import XRayDiagnosisInference
from config import PATHS
import base64

app = Flask(__name__)
CORS(app)

# ── Configuration ───────────────────────────────────────────────
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png', 'gif', 'bmp', 'tiff'}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER']       = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH']  = 50 * 1024 * 1024   # 50 MB

# ── Model loading ───────────────────────────────────────────────
chest_inference = None

try:
    if os.path.exists(PATHS["chest_model"]):
        chest_inference = XRayDiagnosisInference(
            PATHS["chest_model"], xray_type="chest"
        )
        print("[OK] Chest model loaded successfully")
    else:
        print("[Warning] Chest model not found - please train model first")
except Exception as e:
    print(f"[ERROR] Could not load chest model - {e}")


# ── Helpers ─────────────────────────────────────────────────────
def allowed_file(filename: str) -> bool:
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def ndarray_to_base64_jpg(rgb_array: np.ndarray) -> str:
    """Encode a uint8 RGB numpy array as a base64 JPEG string."""
    bgr = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
    _, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return base64.b64encode(buf).decode("utf-8")


def file_to_base64_jpg(filepath: str) -> str:
    img = cv2.imread(filepath)
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return base64.b64encode(buf).decode("utf-8")


# ── Routes ───────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({
        "status": "ok",
        "message": "X-ray Diagnosis API is running",
        "model_loaded": chest_inference is not None,
    })


@app.route('/api/predict', methods=['POST'])
def predict():
    """
    Predict disease AND generate Grad-CAM++ heatmap from an uploaded X-ray.

    Response JSON keys
    ------------------
    success        : bool
    prediction     : { disease, confidence, interpretation }
    all_predictions: [ { disease, confidence, percentage } ]
    original_image  : base64 JPEG — original X-ray
    gradcam_image   : base64 JPEG — Grad-CAM++ overlay
    metrics         : { TopK_Energy_Ratio, Sparsity, ... }
    patient_id, age, gender, xray_type
    """
    if 'image' not in request.files:
        return jsonify({"success": False, "error": "No file uploaded"}), 400

    file     = request.files['image']
    xray_type = request.form.get('xray_type', 'chest')

    if file.filename == '':
        return jsonify({"success": False, "error": "No file selected"}), 400

    if not allowed_file(file.filename):
        return jsonify({
            "success": False,
            "error": f"Unsupported file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        }), 400

    if not chest_inference:
        return jsonify({
            "success": False,
            "error": "Model not loaded. Please train the model first."
        }), 503

    try:
        # Save upload
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # ── Grad-CAM++ single-pass (deterministic: same image = same heatmap) ──
        gradcam_result = chest_inference.generate_gradcam(
            filepath,
            use_smooth=False,   # single-pass Grad-CAM++ — 100% reproducible
            apply_mask=True,    # restrict activation to lung region
            alpha=0.45,
        )

        # ── Plain prediction for confidence details ──
        pred = chest_inference.predict(filepath)

        # ── Encode images ──
        original_b64 = ndarray_to_base64_jpg(gradcam_result["original_rgb"])
        gradcam_b64  = ndarray_to_base64_jpg(gradcam_result["overlay_rgb"])

        # ── Cleanup ──
        try:
            os.remove(filepath)
        except Exception:
            pass

        return jsonify({
            "success": True,
            "patient_id":  request.form.get('patient_id', 'N/A'),
            "age":         request.form.get('age',        'N/A'),
            "gender":      request.form.get('gender',     'N/A'),
            "xray_type":   xray_type,
            "prediction": {
                "disease":        pred["primary_diagnosis"],
                "confidence":     pred["primary_confidence"],
                "interpretation": (
                    f"The model indicates {pred['primary_diagnosis']} "
                    f"with {pred['primary_confidence'] * 100:.1f}% confidence. "
                    f"Grad-CAM++ highlights the regions used for this decision."
                ),
            },
            "all_predictions": [
                {
                    "disease":    p["disease"],
                    "confidence": round(p["confidence"] * 100, 2),
                    "percentage": round(p["percentage"],        2),
                }
                for p in pred["all_predictions"]
            ],
            "original_image": original_b64,
            "gradcam_image":  gradcam_b64,
            "metrics":        gradcam_result["metrics"],
        }), 200

    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"success": False, "error": f"Prediction failed: {e}"}), 500


@app.route('/api/batch-predict', methods=['POST'])
def batch_predict():
    """Batch prediction for multiple X-ray images (no Grad-CAM)."""
    if 'files' not in request.files:
        return jsonify({"success": False, "error": "No files uploaded"}), 400

    files     = request.files.getlist('files')
    xray_type = request.form.get('xray_type', 'chest')

    if not files:
        return jsonify({"success": False, "error": "No files selected"}), 400

    if not chest_inference:
        return jsonify({"success": False, "error": "Model not loaded."}), 503

    try:
        results = []
        for f in files:
            if not allowed_file(f.filename):
                continue
            filename = secure_filename(f.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            f.save(filepath)
            pred = chest_inference.predict(filepath)
            results.append({
                "filename":           filename,
                "primary_diagnosis":  pred["primary_diagnosis"],
                "primary_confidence": round(pred["primary_confidence"] * 100, 2),
            })
            try:
                os.remove(filepath)
            except Exception:
                pass

        return jsonify({
            "success":     True,
            "total_files": len(results),
            "predictions": results,
        }), 200

    except Exception as e:
        return jsonify({"success": False, "error": f"Batch prediction failed: {e}"}), 500


@app.route('/api/models-info', methods=['GET'])
def models_info():
    from config import PATHS
    return jsonify({
        "chest_model": {
            "path":     PATHS["chest_model"],
            "exists":   os.path.exists(PATHS["chest_model"]),
            "backbone": "efficientnet_b3",
            "gradcam":  "SmoothGrad-CAM++ (15 samples)",
        }
    })


# ── Error handlers ──────────────────────────────────────────────
@app.errorhandler(413)
def too_large(e):
    return jsonify({"success": False, "error": "File too large (max 50 MB)"}), 413

@app.errorhandler(500)
def internal_error(e):
    return jsonify({"success": False, "error": "Internal server error"}), 500


# ── Entry point ─────────────────────────────────────────────────
if __name__ == '__main__':
    print("Starting X-ray Diagnosis API  |  Grad-CAM++ Edition")
    print("Endpoints:")
    print("  GET  /")
    print("  GET  /api/health")
    print("  POST /api/predict")
    print("  POST /api/batch-predict")
    print("  GET  /api/models-info")
    app.run(debug=True, host='0.0.0.0', port=5000)
