from inference import XRayDiagnosisInference
from config import PATHS
import os, numpy as np

# Find any test image
test_img = None
for root_dir, dirs, files in os.walk('data'):
    for f in files:
        if f.lower().endswith(('.jpg', '.png', '.jpeg')):
            test_img = os.path.join(root_dir, f)
            break
    if test_img:
        break

if not test_img:
    print("No test image found in data/. Checking uploads/…")
    for f in os.listdir('uploads'):
        if f.lower().endswith(('.jpg', '.png', '.jpeg')):
            test_img = os.path.join('uploads', f)
            break

if not test_img:
    print("ERROR: no test image available.")
    exit(1)

print(f"Test image: {test_img}")
eng = XRayDiagnosisInference(PATHS["chest_model"])

# Run twice on same image — results must be bit-identical
r1 = eng.generate_gradcam(test_img, use_smooth=False)
r2 = eng.generate_gradcam(test_img, use_smooth=False)

diff = float(np.abs(r1["cam"].astype(float) - r2["cam"].astype(float)).max())
print(f"Max pixel diff between run 1 and run 2: {diff:.8f}")
if diff < 1e-5:
    print("PASS — heatmap is 100% deterministic for the same image.")
else:
    print("FAIL — heatmap still varies. Investigate further.")

print(f"Predicted class : {r1['predicted_label']}")
print(f"Confidence      : {r1['confidence']*100:.1f}%")
print(f"Metrics         : {r1['metrics']}")
