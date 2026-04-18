# 🏥 X-Ray Diagnosis GUI - User Guide

## 🚀 How to Use

### Step 1: Start the Application
```bash
python gui_app.py
```

### Step 2: Select an X-Ray Image

**Click the "📂 Select X-Ray Image" button**

This will open a file explorer dialog where you can:
- 📁 Browse through your computer
- 🖼️ Select any X-ray image (JPG, PNG, BMP, TIFF)
- ✅ Confirm your selection

**File Types Supported:**
- `.jpg` / `.jpeg`
- `.png`
- `.bmp`
- `.tiff`

### Step 3: View the Image

Once selected, the application will:
- ✅ Load the image
- ✅ Show it in the preview area
- ✅ Enable the diagnose button
- ✅ Display a confirmation message

### Step 4: Analyze the Image

**Click the "🔍 Diagnose" button**

The model will:
- 📊 Process the X-ray image
- 🧠 Run AI analysis
- 📈 Calculate confidence scores

### Step 5: View Results

**Primary Diagnosis (Top Result)**
- Shows the most likely disease
- Color-coded: 
  - 🟢 Green = High confidence (>80%)
  - 🟡 Orange = Medium confidence (50-80%)
  - 🔴 Red = Lower confidence (<50%)

**Confidence Level**
- ✅ Very High (>90%)
- ✓ High (>80%)
- ⚠️ Moderate (70-80%)
- ⚠️ Low (<70%)

**All Predictions Table**
- Shows all diseases with confidence scores
- Visual indicators:
  - 🟢 Green circle: High confidence
  - 🟡 Yellow circle: Medium confidence
  - 🔴 Red circle: Lower confidence

---

## 🛠️ Using the Controls

### 📂 Select X-Ray Image Button
- Opens file explorer
- Browse to find your X-ray image
- Click "Open" to select

### 🔍 Diagnose Button
- Analyzes the selected image
- Shows results immediately
- Disabled until image is selected

### 🗑️ Clear Button
- Clears current image and results
- Resets to initial state
- Ready for new image selection

---

## 📊 Understanding Results

### Example Result:
```
Primary Diagnosis: covid_with_PNEUMONIA
Confidence: 95.2% ✅ (Very High)

All Predictions:
🟢 covid_with_PNEUMONIA    95.20%
🔴 covid_without_PNEUMONIA  4.80%
```

**Interpretation:**
- Model is very confident (95%) this is COVID with pneumonia
- Only 5% chance it's COVID without pneumonia
- This is a strong, reliable diagnosis

---

## 💡 Tips for Best Results

1. **Use Good Quality Images**
   - Clear X-ray images
   - Proper size (256x256 or larger)
   - No extreme blur or noise

2. **Proper Image Orientation**
   - Image should be properly oriented
   - Not rotated incorrectly
   - Standard medical X-ray format

3. **Trust the Confidence Score**
   - >90% = Very reliable
   - 80-90% = Reliable
   - 70-80% = Somewhat reliable
   - <70% = Uncertain (consult specialist)

4. **Always Verify with Professional**
   - This is AI assistance, not diagnosis
   - Always consult with medical professionals
   - Use as a second opinion tool

---

## ⚠️ Important Notes

### Medical Disclaimer
- This system is for research and educational purposes
- NOT a medical diagnosis tool
- Should NOT be used for clinical decisions without professional review
- Always consult qualified medical professionals

### Accuracy
- Model trained on COVID dataset
- ~94% validation accuracy
- Performance depends on image quality
- May vary with different disease types

---

## 🎯 Device Information

The GUI shows your system:
- **GPU/CPU Status**: Shows if using graphics card (faster) or CPU (slower)
- **Processing Speed**: GPU ~0.5s per image, CPU ~2s per image

---

## 🚨 Troubleshooting

### "Please select an image first"
- Click "📂 Select X-Ray Image" button
- Choose an image file
- Click "Diagnose"

### "Model not loaded"
- Ensure `models/covid_xray_model.pt` exists
- Run training if not: `python run_training.py`
- Restart the application

### Image Preview is Black
- Image might be corrupted
- Try different image file
- Ensure file is valid X-ray image

### Very Slow Processing
- Using CPU instead of GPU
- Check Device: status shows GPU or CPU
- Consider using GPU if available

### Low Confidence Scores
- Image quality might be poor
- Image not in standard X-ray format
- Model may need retraining with more data

---

## 🎨 Understanding the Interface

```
┌─ 🏥 Generic X-Ray Diagnosis System ─────────────────────┐
│                                                          │
│ Device: GPU                                              │
│                                                          │
│ ┌─ Controls ──────────────────────────────────────────┐│
││ [📂 Select] [🔍 Diagnose] [🗑️ Clear] Status: Ready ││
│ └───────────────────────────────────────────────────┘│
│                                                          │
│ ┌─ X-Ray Image ────────┐ ┌─ Results ────────────────┐ │
│ │                      │ │ Primary Diagnosis        │ │
│ │   [Image Preview]    │ │ covid_with_PNEUMONIA    │ │
│ │   (400x300)          │ │ Confidence: 95.2% ✅     │ │
│ │                      │ │                          │ │
│ │                      │ │ All Predictions:         │ │
│ │                      │ │ ┌────────────────────┐  │ │
│ │                      │ │ │🟢 Disease | Conf  │  │ │
│ │                      │ │ │ covid_with | 95.2%│  │ │
│ │                      │ │ │🔴 covid_without   │  │ │
│ │                      │ │ │         | 4.8%    │  │ │
│ │                      │ │ └────────────────────┘  │ │
│ └──────────────────────┘ └─────────────────────────┘ │
└─────────────────────────────────────────────────────────┘
```

---

## 🎓 Quick Start (3 Steps)

1. **Start App**
   ```bash
   python gui_app.py
   ```

2. **Select Image**
   - Click "📂 Select X-Ray Image"
   - Choose your image file
   - Confirm selection

3. **Get Diagnosis**
   - Click "🔍 Diagnose"
   - View results
   - Check confidence scores

✅ Done!

---

## 📱 Using with Multiple Images

To test multiple images:

1. Analyze first image
2. Click "🗑️ Clear"
3. Click "📂 Select X-Ray Image" again
4. Choose next image
5. Click "🔍 Diagnose"

Repeat as needed!

---

**Happy diagnosing! 🏥**

For more information, see:
- `GENERIC_MODEL_GUIDE.md` - How to add diseases
- `PYTORCH_CONVERSION_SUMMARY.md` - Technical details
- `FINAL_STATUS.md` - System overview
