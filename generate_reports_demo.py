"""
Demonstration: Generate Professional Medical Reports from AI Predictions
"""

from inference import XRayDiagnosisInference
from report_generator import ChestXRayReportGenerator
from config import PATHS

def main():
    print("\n" + "="*80)
    print("X-RAY DIAGNOSIS REPORT GENERATION SYSTEM")
    print("="*80 + "\n")
    
    # Initialize systems
    print("1️⃣  Loading AI model...")
    inference_engine = XRayDiagnosisInference(PATHS['chest_model'])
    
    print("2️⃣  Initializing report generator...")
    report_gen = ChestXRayReportGenerator()
    
    # Test images
    test_images = [
        ('data/test/covid_without_PNEUMONIA/cwop(1).jpg', 'COVID without Pneumonia'),
        ('data/test/covid_with_PNEUMONIA/cwp(1).jpeg', 'COVID with Pneumonia'),
        ('data/test/covid_without_PNEUMONIA/cwop(10).jpeg', 'COVID without Pneumonia (Test 2)'),
    ]
    
    # Generate reports for each test image
    for image_path, label in test_images:
        print(f"\n{'─'*80}")
        print(f"📸 Analyzing: {label}")
        print(f"📁 File: {image_path}")
        print(f"{'─'*80}\n")
        
        try:
            # Get AI predictions
            model_output = inference_engine.predict(image_path)
            
            # Generate patient info (optional)
            patient_info = {
                "patient_id": "TEST-001",
                "age": "45",
                "gender": "Male"
            }
            
            # Generate professional report
            report = report_gen.generate_report(
                model_output=model_output,
                patient_info=patient_info,
                detailed=True
            )
            
            # Display formatted report
            formatted_report = report_gen.format_report_for_display(report)
            print(formatted_report)
            
            # Export to JSON (optional)
            report_gen.export_report_as_json(
                report,
                f"reports/report_{label.replace(' ', '_')}.json"
            )
            
        except Exception as e:
            print(f"❌ Error processing {image_path}: {str(e)}")
    
    print("\n" + "="*80)
    print("✅ REPORT GENERATION COMPLETE")
    print("="*80 + "\n")

if __name__ == "__main__":
    main()
