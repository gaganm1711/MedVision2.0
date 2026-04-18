"""
Test PDF Report Generation - Both Doctor and Patient Friendly Versions
"""

from inference import XRayDiagnosisInference
from report_generator import ChestXRayReportGenerator
from pdf_report_generator import PDFReportGenerator
from config import PATHS
import os

def main():
    print("\n" + "="*80)
    print("COMPLETE X-RAY DIAGNOSIS REPORT SYSTEM WITH PDF GENERATION")
    print("="*80 + "\n")
    
    # Initialize systems
    print("1️⃣  Loading AI model...")
    inference_engine = XRayDiagnosisInference(PATHS['chest_model'])
    
    print("2️⃣  Initializing report generators...")
    text_report_gen = ChestXRayReportGenerator()
    pdf_report_gen = PDFReportGenerator()
    
    # Test images
    test_images = [
        ('data/test/covid_without_PNEUMONIA/cwop(1).jpg', 'COVID_without_Pneumonia'),
        ('data/test/covid_with_PNEUMONIA/cwp(1).jpeg', 'COVID_with_Pneumonia'),
    ]
    
    # Generate reports for each test image
    for image_path, label in test_images:
        print(f"\n{'─'*80}")
        print(f"📸 PROCESSING: {label}")
        print(f"📁 File: {image_path}")
        print(f"{'─'*80}\n")
        
        try:
            # Get AI predictions
            print("   → Getting AI predictions...")
            model_output = inference_engine.predict(image_path)
            
            # Generate text report
            print("   → Generating text report...")
            patient_info = {
                "patient_id": "TEST-2026-001",
                "age": "45",
                "gender": "Male"
            }
            
            report = text_report_gen.generate_report(
                model_output=model_output,
                patient_info=patient_info,
                detailed=True
            )
            
            # Generate PDFs
            print("   → Generating PDF reports...")
            pdf_paths = pdf_report_gen.generate_both_pdfs(
                report,
                output_dir="reports"
            )
            
            print(f"\n   ✅ Reports generated successfully!")
            print(f"   📄 Doctor Report: {pdf_paths['doctor_report']}")
            print(f"   📄 Patient Report: {pdf_paths['patient_report']}")
            
            # Display quick summary
            print(f"\n   📊 ANALYSIS SUMMARY:")
            print(f"   • Primary Diagnosis: {model_output['primary_diagnosis']}")
            print(f"   • Confidence: {model_output['primary_confidence']*100:.2f}%")
            print(f"   • Status: ✅ READY FOR DOWNLOAD")
            
        except Exception as e:
            print(f"   ❌ Error: {str(e)}")
            import traceback
            traceback.print_exc()
    
    # Summary
    print("\n" + "="*80)
    print("📊 REPORT GENERATION SUMMARY")
    print("="*80)
    
    # List all generated reports
    if os.path.exists("reports"):
        reports = os.listdir("reports")
        pdf_reports = [f for f in reports if f.endswith('.pdf')]
        
        print(f"\n✅ Total Reports Generated: {len(pdf_reports)}\n")
        
        for i, report in enumerate(sorted(pdf_reports), 1):
            report_path = os.path.join("reports", report)
            file_size = os.path.getsize(report_path) / 1024  # KB
            print(f"   {i}. {report}")
            print(f"      Size: {file_size:.1f} KB")
            print(f"      Path: {report_path}\n")
    
    print("="*80)
    print("✅ ALL REPORTS READY FOR DOWNLOAD!")
    print("="*80)
    print("\n📝 Report Types Generated:")
    print("   • Doctor-Friendly Reports: Technical, detailed, medical language")
    print("   • Patient-Friendly Reports: Simple, easy-to-understand language")
    print("\n" + "="*80 + "\n")

if __name__ == "__main__":
    main()
