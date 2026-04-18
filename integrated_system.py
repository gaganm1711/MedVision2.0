"""
Integrated X-Ray Diagnosis System with PDF Report Generation
Complete workflow: Prediction → Report Generation → PDF Export (Doctor + Patient Versions)
"""

from inference import XRayDiagnosisInference
from report_generator import ChestXRayReportGenerator
from pdf_report_generator import PDFReportGenerator
from config import PATHS
import os
from datetime import datetime


class XRayDiagnosisReportSystem:
    """Complete system for X-ray diagnosis with professional PDF reporting"""
    
    def __init__(self):
        """Initialize all components"""
        self.inference = XRayDiagnosisInference(PATHS['chest_model'])
        self.text_generator = ChestXRayReportGenerator()
        self.pdf_generator = PDFReportGenerator()
        self.reports_dir = "reports"
        os.makedirs(self.reports_dir, exist_ok=True)
    
    def analyze_and_report(
        self,
        image_path: str,
        patient_id: str = None,
        age: str = None,
        gender: str = None,
        generate_pdfs: bool = True
    ) -> dict:
        """
        Complete workflow: Analyze image and generate both doctor and patient reports
        
        Args:
            image_path: Path to X-ray image
            patient_id: Optional patient ID
            age: Optional patient age
            gender: Optional patient gender
            generate_pdfs: Whether to generate PDF reports
            
        Returns:
            Dictionary with analysis results and report paths
        """
        print(f"\n{'='*80}")
        print(f"🔍 X-RAY ANALYSIS AND REPORTING")
        print(f"{'='*80}\n")
        
        # Step 1: Make prediction
        print(f"Step 1/4: Analyzing image...")
        model_output = self.inference.predict(image_path)
        print(f"   ✓ Analysis complete")
        print(f"   • Diagnosis: {model_output['primary_diagnosis']}")
        print(f"   • Confidence: {model_output['primary_confidence']*100:.2f}%\n")
        
        # Step 2: Generate text report
        print(f"Step 2/4: Generating text report...")
        patient_info = {}
        if patient_id:
            patient_info['patient_id'] = patient_id
        if age:
            patient_info['age'] = age
        if gender:
            patient_info['gender'] = gender
        
        report = self.text_generator.generate_report(
            model_output=model_output,
            patient_info=patient_info if patient_info else None,
            detailed=True
        )
        print(f"   ✓ Text report generated\n")
        
        # Step 3: Generate PDF reports
        pdf_paths = None
        if generate_pdfs:
            print(f"Step 3/4: Generating PDF reports...")
            pdf_paths = self.pdf_generator.generate_both_pdfs(
                report,
                output_dir=self.reports_dir
            )
            print(f"   ✓ Doctor-friendly PDF: {os.path.basename(pdf_paths['doctor_report'])}")
            print(f"   ✓ Patient-friendly PDF: {os.path.basename(pdf_paths['patient_report'])}\n")
        
        # Step 4: Summary
        print(f"Step 4/4: Preparing results...")
        
        result = {
            "status": "success",
            "timestamp": datetime.now().isoformat(),
            "image_file": image_path,
            "analysis": {
                "primary_diagnosis": model_output['primary_diagnosis'],
                "primary_confidence": model_output['primary_confidence'],
                "confidence_percentage": f"{model_output['primary_confidence']*100:.2f}%",
                "all_predictions": model_output['all_predictions']
            },
            "reports": {
                "text_report": report,
                "pdf_reports": pdf_paths
            }
        }
        
        print(f"   ✓ Results ready for delivery\n")
        print(f"{'='*80}")
        print(f"✅ COMPLETE! Reports are ready.")
        print(f"{'='*80}\n")
        
        return result
    
    def print_report_summary(self, result: dict):
        """Print a summary of the analysis and reports"""
        if result['status'] != 'success':
            print(f"❌ Analysis failed: {result.get('error', 'Unknown error')}")
            return
        
        print(f"\n{'='*80}")
        print(f"📊 ANALYSIS SUMMARY")
        print(f"{'='*80}\n")
        
        analysis = result['analysis']
        print(f"Image: {result['image_file']}")
        print(f"Timestamp: {result['timestamp']}\n")
        
        print(f"🎯 PRIMARY DIAGNOSIS")
        print(f"   • Disease: {analysis['primary_diagnosis']}")
        print(f"   • Confidence: {analysis['confidence_percentage']}\n")
        
        print(f"📈 ALL PREDICTIONS")
        for pred in analysis['all_predictions']:
            print(f"   • {pred['disease']}: {pred['percentage']:.2f}%\n")
        
        if result['reports']['pdf_reports']:
            print(f"📄 GENERATED REPORTS")
            print(f"   ✓ Doctor Report: {result['reports']['pdf_reports']['doctor_report']}")
            print(f"   ✓ Patient Report: {result['reports']['pdf_reports']['patient_report']}\n")
        
        print(f"{'='*80}\n")


# Example usage
if __name__ == "__main__":
    # Initialize system
    system = XRayDiagnosisReportSystem()
    
    # Test with sample images
    test_cases = [
        {
            "image": "data/test/covid_without_PNEUMONIA/cwop(1).jpg",
            "patient_id": "PAT-2026-001",
            "age": "45",
            "gender": "Male"
        },
        {
            "image": "data/test/covid_with_PNEUMONIA/cwp(1).jpeg",
            "patient_id": "PAT-2026-002",
            "age": "52",
            "gender": "Female"
        }
    ]
    
    # Process each test case
    for test in test_cases:
        try:
            result = system.analyze_and_report(
                image_path=test['image'],
                patient_id=test['patient_id'],
                age=test['age'],
                gender=test['gender'],
                generate_pdfs=True
            )
            
            # Print summary
            system.print_report_summary(result)
            
        except Exception as e:
            print(f"❌ Error processing {test['image']}: {str(e)}")
            import traceback
            traceback.print_exc()
