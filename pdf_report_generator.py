"""
Professional PDF Report Generator for Medical Imaging
Generates both Doctor-Friendly and Patient-Friendly reports
"""

from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, PageBreak, Image as RLImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY, TA_RIGHT
from datetime import datetime
import os
from typing import Dict, Any


class PDFReportGenerator:
    """Generate professional PDF reports for medical imaging with two versions"""
    
    def __init__(self):
        """Initialize PDF generator"""
        self.styles = getSampleStyleSheet()
        self._create_custom_styles()
    
    def _create_custom_styles(self):
        """Create custom paragraph styles"""
        self.styles.add(ParagraphStyle(
            name='CustomTitle',
            parent=self.styles['Heading1'],
            fontSize=20,
            textColor=colors.HexColor('#1F4788'),
            spaceAfter=12,
            alignment=TA_CENTER,
            fontName='Helvetica-Bold'
        ))
        
        self.styles.add(ParagraphStyle(
            name='SectionHead',
            parent=self.styles['Heading2'],
            fontSize=14,
            textColor=colors.HexColor('#2E5C8A'),
            spaceAfter=10,
            spaceBefore=6,
            fontName='Helvetica-Bold',
            borderColor=colors.HexColor('#2E5C8A'),
            borderWidth=2,
            borderPadding=8
        ))
        
        self.styles.add(ParagraphStyle(
            name='CustomBody',
            parent=self.styles['BodyText'],
            fontSize=11,
            alignment=TA_JUSTIFY,
            spaceAfter=10,
            leading=14
        ))
        
        self.styles.add(ParagraphStyle(
            name='PatientText',
            parent=self.styles['BodyText'],
            fontSize=12,
            alignment=TA_LEFT,
            spaceAfter=12,
            leading=16,
            textColor=colors.HexColor('#333333')
        ))
        
        self.styles.add(ParagraphStyle(
            name='Disclaimer',
            parent=self.styles['Normal'],
            fontSize=9,
            textColor=colors.HexColor('#CC0000'),
            alignment=TA_CENTER,
            spaceAfter=6,
            fontName='Helvetica-Bold'
        ))
    
    def generate_doctor_pdf(self, report_data: Dict[str, Any], filepath: str = None) -> str:
        """
        Generate professional doctor-friendly PDF report
        
        Args:
            report_data: Report dictionary from ChestXRayReportGenerator
            filepath: Output PDF path
            
        Returns:
            Path to generated PDF
        """
        if not filepath:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filepath = f"reports/doctor_report_{timestamp}.pdf"
        
        # Ensure reports directory exists
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        
        doc = SimpleDocTemplate(
            filepath,
            pagesize=A4,
            rightMargin=0.75*inch,
            leftMargin=0.75*inch,
            topMargin=0.75*inch,
            bottomMargin=0.75*inch
        )
        
        elements = []
        
        # Title
        elements.append(Paragraph("🫁 Chest X-Ray AI-Assisted Analysis Report", self.styles['CustomTitle']))
        elements.append(Spacer(1, 0.1*inch))
        elements.append(Paragraph(f"<b>FOR RADIOLOGIST / CLINICAL USE</b>", self.styles['Disclaimer']))
        elements.append(Spacer(1, 0.2*inch))
        
        # Patient Information
        patient_info = report_data.get('patient_info', 'Not provided')
        elements.append(Paragraph("<b>Patient Information:</b>", self.styles['SectionHead']))
        elements.append(Paragraph(patient_info.replace('\n', '<br/>'), self.styles['CustomBody']))
        elements.append(Spacer(1, 0.15*inch))
        
        # Scan Overview
        elements.append(Paragraph("1. SCAN OVERVIEW", self.styles['SectionHead']))
        elements.append(Paragraph(report_data.get('section_1_scan_overview', ''), self.styles['CustomBody']))
        elements.append(Spacer(1, 0.15*inch))
        
        # Radiological Findings
        elements.append(Paragraph("2. AI-ASSISTED RADIOLOGICAL FINDINGS", self.styles['SectionHead']))
        findings = report_data.get('section_2_radiological_findings', '').replace('\n', '<br/>')
        elements.append(Paragraph(findings, self.styles['CustomBody']))
        elements.append(Spacer(1, 0.15*inch))
        
        # Clinical Interpretation
        elements.append(Paragraph("3. CLINICAL INTERPRETATION", self.styles['SectionHead']))
        interpretation = report_data.get('section_3_clinical_interpretation', '').replace('\n', '<br/>')
        elements.append(Paragraph(interpretation, self.styles['CustomBody']))
        elements.append(Spacer(1, 0.15*inch))
        
        # Possible Associations
        elements.append(Paragraph("4. POSSIBLE MEDICAL ASSOCIATIONS", self.styles['SectionHead']))
        associations = report_data.get('section_4_possible_associations', '').replace('\n', '<br/>')
        elements.append(Paragraph(associations, self.styles['CustomBody']))
        elements.append(Spacer(1, 0.15*inch))
        
        # Confidence Notes
        elements.append(Paragraph("5. CONFIDENCE & EXPLAINABILITY ANALYSIS", self.styles['SectionHead']))
        confidence = report_data.get('section_6_confidence_notes', '').replace('\n', '<br/>')
        elements.append(Paragraph(confidence, self.styles['CustomBody']))
        elements.append(Spacer(1, 0.15*inch))
        
        # Recommendations
        elements.append(Paragraph("6. CLINICAL RECOMMENDATIONS", self.styles['SectionHead']))
        recommendations = report_data.get('section_7_recommendations', '').replace('\n', '<br/>')
        elements.append(Paragraph(recommendations, self.styles['CustomBody']))
        elements.append(Spacer(1, 0.15*inch))
        
        # Disclaimer
        elements.append(PageBreak())
        elements.append(Paragraph("MEDICAL SAFETY DISCLAIMER", self.styles['SectionHead']))
        disclaimer = report_data.get('section_8_disclaimer', '').replace('\n', '<br/>')
        elements.append(Paragraph(disclaimer, self.styles['CustomBody']))
        
        # Build PDF
        doc.build(elements)
        print(f"✓ Doctor-friendly PDF generated: {filepath}")
        return filepath
    
    def generate_patient_pdf(self, report_data: Dict[str, Any], filepath: str = None) -> str:
        """
        Generate easy-to-understand patient-friendly PDF report
        
        Args:
            report_data: Report dictionary from ChestXRayReportGenerator
            filepath: Output PDF path
            
        Returns:
            Path to generated PDF
        """
        if not filepath:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filepath = f"reports/patient_report_{timestamp}.pdf"
        
        # Ensure reports directory exists
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        
        doc = SimpleDocTemplate(
            filepath,
            pagesize=letter,
            rightMargin=0.75*inch,
            leftMargin=0.75*inch,
            topMargin=0.75*inch,
            bottomMargin=0.75*inch
        )
        
        elements = []
        
        # Title
        elements.append(Paragraph("Your X-Ray Analysis Report", self.styles['CustomTitle']))
        elements.append(Spacer(1, 0.1*inch))
        elements.append(Paragraph(
            f"<b>Report Date: {datetime.now().strftime('%B %d, %Y')}</b>",
            self.styles['BodyText']
        ))
        elements.append(Spacer(1, 0.2*inch))
        
        # Welcome Message
        elements.append(Paragraph(
            "Dear Patient,<br/><br/>"
            "This is a summary of your chest X-ray analysis performed using advanced "
            "medical imaging technology. We have created this report in simple language "
            "to help you understand the findings. Please discuss these results with your doctor.",
            self.styles['PatientText']
        ))
        elements.append(Spacer(1, 0.2*inch))
        
        # What Was Done
        elements.append(Paragraph("What Was Done?", self.styles['SectionHead']))
        elements.append(Paragraph(
            "Your chest X-ray was analyzed using advanced artificial intelligence technology. "
            "This technology is trained to recognize patterns in X-rays that may be associated with "
            "various respiratory conditions. Think of it as a helper tool for doctors to better "
            "understand what the X-ray shows.",
            self.styles['PatientText']
        ))
        elements.append(Spacer(1, 0.15*inch))
        
        # What Was Found
        elements.append(Paragraph("What Was Found?", self.styles['SectionHead']))
        
        # Extract simple explanation
        patient_explanation = report_data.get('section_5_patient_explanation', '')
        elements.append(Paragraph(patient_explanation, self.styles['PatientText']))
        elements.append(Spacer(1, 0.15*inch))
        
        # What This Means
        elements.append(Paragraph("What Should I Do?", self.styles['SectionHead']))
        elements.append(Paragraph(
            "<b>Important Steps:</b><br/>"
            "1. ✓ Schedule an appointment with your doctor<br/>"
            "2. ✓ Show your doctor this report<br/>"
            "3. ✓ Tell your doctor about any symptoms you have<br/>"
            "4. ✓ Follow your doctor's advice for next steps<br/>"
            "5. ✓ Do NOT make treatment decisions based on this report alone<br/>",
            self.styles['PatientText']
        ))
        elements.append(Spacer(1, 0.15*inch))
        
        # Symptoms to Watch
        elements.append(Paragraph("When to Seek Immediate Medical Care:", self.styles['SectionHead']))
        elements.append(Paragraph(
            "Go to the nearest emergency room or call emergency services if you experience:<br/>"
            "• Severe difficulty breathing or shortness of breath<br/>"
            "• Chest pain or pressure<br/>"
            "• Coughing up blood<br/>"
            "• Severe dizziness or confusion<br/>"
            "• Lips or fingertips turning blue<br/>",
            self.styles['PatientText']
        ))
        elements.append(Spacer(1, 0.15*inch))
        
        # Common Questions
        elements.append(Paragraph("Common Questions", self.styles['SectionHead']))
        elements.append(Paragraph(
            "<b>Q: Does this report confirm a disease?</b><br/>"
            "A: No. This report shows what patterns the AI detected. Your doctor must review "
            "this along with your symptoms and other tests to make a diagnosis.<br/><br/>"
            
            "<b>Q: How accurate is this analysis?</b><br/>"
            "A: The AI system is very accurate, but it is not perfect. Your doctor's expertise "
            "is always more important than any technology.<br/><br/>"
            
            "<b>Q: What should I do with this report?</b><br/>"
            "A: Show it to your doctor at your next appointment. Let your doctor decide what "
            "tests or treatments you may need.<br/>",
            self.styles['PatientText']
        ))
        elements.append(Spacer(1, 0.15*inch))
        
        # Important Notice
        elements.append(PageBreak())
        elements.append(Paragraph("⚠️ IMPORTANT NOTICE", self.styles['SectionHead']))
        elements.append(Paragraph(
            "<b>This Report is NOT a Diagnosis</b><br/><br/>"
            "This AI report is designed to assist doctors, not to diagnose disease on its own. "
            "Only a qualified doctor can make a medical diagnosis based on:<br/>"
            "• Your medical history<br/>"
            "• Your symptoms<br/>"
            "• Physical examination<br/>"
            "• Laboratory tests<br/>"
            "• This X-ray analysis<br/>"
            "• Other tests as needed<br/><br/>"
            
            "<b>Next Steps:</b><br/>"
            "1. Schedule an appointment with your doctor<br/>"
            "2. Bring this report to your appointment<br/>"
            "3. Discuss the findings with your doctor<br/>"
            "4. Follow your doctor's recommendations<br/><br/>"
            
            "If you have any questions about this report, please ask your doctor. "
            "Do not try to interpret these findings on your own or use them for self-diagnosis.",
            self.styles['PatientText']
        ))
        elements.append(Spacer(1, 0.15*inch))
        
        # Contact Information
        elements.append(Paragraph(
            "For questions or concerns, please contact your healthcare provider.<br/>"
            "If you are experiencing an emergency, call emergency services immediately.",
            self.styles['Disclaimer']
        ))
        
        # Build PDF
        doc.build(elements)
        print(f"✓ Patient-friendly PDF generated: {filepath}")
        return filepath
    
    def generate_both_pdfs(
        self,
        report_data: Dict[str, Any],
        output_dir: str = "reports"
    ) -> Dict[str, str]:
        """
        Generate both doctor and patient PDFs
        
        Args:
            report_data: Report dictionary from ChestXRayReportGenerator
            output_dir: Output directory for PDFs
            
        Returns:
            Dictionary with paths to both PDFs
        """
        os.makedirs(output_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        doctor_pdf = os.path.join(output_dir, f"doctor_report_{timestamp}.pdf")
        patient_pdf = os.path.join(output_dir, f"patient_report_{timestamp}.pdf")
        
        print(f"\n{'='*70}")
        print("📄 GENERATING PDF REPORTS")
        print(f"{'='*70}\n")
        
        doctor_path = self.generate_doctor_pdf(report_data, doctor_pdf)
        patient_path = self.generate_patient_pdf(report_data, patient_pdf)
        
        return {
            "doctor_report": doctor_path,
            "patient_report": patient_path
        }
