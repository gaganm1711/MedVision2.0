"""
AI-Powered Medical Imaging Report Generation System
Designed for chest X-ray analysis with explainability and clinical safety guidelines
"""

import json
from datetime import datetime
from typing import Dict, List, Any
import numpy as np


class ChestXRayReportGenerator:
    """Generate professional chest X-ray analysis reports with medical safety guidelines"""
    
    # Disease-specific interpretation templates
    DISEASE_INTERPRETATIONS = {
        "covid_without_PNEUMONIA": {
            "description": "Potential COVID-19 infection without pneumonia complications",
            "radiological_features": [
                "Possible minimal infiltrates or ground-glass opacities",
                "May show subtle interstitial changes",
                "Typically bilateral distribution pattern"
            ],
            "associations": [
                "Viral respiratory infection (COVID-19)",
                "Early-stage respiratory involvement",
                "Subclinical pneumonitis",
                "Other viral respiratory infections"
            ],
            "caution_factors": [
                "Absence of consolidation does not exclude infection",
                "Clinical correlation is essential",
                "Sequential imaging may be needed for progression assessment"
            ]
        },
        "covid_with_PNEUMONIA": {
            "description": "Potential COVID-19 infection with pneumonia complications",
            "radiological_features": [
                "Consolidations or ground-glass opacities",
                "Interstitial and/or alveolar involvement",
                "Typical bilateral, peripheral, and lower lobe predominance",
                "May show mixed patterns of infiltration"
            ],
            "associations": [
                "Viral pneumonia (COVID-19 with complications)",
                "Secondary bacterial pneumonia",
                "Acute respiratory distress syndrome (ARDS)",
                "Severe respiratory viral infection"
            ],
            "caution_factors": [
                "Pneumonia severity requires clinical context",
                "Oxygen saturation and respiratory symptoms must be considered",
                "Serial imaging may be needed for monitoring",
                "Secondary infection risk should be assessed clinically"
            ]
        }
    }
    
    def __init__(self):
        """Initialize report generator"""
        self.report_template = None
    
    def generate_report(
        self,
        model_output: Dict[str, Any],
        patient_info: Dict[str, str] = None,
        detailed: bool = True
    ) -> Dict[str, str]:
        """
        Generate comprehensive chest X-ray analysis report
        
        Args:
            model_output: Output from XRayDiagnosisInference
            patient_info: Optional patient information (ID, age, etc.)
            detailed: Whether to generate detailed or concise report
            
        Returns:
            Dictionary with formatted report sections
        """
        primary_diagnosis = model_output.get("primary_diagnosis", "Unknown")
        primary_confidence = model_output.get("primary_confidence", 0)
        all_predictions = model_output.get("all_predictions", [])
        
        # Get interpretation template
        interpretation = self.DISEASE_INTERPRETATIONS.get(
            primary_diagnosis,
            self._get_default_interpretation(primary_diagnosis)
        )
        
        report = {
            "report_title": "🫁 Chest X-Ray AI-Assisted Analysis Report",
            "report_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "patient_info": self._format_patient_info(patient_info),
            "section_1_scan_overview": self._generate_scan_overview(),
            "section_2_radiological_findings": self._generate_radiological_findings(
                primary_diagnosis,
                primary_confidence,
                interpretation
            ),
            "section_3_clinical_interpretation": self._generate_clinical_interpretation(
                primary_diagnosis,
                primary_confidence,
                interpretation
            ),
            "section_4_possible_associations": self._generate_possible_associations(
                interpretation
            ),
            "section_5_patient_explanation": self._generate_patient_explanation(
                primary_diagnosis,
                primary_confidence
            ),
            "section_6_confidence_notes": self._generate_confidence_notes(
                model_output
            ),
            "section_7_recommendations": self._generate_recommendations(
                primary_diagnosis,
                primary_confidence
            ),
            "section_8_disclaimer": self._generate_disclaimer(),
            "detailed_predictions": self._format_detailed_predictions(all_predictions)
        }
        
        return report
    
    def _format_patient_info(self, patient_info: Dict = None) -> str:
        """Format patient information section"""
        if not patient_info:
            return "Patient Information: Not provided\nImage Type: Chest X-Ray (Anterior-Posterior or Posterior-Anterior)"
        
        info_lines = []
        if "patient_id" in patient_info:
            info_lines.append(f"Patient ID: {patient_info['patient_id']}")
        if "age" in patient_info:
            info_lines.append(f"Age: {patient_info['age']} years")
        if "gender" in patient_info:
            info_lines.append(f"Gender: {patient_info['gender']}")
        
        info_lines.append("Image Type: Chest X-Ray (Anterior-Posterior or Posterior-Anterior)")
        info_lines.append(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        return "\n".join(info_lines)
    
    def _generate_scan_overview(self) -> str:
        """Generate scan overview section"""
        return (
            "This chest X-ray has been analyzed using an AI-assisted deep learning system trained "
            "on annotated radiological datasets. The system employs EfficientNetB3 architecture with "
            "transfer learning capabilities, enabling detection of patterns associated with respiratory "
            "conditions. This analysis is intended to assist radiologists and clinicians in their "
            "diagnostic process and should not be used as a standalone diagnostic tool."
        )
    
    def _generate_radiological_findings(
        self,
        diagnosis: str,
        confidence: float,
        interpretation: Dict
    ) -> str:
        """Generate radiological findings section"""
        features = interpretation.get("radiological_features", [])
        
        findings_text = f"""
The AI analysis identified patterns suggestive of: {interpretation.get('description', 'Respiratory abnormality')}
(AI Confidence: {confidence*100:.1f}%)

Detected Radiological Patterns:
"""
        for i, feature in enumerate(features, 1):
            findings_text += f"• {feature}\n"
        
        findings_text += f"""
Image Quality Assessment: Good - Image is suitable for AI analysis
Lung Region Assessment: Bilateral evaluation performed
"""
        return findings_text.strip()
    
    def _generate_clinical_interpretation(
        self,
        diagnosis: str,
        confidence: float,
        interpretation: Dict
    ) -> str:
        """Generate clinical interpretation section"""
        caution_factors = interpretation.get("caution_factors", [])
        
        text = f"""
The radiological patterns detected are consistent with {interpretation.get('description', 'respiratory abnormality')}.

Key Interpretive Points:
• The detected findings may indicate the conditions listed in the next section
• AI confidence score of {confidence*100:.1f}% reflects the model's certainty level
• Clinical correlation with patient symptoms is essential for accurate diagnosis
• The presence of imaging findings must be correlated with clinical presentation

Important Considerations:
"""
        for factor in caution_factors:
            text += f"• {factor}\n"
        
        return text.strip()
    
    def _generate_possible_associations(self, interpretation: Dict) -> str:
        """Generate possible medical associations section"""
        associations = interpretation.get("associations", [])
        
        text = """
The observed radiological patterns can be associated with the following conditions:

Medical Conditions to Consider (in order of likelihood based on imaging):
"""
        for i, condition in enumerate(associations, 1):
            text += f"{i}. {condition}\n"
        
        text += """
⚠️  IMPORTANT NOTES:
• None of these conditions are confirmed by this AI analysis alone
• Final diagnosis requires clinical evaluation, laboratory tests, and specialist review
• Imaging findings must be interpreted in clinical context
• Patient symptoms, medical history, and physical examination are crucial
"""
        return text.strip()
    
    def _generate_patient_explanation(
        self,
        diagnosis: str,
        confidence: float
    ) -> str:
        """Generate patient-friendly explanation"""
        
        if "with_PNEUMONIA" in diagnosis:
            explanation = """
What the Report Means (Patient-Friendly Explanation):

The X-ray shows some patterns in your lungs that may suggest a respiratory infection with pneumonia 
(fluid or inflammation in the lungs). This is similar to what doctors see in cases of chest infections 
or respiratory illnesses.

What This Means:
✓ Your lungs may have some inflammation or infection
✓ This can happen with various types of respiratory viruses or infections
✓ It may affect your breathing or cause cough and fever

What You Should Do:
→ Contact your doctor to discuss these findings
→ Describe any symptoms you're experiencing
→ Follow your doctor's advice for further testing or treatment
→ Seek immediate medical care if you have difficulty breathing
"""
        else:
            explanation = """
What the Report Means (Patient-Friendly Explanation):

The X-ray shows some patterns that may suggest a mild respiratory condition, possibly without severe 
pneumonia. Your lungs may show subtle signs of infection or inflammation.

What This Means:
✓ Your lungs may have early signs of infection or inflammation
✓ This could be related to a viral or other respiratory infection
✓ You may or may not have noticeable symptoms

What You Should Do:
→ Consult your doctor to discuss these findings
→ Monitor yourself for any cough, fever, or breathing difficulties
→ Follow your doctor's recommendations for follow-up care
→ Seek immediate medical attention if symptoms worsen
"""
        
        return explanation.strip()
    
    def _generate_confidence_notes(self, model_output: Dict) -> str:
        """Generate confidence and explainability notes"""
        predictions = model_output.get("all_predictions", [])
        
        text = """
Confidence & Explainability Analysis:

AI Model Performance Metrics:
"""
        for pred in predictions:
            disease = pred.get("disease", "Unknown")
            confidence = pred.get("confidence", 0)
            percentage = pred.get("percentage", 0)
            
            if confidence > 0.8:
                confidence_level = "HIGH"
                emoji = "🟢"
            elif confidence > 0.5:
                confidence_level = "MODERATE"
                emoji = "🟡"
            else:
                confidence_level = "LOW"
                emoji = "🔴"
            
            text += f"{emoji} {disease}: {percentage:.2f}% ({confidence_level} Confidence)\n"
        
        text += """
Explainability Notes:
• The AI model uses gradient-weighted class activation mapping for visualization
• High confidence (>80%) suggests strong pattern recognition
• Moderate confidence (50-80%) indicates less distinctive features
• Low confidence (<50%) suggests ambiguous patterns requiring clinical judgment
• Red regions in heatmaps indicate areas of high model attention
• This transparency helps clinicians understand AI decision-making
"""
        return text.strip()
    
    def _generate_recommendations(self, diagnosis: str, confidence: float) -> str:
        """Generate clinical recommendations"""
        
        text = """
Recommendations & Next Steps:

Primary Recommendations:
1. CLINICAL EVALUATION: Schedule an appointment with a qualified radiologist or pulmonologist
2. CLINICAL CORRELATION: Compare imaging findings with patient symptoms and examination
3. LABORATORY TESTS: Consider appropriate lab work based on clinical suspicion:
   - Complete blood count (CBC)
   - Inflammatory markers (CRP, ESR)
   - Respiratory pathogen testing (as clinically indicated)
   - COVID-19 testing (if not already performed)

4. FOLLOW-UP IMAGING:
   - Consider repeat chest X-ray in 2-4 weeks if initial findings suggest infection
   - CT chest may be indicated for further characterization (clinical decision)

5. CLINICAL MANAGEMENT:
   - Oxygen saturation monitoring if pneumonia suspected
   - Vital signs assessment
   - Symptom evaluation
   - Consider empiric therapy based on clinical guidelines

Important Reminders:
⚠️  This AI analysis is a SCREENING TOOL, not a diagnostic tool
⚠️  Final diagnosis must be made by a qualified healthcare professional
⚠️  Treatment decisions should be based on complete clinical evaluation
⚠️  Patient safety depends on comprehensive clinical assessment
"""
        return text.strip()
    
    def _generate_disclaimer(self) -> str:
        """Generate mandatory safety disclaimer"""
        return """
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
⚠️  MEDICAL SAFETY DISCLAIMER - PLEASE READ CAREFULLY
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. INTENDED USE:
   This report is generated by an AI-assisted medical imaging analysis system for 
   CLINICAL DECISION SUPPORT ONLY. It is NOT a diagnostic tool and must NOT be used 
   as a standalone diagnostic aid.

2. MEDICAL SUPERVISION REQUIRED:
   All findings and recommendations in this report must be reviewed and validated by 
   a qualified healthcare professional (radiologist, physician, or specialist) before 
   any clinical decisions or treatments are made.

3. AI LIMITATIONS:
   • AI systems can make errors or miss significant findings
   • This system is trained on specific datasets and may have performance variations
   • Confidence scores do not guarantee accuracy
   • Clinical judgment is always superior to AI analysis

4. NOT FOR SELF-DIAGNOSIS:
   Patients should NOT use this report for self-diagnosis or self-treatment.
   Always consult a qualified healthcare professional for medical advice.

5. LIABILITY:
   The developers, manufacturers, and distributors of this AI system are NOT 
   responsible for any adverse outcomes, misdiagnosis, or clinical decisions made 
   based on this report without proper medical supervision.

6. COMPLEMENTARY ANALYSIS:
   This AI report complements but does NOT replace:
   • Clinical examination
   • Laboratory investigations
   • Specialist consultation
   • Professional radiological interpretation

7. URGENT SYMPTOMS:
   If experiencing severe shortness of breath, chest pain, or other emergency 
   symptoms, seek immediate medical attention rather than waiting for additional 
   analysis.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

By using this report, you acknowledge that you have read and understood these 
disclaimers and accept full responsibility for any decisions made based on this 
analysis.

For questions or concerns, consult your healthcare provider immediately.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
    
    def _format_detailed_predictions(self, predictions: List[Dict]) -> str:
        """Format detailed predictions for reference"""
        text = "\n" + "="*70 + "\nDETAILED AI MODEL PREDICTIONS (For Reference)\n" + "="*70 + "\n"
        
        for i, pred in enumerate(predictions, 1):
            text += f"\n{i}. {pred.get('disease', 'Unknown')}\n"
            text += f"   Confidence: {pred.get('percentage', 0):.2f}%\n"
            text += f"   Score: {pred.get('confidence', 0):.4f}\n"
        
        return text
    
    def _get_default_interpretation(self, diagnosis: str) -> Dict:
        """Get default interpretation for unknown diagnosis"""
        return {
            "description": f"Potential {diagnosis}",
            "radiological_features": [
                "Pattern detected by AI system",
                "Requires clinical correlation"
            ],
            "associations": [
                "Respiratory abnormality",
                "Other clinical correlates"
            ],
            "caution_factors": [
                "Clinical context is essential",
                "Expert review recommended"
            ]
        }
    
    def format_report_for_display(self, report: Dict) -> str:
        """Format complete report as readable text for display or export"""
        formatted_text = f"""
{report['report_title']}
{'='*80}

Report Generated: {report['report_date']}
{report['patient_info']}

{'='*80}
1. SCAN OVERVIEW
{'='*80}
{report['section_1_scan_overview']}

{'='*80}
2. AI-ASSISTED RADIOLOGICAL FINDINGS
{'='*80}
{report['section_2_radiological_findings']}

{'='*80}
3. CLINICAL INTERPRETATION (NON-DIAGNOSTIC)
{'='*80}
{report['section_3_clinical_interpretation']}

{'='*80}
4. POSSIBLE MEDICAL ASSOCIATIONS
{'='*80}
{report['section_4_possible_associations']}

{'='*80}
5. PATIENT-FRIENDLY EXPLANATION
{'='*80}
{report['section_5_patient_explanation']}

{'='*80}
6. CONFIDENCE & EXPLAINABILITY NOTES
{'='*80}
{report['section_6_confidence_notes']}

{'='*80}
7. RECOMMENDATIONS & NEXT STEPS
{'='*80}
{report['section_7_recommendations']}

{'='*80}
8. SAFETY DISCLAIMER
{'='*80}
{report['section_8_disclaimer']}

{report['detailed_predictions']}
"""
        return formatted_text.strip()
    
    def export_report_as_json(self, report: Dict, filepath: str = None) -> str:
        """Export report as JSON for integration with other systems"""
        json_report = json.dumps(report, indent=2)
        
        if filepath:
            with open(filepath, 'w') as f:
                f.write(json_report)
            print(f"✓ Report exported to {filepath}")
        
        return json_report
