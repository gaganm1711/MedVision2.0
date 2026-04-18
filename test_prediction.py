from inference import XRayDiagnosisInference
from config import PATHS

print("Loading model...")
inf = XRayDiagnosisInference(PATHS['chest_model'])

print("Making prediction...")
result = inf.predict('data/test/covid_without_PNEUMONIA/cwop(1).jpg')

print('\n✅ Prediction successful!')
print('='*50)
print('Disease:', result['primary_diagnosis'])
print('Confidence:', f"{result['primary_confidence']*100:.2f}%")
print('\nAll predictions:')
for pred in result['all_predictions']:
    print(f"  - {pred['disease']}: {pred['percentage']:.2f}%")
print('='*50)
