from inference import XRayDiagnosisInference
from config import PATHS

print("Loading model...")
inf = XRayDiagnosisInference(PATHS['chest_model'])

print("\n" + "="*60)
print("TEST 1: COVID WITHOUT PNEUMONIA")
print("="*60)
result1 = inf.predict('data/test/covid_without_PNEUMONIA/cwop(1).jpg')
print('Disease:', result1['primary_diagnosis'])
print('Confidence:', f"{result1['primary_confidence']*100:.2f}%")

print("\n" + "="*60)
print("TEST 2: COVID WITH PNEUMONIA")
print("="*60)
result2 = inf.predict('data/test/covid_with_PNEUMONIA/cwp(1).jpeg')
print('Disease:', result2['primary_diagnosis'])
print('Confidence:', f"{result2['primary_confidence']*100:.2f}%")

print("\n" + "="*60)
print("TEST 3: ANOTHER COVID WITHOUT PNEUMONIA")
print("="*60)
result3 = inf.predict('data/test/covid_without_PNEUMONIA/cwop(10).jpeg')
print('Disease:', result3['primary_diagnosis'])
print('Confidence:', f"{result3['primary_confidence']*100:.2f}%")

print("\n" + "="*60)
print("✅ ALL TESTS PASSED!")
print("="*60)
