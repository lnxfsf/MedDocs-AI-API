from ai_service import analyze_document

sample_document = """
LABORATORY TEST REPORT

Patient: John Doe
Date: 2026-11-20

Complete Blood Count:

Hemoglobin: 14.2 g/dL
White Blood Cells: 7.5 x10^9/L
Platelets: 250 x10^9/L

The results are within the reference ranges
provided by the laboratory.
"""

result = analyze_document(sample_document)

print("\nAI ANALYSIS:")
print(result)
