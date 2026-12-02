
from ai_service import analyze_document_groq
import json
import time

sample_document = """
NORTHSTAR MEDICAL LABORATORY
FICTIONAL DEMO DOCUMENT

Patient: Alex Morgan
Document date: 2026-11-19

Complete Blood Count (CBC)

Hemoglobin: 14.2 g/dL
Reference range: 13.5-17.5 g/dL

White Blood Cells: 7.5 x10^9/L
Reference range: 4.0-11.0 x10^9/L

Platelets: 250 x10^9/L
Reference range: 150-400 x10^9/L

This is a fictional document for software testing.
Not intended for clinical use.
"""

start = time.perf_counter()

result = analyze_document_groq(sample_document)

duration = time.perf_counter() - start

print(json.dumps(result, indent=4, ensure_ascii=False))
print(f"\nProcessing time: {duration:.2f} seconds")
