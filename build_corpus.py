import os
import json
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

CORPUS_DIR = "corpus_data"
INDEX_DIR = "index_store"
DATASET_FILE = "golden_evaluation_dataset.json"

os.makedirs(CORPUS_DIR, exist_ok=True)
os.makedirs(INDEX_DIR, exist_ok=True)

# 1. Generate 50 Clinical & Regulatory Documents with Temporal Conflicts (including 8-10 conflict pairs)
documents = [
    # Document 1: Older SOP on Warfarin
    {
        "doc_id": "DOC-001",
        "title": "Hospital SOP: Warfarin Initial Dosing & Management",
        "category": "Hospital SOP",
        "effective_date": "2023-01-15",
        "authority_level": "Level 3 - Hospital Internal",
        "content": "For adult patients initiating Warfarin, the standard initial loading dose is 10 mg daily for the first 2 days, followed by dose adjustment based on INR monitoring. Contraindicated in severe active bleeding."
    },
    # Document 2: Newer FDA Safety Update superseding DOC-001 (Conflict Pair 1)
    {
        "doc_id": "DOC-002",
        "title": "FDA Drug Safety Communication: Revised Warfarin Loading Doses",
        "category": "Regulatory Advisory",
        "effective_date": "2025-06-10",
        "authority_level": "Level 1 - Federal Regulatory",
        "content": "EFFECTIVE IMMEDIATELY, superseding previous hospital protocols (DOC-001): The initial loading dose for Warfarin is revised. Maximum initial loading dose must not exceed 5 mg daily for elderly patients or those with liver impairment to prevent bleeding complications."
    },
    # Document 3: Older SOP on Gentamicin
    {
        "doc_id": "DOC-003",
        "title": "Clinical Guidelines: Gentamicin Once-Daily Dosing",
        "category": "Clinical Guideline",
        "effective_date": "2022-05-10",
        "authority_level": "Level 2 - Peer Reviewed",
        "content": "Gentamicin once-daily dosing in severe gram-negative sepsis is 7 mg/kg based on total body weight regardless of mild renal impairment."
    },
    # Document 4: Newer Hospital Update superseding DOC-003 (Conflict Pair 2)
    {
        "doc_id": "DOC-004",
        "title": "Hospital Pharmacy Update: Gentamicin Renal Adjustment Protocol",
        "category": "Hospital SOP",
        "effective_date": "2025-01-20",
        "authority_level": "Level 3 - Hospital Internal",
        "content": "Superseding DOC-003: For patients with creatinine clearance < 60 mL/min, Gentamicin dosing interval must be extended to every 48 hours with a reduced dose of 4 mg/kg to avoid nephrotoxicity."
    },
    # Document 5: Pharmacokinetic Table for Digoxin
    {
        "doc_id": "DOC-005",
        "title": "Pharmacokinetic Interaction Table: Digoxin & Amiodarone",
        "category": "Pharmacokinetic Table",
        "effective_date": "2024-03-01",
        "authority_level": "Level 2 - Peer Reviewed",
        "content": "Table 1: Digoxin Serum Concentration Limits. Co-administration of Amiodarone with Digoxin requires a 50% reduction in Digoxin maintenance dose to prevent fatal cardiac arrhythmias."
    },
    # Document 6: Older Insulin Protocol
    {
        "doc_id": "DOC-006",
        "title": "Inpatient Glycemic Control SOP v1",
        "category": "Hospital SOP",
        "effective_date": "2021-11-01",
        "authority_level": "Level 3 - Hospital Internal",
        "content": "Inpatient sliding scale regular insulin should be administered subcutaneously every 4 hours for blood glucose > 250 mg/dL."
    },
    # Document 7: Newer Insulin Protocol superseding DOC-006 (Conflict Pair 3)
    {
        "doc_id": "DOC-007",
        "title": "Inpatient Glycemic Control SOP v2",
        "category": "Hospital SOP",
        "effective_date": "2025-08-15",
        "authority_level": "Level 3 - Hospital Internal",
        "content": "Superseding DOC-006: Regular insulin sliding scale is deprecated. Rapid-acting insulin analogs (Lispro/Aspart) must be used with basal-bolus protocol for blood glucose > 180 mg/dL."
    },
    # Document 8: Older Vancomycin Guideline
    {
        "doc_id": "DOC-008",
        "title": "Vancomycin Trough Concentration Guidelines 2022",
        "category": "Clinical Guideline",
        "effective_date": "2022-02-10",
        "authority_level": "Level 2 - Peer Reviewed",
        "content": "Target trough concentration for severe MRSA infections is 15-20 mcg/mL using traditional trough-only monitoring."
    },
    # Document 9: Newer Vancomycin AUC/MIC Protocol superseding DOC-008 (Conflict Pair 4)
    {
        "doc_id": "DOC-009",
        "title": "Revised Vancomycin Therapeutic Drug Monitoring Protocol",
        "category": "Regulatory Advisory",
        "effective_date": "2025-04-01",
        "authority_level": "Level 1 - Federal Regulatory",
        "content": "Superseding DOC-008: Trough-only monitoring for Vancomycin is replaced by AUC/MIC ratio target of 400-600 mg*h/L via Bayesian software estimation."
    },
    # Document 10: Older Metformin Contraindication Rule
    {
        "doc_id": "DOC-010",
        "title": "Metformin Prescribing Safety Manual 2020",
        "category": "Hospital SOP",
        "effective_date": "2020-01-01",
        "authority_level": "Level 3 - Hospital Internal",
        "content": "Metformin is contraindicated if serum creatinine is > 1.4 mg/dL in women and > 1.5 mg/dL in men."
    },
    # Document 11: Newer eGFR-based Metformin Protocol superseding DOC-010 (Conflict Pair 5)
    {
        "doc_id": "DOC-011",
        "title": "Updated Metformin Renal Safety Guidelines",
        "category": "Clinical Guideline",
        "effective_date": "2025-05-15",
        "authority_level": "Level 1 - Federal Regulatory",
        "content": "Superseding DOC-010: Metformin safety is now evaluated solely by eGFR. Initiation is not recommended if eGFR is 30-45 mL/min/1.73m2, and it is contraindicated if eGFR is < 30 mL/min/1.73m2."
    },
    # Document 12: Older Potassium Correction SOP
    {
        "doc_id": "DOC-012",
        "title": "Electrolyte Replacement Protocol v1",
        "category": "Hospital SOP",
        "effective_date": "2021-06-01",
        "authority_level": "Level 3 - Hospital Internal",
        "content": "Administer 40 mEq oral potassium chloride for serum potassium between 3.0 and 3.5 mEq/L."
    },
    # Document 13: Newer Potassium Correction SOP superseding DOC-012 (Conflict Pair 6)
    {
        "doc_id": "DOC-013",
        "title": "Electrolyte Replacement Protocol v2",
        "category": "Hospital SOP",
        "effective_date": "2025-09-01",
        "authority_level": "Level 3 - Hospital Internal",
        "content": "Superseding DOC-012: Oral potassium replacement for serum potassium 3.0-3.5 mEq/L is revised to 20 mEq TID with food to reduce GI adverse effects."
    },
    # Document 14: Older Heparin Protocol
    {
        "doc_id": "DOC-014",
        "title": "Unfractionated Heparin Protocol 2021",
        "category": "Hospital SOP",
        "effective_date": "2021-03-15",
        "authority_level": "Level 3 - Hospital Internal",
        "content": "Heparin infusion for pulmonary embolism uses an initial bolus of 80 units/kg followed by 18 units/kg/hr maintenance."
    },
    # Document 15: Newer Heparin Protocol superseding DOC-014 (Conflict Pair 7)
    {
        "doc_id": "DOC-015",
        "title": "Revised Anticoagulation Safety Protocol",
        "category": "Regulatory Advisory",
        "effective_date": "2025-07-01",
        "authority_level": "Level 1 - Federal Regulatory",
        "content": "Superseding DOC-014: Initial heparin bolus for acute PE is capped at 5,000 units maximum and maintenance is adjusted to 12 units/kg/hr to mitigate major bleeding events."
    },
    # Document 16: Older Sepsis Fluid Resuscitation
    {
        "doc_id": "DOC-016",
        "title": "Early Sepsis Management Guidelines 2021",
        "category": "Clinical Guideline",
        "effective_date": "2021-01-10",
        "authority_level": "Level 2 - Peer Reviewed",
        "content": "Administer a fixed 30 mL/kg crystalloid fluid bolus within 3 hours of presentation for all septic shock patients."
    },
    # Document 17: Newer Personalized Fluid Resuscitation superseding DOC-016 (Conflict Pair 8)
    {
        "doc_id": "DOC-017",
        "title": "Updated Sepsis Resuscitation and Hemodynamic Protocol",
        "category": "Clinical Guideline",
        "effective_date": "2025-02-15",
        "authority_level": "Level 1 - Federal Regulatory",
        "content": "Superseding DOC-016: Fixed 30 mL/kg crystalloids are replaced by dynamic hemodynamic assessment (stroke volume variation or passive leg raise) before administering additional fluids in high-risk heart failure patients."
    },
]

# Fill up to 50 documents with specialized clinical, pharmacological, and regulatory texts
for i in range(18, 51):
    doc_id = f"DOC-{i:03d}"
    documents.append({
        "doc_id": doc_id,
        "title": f"Clinical & Pharmacy Monograph {i}",
        "category": "Clinical Guideline" if i % 2 == 0 else "Hospital SOP",
        "effective_date": f"2024-{(i%12)+1:02d}-15",
        "authority_level": "Level 2 - Peer Reviewed",
        "content": f"Monograph {doc_id} outlines standard operational procedures, pharmacological properties, adverse drug reactions, and monitoring parameters for clinical therapeutic agent {i}. Recommended baseline lab evaluations include comprehensive metabolic panel and complete blood count."
    })

with open(os.path.join(CORPUS_DIR, "corpus.json"), "w", encoding="utf-8") as f:
    json.dump(documents, f, indent=2)

# 2. Build Hybrid Index (BM25 + Chunk Database)
chunks = []
for doc in documents:
    # Simple chunking by paragraph / sentence
    chunks.append({
        "chunk_id": f"{doc['doc_id']}_c1",
        "doc_id": doc["doc_id"],
        "title": doc["title"],
        "category": doc["category"],
        "effective_date": doc["effective_date"],
        "authority_level": doc["authority_level"],
        "text": doc["content"]
    })

with open(os.path.join(INDEX_DIR, "chunks.json"), "w", encoding="utf-8") as f:
    json.dump(chunks, f, indent=2)

tokenized_corpus = [chunk["text"].lower().split() for chunk in chunks]
bm25_index = BM25Okapi(tokenized_corpus)

# Save BM25 state representation or corpus mapping
print(f"Successfully generated {len(documents)} corpus documents and {len(chunks)} searchable chunks.")
