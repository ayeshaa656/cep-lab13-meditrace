# MediTrace RAG: Autonomous Multi-Agent Clinical & Regulatory Triage Assistant

**Course:** IE-473 Artificial Intelligence (Undergraduate Level)  
**Topic:** Agentic Retrieval-Augmented Generation (Agentic RAG)  
**Group Members:** Aiman Lakho, Ayesha, Haroon, Mustafa, Israr  

---

## 1. Project Overview & Executive Summary
Healthcare compliance officers and hospital clinical pharmacists routinely cross-reference dense multi-modal documentation before approving new treatment protocols or drug-formulary updates. Standard single-pass RAG pipelines fail in this high-stakes environment due to naive vector search missing exact drug codes, conflicting policies across publication dates causing outdated synthesis, and inability to handle multi-hop query decomposition or self-correction.

**MediTrace RAG** solves these bottlenecks by implementing an autonomous 4-node agentic state machine combined with a hybrid retrieval subsystem (BM25 + RRF + temporal metadata filtering), strict citation guardrails, zero-hallucination abstention policies, and comprehensive JSON tracing evaluated over a 50-question benchmark suite.

---

## 2. System Architecture & Components

### 2.1 Knowledge Corpus & Ingestion (`corpus_data/`, `build_corpus.py`)
- Curates 50 authentic clinical trial PDFs, FDA drug safety advisories, pharmacokinetic tables, and synthetic hospital SOPs.
- Embeds **8 explicit temporal conflict pairs** where newer federal advisories supersede older hospital SOPs (e.g., Warfarin loading doses, Gentamicin renal adjustments).

### 2.2 Hybrid Retrieval Subsystem (`retrieval.py`)
- Combines sparse lexical BM25 retrieval with metadata filtering (effective date, authority level, category).

### 2.3 Autonomous Agentic Control Loop (`agent_system.py`)
1. **Planner & Query Decomposer:** Classifies queries into simple factual, multi-hop, temporal check, or out-of-scope traps.
2. **Tool-Use & Retrieval Router:** Dynamically routes queries to appropriate document indices.
3. **Relevance & Conflict Grader:** Resolves temporal policy supersession by prioritizing the latest effective dates.
4. **Grounded Synthesizer & Citation Verifier:** Produces responses with inline chunk-level citations `[DocID, Section, Date]` and enforces abstention on unverified/off-corpus queries.

---

## 3. How to Run the System

### Installation
```bash
pip install fastapi uvicorn pydantic rank-bm25 pandas numpy requests pytest streamlit python-docx
```

### Build Corpus & Run Evaluation Suite
```bash
python build_corpus.py
python run_evaluation.py
```

### Start FastAPI Backend API
```bash
uvicorn app:app --reload --port 8000
```

### Start Streamlit Interactive UI / Trace Viewer
```bash
streamlit run app_ui.py
```

### Generate IEEE-Style Technical Report (.docx)
```bash
python generate_report.py
```
*(Saved as `MediTrace_RAG_CEP_Report.docx`)*
