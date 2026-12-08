from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import json
import os
from agent_system import AgenticRAGSystem
from naive_rag import NaiveDenseRAG

app = FastAPI(
    title="MediTrace RAG: Autonomous Multi-Agent Clinical & Regulatory Triage Assistant",
    description="IE-473 Complex Engineering Problem (CEP) - Agentic RAG System for Healthcare Compliance",
    version="1.0.0"
)

agent_system = AgenticRAGSystem()
naive_system = NaiveDenseRAG()

class QueryRequest(BaseModel):
    query: str
    mode: Optional[str] = "agentic"  # "agentic" or "naive"

class CitationModel(BaseModel):
    doc_id: str
    section: str
    effective_date: Optional[str] = None
    authority_level: Optional[str] = None

class QueryResponse(BaseModel):
    query: str
    mode: str
    final_response: str
    citations: List[CitationModel]
    execution_trace: Optional[dict] = None

@app.get("/")
def read_root():
    return {
        "title": "MediTrace RAG API",
        "group_members": ["Ayesha", "Haroon", "Mustafa", "Israr"],
        "course": "IE-473 Artificial Intelligence (Undergraduate Level)",
        "status": "Active & Operational"
    }

@app.post("/api/v1/query", response_model=QueryResponse)
def execute_query(req: QueryRequest):
    if req.mode == "naive":
        res = naive_system.run_query(req.query)
        return {
            "query": req.query,
            "mode": "naive",
            "final_response": res["final_response"],
            "citations": res["citations"],
            "execution_trace": None
        }
    else:
        trace = agent_system.run_query(req.query)
        return {
            "query": req.query,
            "mode": "agentic",
            "final_response": trace["final_response"],
            "citations": trace.get("citations", []),
            "execution_trace": trace
        }

@app.get("/api/v1/evaluation")
def get_evaluation_results():
    eval_file = "evaluation_results.json"
    if os.path.exists(eval_file):
        with open(eval_file, "r", encoding="utf-8") as f:
            return json.load(f)
    raise HTTPException(status_code=404, detail="Evaluation results not found.")
