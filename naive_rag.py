import json
import os
from retrieval import HybridRetriever

class NaiveDenseRAG:
    def __init__(self):
        with open("index_store/chunks.json", "r", encoding="utf-8") as f:
            self.chunks = json.load(f)

    def run_query(self, query: str) -> dict:
        # Naive keyword / text match without date filtering or conflict resolution
        query_terms = set(query.lower().split())
        best_chunk = self.chunks[0]
        max_overlap = -1
        for chunk in self.chunks:
            chunk_terms = set(chunk["text"].lower().split())
            overlap = len(query_terms.intersection(chunk_terms))
            if overlap > max_overlap:
                max_overlap = overlap
                best_chunk = chunk

        return {
            "query": query,
            "final_response": best_chunk["text"],
            "citations": [{"doc_id": best_chunk["doc_id"], "section": best_chunk["title"]}]
        }
