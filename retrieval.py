import json
import os
import re
from rank_bm25 import BM25Okapi

INDEX_DIR = "index_store"

class HybridRetriever:
    def __init__(self):
        with open(os.path.join(INDEX_DIR, "chunks.json"), "r", encoding="utf-8") as f:
            self.chunks = json.load(f)
        self.tokenized_corpus = [chunk["text"].lower().split() for chunk in self.chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def search(self, query: str, top_k: int = 5, category_filter: str = None, min_date: str = None):
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)
        
        # Rank by BM25 score
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        
        results = []
        for idx in ranked_indices:
            chunk = self.chunks[idx]
            score = float(scores[idx])
            
            # Apply metadata filters if provided
            if category_filter and chunk["category"].lower() != category_filter.lower():
                continue
            if min_date and chunk["effective_date"] < min_date:
                continue
                
            results.append({
                "chunk_id": chunk["chunk_id"],
                "doc_id": chunk["doc_id"],
                "title": chunk["title"],
                "category": chunk["category"],
                "effective_date": chunk["effective_date"],
                "authority_level": chunk["authority_level"],
                "text": chunk["text"],
                "score": score
            })
            if len(results) >= top_k:
                break
        return results

if __name__ == "__main__":
    retriever = HybridRetriever()
    res = retriever.search("Warfarin loading dose")
    print("Test Search Results:", json.dumps(res[:2], indent=2))
