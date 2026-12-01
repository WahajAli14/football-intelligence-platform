"""
Phase 3B-1: frozen retrieval snapshot for manual evidence labeling.

This captures exactly what RAGChain.retrieve() returns for each of the 23
questions in evals/questions.py - full chunk text, not just chunk_id - so a
human reviewer can judge evidence sufficiency without re-querying ChromaDB
and without ever looking at a generated answer (that would let the model's
own behavior contaminate the ground truth it's later graded against).

Deliberately a SEPARATE artifact from evals/citation_eval.py's output - the
existing Phase 1/2/3A evaluation records stay untouched. Zero OpenAI calls:
retrieve() only touches ChromaDB's local embedding model (+ BM25 when
retrieval_mode="hybrid"/"rerank"), never the LLM.

Frozen for this snapshot (recorded per-question and worth restating here):
- retrieval_mode: "dense" (DEFAULT_RETRIEVAL_MODE, app/config/rag.py)
- top_k: 3 (matches evals/citation_eval.py's n_results=3, so this snapshot
  describes the exact retrieval behind the already-committed 3A answers)
- corpus: app/config/source.py's actual production collections
  ("football_docs_chunked", "ucl_technical_report_2025") - NOT the "_v2"
  cleaned collections. See the Phase 3B-1 report: despite EVAL_FINDINGS.md
  describing v2 chunking as a confirmed win "kept regardless of the hybrid
  outcome," app/config/source.py was never repointed at the "_v2"
  collections, so production (and this snapshot, and 3A's eval) actually
  runs on the original, uncleaned chunking. Recorded as-is, not silently
  "fixed" by switching corpora out from under an unrelated eval.

Usage:
    .venv/bin/python -m evals.retrieval_snapshot
"""
import json
from datetime import datetime, timezone
from pathlib import Path

from app.config.rag import DEFAULT_RETRIEVAL_MODE
from app.config.source import KNOWLEDGE_SOURCES
from app.services.llm_service import PROMPT_VERSION
from app.services.rag_chain import get_rag_chain
from evals.questions import evaluation_questions

RESULTS_DIR = Path(__file__).resolve().parent / "results"
TOP_K = 3


def main():
    rag_chain = get_rag_chain()
    snapshot = []

    for i, item in enumerate(evaluation_questions, 1):
        query = item["user_input"]
        question_id = f"Q{i:02d}"
        print(f"[{question_id}] {query}")

        retrieved = rag_chain.retrieve(
            query=query,
            source_ids=item["source_ids"],
            n_results=TOP_K,
            retrieval_mode=DEFAULT_RETRIEVAL_MODE,
        )

        chunks = []
        for rank, doc in enumerate(retrieved, 1):
            chunks.append({
                "rank": rank,
                "chunk_id": doc["chunk_id"],
                "text": doc["document"],
                "title": doc["metadata"].get("title"),
                "parent_id": doc["metadata"].get("parent_id"),
                "similarity_score": doc.get("similarity_score"),
            })

        snapshot.append({
            "question_id": question_id,
            "user_input": query,
            "category": item["category"],
            "source_ids": item["source_ids"],
            "retrieval_mode": DEFAULT_RETRIEVAL_MODE,
            "top_k": TOP_K,
            "collections": {
                sid: KNOWLEDGE_SOURCES[sid]["collection"] for sid in item["source_ids"]
            },
            "generator_prompt_version": PROMPT_VERSION,
            "retrieved_chunks": chunks,
        })

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"retrieval_snapshot_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    out_path.write_text(json.dumps({
        "frozen_config": {
            "retrieval_mode": DEFAULT_RETRIEVAL_MODE,
            "top_k": TOP_K,
            "generator_prompt_version": PROMPT_VERSION,
            "note": (
                "Corpus is app/config/source.py's production collections "
                "(original chunking) - NOT the '_v2' cleaned collections "
                "used by evals/retrieval_eval.py and evals/run_eval.py. "
                "See Phase 3B-1 report."
            ),
        },
        "questions": snapshot,
    }, indent=2))
    print(f"\nSaved {len(snapshot)} question snapshots to {out_path}")


if __name__ == "__main__":
    main()
