"""
Phase 3A evaluation: citation validity and schema compliance, via the real
rag_chain.ask() (never a mock path) - one generation call per question, no
RAGAS judge involved. Cheaper than evals/run_eval.py's full pipeline (~19
OpenAI calls per question), but not free like evals/retrieval_eval.py
(zero calls) - this is measuring generation-time behavior (the structured
citation schema from llm_service.py), which requires an actual generation
call per question.

- Citation validity: of the citation_ids the model emitted across all
  claims, what fraction belong to a chunk_id that was actually in the
  retrieved context for that question? Computed per-question by
  LLMService._validate_citations and carried through rag_chain.ask()'s
  response dict.
- Schema compliance: what fraction of responses parsed as a valid
  {answer, claims: [...]} structure at all? Under OpenAI's strict
  structured-output mode this should be 1.0 in practice - a value below
  that means something is actually wrong, not model creativity.

Citation *coverage* (did every claim that needed one get one) is
deliberately not measured here - see PROJECT_PLAN.md's 3A section for why
that's a manual spot-check for now, not an automated metric.

Usage:
    .venv/bin/python -m evals.citation_eval
"""
import json
from datetime import datetime, timezone
from pathlib import Path

from app.services.llm_service import PROMPT_VERSION
from app.services.rag_chain import get_rag_chain
from evals.gold_metrics import _mean
from evals.questions import evaluation_questions

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def main():
    rag_chain = get_rag_chain()
    rows = []
    failures = []

    for i, item in enumerate(evaluation_questions, 1):
        query = item["user_input"]
        print(f"[{i}/{len(evaluation_questions)}] {query}")

        try:
            result = rag_chain.ask(query=query, source_ids=item["source_ids"], n_results=3)
        except Exception as e:
            print(f"   FAILED: {e}")
            failures.append({"user_input": query, "error": str(e)})
            continue

        retrieved_ids = {d["chunk_id"] for d in result["retrieved_documents"]}
        invalid_citations = sorted({
            cid
            for claim in result["claims"]
            for cid in claim.get("citation_ids", [])
            if cid not in retrieved_ids
        })

        rows.append({
            "user_input": query,
            "category": item["category"],
            "schema_valid": result["schema_valid"],
            "citation_validity": result["citation_validity"],
            "num_claims": len(result["claims"]),
            "num_citations": sum(len(c.get("citation_ids", [])) for c in result["claims"]),
            "invalid_citations": invalid_citations,
            "answer": result["answer"],
            "claims": result["claims"],
        })

    print(f"\n{len(rows)} scored, {len(failures)} failed")

    aggregate = {
        "schema_compliance": _mean([1.0 if r["schema_valid"] else 0.0 for r in rows]),
        "citation_validity": _mean([r["citation_validity"] for r in rows]),
        "mean_claims_per_answer": _mean([r["num_claims"] for r in rows]),
        "mean_citations_per_answer": _mean([r["num_citations"] for r in rows]),
        "questions_with_invalid_citations": sum(1 for r in rows if r["invalid_citations"]),
    }

    print("\nAggregate:")
    for name, value in aggregate.items():
        print(f"  {name}: {value}")

    flagged = [r for r in rows if r["invalid_citations"]]
    if flagged:
        print("\nQuestions with invalid citation_ids (not in retrieved set):")
        for r in flagged:
            print(f"  - {r['user_input']}: {r['invalid_citations']}")

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"citation_eval_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    out_path.write_text(json.dumps({
        "prompt_version": PROMPT_VERSION,
        "aggregate": aggregate,
        "failures": failures,
        "per_question": rows,
    }, indent=2))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
