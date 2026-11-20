# Football Intelligence Platform

## Product Statement

Football Intelligence Platform is a tactical intelligence assistant that helps
football analysts research, compare, and explain football information using
grounded evidence from multiple knowledge sources.

## Project Identity

- Project name: Football Intelligence Platform
- Local folder: football-intelligence-platform
- GitHub repository: football-intelligence-platform

## End Goal

Build a production-oriented AI platform for football knowledge and tactical
intelligence that can:

- ingest and manage multiple football knowledge sources
- retrieve information accurately across documents and structured sources
- generate grounded answers with citations
- evaluate retrieval and generation quality
- support metadata-aware, hybrid, and reranked retrieval
- maintain conversational memory safely
- expose capabilities through APIs and MCP
- evolve into an agentic football intelligence system with specialized agents
- be deployable, observable, secure, and maintainable

RAG is the foundation of the project, not the final product.

## Table of Contents

- Project Identity
- Product Statement
- End Goal
- Core Architecture
- Current Technology Stack
- Security Principles From the Beginning
- Current Baseline Configuration
- Current Progress
- Phase 1 - Evaluation Baseline
- Retrieval Experiment Discipline
- Phase 2 - Retrieval Quality
- Phase 3 - Context, Grounding and Advanced Guardrails
- Failure Handling
- Phase 4 - Conversation and Memory
- Phase 5 - Ingestion Platform
- Embedding / Index Version Migration
- Phase 6 - Production Engineering
- Phase 7 - Security and Permissions
- Phase 8 - User-Facing Football Intelligence Workflows
- Phase 9 - MCP Interface & Tool Exposure
- Phase 10 - V1 Portfolio Documentation
- V2 - Tools and Single-Agent Intelligence
- JEV Note
- V3 - Advanced Intelligence
- Ongoing Production Optimization
- Final Target Architecture
- Portfolio Goal
- High-Level Roadmap
- Guiding Principles
- Architectural Layering and Separation of Concerns
- Versioned Completion Targets
- Final Product Principle
- Canonical Rules
- Immediate Execution Path

## 1. Core Architecture

```text
Users / Client
      |
      v
FastAPI
      |
      v
RAG / Intelligence Orchestrator
      |
      +-------------------------+
      |                         |
      v                         v
Retrieval Layer            LLM Layer
      |                         ^
      v                         |
Vector / BM25 / Reranker        |
      |                         |
      +------ Context ----------+
                |
                v
          Grounded LLM
                |
                v
         Grounding / QA
```

Knowledge Sources:

- PDFs
- football profiles
- future structured football sources

Evolution:

```text
Evaluation -> Retrieval Experiments -> Hybrid Search -> Reranking
-> Context/Grounding -> Memory -> Guardrails -> Production Engineering
-> MCP Interface -> Tools/Agent -> Advanced Intelligence
```

## 2. Current Technology Stack

- Python
- FastAPI
- Pydantic
- ChromaDB
- OpenAI models
- PDF ingestion using pdftotext
- unstructured as PDF fallback
- Custom chunking
- Persistent vector storage
- Token and cost tracking
- Source registry
- Multi-source retrieval
- RAGAS evaluation planned

### 2.1 Security Principles From the Beginning

Basic security is a design constraint from the start rather than a late retrofit.

Apply from the beginning:

- environment variables and secrets management
- request/input validation
- public source allowlisting through SourceID
- safe error responses
- no raw collection names exposed through public APIs
- prompt-injection awareness
- token/request limits
- defensive prompt handling where user-controlled text can affect retrieval or
  generation

Advanced guardrails are implemented later in the Context and Generation Quality
phase:

- hallucination / grounding checks
- answer constraints
- refusal when evidence is insufficient
- prompt management and versioning
- stronger output validation

Add deeper security controls when the product requires them:

- document-level permissions
- source-level ACLs
- advanced authorization
- audit logging
- stronger tenant/user isolation

## Current Baseline Configuration

Before any retrieval improvement is evaluated, record the exact configuration
used for the baseline.

At minimum document:

- embedding model
- chunking strategy
- chunk size
- chunk overlap
- n_results
- retrieval mode
- source selection behavior
- vector database/index configuration relevant to retrieval
- generation model used during evaluation

The baseline must be captured before changing retrieval so later experiments
can be compared against a known reference configuration.

## 3. Current Progress

### Completed

- FastAPI application structure
- health endpoint
- /search
- /ask
- /stats
- /stats/reset
- persistent ChromaDB client
- football profile knowledge base
- OpenAI-based answer generation
- RAG orchestration
- token tracking
- cost tracking
- configurable RAG settings
- fixed chunking
- paragraph chunking
- sentence-grouping chunking
- chunk overlap
- chunk metadata
- document loader
- TXT loading
- directory loading
- chunked ingestion
- original vs chunked collection comparison
- longer football documents
- chunking experiments
- PDF folder structure
- real UEFA technical report ingestion
- pdftotext extraction
- unstructured PDF fallback
- fixed PDF chunking configuration
- reusable PDF ingestion script
- UEFA report Chroma collection
- PDF search through /search
- PDF answers through /ask
- public source_id abstraction
- knowledge source registry
- dynamic source routing
- multi-source /search
- multi-source /ask
- source attribution in retrieved metadata

### Current Stage

RAG evaluation baseline

The next goal is to establish measurable quality before adding more retrieval
complexity.

## Phase 1 - Evaluation Baseline

### 4.1 Evaluation Dataset

Create `evals/questions.py` containing approximately 15 controlled test cases:

- football-profile factual questions
- UEFA-report factual questions
- cross-source questions
- multi-context questions
- unsupported / hallucination-resistance questions

Each test case should contain:

```json
{
    "user_input": "...",
    "reference": "...",
    "source_ids": [...]
}
```

### 4.2 Evaluation Runner

Create:

`evals/run_eval.py`

The runner should:

1. load evaluation questions
2. call the real `rag_chain.ask()`
3. collect generated responses
4. collect retrieved contexts
5. preserve reference answers
6. build the evaluation dataset
7. later pass it to RAGAS

### 4.3 RAGAS Integration

Initial metrics:

- Faithfulness
- Answer / Response Relevancy
- Context Precision
- Context Recall

Later add:

- Factual Correctness
- additional task-specific metrics where useful

Store evaluation outputs so later retrieval changes can be compared against the
baseline.

#### Known limitation: Context Precision on multi-context and unsupported questions

`ContextPrecisionWithReference` (ragas 0.4.3, `ragas.metrics.collections`)
judges each retrieved chunk **individually** against the full reference
answer ("does this one chunk, by itself, support the whole reference?"). That
breaks down for two of our five question categories:

- **`multi_context`** (comparison questions, e.g. "compare Real Madrid and
  Bayern Munich's transition play"): our knowledge base stores facts one team
  per chunk, so no single chunk can ever satisfy a reference answer that
  synthesizes two teams. Verified directly (by replaying the judge's
  per-chunk calls and reading the discarded `reason` field) that retrieval
  was fetching the correct chunks for these questions; every chunk still
  scored "not useful" purely because of the single-chunk-vs-whole-reference
  check. Context Precision on this category should be expected to sit near
  zero regardless of retrieval quality — it is not a retrieval signal here.
- **`unsupported`** (hallucination-resistance questions, where the reference
  itself is "the sources don't contain this"): there's no principled
  definition of a "useful" chunk when the correct answer is that nothing is
  relevant. Observed the judge give inconsistent verdicts across
  near-identical chunks for this reason (e.g. marking only one of three
  equally Chelsea-free chunks as "supporting" the no-data conclusion),
  producing a near-arbitrary score anywhere from 0 to ~1 depending on chunk
  order.

Read Context Precision only for `football_profile`, `uefa_report`, and
`cross_source` categories (use `evals/analyze_results.py`'s per-category
breakdown, not the single aggregate number). Faithfulness, Answer Relevancy,
and Context Recall are not subject to this limitation. Do not "fix" retrieval
in response to a low aggregate Context Precision without first checking
whether it's being dragged down by `multi_context`/`unsupported` rows.

### 4.4 Retrieval Experiment Discipline

Every meaningful retrieval change should be treated as an experiment rather
than automatically being accepted.

```text
Define baseline
      ↓
Change ONE meaningful variable
      ↓
Run the same evaluation dataset
      ↓
Compare quality + latency + cost
      ↓
Keep / reject / investigate
```

Examples:

- 800-token chunks vs 500-token chunks
- different overlap values
- dense-only vs hybrid retrieval
- different n_results
- reranking vs no reranking
- different embedding models

Track at minimum:

- Context Precision
- Context Recall
- Faithfulness
- Answer / Response Relevancy
- latency
- token usage
- estimated cost

A new retrieval technique should not remain in the system merely because it is
more advanced. It should show measurable value.

## Phase 2 - Retrieval Quality

After the baseline is measured, and before any retrieval experiment runs,
add a deterministic ground-truth layer so retrieval quality can be judged
independently of the RAGAS judge model. This is necessary given the Context
Precision limitation documented in Phase 1 §4.3 — an LLM judge alone cannot
be trusted to say whether a retrieval change actually helped.

### 2A - Metadata and Gold Retrieval Labels

Add richer, stable identifiers (prerequisite for both gold labeling and
later filtering):

- source ID
- document ID
- source title
- document title
- page metadata
- chunk position
- ingestion version

Do not expose raw database collection names to public clients.

Build a gold retrieval set: for each of the 23 questions in
`evals/questions.py`, manually label which chunk/document IDs are actually
relevant. This is one-time manual work — budget real time per question, not
a few minutes each; `multi_context`/`cross_source` questions may have
several relevant chunks each, and under-labeling would create false
"recall" failures in every experiment that follows.

With gold labels in place, compute deterministic IR metrics directly
against them — no LLM involved, fully reproducible run to run:

- Recall@k
- Precision@k
- MRR (Mean Reciprocal Rank)
- nDCG@k (most useful once reranking, 2D, is in place — it specifically
  rewards ordering, not just membership)

Report these alongside the existing RAGAS metrics for every retrieval
experiment from here on:

```text
Recall@3, Precision@3, MRR, (nDCG@3)
RAGAS Context Precision, RAGAS Context Recall
RAGAS Faithfulness, RAGAS Answer Relevancy
latency, token usage, estimated cost
```

Do not treat a RAGAS-only comparison as sufficient evidence that a retrieval
change helped — cross-check against the deterministic numbers, especially
given the Context Precision limitation already found.

### 2B - Hybrid Retrieval - EVALUATED; DENSE RETAINED

Combine:

Dense/vector retrieval
+
Lexical/BM25 retrieval

Fuse with Reciprocal Rank Fusion (RRF): score each document as the sum of
`1/(k + rank)` across each ranking (k = 60, per the original paper), rather
than trying to normalize incompatible raw similarity/BM25 score scales.
(Cormack, Clarke, Büttcher, "Reciprocal Rank Fusion Outperforms Condorcet
and Individual Rank Learning Methods," SIGIR 2009.)

Evaluate against the same final top-k as the current baseline, using both
the deterministic metrics from 2A and RAGAS.

**Result: implemented, measured, and rejected as the default.** Hybrid
(dense + BM25, RRF k=60) underperforms dense-only on every deterministic
metric (Recall@k, Precision@k, MRR, nDCG@k), on both the original and the
cleaned-chunking (2A follow-up) collections. A candidate-pool diagnostic
found real evidence BM25 surfaces that dense misses on 2 of 21 questions,
but current fusion doesn't successfully promote it into the final top-k
either way, while actively displacing a correct dense result on 3
questions. Full breakdown, numbers, and the specific gains/losses in
EVAL_FINDINGS.md's "Phase 2B: chunking cleanup confirmed, hybrid retrieval
rejected" entry.

`DEFAULT_RETRIEVAL_MODE` stays `"dense"`. The hybrid code path
(`app/services/bm25_index.py`, `rag_service.py`'s `retrieval_mode="hybrid"`
path) stays in the repo, flag-gated, as a documented negative result - not
deleted, since re-deriving it would waste the diagnostic work already
done. Weighted RRF was considered and deliberately deferred: 21
gold-labeled questions, already repeatedly inspected by hand, with no
held-out validation set, isn't a sound basis to tune a weight against.
Revisit hybrid candidates together with a reranker in 2D rather than
tuning RRF weights alone against this same question set.

The chunking-cleanup work itself (`app/services/chunking.py`'s
`clean_and_merge_chunks`, cleaned `_v2` collections, `evals/gold_labels_v2.py`)
is a confirmed, independent win over the Phase 2A baseline on every
deterministic metric - kept regardless of the hybrid-retrieval outcome.

### 2C - Explicit Metadata Filtering - SCOPE NARROWED; 2C-v1 IMPLEMENTED

Filtering must be explicit and caller-visible — applied only when the
caller actually specifies a scope, never silently inferred by the system.
An incorrectly inferred restrictive filter can drop recall to zero for
evidence that exists in an excluded source. (Source-level filtering already
existed before 2C, via `source_ids`.)

Of the originally listed dimensions (source, document, team, competition,
season, page/section), only two are actually supported by this corpus
today:

- **2C-v1 - `document_ids` (dense-only). Implemented and VALIDATED;
  CLOSED.** Explicit `document_ids` on `SearchRequest`, threaded through
  `/search`, `/ask`, `RAGChain`, and
  `search_accross_sources`/`retrieve_similar_documents`, filtering via
  Chroma's `where={"parent_id": {"$in": [...]}}`. `document_ids` combined
  with `retrieval_mode="hybrid"` raises `ValueError` rather than silently
  ignoring the filter. No `document_ids` means no filtering - identical to
  pre-2C behavior. Validated with 4 deterministic cases, zero OpenAI calls
  (filtering is deterministic - it either returns chunks from the
  specified documents or it does not - so no full RAGAS run was needed):
  (1) no `document_ids` → chunk IDs identical to the pre-2C baseline for
  all 23 questions, not just metric-equal; (2) a correct single ID →
  every returned chunk's `parent_id` matches; (3) a nonexistent ID →
  zero results, no fallback to unfiltered search; (4) a multi-ID list →
  results correctly span all requested documents, nothing outside them.
  All 4 passed. See EVAL_FINDINGS.md.
- **2C-v2 - `team` metadata (deferred, no current use case).**
  `football_profiles` is already one document per team, so
  `team="Arsenal"` and `document_ids=["<arsenal_doc_id>"]` would behave
  identically today. Revisit only if a team gets multiple documents (e.g.
  several reports), or team evidence starts spanning multiple documents or
  sources.
- **competition, season, page/section - deferred indefinitely.** The
  corpus is one UEFA report (one season, one competition) and one
  document per football profile - these dimensions aren't present in the
  data to filter on; adding them now would be manufacturing metadata the
  corpus doesn't support, not a real feature.

### 2D - Reranking

Retrieve a wider candidate pool and rerank before generation, keeping the
final context count fixed so the comparison to baseline stays
apples-to-apples. The 2B lesson matters here: RRF already *fuses* dense and
BM25 down to a final top-k before anything else sees it, which is exactly
what underperformed. 2D must rerank the **deduplicated union** of dense
top-N and BM25 top-N (reusing `_dense_search_multi`/`_bm25_search_multi`
from 2B as-is), not the RRF-fused top-k - a different pipeline from 2B, not
a re-run of it:

```text
Query
 -> dense top-N (N=10)  -\
                           >- union, dedupe by chunk_id -> reranker -> top-3
 -> BM25 top-N (N=10)   -/
```

**2D-1 locked experiment spec** (fix before running, do not tune mid-run):

- `candidate_pool_per_retriever = 10`, `final_k = 3`
- reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2` (sentence-transformers,
  local, zero API cost) - this is the *initial* locked reranker for 2D-1,
  not necessarily the final production choice; a negative result means
  this reranker/pipeline didn't help, not that reranking as a technique is
  useless
- record candidate recall over the deduplicated union *before* reranking,
  in addition to the usual Recall@3/Precision@3/MRR/nDCG@3 on the final
  top-3. This separates reranker failure (gold chunk was in the union, but
  the reranker didn't surface it) from candidate-generation failure (gold
  chunk was never in the union to begin with) - a distinction 2B's
  diagnostics didn't have and had to reconstruct after the fact.

nDCG@k becomes the most informative deterministic metric at this stage,
since reranking is fundamentally an ordering problem.

**2D-1 result (pool=10, v2 corpus): recall=0.6028, precision=0.3968,
MRR=0.7381, nDCG=0.5930, union_recall=0.8504** - a small aggregate edge
over dense (0.5833/0.4127/0.7063/0.5856), but with real volatility
underneath (4 gains, 5 losses, 12 unchanged on recall across 21 scored
questions) - not yet a clean keep/reject decision. The 85.04%→60.28% gap
between pre-rerank union recall and final Recall@3 was investigated on the
two full-collapse losses and traced to two separate, verified causes:

1. **A real candidate-generation gap**: on one question, one of two gold
   chunks ranked 19th in dense and 18th in BM25 (out of 1098 chunks) -
   just outside the `pool=10` cutoff, not deeply buried.
2. **A reranker misjudgment with a genuine confound**: a different chunk,
   truncated mid-word by a verified PDF-extraction artifact (the raw
   extracted text itself breaks "counter-pressing" into "counter-press" +
   a new, unrelated heading - confirmed directly from `DocumentLoader`'s
   raw output, before any of this project's own chunking code runs),
   consistently outranks the correct gold chunk. Fixing the truncation
   likely won't resolve this, because even whole, that chunk is
   legitimately topically adjacent (mentions teams gaining from
   counter-pressing) - the deeper issue is this specific MS MARCO-trained
   cross-encoder not reliably distinguishing primary topic from secondary
   mention, or team-level stats from player-level anecdotes mentioning the
   same term.

### 2D-2 - candidate pool expansion - EVALUATED; REJECTED

Tests whether cause 1 (candidate-generation gap) is fixable by widening
the pool, while deliberately *not* touching cause 2 (the PDF extraction
artifact) in the same experiment - re-ingesting to fix extraction changes
every chunk ID, which would invalidate the gold labels and make this
experiment's result non-comparable to 2D-1. One variable at a time.

**Locked spec**: `candidate_pool_per_retriever = 20` (up from 2D-1's 10),
everything else unchanged - same reranker, same v2 corpus, same gold
labels, same `final_k = 3`, same 23 questions.

**Hypothesis, recorded before running** (deliberately non-directional -
see below for why): increasing the pool from 10 to 20 is expected to
improve or preserve pre-rerank union recall, since it can only add
candidates, never remove them. Final Recall@3 may improve, stay the same,
or *get worse* - a wider pool adds both additional correct candidates
*and* additional distractors, and this reranker has already demonstrated
(in 2D-1) that it doesn't reliably separate primary evidence from
plausible-but-wrong secondary mentions. A specific predicted recall range
is not recorded, deliberately: more candidates could just as easily give
the reranker more ways to get it wrong as more ways to get it right.

**New diagnostic: Oracle Recall@3** - `min(3, |pool ∩ gold|) / |gold|`,
computed directly from the already-built candidate pool (no extra
retrieval). This separates two things the 2D-1 result's single
union-recall number conflated:

- **Capacity limit**: even a perfect selector can only fill 3 slots -
  Oracle Recall@3 is the ceiling given that constraint alone.
- **Selection limit**: the gap between Oracle Recall@3 and the actual
  reranker's Recall@3 is attributable to the reranker's own judgment,
  not to a 3-slot output limit or to candidate generation.

**Also fixed in this pass**: `evals/retrieval_eval.py`'s rerank-mode
diagnostic previously rebuilt the candidate pool a second time just to
compute union recall, after `RAGChain.retrieve()` had already built it
once internally - doubling candidate-generation cost per question. Now
built once, reused for both the diagnostics and the reranking step, with
candidate-generation time and reranking time measured and recorded
separately, so a latency comparison between 2D-1 (pool=10) and 2D-2
(pool=20) isn't contaminated by redundant work.

**Caveat carried over from 2B**: only 21 of 23 questions have non-empty
gold sets, already repeatedly hand-inspected while diagnosing 2D-1 - any
result here is directional evidence for this corpus, not a statistically
solid verdict, and should not be over-tuned against.

**Result, N=10 (2D-1) vs N=20 (2D-2), v2 corpus, same 23 questions:**

```text
metric                 N=10 (2D-1)   N=20 (2D-2)    delta
recall@3                 0.6028        0.5933     -0.0095
precision@3              0.3968        0.3810     -0.0158
MRR                       0.7381        0.7222     -0.0159
nDCG@3                    0.5930        0.5818     -0.0112
union_recall              0.8504        0.9040     +0.0536
oracle_recall@3           0.8385        0.8861     +0.0476
mean total latency (s)    0.875         1.246      +0.371
  candidate-gen latency    0.382         0.447      +0.065
  rerank latency           0.493         0.798      +0.305
```

The non-directional hypothesis's "could get worse" branch is exactly what
happened. `union_recall` and `oracle_recall@3` both improved (+5.4 and
+4.8 points) - the wider pool genuinely found more correct candidates, as
expected since it can only add, never remove. But **every final-quality
metric got worse anyway** - this is the predicted "more candidates, more
distractors" failure mode, not a coincidence. All of the degradation is
isolated to the `uefa_report` category (0.45 → 0.4167); every other
category is byte-identical - exactly the corpus section where the team-
vs-player/primary-vs-secondary-topic confusion was already hand-traced in
2D-1. A wider pool handed that already-confused reranker more ways to get
it wrong, specifically where it was already struggling. Latency also
increased 42% overall (mostly reranking - cross-encoder time nearly
doubled, +62%, from scoring twice as many candidates).

**At N=10, Oracle Recall@3 (0.8385) is very close to union_recall
(0.8504)** - the 3-slot output cap itself costs almost nothing (1.2
points), meaning **nearly the entire 0.8385 → 0.6028 gap (23.6 points) is
the reranker's own selection judgment, not a candidate or capacity
problem.** This sharpens the 2D-1 diagnosis: the bottleneck is squarely
ranking quality, not candidate generation or output-slot capacity.

**Decision: `RERANK_CANDIDATE_POOL` stays `10`.** Widening the pool
doesn't fix a weak ranker, it just gives it more rope. Any further
improvement attempt should target the reranker's judgment itself (a
different/stronger model, as its own separately-flagged experiment - not
tuned against this same 21-question set) rather than candidate-pool size.

For advanced experimentation in V3, a Jev-based stage may be evaluated
after the standard reranker - see "JEV Note" under V3 for what Jev
actually is, now that it's been identified, and why it stays deferred
there rather than pulled into Phase 2.

### 2D closure - CLOSED; EXPERIMENTAL OPT-IN RETAINED

**Decision: retain cross-encoder reranking as an opt-in `retrieval_mode`,
not the default.** `DEFAULT_RETRIEVAL_MODE` stays `"dense"`. The aggregate
edge measured in 2D-1 (recall 0.6028 vs 0.5833) does not justify promoting
reranking to the default when it produced two full-collapse losses on the
same 21-question set, and 2D-2 showed the cause is the reranker's own
selection judgment rather than something fixable by pool tuning. The
implementation is not discarded - it is real, working code with a real
(if inconsistent) benefit on some questions, and deleting it would throw
away evidence a future reranker-model experiment would need as a
comparison point.

**Labeling**: `retrieval_mode="rerank"` is *experimental*, not
production-approved. A caller selecting it explicitly should understand it
may select worse evidence than dense on any given query - this is a known,
measured property, not a hedge.

**Implementation gap found and fixed as part of this closure**:
`retrieval_mode` was fully wired internally (`RAGChain.retrieve`/`.ask`,
`rag_service.py`'s `_check_document_ids_supported` already rejected
`document_ids` combined with `"hybrid"` or `"rerank"`) but `SearchRequest`
had no `retrieval_mode` field and `routes.py` never passed one through to
`/search` or `/ask` - so API callers could never actually reach hybrid or
rerank, despite both being implemented and evaluated. Fixed: `SearchRequest`
now exposes `retrieval_mode: Literal["dense", "hybrid", "rerank"]`
(default `"dense"`), threaded through both endpoints, with Pydantic
validation rejecting any other value and the existing
`_check_document_ids_supported` guard still rejecting `document_ids` +
`"hybrid"`/`"rerank"` combinations (now reachable from the public API, so
this guard actually matters there now).

**Production-promotion criteria** (what would justify changing
`DEFAULT_RETRIEVAL_MODE` away from `"dense"`, or recommending `"rerank"` to
callers by default) - deliberately not "zero regressions on every
question," since requiring that from *any* retrieval system would reject
even a genuinely better one:

1. Evaluated on a **held-out benchmark** of questions not used while
   building or diagnosing 2D-1/2D-2 (this 23-question set is now
   contaminated for that purpose - it drove the pool-size and diagnosis
   decisions above).
2. **Meaningful aggregate improvement** over dense-only on that held-out
   set (recall/precision/MRR/nDCG), not just a marginal edge like 2D-1's.
3. **No category-level collapse** - 2D-2's rejection was driven by
   degradation concentrated entirely in one category (`uefa_report`); a
   candidate replacement must not reproduce that pattern.
4. **Regression tolerance defined before the run, not after** - frequency
   and severity of per-question losses must stay within a limit set in
   advance, not judged post-hoc against whatever the run happens to show.
5. **Latency within a predefined budget** for the intended use case -
   2D-2's +42% latency for a net quality loss is the cautionary example.
6. **Model/config locked by name and version** before the eval run, the
   same discipline already applied to the RAGAS judge (`gpt-4.1`,
   `temperature=0`) and to 2D-1/2D-2's reranker
   (`cross-encoder/ms-marco-MiniLM-L-6-v2`, pool=10) - not tuned mid-run.

Until a model clears all six against a held-out set, reranking stays
exactly as it is now: available via `retrieval_mode="rerank"`, documented
as experimental, not the default.

Measure every major retrieval change against the baseline — both RAGAS and
the deterministic metrics from 2A.

## Phase 3 - Context, Grounding and Advanced Guardrails

Basic guardrails already exist from the beginning (`LLMService._build_prompt`'s
anti-hallucination instructions, `LLMServiceError`'s infrastructure-failure
path). This phase strengthens generation-time controls after retrieval is
measurable and stable (Phase 2 closed).

The model should distinguish:

retrieved evidence
vs
model-generated synthesis

Sequenced 3A→3E, each building on the previous rather than run in
isolation - structured citations have to exist before claim-support
verification can check them, and the prompt that produces citations has
to be versioned before a refusal-behavior measurement against it means
anything:

### 3A - Citation foundation

**The concrete starting gap**: `LLMService._build_context()` builds each
context block as `f"Title: {title}\nContent: {content}\n\n"` - it never
includes `chunk_id`, even though `chunk_id` has been present in the
retrieved-document dict since Phase 2A (set in `_dense_search()` in
`rag_service.py`, passed through unchanged by `RAGChain.retrieve()`/
`.ask()`). `_build_prompt()`'s instruction to "cite which document you're
referencing" has never had an ID to reference - the model cannot cite a
specific chunk with context it was never shown.

**Pre-implementation check (done)**: traced `chunk_id` through
`_dense_search()` → `RAGChain.retrieve()`/`.ask()` →
`LLMService.generate_answer()` → `_build_context()` and confirmed it
survives intact into the dict `_build_context()` receives - it's a
missing-field-in-prompt-construction gap, not a propagation bug. No
hidden rework risk.

**Structured citation format, locked before implementation**:

```json
{
  "answer": "Manchester City led counter-pressing intensity with 84% of actions occurring in the opposition half.",
  "claims": [
    {
      "text": "Manchester City led counter-pressing intensity with 84% of actions occurring in the opposition half.",
      "citation_ids": ["UCL_Technical-Report_2025_DIGITAL_chunk829"]
    }
  ]
}
```

Chosen over inline markers (e.g. `[chunk_123]` in free text) because
structured output lets citation validity be checked deterministically
(parse the array, don't regex a model's free-form text) - the same
"lock the parameter, then measure" discipline already applied to
`document_ids`, `RERANK_CANDIDATE_POOL`, and `RRF_K`.

**Rules locked before implementation**:

- Every substantive factual claim about the football evidence must have
  at least one citation; a claim may cite multiple chunks (cross-source
  comparisons).
- Citation IDs must belong to the chunks actually provided to the model
  for that request - never invented, never carried over from a different
  request.
- An unsupported/partial-evidence response must explicitly acknowledge
  the missing information; it must not invent a citation to cover for
  evidence that isn't there.
- An invalid structured response (fails schema validation) is never
  silently accepted as a verified answer - report a validation failure
  or follow a clearly defined recovery path, not a best-effort guess.
- The prompt producing this format is versioned (a simple version string
  recorded alongside eval results is enough at this stage) - if the
  prompt changes between runs, citation behavior changes, and a 3A
  before/after comparison becomes invalid without knowing that happened.

**3A evaluation** - two deterministic, zero-judge metrics (one
generation call per question, no RAGAS judge needed for these):

- **Citation validity**: of the emitted `citation_ids`, what fraction
  refer to chunk IDs that were actually in the retrieved set for that
  question?
- **Schema compliance**: what fraction of responses parse as valid
  `{answer, claims: [...]}` structures at all?

**Citation coverage** (of the claims that needed a citation, what
fraction got one) is deliberately *not* a new automated judge-based
metric yet - "does this claim require a citation" is subjective enough
that building judge infrastructure for it now would be scope creep ahead
of 3B. A small manual audit across the 23 questions substitutes for it:
check whether the answer text contains unsupported/uncited assertions
that the `claims` array omitted entirely (a model could emit a
perfectly schema-valid, fully-cited `claims` array while still leaving
an uncited claim in the free-text `answer` - the two aren't
automatically consistent).

### 3B - Grounding and refusal

Claim-support verification (does the cited chunk's text actually support
the claim attributed to it, not just "does the ID exist"), answer
completeness, and insufficient-evidence handling.

**Non-empty retrieval is not the same as sufficient evidence.** The
current early return in `RAGChain.ask()` (`"No relevant documents found
to answer the question."`) only fires when retrieval returns zero
results - it is a valid empty-retrieval fallback, not an
evidence-sufficiency check. A query about a team/topic outside the
corpus (e.g. Inter Miami) still retrieves *something* (whatever's
nearest in embedding space) - retrieval succeeds, evidence is
insufficient, and nothing currently catches that distinction. 3B must
add a check for this case specifically, and it must stay clearly
separate from infrastructure failure: an infrastructure/provider failure
(ChromaDB down, LLM timeout - `LLMServiceError`'s existing path) is a
controlled error, never a "the evidence doesn't answer this" refusal,
and the two must never be conflated into the same response shape. See
"Failure Handling" above for the two failure modes this corresponds to.

### 3C - Prompt and output robustness

Schema error recovery and regression checks on top of 3A's versioned
prompt and validated schema - making generation reproducible and
resilient, not just correct on a given run.

### 3D - Context optimization

Token budgeting, context compression, query rewriting where justified -
deliberately sequenced after grounding is verifiable (3A/3B), since any
of these three can obscure the evidence trail if applied before
citations and claim-support checks exist to catch that.

### 3E - Advanced guardrails

Stronger prompt-injection defenses, adversarial testing, output
validation beyond 3A's schema check.

### Failure Handling

The system must distinguish between infrastructure failure and insufficient
evidence.

#### Infrastructure Failure

```text
Infrastructure / provider / database failure
        ↓
Controlled error
        ↓
No fabricated answer
```

Examples include:

- vector database unavailable
- LLM provider failure
- ingestion/index corruption
- timeout or dependency failure

The system should return a controlled error and must not generate an answer
pretending retrieval succeeded.

#### Insufficient Evidence

```text
Retrieval succeeds
        ↓
Evidence is insufficient
        ↓
Grounded refusal / insufficient-information response
```

The system should explicitly state that the available evidence is insufficient
rather than inventing missing facts.

## Phase 4 - Conversation and Memory

Memory remains part of V1, but it should only be implemented after retrieval
quality and the evaluation baseline are stable.

Important separation:

knowledge retrieval != conversation memory

Target flow:

```text
User Query
    ↓
Retrieve authoritative football evidence
    ↓
Retrieve relevant conversation history
    ↓
Context Builder
    ↓
LLM
```

Implement:

- session IDs
- short-term conversational history
- relevant memory selection
- token-aware history management
- reference resolution across turns where useful

Memory provides conversational context. The football knowledge base remains
the authoritative evidence source.

Do not allow conversation memory to replace or override authoritative
retrieval.

## Phase 5 - Ingestion Platform

Evolve ingestion beyond one-off scripts and formalize the data pipeline:

```text
Source
  ↓
Extract
  ↓
Clean
  ↓
Validate
  ↓
Deduplicate
  ↓
Chunk
  ↓
Embed
  ↓
Store
  ↓
Index
```

This pipeline should preserve source lineage and make ingestion decisions
measurable and repeatable.

Add:

- batching
- upsert
- update/delete support
- document deduplication safeguards
- PDF boilerplate cleaning
- page-level metadata
- chunking policies by document type
- embedding-model/version metadata
- upload API
- background ingestion jobs
- ingestion status endpoint

Eventually move from collection-per-document patterns toward a scalable shared
knowledge-base design with metadata-based isolation where appropriate.

### Embedding / Index Version Migration

When changing embedding models or other index-defining settings, do not
overwrite the existing baseline index in place.

Use a versioned migration flow:

```text
Embedding model v1
       ↓
New embedding model
       ↓
New versioned index / collection
       ↓
Re-embed corpus
       ↓
Evaluate against v1
       ↓
Promote only if better
```

The same principle applies to major index configuration changes that would
invalidate comparability with the current baseline.

## Phase 6 - Production Engineering

### Logging and Monitoring

Track:

- request latency
- retrieval latency
- LLM latency
- token usage
- cost
- source usage
- retrieval scores
- failures
- ingestion events

### Testing

Add:

- unit tests
- integration tests
- ingestion tests
- retrieval regression tests
- evaluation regression tests

### Deployment

Add:

- Dockerfile
- Docker Compose
- Poppler system dependency
- environment-based configuration
- health/readiness checks
- CI/CD

Later add caching and asynchronous/background processing where justified.

## Phase 7 - Security and Permissions

Before exposing broader capabilities:

- source-level permissions
- document-level access controls
- validated source selection
- prompt-injection defenses
- safe tool boundaries
- secrets management
- request limits
- audit logging

Retrieval permissions must be enforced before documents are supplied to the
LLM.

## Phase 8 - User-Facing Football Intelligence Workflows

V1 should expose clear analyst-oriented workflows rather than behaving only
like a generic RAG API.

Core product actions:

**Ask** — Example: How does Arsenal build against a high press?

**Compare** — Example: Compare Arsenal and Bayern's pressing approaches.

**Research** — Example: What does the UEFA report say about transition
efficiency?

**Evidence / Explain** — Example: What evidence supports this tactical
conclusion?

The product layer should make the platform useful to a football analyst while
continuing to use the same evaluated retrieval and grounding pipeline
underneath.

## Phase 9 - MCP Interface & Tool Exposure

V1 exposes stable platform capabilities through MCP; V2 enables agents to
intelligently consume those capabilities through tools and MCP workflows.

MCP is part of V1 because it is an interface for exposing stable capabilities,
not inherently an agentic feature.

The REST API and MCP interface must reuse the same underlying
application/service layer:

```text
REST API ----+
             |
             +----> Application / Service Layer
             |
MCP ---------+
                    |
                    v
              Retrieval / RAG
                    |
                    v
                 Data
```

Possible MCP capabilities:

- search football knowledge
- retrieve report evidence
- compare teams or tactical concepts
- inspect available knowledge sources
- expose supported analytical functions

Example:

```text
MCP Client
    ↓
search_football_knowledge()
    ↓
Search Service
    ↓
Retrieval Pipeline
```

Architectural rule:

MCP must not contain a separate retrieval implementation.

It should expose existing, tested capabilities through a second interface.

External MCP consumption is optional and belongs to V2 when agentic workflows
need it.

## Phase 10 - V1 Portfolio Documentation

After V1 implementation is complete, package the engineering work so the
repository demonstrates measured decisions rather than only technologies.

Required portfolio artifacts:

```text
V1 implementation complete
        ↓
Benchmark results
        ↓
Architecture diagram
        ↓
README
        ↓
Demo
        ↓
Technical decisions
        ↓
Before / after metrics
        ↓
Portfolio-ready
```

Document comparisons such as:

```text
Baseline retrieval
      ↓
Hybrid retrieval
      ↓
Reranking
```

Show the effect on:

- Context Recall
- Context Precision
- Faithfulness
- Answer / Response Relevancy
- latency
- token usage
- cost

Also document important engineering decisions such as chunking strategy,
source abstraction, ingestion design, security boundaries, and why particular
techniques were kept or rejected.

## 12. V2 - Tools and Single-Agent Intelligence

Only after V1 capabilities are measurable, stable, and exposed.

### Tool Calling

Turn useful platform capabilities into tools such as:

- tactical document search
- team profile retrieval
- report comparison
- evidence lookup
- statistics lookup when structured sources are added

### Single Orchestrating Agent

Build one football intelligence agent that decides when to use available
tools.

Progression:

```text
RAG
 ↓
Stable Services
 ↓
MCP / Tool Exposure
 ↓
Tool Calling
 ↓
Single Agent
 ↓
Agent Evaluation
```

Do not introduce multiple agents unless the single-agent architecture has a
measurable limitation.

### JEV Note

"JEV" is now identified as **Jev**, a hosted judge/reranker API from
TypeSafe AI (`POST https://api.typesafe.ai/v1/systemone`) that scores each
candidate against the query with a typed relevance judgment and batches
many candidates per request. Reported numbers (vendor blogs, one narrow
non-English academic preprint - **not independently verified, treat with
the same skepticism as any "more advanced" claim per this plan's own
experiment discipline**) show real gains over both BM25-only and
cross-encoder baselines on nDCG@10/MRR. Pricing is cheap ($0.042/million
input tokens, output free), but three things distinguish it from the
local reranker (Phase 2D) this plan already uses:

- **Cost**: near-zero at this corpus's scale, but non-zero and external -
  unlike the fully local, free `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- **Data leaves the machine**: every reranked query + candidate passage
  goes to TypeSafe's API, a new third-party data-sharing surface that
  local reranking and even BM25/dense retrieval don't have.
- **Access may be gated** - TypeSafe reportedly paused new signups around
  2026-09-22; confirm current access before planning around it.

It remains deliberately deferred to V3, not pulled forward into Phase 2 -
Phase 2's reranking experiment (2D) is already locked to the free, local
cross-encoder, and should be evaluated and decided on its own first.
If picked up later: implement as its own explicitly-flagged
`retrieval_mode` (e.g. `"jev"`), gated behind a required `JEV_API_KEY` env
var so it only ever runs when explicitly opted into, never as a silent
default - same explicit-only philosophy as `document_ids` (Phase 2C) never
being silently inferred. Keep provider-specific client code behind its own
module (mirroring `llm_service.py`'s boundary for OpenAI), fetch the real
official request/response schema from TypeSafe's docs before writing any
client rather than trusting third-party summaries, and evaluate against
the same Recall@3/Precision@3/MRR/nDCG@3 plus union-recall diagnostic used
for 2D - keep/reject on evidence, same as every other retrieval experiment
in this plan.

It is not a V1 requirement and should only be built, and only kept, if it
demonstrates measurable value over the local reranker.

## 13. V3 - Advanced Intelligence

V3 stays deliberately small and experimental.

Only add these capabilities when they provide measurable product value:

- specialized agents
- multi-agent orchestration
- optional JEV experiments
- advanced structured football analytics

Potential specialized roles, only if justified:

**Retrieval Agent** — Finds and organizes evidence.

**Tactical Analysis Agent** — Synthesizes tactical information from retrieved
evidence.

**QA / Reviewer Agent** — Checks grounding, citations, and unsupported claims.

Potential flow:

```text
User
 -> Orchestrator
 -> Retrieval Agent
 -> Analysis Agent
 -> QA / Reviewer
 -> Final answer
```

JEV and multi-agent orchestration are not mandatory milestones. They should
only remain if they outperform simpler approaches or unlock a clear product
capability.

## 14. Ongoing Production Optimization

Optimization is an engineering activity applied when measurements justify it,
not a separate "advanced intelligence" feature.

Focus on:

- retrieval quality
- candidate counts
- chunk sizes
- overlap
- reranking strategy
- embedding choices
- token consumption
- LLM cost
- latency
- caching
- batch ingestion
- database layout
- source routing
- deduplication
- prompt efficiency

Avoid premature optimization.

## 15. Final Target Architecture

```text
                         CLIENTS
                            |
                 +----------+----------+
                 |                     |
                 v                     v
              REST API            MCP Interface
                 |                     |
                 +----------+----------+
                            |
                            v
                 Application / Orchestrator
                            |
          +-----------------+-----------------+
          |                                   |
          v                                   v
      Retrieval                         Memory / State
          |
   +------+------+
   |             |
   v             v
Dense Search    BM25
   |             |
   +------v------+
       Reranker
          |
          v
   Context Builder
          |
          v
     Grounded LLM
          |
          v
 Guardrails / Grounding / QA
          |
          v
       Response
```

V2 adds tool calling and a single agent above the same services.
V3 may add specialized agents, JEV experiments, and structured analytics.

Knowledge Layer:

- football profiles
- UEFA technical reports
- future tactical reports
- future structured football data

Evaluation Layer:

- RAGAS
- retrieval regression tests
- answer quality tests
- agent evaluation

## 16. Portfolio Goal

The finished project should demonstrate more than "I built a chatbot."

It should demonstrate:

- backend API engineering
- document ingestion pipelines
- vector databases
- embeddings and retrieval
- multi-source knowledge architecture
- RAG evaluation
- hybrid retrieval
- reranking
- LLM orchestration
- observability
- cost awareness
- security
- production deployment
- MCP
- agent architecture

The repository should clearly show architectural evolution and measured
improvements rather than simply accumulating AI features.

## 17. High-Level Roadmap

```text
Phase 1  — Evaluation Baseline                         CURRENT
Phase 2  — Retrieval Quality                           NEXT
Phase 3  — Context + Grounding + Guardrails            PLANNED
Phase 4  — Memory                                      PLANNED
Phase 5  — Ingestion Platform                          PLANNED
Phase 6  — Production Engineering                      PLANNED
Phase 7  — Security and Permissions                    PLANNED
Phase 8  — User-Facing Product Workflows               PLANNED
Phase 9  — MCP Interface & Tool Exposure               PLANNED
Phase 10 — Portfolio Documentation                     PLANNED
-------------------------------------------------------------
V1 — PRODUCTION FOOTBALL INTELLIGENCE RAG
-------------------------------------------------------------
Phase 11 — Tool Calling                                V2
Phase 12 — Single Orchestrating Agent                  V2
Phase 13 — MCP-Powered Agent Workflows                 V2
Phase 14 — Agent Evaluation                            V2
-------------------------------------------------------------
V2 — AGENTIC FOOTBALL INTELLIGENCE
-------------------------------------------------------------
Phase 15 — Specialized Agents                          V3, OPTIONAL
Phase 16 — Multi-Agent Orchestration                   V3, OPTIONAL
Phase 17 — JEV Experiments                             V3, OPTIONAL / EXPERIMENTAL
Phase 18 — Structured Football Analytics               V3
-------------------------------------------------------------
V3 — ADVANCED INTELLIGENCE
-------------------------------------------------------------
```

V1 is the portfolio-ready stopping point.

V2 and V3 are extensions, not prerequisites for shipping the project.

The project should not move into V2 until V1 retrieval quality, evaluation,
security, testing, deployment, MCP exposure, and interfaces are stable.

## 18. Guiding Principles

1. Build one capability at a time.
2. Test every major change before moving forward.
3. Measure retrieval quality rather than assuming improvement.
4. Keep routes thin and business logic in services.
5. Keep public source IDs separate from database implementation details.
6. Prefer explicit source selection before automatic routing.
7. Do not add agents where ordinary application logic is sufficient.
8. Do not add complexity solely for portfolio buzzwords.
9. Keep claims grounded in retrieved evidence.
10. Optimize only after the main architecture works.
11. Preserve proper layering and separation of concerns throughout every
    phase.
12. Keep knowledge retrieval authoritative; memory only supplies
    conversational context.
13. Make advanced techniques such as hybrid retrieval, reranking, JEV, and
    agents earn their place through measurable value.
14. Treat MCP as an interface over existing services, never as a duplicate
    implementation path.

## 19. Architectural Layering and Separation of Concerns

The project should maintain clear boundaries between layers so that each
component has one primary responsibility and can evolve independently.

Recommended layering:

```text
API / Presentation Layer
        |
        v
Application / Orchestration Layer
        |
        v
Domain / Service Layer
        |
        +-------------------+
        |                   |
        v                   v
Retrieval Layer         LLM / Generation Layer
        |                   |
        v                   v
Data Access Layer       Provider Integrations
        |
        v
Infrastructure Layer
```

### Layer Responsibilities

**API / Presentation Layer**

- FastAPI routes
- request/response validation
- HTTP status codes
- public API contracts
- no retrieval or database business logic

**Application / Orchestration Layer**

- RAGChain
- coordinates retrieval, generation, evaluation, and future tools
- should not contain low-level Chroma/OpenAI implementation details

**Domain / Service Layer**

- source resolution
- retrieval workflows
- ranking/merging logic
- context construction
- ingestion workflows
- evaluation workflows

**Data Access Layer**

- ChromaDB access
- collection/index operations
- future lexical/vector-store adapters
- no API-specific behavior

**Provider / Integration Layer**

- OpenAI or other LLM clients
- embedding providers
- external APIs
- MCP interface adapters and future external MCP integrations

**Infrastructure Layer**

- configuration
- logging
- Docker
- secrets/environment handling
- monitoring
- background jobs

### Architectural Rules

1. Routes stay thin.
2. Database-specific details must not leak into public API contracts.
3. LLM-provider-specific code should remain behind a service/provider
   boundary.
4. Retrieval logic should be reusable outside FastAPI routes.
5. Evaluation code should call the same production retrieval/generation path
   wherever possible.
6. Ingestion should be independent from query-serving code.
7. Cross-layer imports should move inward through defined interfaces, not
   create circular dependencies.
8. Shared models/configuration should live in clear common modules rather than
   being duplicated.
9. New features such as hybrid search, reranking, agents, or MCP should fit
   into an existing layer or justify a new one.
10. Refactor when responsibilities begin to mix, rather than allowing one
    large service or route file to become the system.

This layering is a project requirement, not a cosmetic cleanup task. Every
major phase should preserve separation of concerns and avoid unnecessary
coupling.

## 20. Versioned Completion Targets

### V1 - Production Football Intelligence RAG

V1 is the portfolio-ready product.

Required capabilities:

- Core RAG
- multi-source retrieval
- RAGAS evaluation baseline
- formal retrieval experiment workflow
- metadata-aware retrieval
- hybrid retrieval when evaluation demonstrates value
- reranking when evaluation demonstrates value
- context management and grounding
- conversational memory after retrieval is stable
- basic + advanced guardrails
- robust ingestion pipeline
- security fundamentals
- observability
- automated tests
- Docker/deployment
- analyst-oriented user workflows
- MCP Interface & Tool Exposure
- proper layered architecture and separation of concerns
- benchmark results and portfolio documentation

Recommended dependency order:

```text
Core RAG
   ↓
Evaluation baseline
   ↓
Retrieval experiments
   ↓
Metadata filtering
   ↓
Hybrid + reranking
   ↓
Context + grounding
   ↓
Memory
   ↓
Guardrails / security hardening
   ↓
Ingestion hardening
   ↓
Observability + testing
   ↓
Docker / deployment
   ↓
Analyst workflows
   ↓
MCP Interface & Tool Exposure
   ↓
Portfolio documentation
   ↓
V1 COMPLETE
```

#### V1 Guardrail Model

From the beginning:

- input validation
- source allowlisting
- prompt-injection awareness
- safe errors
- token/request limits
- secrets management
- no raw collection names exposed

After retrieval is stable:

- hallucination / grounding checks
- answer constraints
- refusal when evidence is insufficient
- prompt management
- stronger output validation

#### Memory Rule

knowledge retrieval != conversation memory

Memory supplies conversational context.
The knowledge base supplies authoritative evidence.
Memory must never replace or override evidence retrieval.

#### MCP Rule

```text
REST API ----+
             +----> Same services
MCP ---------+
```

V1 builds and exposes capabilities.
MCP does not get its own retrieval pipeline.

### V2 - Agentic Football Intelligence

V2 teaches an agent to use the reliable capabilities built in V1.

Scope:

- tool calling
- single orchestrating football intelligence agent
- MCP-powered workflows
- richer analysis workflows
- agent evaluation

Progression:

```text
Stable V1 Services
      ↓
Tool Calling
      ↓
Single Agent
      ↓
MCP-Powered Workflows
      ↓
Agent Evaluation
      ↓
V2 COMPLETE
```

Do not add multiple agents merely for architectural novelty.

### V3 - Advanced Intelligence

V3 is intentionally small and experimental.

Scope:

- specialized agents
- multi-agent orchestration
- optional JEV experiments
- advanced structured football analytics

Potential advanced retrieval experiment:

```text
Candidate Retrieval
        ↓
Hybrid Search
        ↓
Reranker
        ↓
JEV
        ↓
Final Context
        ↓
LLM
```

JEV is optional.

Specialized agents and multi-agent orchestration are optional.

They should only be adopted when they outperform simpler alternatives or
enable a clear product capability.

Advanced permissions, tracing, and optimization are not "V3 intelligence"
features. They should be added to the production architecture whenever real
requirements justify them.

## 21. Final Product Principle

The project should evolve according to one simple distinction:

- **V1**: Build and expose reliable capabilities.
- **V2**: Make an agent intelligently use those capabilities.
- **V3**: Experiment with whether specialized agents, JEV, and advanced
  analytics materially improve the system.

The project does not need to become a large multi-agent research platform to
be considered complete.

A measured, secure, deployed, well-documented V1 is already the primary
portfolio milestone.

## Canonical Rules

Use these sections as the authoritative source when a rule appears elsewhere
in the plan.

| Rule                                 | Source of truth                                       |
| ------------------------------------ | ------------------------------------------------------ |
| Baseline configuration               | Current Baseline Configuration                         |
| Evaluation discipline                | Retrieval Experiment Discipline                        |
| Failure handling                     | Failure Handling                                        |
| Memory boundary                      | Conversation and Memory                                 |
| MCP architecture                     | MCP Interface & Tool Exposure                           |
| Layering / separation of concerns    | Architectural Layering and Separation of Concerns       |
| V1 / V2 / V3 scope                   | Versioned Completion Targets                            |
| Embedding/index migration            | Embedding / Index Version Migration                     |

If duplicate wording elsewhere conflicts with a canonical section, the
canonical section wins.

## Immediate Execution Path

Stop planning and implement the evaluation baseline.

```text
CURRENT
RAG evaluation baseline
        ↓
Inspect actual current RAG implementation/configuration
        ↓
Document baseline configuration
        ↓
evals/questions.py
        ↓
evals/run_eval.py
        ↓
Run baseline through the real RAGChain
        ↓
Collect real retrieved contexts + generated answers
        ↓
Run RAGAS metrics
        ↓
Record baseline results
        ↓
Only then improve retrieval
```

Before writing or finalizing the evaluation runner, inspect the actual
current:

- RAGChain
- retrieval service
- source IDs
- request/response models
- chunking configuration
- embedding configuration
- n_results
- retrieved-document structure

The evaluation runner should call the same production code path rather than a
parallel mock interface.
