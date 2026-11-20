# Evaluation Findings

A record of failure points discovered while building the Phase 1/2A
evaluation pipeline (`evals/`), and how each was resolved. `CLAUDE.md`'s
"Known code issues" section lists what's still open; this file is the
resolved counterpart - read it before re-investigating something that's
already been diagnosed here.

## Judge model: GPT-5+/6+ models reject temperature control

**What broke:** early baselines used `gpt-6-luna` as the judge. Repeated
scoring of identical input showed real run-to-run variance (e.g.
Faithfulness swinging 0.44 to 0.78 on the exact same answer+context).

**Root cause:** verified directly against the raw OpenAI API (not ragas)
that every GPT-5+/6+ model rejects `temperature != 1` outright ("Only the
default (1) value is supported"). The model's temperature was permanently
locked to 1.0 regardless of what was requested - this is an OpenAI-side
constraint, not a ragas bug.

**Resolution:** switched the judge to `gpt-4.1`, which honors
`temperature=0` for genuine reproducibility. See `evals/judge.py`'s
docstring for the full reasoning. Don't reach for repeated-sampling/
averaging to manage this kind of variance when a model that supports real
`temperature=0` is available - it treats the symptom, not the cause.

## Rate-limit crash on the first full gpt-4.1 run

**What broke:** the first full run against the new judge failed on ~64% of
questions with rate-limit errors.

**Root cause:** `asyncio.gather` fired all ~92 judge calls (23 questions x
4 metrics) simultaneously against a 30,000 TPM account limit for `gpt-4.1`.

**Resolution:** added a concurrency cap (`asyncio.Semaphore`, tuned to 2)
and exponential backoff retry (`evals/run_eval.py`'s `_call_with_retry`).

## Long runs getting killed mid-flight

**What broke:** the Bash tool's 30-minute background-task limit killed two
full eval runs partway through, independent of any code bug.

**Resolution:** restructured scoring to be per-question and checkpointed to
`evals/results/checkpoint.json` as each question finishes (atomic write via
temp-file + `Path.replace()`, judge-config fingerprint validation so a
checkpoint from different settings is discarded rather than silently
reused, and exclusion of partial-failure rows - a question with any `None`
metric doesn't count as "done"). Both real kill events were recovered from
cleanly afterward.

## RAGAS's modern metrics never populate `.reason`

**What looked broken:** every `{metric}_reason` field in every baseline
JSON is `null`.

**Root cause:** checked `ragas.metrics.collections`' actual source
(`faithfulness/metric.py`, `answer_relevancy/metric.py`,
`context_precision/metric.py`, `context_recall/metric.py`, ragas 0.4.3) -
none of them construct `MetricResult` with a `reason` argument, so it
defaults to `None` for every score, on every question, always. This is not
something our retry/checkpoint code could have captured even if it tried.

**Workaround, where the reason is actually needed:** `ContextPrecisionWithReference`
*does* generate a reason per retrieved chunk internally (visible in
`ContextPrecisionOutput`), it's just discarded before the aggregate score is
returned. To see it, replay the judge's per-chunk prompt/call directly
rather than relying on `metric.ascore()`'s return value - see the diagnostic
approach used to find the next two issues below.

## Context Precision is structurally unreliable for two categories

**What looked broken:** `multi_context` questions scored near-zero Context
Precision despite retrieval fetching exactly the right chunks;
`unsupported` questions produced wildly inconsistent Context Precision
(anywhere from 0 to ~1) across runs.

**Root cause:** `ContextPrecisionWithReference` judges each retrieved chunk
**in isolation** against the *whole* reference answer. For a comparison
question (`multi_context`) whose reference synthesizes two teams, no single
chunk about one team can ever satisfy that check - every chunk fails
regardless of retrieval quality. For "nothing is relevant" questions
(`unsupported`), there's no principled definition of a "useful" chunk, and
the judge gives inconsistent verdicts on near-identical chunks as a result.

**Resolution:** documented as a known limitation (`PROJECT_PLAN.md` Phase 1
§4.3). Read Context Precision per-category (`evals/analyze_results.py`),
never as a single aggregate, and never "fix" retrieval in response to a low
aggregate score without checking whether it's these two categories dragging
it down.

## `chunk_id` was silently dropped from the retrieval pipeline

**What broke:** no retrieved document - not in the `/search` or `/ask` API
response, not in the eval dataset - could be traced back to the specific
chunk it came from, which blocked building gold retrieval labels (nothing
stable to reference).

**Root cause:** `collection.query()`'s `results["ids"]` was requested from
Chroma but never read in `rag_service.py`'s `retrieve_similar_documents()`.

**Resolution:** surfaced `chunk_id` end-to-end - `rag_service.py`, the
`DocumentResult` response model (`/ask`'s response needed no change, since
it's a raw `List[Dict]`), and `evals/run_eval.py`'s baseline output
(`retrieved_chunk_ids` per question). Verified with a direct service call
and a live `/search` request before trusting it.

## PDF text-extraction order doesn't always match reading order

**What was found:** building gold retrieval labels for the Liverpool/Milan
pressing question, the supporting text turned out to be split across
non-contiguous chunk indices (412-415, then 417) - and 412-415 *logically
continue* a quote that starts in 417, despite having lower chunk indices.

**Root cause:** the UEFA report PDF interleaves a sidebar/pull-quote with
the main body paragraph on that page. `pdftotext`/`unstructured` extracted
them in a different order than the visual reading order.

**Status:** documented, not fixed. No amount of chunk-size/overlap tuning
can make a contiguous chunk range capture this passage - it needs a
layout-aware re-extraction (e.g. `unstructured`'s `hi_res` mode), which
would change every chunk ID and invalidate the gold labels built against
the current extraction. Deliberately deferred rather than bundled into
unrelated work. See `evals/gold_labels.py`'s note on this question.

## A hallucination-resistance reference turned out to be subtly wrong

**What was found:** the "unsupported" question about Erling Haaland's goal
tally assumed the corpus had zero information about him. Building gold
labels by searching the raw corpus (not retrieval output) found the report
*does* mention one specific Haaland goal (against Sparta Praha, on an
"eye-catching goals" list) - just not a cumulative tally, which is what the
question actually asks.

**Why it was almost missed:** the first search for "Haaland" used `| head
-5`, which truncated mid-chunk and cut off the one line that contained the
match - so it looked like "not found" on first pass. Caught by re-checking
directly against the raw file instead of trusting a piped/truncated view.

**Resolution:** split a new `partial_evidence` category out from
`unsupported` (relevant evidence exists but is insufficient, vs. no
relevant evidence at all). Rewrote the reference in `evals/questions.py` to
describe what the corpus actually contains, and gave it its own gold label
(`chunk810`) in `evals/gold_labels.py` rather than an empty one.

## Phase 2B: chunking cleanup confirmed, hybrid retrieval rejected

**What was tested**, via the zero-cost `evals/retrieval_eval.py` (Recall@k/
Precision@k/MRR/nDCG@k against gold labels, no generation, no RAGAS judge -
built specifically because this comparison burned real OpenAI quota the
first time around by running the full `evals/run_eval.py` pipeline four
times in a row - see the quota-exhaustion entry below):

```text
config              recall@k  precision@k   MRR     nDCG@k
v1-dense (frozen)     0.5119     0.3492    0.627     0.5069
v1-hybrid             0.3984     0.2698    0.4365    0.3761
v2-dense              0.5833     0.4127    0.7063    0.5856
v2-hybrid             0.5476     0.3651    0.6587    0.539
```

**Chunking cleanup (v2) is a clear, confirmed win.** `v2-dense` beats the
frozen `v1-dense` baseline on every metric. This is independent of hybrid
retrieval entirely - the comparison was deliberately run dense-only first
so the two variables (chunking, retrieval mode) weren't conflated.

**Hybrid retrieval (dense + BM25, RRF k=60) is rejected - it underperforms
dense-only on both chunk versions**, not just the dirty v1 corpus. A
candidate-pool diagnostic (checking membership in each method's own top-20
pool *before* fusion, run on v2) explains why, precisely:

- 1 question gained a correct hit at the final top-3 that dense alone
  missed ("Which team uses aggressive high pressing?").
- 3 questions lost recall entirely or partially under hybrid that dense
  alone had right, including one ("Which teams excelled in counter-
  pressing") where BM25 had *zero* evidence for that specific gold chunk
  (absent from its own top-20 pool) - RRF still demoted a confident,
  correct dense result in favor of something that scored moderately in
  both rankings. This is RRF behaving exactly as designed (rewarding
  cross-method agreement over single-method confidence), not a bug - it's
  just the wrong behavior for this corpus/query style.
- 2 more questions have real evidence in BM25's own top-20 pool that
  dense's pool entirely lacks, but current fusion still fails to promote
  either into the final top-3 anyway - useful evidence existing in the
  combined pool and fusion successfully surfacing it are two different
  things.
- 6 further questions kept the same recall under both modes but shifted
  MRR/nDCG (3 better under hybrid, 3 worse) - reordering within an
  already-correct top-3, not a hit/miss change.
- The remaining 11 of 21 scored questions: 3 literally identical
  retrieved_chunk_ids, 8 different chunk IDs but identical metrics (same
  hit count and rank position, different non-gold filler in the unused
  slots). Collapsing all of this into "identical outcome" understates how
  much actually changed underneath an unchanged aggregate number - the net
  effect nets out close to a wash/slight negative, but it isn't from
  nothing moving.

**Weighted RRF (giving dense and BM25 unequal weight in the fusion sum) was
considered and deliberately deferred** - not because of parameter-space
size (with `k` fixed, it's really one degree of freedom: the dense:BM25
ratio), but because there are only 21 gold-labeled questions here, already
repeatedly inspected by hand while debugging this exact feature, and no
held-out validation set. Tuning a weight against the only data available
and calling the result validated would be fitting to the test set, not
measuring anything.

**Decision: Phase 2B evaluated, dense retained.** `v2-dense` is the
default going forward. The hybrid code path stays in the repo (cleanly
flag-gated, `RETRIEVAL_MODE=hybrid`) as a documented, evidence-backed
negative result, not a live default. Revisit combining a wider hybrid
candidate pool with a reranker (Phase 2D) rather than tuning RRF weights
further on this same question set.

## OpenAI quota exhaustion mid-experiment

**What happened:** a `v2-hybrid` run against `evals/run_eval.py` (full
generation + RAGAS judge) returned all `None`/zero requests - "OpenAI
quota exceeded". Checking the *previous* run's results more carefully (not
just the log tail) showed the same failure had already started 13 of 23
questions into the `v2-dense` run before that - generation still worked,
but judge scoring failed and silently fell back to `None` after
exhausting retries. The `None`s didn't skew that run's printed aggregate
(filtered out of the mean), but the surviving subset wasn't random - every
`cross_source`, almost every `multi_context`, both `unsupported`, and the
`partial_evidence` question were among the missing 13, while the easier
`football_profile`/`uefa_report` categories mostly survived. Treating that
aggregate as a real result (which an earlier pass through this work
briefly did) would have been comparing a biased subset to the frozen
baseline's full 23.

**Root cause:** `evals/run_eval.py`'s full pipeline costs roughly 19 OpenAI
calls per question (1 generation call, then several per RAGAS metric -
`ContextPrecisionWithReference` alone calls the judge once per retrieved
chunk, not once per question) - and it got run four times in a row
(`v1-hybrid`, `v2-dense`, `v2-hybrid`, plus the original frozen baseline)
while iterating on a retrieval change, burning through the account's quota
well before the comparison was actually finished.

**Resolution:** built `evals/retrieval_eval.py` - Recall@k/Precision@k/
MRR/nDCG@k against gold labels with zero OpenAI calls at all (this
project's ChromaDB collections use Chroma's own local default embedding
model, not an OpenAI one, and BM25 is already local). Use it while
iterating on any retrieval change; only run the full `evals/run_eval.py`
once a retrieval-only result looks genuinely promising enough to justify
checking answer quality too.

A separate bug found while diagnosing this: `evals/analyze_results.py`'s
per-category breakdown crashed (`TypeError`) whenever an entire category's
mean came back `None` (exactly what the partial-failure `v2-dense` run
triggered) - fixed to print `None` instead of crashing.

## Building gold retrieval labels from retrieval output would be circular

**Risk avoided:** if "relevant chunk" labels are built by looking at what
the current retriever returns, the labels just validate retrieval against
itself - a bad retriever and a "correct" gold set could agree with each
other for the wrong reason.

**Approach used:** dumped the full corpus directly via ChromaDB's `.get()`
(not `.query()` - no embedding similarity involved) to local JSONL files,
then found supporting chunks by searching the raw text for the specific
facts each reference cites. Gold labels were built with zero dependency on
what the retriever happens to rank highly.

## Phase 2C scope narrowed to what the corpus actually supports

The original Phase 2C plan listed six filterable dimensions: source,
document, team, competition, season, page/section. Source-level filtering
already existed (`source_ids`). Of the rest, only `document_ids` turned out
to have real data behind it:

- **football_profiles** is 8 separate documents (one per team) - filtering
  by document is meaningful here, and this is where the one demonstrated
  win came from (below).
- **ucl_technical_report_2025** is a single ingested PDF - one `doc_id`,
  one `parent_id` shared by every chunk in the whole collection. Filtering
  by `document_ids` here would return the entire collection unfiltered;
  there's nothing to narrow down to until more reports/PDFs are ingested,
  or the single report is deliberately split into multiple logical
  sub-documents at ingestion.
- **team** metadata would be redundant with `document_ids` today, since
  football_profiles is already one document per team - `team="Arsenal"`
  and `document_ids=["<arsenal_doc_id>"]` behave identically. Deferred
  until a team has multiple documents, or team evidence starts spanning
  documents/sources.
- **competition, season, page/section** aren't present in this corpus at
  all (one competition, one season) - deferred indefinitely rather than
  manufacturing metadata dimensions the data doesn't support.

**2C-v1 (`document_ids`, dense-only) - demonstrated value case.** Of 6
single-document football_profile questions tested with and without the
filter, 5 showed zero difference (dense retrieval already found the right
chunk without help). One showed a real rescue: *"Which team uses aggressive
high pressing?"* doesn't name Bayern, so unscoped dense pulled a generic
"High Pressing Explanation" doc from a different source (recall 0.0, wrong
document entirely). Scoped to `document_ids=["doc_5"]` (Bayern's profile),
recall/MRR/nDCG all went to 1.0. This is the actual value proposition of
explicit filtering: it does nothing when retrieval is already right, and
fully rescues cases where the query itself is too generic for embeddings
to find the right document unaided - it is a caller-provided hint, not a
retrieval-quality technique like hybrid search or reranking, and the
caller (UI, conversation state, access control) is expected to supply it,
never the retrieval layer guessing it from the query text.

**2C-v1 validation - 4 deterministic cases, all passed, zero OpenAI
calls.** Filtering is deterministic (it either returns chunks from the
specified documents or it does not), so no full RAGAS run was needed:

1. No `document_ids` → `retrieved_chunk_ids` identical to the pre-2C
   baseline across all 23 questions, diffed directly (not just
   metric-equal - the Phase 2B hybrid comparison already showed identical
   metrics can hide different chunk IDs underneath).
2. Correct single `document_ids=["doc_5"]` → all 3 returned chunks had
   `parent_id: doc_5`, nothing from any other document.
3. Nonexistent `document_ids=["doc_999"]` → 0 results, no fallback to
   unfiltered search.
4. Multi-document `document_ids=["doc_5", "doc_1"]` → results correctly
   spanned both requested documents (Bayern + Arsenal chunks
   interleaved by relevance), nothing from any other document.

**2C-v1 closed.**

## 2D-1 experiment spec locked before implementation

Phase 2B's hybrid retrieval fused dense and BM25 via RRF down to a final
top-k *before* anything else could see the full candidate set - exactly
the step that underperformed. 2D must not repeat that mistake under a
different name: reranking the RRF-fused top-k would just be reranking an
already-pruned, already-wrong pool.

2D-1 instead reranks the **deduplicated union** of dense top-N and BM25
top-N (reusing `_dense_search_multi`/`_bm25_search_multi` from 2B
directly - no new retrieval primitives needed, only a different
combination step in place of `_rrf_fuse`):

```text
dense top-10  -\
                 >- union, dedupe by chunk_id -> cross-encoder rerank -> top-3
BM25 top-10   -/
```

Locked before running, not tuned mid-experiment:

- `candidate_pool_per_retriever = 10`, `final_k = 3`
- reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`
  (sentence-transformers, local, zero API cost) - the *initial* locked
  choice for 2D-1, not necessarily the final production reranker; a
  negative result means this reranker/pipeline didn't help, not that
  reranking as a technique is useless
- an additional diagnostic 2B's analysis had to reconstruct after the
  fact: record candidate recall over the deduplicated union *before*
  reranking, separately from Recall@3/Precision@3/MRR/nDCG@3 on the final
  top-3. This distinguishes a reranker failure (gold chunk was in the
  union, reranker didn't surface it) from a candidate-generation failure
  (gold chunk was never in the union) from the start, rather than
  diagnosing it after the fact the way 2B's candidate-pool analysis did.

## Phase 2D-1 result: small aggregate edge, real volatility underneath

23-question `evals/retrieval_eval.py` run, v2 corpus, `pool=10`:

```text
config              recall@k  precision@k   MRR     nDCG@k   union_recall
v2-dense (baseline)  0.5833     0.4127     0.7063    0.5856        -
v2-rerank (2D-1)     0.6028     0.3968     0.7381    0.5930      0.8504
```

A small edge over dense on 3 of 4 metrics, but underneath: 4 gains
(including two full 0.0→1.0 rescues), 5 losses (including two full
1.0→0.0 collapses), 12 unchanged, across 21 scored questions - not a
clean win on inspection.

**Traced both full-collapse losses to root cause, verified directly
against the real ChromaDB collection, not guessed at:**

1. **Candidate-generation gap.** One gold chunk ranked 19th in dense and
   18th in BM25 out of the full 1098-chunk collection - just outside the
   `pool=10` cutoff per retriever, not deeply buried.
2. **Reranker misjudgment with a genuine confound.** A different chunk
   consistently outranked the correct gold chunk on two separate
   questions. Traced directly to the raw PDF extraction output (via
   `DocumentLoader.load_pdf()`, before any chunking code runs): the
   original text itself breaks mid-word - `"...gained most from the
   counter-press\n\nDEFENCE TO ATTACK\nPARIS' COUNTERATTACKING
   MENACE..."` - a genuine PDF-extraction artifact, not a bug in this
   project's own `_chunk_paragraph`/`_chunk_fixed` logic (confirmed: the
   paragraph is only 229 characters, well under `chunk_size=400`, so our
   own chunker isn't the one making the cut). Repairing the truncation
   likely wouldn't fully fix the ranking problem, though: even whole,
   that chunk legitimately mentions teams gaining from counter-pressing -
   it's topically adjacent, not nonsense. The deeper issue is this
   specific MS MARCO-trained cross-encoder not reliably distinguishing
   primary topic from secondary mention, or team-level aggregate stats
   from player-level anecdotes (Pedri, João Neves) that mention the same
   term.

## Phase 2D-2: candidate pool expansion (10→20) - evaluated, rejected

Tested whether the candidate-generation gap (cause 1 above) is fixable by
widening the pool, deliberately without touching the PDF extraction
artifact (cause 2) in the same run - re-ingesting to fix extraction would
change every chunk ID and invalidate the gold labels, making the result
non-comparable. One variable at a time.

Added two diagnostics this pass: **Oracle Recall@3** (`min(3, |pool ∩
gold|) / |gold|` - the best Recall@3 any selector could achieve from the
exact candidate pool, separating a 3-slot capacity limit from the
reranker's own selection judgment) and per-stage **latency** (candidate
generation vs. reranking measured separately). Also fixed a real
inefficiency found while adding latency measurement:
`evals/retrieval_eval.py` was rebuilding the candidate pool a second time
just to compute the union-recall diagnostic, after `RAGChain.retrieve()`
had already built it once internally - doubling candidate-generation cost
per question. Now built once and reused for both the diagnostics and the
reranking step.

**Hypothesis recorded before running** (deliberately non-directional):
widening the pool should improve or preserve union recall (it can only
add candidates), but final Recall@3 could improve, stay flat, or get
worse - more candidates means more distractors too, and 2D-1 already
showed this reranker doesn't reliably separate primary evidence from
plausible-but-wrong secondary mentions.

**Result:**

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

The "could get worse" branch of the hypothesis is exactly what happened.
`union_recall` and `oracle_recall@3` both improved - the wider pool
genuinely found more correct candidates, as expected. But **every final
metric got worse anyway**: the predicted "more candidates, more
distractors" failure mode, not a coincidence. All of the degradation is
isolated to the `uefa_report` category (0.45 → 0.4167); every other
category is byte-identical to the N=10 run - exactly the corpus section
where the team-vs-player/primary-vs-secondary-topic confusion was already
hand-traced above. A wider pool just handed that already-confused
reranker more ways to get it wrong, specifically where it was already
struggling. Latency also increased 42% overall (mostly reranking time,
+62%, from scoring twice as many candidates).

**The Oracle Recall@3 diagnostic sharpens the whole 2D-1/2D-2 picture**:
at N=10, Oracle Recall@3 (0.8385) sits very close to union_recall
(0.8504) - the 3-slot output cap itself costs almost nothing (1.2
points). That means **nearly the entire 0.8385 → 0.6028 gap (23.6 points)
is the reranker's own selection judgment**, not a candidate-generation or
output-capacity problem.

**Decision: `RERANK_CANDIDATE_POOL` stays `10`.** Widening the pool
doesn't fix a weak ranker, it just gives it more rope. Any further
improvement attempt should target the reranker's judgment itself - a
different/stronger model, as its own separately-flagged experiment, not
tuned against this same 21-question set - rather than candidate-pool
size.

## Phase 2D closed: experimental opt-in retained, dense stays default

With 2D-1's result (small, volatile aggregate edge) and 2D-2's rejection
(the bottleneck is the reranker's own judgment, not pool size) both in,
stepped back to decide Phase 2D overall rather than chase a third
retrieval-tuning experiment against the same 21-question set.

**Decision: retain `retrieval_mode="rerank"` as opt-in, keep
`DEFAULT_RETRIEVAL_MODE="dense"`.** The code and both experiments are kept
(not deleted) - they're real evidence a future reranker-model comparison
will need, and the capability does help on some questions even though it
isn't reliable enough to be the default. Labeled explicitly as
experimental, not production-approved.

**Real implementation gap found while verifying this was actually
reachable from the public API**: `retrieval_mode` was fully wired through
`RAGChain.retrieve()`/`.ask()` and `rag_service.py` (whose
`_check_document_ids_supported` guard already rejected `document_ids`
combined with `"hybrid"` or `"rerank"`), but `SearchRequest` had no
`retrieval_mode` field at all, and `routes.py` never passed one to
`rag_chain.ask()` / `search_accross_sources()`. So `/search` and `/ask`
could only ever run dense retrieval, regardless of what was implemented
and evaluated internally - a documentation-vs-reality mismatch, not a
design decision. Fixed as part of this closure: `SearchRequest` now has
`retrieval_mode: Literal["dense", "hybrid", "rerank"] = "dense"`, threaded
through both endpoints.

**Production-promotion criteria recorded** (see `PROJECT_PLAN.md`'s "2D
closure" subsection for the full list) - deliberately not "zero
regressions on every question" (that bar would reject even a genuinely
better model), but: held-out benchmark (this 23-question set is now
contaminated for that purpose), meaningful aggregate improvement, no
category-level collapse, a regression tolerance fixed *before* the run,
a latency budget, and the model/config locked by name and version before
evaluating - the same discipline already used for the RAGAS judge and for
2D-1/2D-2's reranker itself.

## Phase 3A: structured-citation JSON truncated under the old `max_tokens`

**What broke:** the first full `evals/citation_eval.py` run (23 questions,
real `rag_chain.ask()` calls, no mock path) scored 21/23 with 2 failures:
"Model response did not match the required structured answer schema."

**Not accepted as noise:** reproduced both failures directly against the
raw OpenAI API (not through the eval harness) with repeated retries, since
`temperature=0.3` is non-deterministic and a single failed call proves
nothing on its own. Every failing attempt showed `finish_reason: "length"`
with `completion_tokens` landing exactly at the `300` cap.

**Root cause:** `max_tokens=300` was a Phase 1-era value, sized for the
old plain-text answer format. Phase 3A's structured `{answer, claims:
[{text, citation_ids}]}` schema repeats each claim's text a second time
inside the `claims` array, on top of the top-level `answer` string -
roughly doubling token needs for the same content, especially for
multi-claim, cross-source questions (the two that failed were both
cross-source/multi-chunk UEFA-report questions). Unlike the old
plain-text format, which degrades gracefully to a cut-off sentence when
truncated, a response cut off mid-JSON is fully unparseable - the entire
answer was lost, not just shortened.

**Resolution:** raised `LLMService.__init__`'s `max_tokens` default from
`300` to `700`. Verified via 8 live retries (4 attempts x the 2
previously-failing questions) before trusting the fix - all 8 passed with
`schema_valid=True`, actual output tokens 282-377, well under the new
cap. Then reran the full 23-question `evals/citation_eval.py`: **23/23
scored, 0 failed, schema_compliance=1.0, citation_validity=1.0, 0
questions with invalid citations** - confirmed no regression, not just a
fix for the two known failures. Results in
`evals/results/citation_eval_20261120T115756Z.json`.
