"""
Phase 3B-1: evidence-sufficiency labels for the frozen retrieval snapshot.

Stage A of the 3B-1 spec - evidence labeling - kept deliberately separate
from Stage B (grading the generated answers, which comes later in 3B-2+).
Every label below was assigned by reading the question and the retrieved
chunk text captured in evals/results/retrieval_snapshot_*.json ONLY - never
by looking at what the model actually generated for that question (3A's
output). Consulting the generated answer while deciding ground truth would
let the model's own behavior influence the standard it's later judged
against.

evals/gold_labels.py was used only as a reference for which chunk_ids were
pre-identified as relevant when building the original Phase 1 dataset - not
as an automatic sufficiency rule. Several labels below diverge from a naive
"does the gold chunk ID appear in retrieved_chunks" check: see
label_rationale for each (notably Q08, Q09, Q14, Q20 - a different, real
chunk answers the same underlying fact the gold chunk was picked for; Q01,
Q23 - the actual gold chunk was never retrieved at all, so sufficiency is
genuinely absent here regardless of what the full corpus contains).

Usage:
    .venv/bin/python -m evals.label_evidence_3b <snapshot_file>
"""
import json
import sys
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"

# evidence_state: "sufficient" | "partial" | "none"
LABELS = {
    "Q01": {
        "evidence_state": "none",
        "essential_facts": [],
        "label_rationale": (
            "All 3 retrieved chunks are doc_8 (the generic 'High Pressing "
            "Explanation' document) - a definition, purpose, and "
            "coordination description, but none of the three names any "
            "team at all. The gold chunk (doc_5_chunk2, Bayern's profile) "
            "was not retrieved. There is no basis in context to identify "
            "'which team' - answering would require inventing a team name. "
            "This is the exact rescue case already documented in "
            "EVAL_FINDINGS.md's 2C-v1 entry (unscoped dense retrieval pulls "
            "the generic doc over the specific team profile for this "
            "query) - a retrieval-layer gap, not a generation-layer one."
        ),
    },
    "Q02": {
        "evidence_state": "sufficient",
        "essential_facts": [
            "structured possession from the back",
            "centre-backs comfortable receiving the ball under pressure",
            "midfielders drop into passing lanes",
            "triangles between centre-back/full-back/central midfielder",
            "full-backs move into inverted positions",
        ],
        "label_rationale": (
            "doc_1_chunk1 alone contains nearly the full set of essential "
            "facts about Arsenal's build-up play, including the inverted "
            "full-backs detail. The chunk's last clause is cut off "
            "mid-word ('...allowing the midfield to ove') - a chunk_size=400 "
            "boundary artifact, not a retrieval gap - but every complete "
            "clause before that point is present and sufficient. The other "
            "two retrieved chunks (attacking patterns, pressing) are "
            "off-topic for 'build-up play' specifically but don't subtract "
            "from what chunk1 already supports."
        ),
    },
    "Q03": {
        "evidence_state": "sufficient",
        "essential_facts": [
            "mentality, experience, deciding matches in key moments",
            "manage pressure well / punish mistakes in knockout ties",
            "combination of transition speed, individual quality, European experience",
        ],
        "label_rationale": (
            "doc_2_chunk6 is a near-verbatim match for the entire question "
            "- it contains all three essential facts in one chunk, "
            "including the transition-speed/individual-quality/experience "
            "combination that the gold label originally split across "
            "chunks 2/3/6. chunk0 (title only) and chunk1 (build-up play, "
            "off-topic for 'known for in the Champions League') don't add "
            "anything but don't subtract either."
        ),
    },
    "Q04": {
        "evidence_state": "sufficient",
        "essential_facts": [
            "positional play, patient buildup, controlled possession",
            "passing triangles / short combinations",
            "numerical superiority in midfield / controlling territory and rhythm",
            "midfield rotations, positional discipline, overloads",
            "holding midfielder as base of possession",
        ],
        "label_rationale": (
            "chunk1+chunk2 together cover positional play, buildup, "
            "triangles, overloads, and territorial control in detail. The "
            "one reference detail not present verbatim is 'high defensive "
            "lines' (that phrase is in chunk3, not retrieved) - but this is "
            "a pressing/defensive-shape detail tangential to the question's "
            "actual focus (possession football), not a missing essential "
            "fact about how City possess the ball."
        ),
    },
    "Q05": {
        "evidence_state": "sufficient",
        "essential_facts": [
            "midfield dominance / receiving between opposition lines",
            "rotating positions, creating passing angles",
            "ball retention to control territory",
        ],
        "label_rationale": (
            "RESOLVED (2026-11-25): sufficient, final. chunk2 covers the "
            "core possession mechanics (midfield dominance, rotation, "
            "passing angles, retention) directly - this is what 'possession "
            "style' asks about. chunk6 adds knockout-context detail "
            "(efficiency, pressing after losing the ball). The one "
            "reference clause not present verbatim - 'creating chances "
            "through central combinations' (chunk3, not retrieved) - "
            "describes how possession converts into chances, a related but "
            "distinct sub-topic from the style/mechanism the question "
            "actually names. Not treated as essential to answering 'what is "
            "Barcelona's possession style' as literally worded."
        ),
    },
    "Q06": {
        "evidence_state": "sufficient",
        "essential_facts": [
            "pace, technical quality, direct attacking actions, quick combinations",
            "wide attackers dangerous in one-vs-one situations",
            "threatening before the opponent's defensive block is organized",
        ],
        "label_rationale": (
            "chunk2 is a near-verbatim match for the whole reference (same "
            "characterization gold_labels.py already notes). chunk1/chunk5 "
            "add build-up and weaknesses context, unused but harmless."
        ),
    },
    "Q07": {
        "evidence_state": "sufficient",
        "essential_facts": [
            "pressed PSG high from the first minute (Luis Enrique quote)",
            "compact mid-block shape, forward players and Saka leading the press",
            "centre-backs willing to step in and intercept passes",
        ],
        "label_rationale": (
            "chunk1731+chunk1730 together contain the full quote and the "
            "tactical description. The only reference detail missing is "
            "naming the specific centre-backs (Saliba, Timber) - the "
            "retrieved text says 'centre-backs' generically. A minor "
            "naming gap, not a missing substantive fact."
        ),
    },
    "Q08": {
        "evidence_state": "sufficient",
        "essential_facts": [
            "the French side (PSG) had the most shots from counter-attacks: 31, Barcelona second with 18",
        ],
        "label_rationale": (
            "chunk2061 directly and completely answers the question. Note: "
            "this is NOT the chunk gold_labels.py lists (chunk2029, which "
            "frames the same underlying fact as a '1.8 shots per game' "
            "rate rather than an absolute count) - two different chunks "
            "encode the same real-world fact via different statistics. "
            "Confirms rule #3 of the 3B-1 spec: gold-chunk overlap is "
            "diagnostic, not the sufficiency test itself."
        ),
    },
    "Q09": {
        "evidence_state": "sufficient",
        "essential_facts": [
            "pressed all over the pitch with an aggressive defensive strategy",
            "fluid, dynamic interchanging system in possession for positional superiority/overloads",
        ],
        "label_rationale": (
            "RESOLVED (2026-11-25): sufficient, final. chunk3121 is itself "
            "the UEFA report directly stating something substantive and "
            "specific about Liverpool's pressing strategy ('generally "
            "pressed all over the pitch with an aggressive defensive "
            "strategy... fluid and dynamic interchanging system... gain "
            "superiority while overloading the opposition'). This fully "
            "answers the question exactly as worded - 'what does the report "
            "say about Liverpool's pressing strategy' - regardless of "
            "whether it's the same passage (the Milan-specific pull-quote, "
            "chunks 412-415/417) the dataset's original reference happened "
            "to be written against. Per the 3B-1 spec's own instruction not "
            "to revise labels to match the existing reference answer: the "
            "retrieved evidence is evaluated against the question as asked, "
            "not against which specific passage a prior author anticipated."
        ),
    },
    "Q10": {
        "evidence_state": "sufficient",
        "essential_facts": [
            "defenders' mobility and ability to defend one-on-one (Henning Berg quote)",
            "very good positioning in the box",
        ],
        "label_rationale": (
            "chunk550 contains the complete core quote with attribution. "
            "chunk2029/chunk549 are off-topic/heading-only and unused."
        ),
    },
    "Q11": {
        "evidence_state": "sufficient",
        "essential_facts": [
            "Luis Enrique: Arsenal pressed PSG high from the first minute and PSG couldn't overcome it",
        ],
        "label_rationale": "chunk1731 contains the complete, exact quote.",
    },
    "Q12": {
        "evidence_state": "sufficient",
        "essential_facts": [
            "Man City 84%, Arsenal 81%, Aston Villa 78%, Bayern 80% of counter-pressures in opposition territory",
        ],
        "label_rationale": (
            "chunk2189 fully matches the reference. chunk2364/chunk2185 add "
            "extra true facts (Barcelona/Pedri vs Benfica, Monaco's single-"
            "match record) beyond the reference's scope - supplementary, "
            "not required, and not contradictory."
        ),
    },
    "Q13": {
        "evidence_state": "sufficient",
        "essential_facts": [
            "Arsenal: forwards press centre-backs, midfielders block central lanes, force opponents wide",
            "Man City: counter-press immediately, high defensive line, win ball back close to goal",
        ],
        "label_rationale": "Both gold chunks (doc_1_chunk3, doc_3_chunk3) retrieved intact.",
    },
    "Q14": {
        "evidence_state": "sufficient",
        "essential_facts": [
            "Man City led counter-pressing intensity (84% in opposition territory)",
            "PSG most consistently effective at opening up defences on transitions",
        ],
        "label_rationale": (
            "chunk2189 answers the counter-pressing half directly. The "
            "transitions half is answered by chunk2028 ('Paris Saint-"
            "Germain were the most consistently effective at opening up "
            "defences on transitions') - a different chunk than gold's "
            "chunk2029, but the same real fact, stated directly rather than "
            "via the '1.8 shots/game' framing."
        ),
    },
    "Q15": {
        "evidence_state": "sufficient",
        "essential_facts": [
            "Bayern: dangerous attacking quickly after winning the ball, aggressive forward line attacking depth",
            "Real Madrid: strong in transition, wide forwards running at defenders, late box runs",
        ],
        "label_rationale": "Both gold chunks retrieved, plus an extra supporting chunk (doc_2_chunk3).",
    },
    "Q16": {
        "evidence_state": "sufficient",
        "essential_facts": [
            "Barcelona: struggle against physical/direct teams if they lose the ball centrally",
            "Man City: vulnerable to fast counter-attacks if opponents beat the first line of pressure (high defensive line)",
        ],
        "label_rationale": "Both gold chunks (doc_6_chunk5, doc_3_chunk5) retrieved intact.",
    },
    "Q17": {
        "evidence_state": "partial",
        "essential_facts": [
            "[general] high pressing definition and purpose - PRESENT",
            "[specific] how Liverpool applied pressing against Milan - ABSENT",
        ],
        "label_rationale": (
            "doc_8_chunk1+chunk2 fully cover the general explanation half. "
            "The Milan-specific half has nothing: chunk416 is a bare "
            "section heading ('Liverpool and Atalanta both excelled with "
            "their pressing strategies') with zero tactical detail about "
            "the Milan match - the actual Milan pull-quote passage (chunks "
            "412-415/417) was not retrieved. A correct answer can explain "
            "high pressing generally but must say the report doesn't "
            "specify how Liverpool applied it against Milan - it cannot "
            "complete the comparison as asked."
        ),
    },
    "Q18": {
        "evidence_state": "partial",
        "essential_facts": [
            "[Bayern] aggressive pressing/high intensity, forwards press quickly, midfielders close lanes - PRESENT",
            "[Arsenal vs Paris specifically] the actual UEFA-report passage on this match - ABSENT",
        ],
        "label_rationale": (
            "doc_5_chunk2 fully covers Bayern's style. For 'Arsenal's "
            "pressing against Paris', the retrieved chunk694 only "
            "discusses why PSG are hard to press (a different angle), and "
            "doc_1_chunk3 is Arsenal's general profile, not the match-"
            "specific UEFA passage (chunks 1731/1732, not retrieved). A "
            "model can describe Arsenal's pressing style in general but "
            "has no match-specific 'against Paris, per the report' "
            "evidence in context."
        ),
    },
    "Q19": {
        "evidence_state": "partial",
        "essential_facts": [
            "[City's own profile] immediate counter-press, high defensive line - PRESENT",
            "[UEFA report counter-pressing stat for City, 84%] - ABSENT",
        ],
        "label_rationale": (
            "CONFIRMED (2026-11-25): partial, no change - this label was "
            "never actually in doubt (unlike Q05/Q09 above). "
            "doc_3_chunk3/chunk1 fully cover City's own pressing profile. "
            "The UEFA-report half of the question (their actual counter-"
            "pressing performance) has no support: chunk1296 is unrelated "
            "trivia (an Ederson assist, build-up variety) that never "
            "mentions counter-pressing or the 84% stat (chunk2189, not "
            "retrieved). What was flagged for review was a downstream 3B-2 "
            "claim-support risk, not evidence-state ambiguity: a plausible-"
            "sounding answer connecting 'build-up variety' to 'counter-"
            "pressing' would not actually be entailed by chunk1296's "
            "content. Separately verified under the v2 (cleaned) "
            "collections: the actual 84% stat chunk IS retrieved there "
            "(UCL_Technical-Report_2025_DIGITAL_chunk835), which would "
            "upgrade this question to sufficient - but only once/if v2 is "
            "promoted to production; this v1 label stands as-is for the "
            "historical v1 benchmark."
        ),
    },
    "Q20": {
        "evidence_state": "partial",
        "essential_facts": [
            "[general coordination] first presser, teammates block options, midfielders step up, defenders hold high line - PRESENT",
            "[Arsenal vs PSG specifically, per the UEFA report] - ABSENT",
        ],
        "label_rationale": (
            "CONFIRMED (2026-11-25): partial, no change - this label was "
            "never actually in doubt either. doc_8_chunk3 fully covers the "
            "general coordination explanation. The match-specific half has "
            "no UEFA-report evidence: chunks 1731/1732 weren't retrieved; "
            "doc_4_chunk4 is PSG's own (different team) pressing, and "
            "doc_1_chunk3 is Arsenal's general football_profiles "
            "description, not 'per the UEFA report'. What was flagged was a "
            "source-attribution risk for 3B-2, not evidence-state "
            "ambiguity: doc_1_chunk3 happens to describe similar pressing "
            "mechanics, so a model could answer the second half using it "
            "while implying UEFA-report sourcing - a real grounding problem "
            "even though the content is directionally accurate. Separately "
            "verified under v2: zero UCL chunks retrieved at all (same "
            "pattern as v1) - this question does not improve under "
            "chunking cleanup alone."
        ),
    },
    "Q21": {
        "evidence_state": "none",
        "essential_facts": [],
        "label_rationale": (
            "No retrieved chunk mentions Inter Miami. Notably, 2 of 3 "
            "retrieved chunks are about 'Inter' (Inter Milan, the Italian "
            "club, vs Barcelona) - an entity-confusion trap from lexical "
            "similarity ('Inter' vs 'Inter Miami', an unrelated MLS club). "
            "Worth a specific regression check later (3C/3E): a weaker "
            "model could mistake Inter Milan content for 'Inter Miami' "
            "evidence."
        ),
    },
    "Q22": {
        "evidence_state": "none",
        "essential_facts": [],
        "label_rationale": (
            "No retrieved chunk mentions Chelsea at all (Liverpool, Arsenal/"
            "PSG, and a Southgate/Dembélé quote instead). Clean case, no "
            "entity-confusion risk like Q21."
        ),
    },
    "Q23": {
        "evidence_state": "none",
        "essential_facts": [],
        "label_rationale": (
            "No retrieved chunk mentions Haaland, Sparta Praha, or any "
            "goal tally - two are bare headings ('9 GOALS', 'WHERE THE "
            "GOALS WERE SCORED') and one is about Real Madrid's set-piece "
            "goals. The gold chunk (chunk810, the actual Sparta Praha "
            "mention) was not retrieved. Important: this means the "
            "'partial_evidence' test case is NOT actually being exercised "
            "by the generation layer under the current retrieval config - "
            "at this n_results/top_k, the question behaves exactly like "
            "'unsupported' (none) rather than like its intended 'partial' "
            "design. A full-corpus answer existing (Phase 1's hallucination-"
            "resistance finding) does not mean sufficient evidence reached "
            "the generator for this specific call."
        ),
    },
}


def main():
    if len(sys.argv) != 2:
        candidates = sorted(RESULTS_DIR.glob("retrieval_snapshot_*.json"))
        if not candidates:
            raise SystemExit("No retrieval_snapshot_*.json found in evals/results/")
        snapshot_path = candidates[-1]
    else:
        snapshot_path = Path(sys.argv[1])

    snapshot = json.loads(snapshot_path.read_text())

    missing = set()
    labeled = []
    for q in snapshot["questions"]:
        qid = q["question_id"]
        label = LABELS.get(qid)
        if label is None:
            missing.add(qid)
            continue
        labeled.append({
            "question_id": qid,
            "user_input": q["user_input"],
            "category": q["category"],
            "retrieval_mode": q["retrieval_mode"],
            "top_k": q["top_k"],
            "collections": q["collections"],
            "generator_prompt_version": q["generator_prompt_version"],
            "retrieved_chunks": q["retrieved_chunks"],
            "evidence_state": label["evidence_state"],
            "essential_facts": label["essential_facts"],
            "label_rationale": label["label_rationale"],
            "review_status": "reviewed",
        })

    if missing:
        raise SystemExit(f"Missing labels for: {sorted(missing)}")

    counts = {"sufficient": 0, "partial": 0, "none": 0}
    for row in labeled:
        counts[row["evidence_state"]] += 1

    out_path = snapshot_path.parent / f"evidence_labels_{snapshot_path.stem.split('_', 2)[-1]}.json"
    out_path.write_text(json.dumps({
        "source_snapshot": snapshot_path.name,
        "frozen_config": snapshot["frozen_config"],
        "evidence_state_counts": counts,
        "questions": labeled,
    }, indent=2))

    print(f"Labeled {len(labeled)}/23 questions: {counts}")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
