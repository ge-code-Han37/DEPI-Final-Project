# Engineering decisions

Short log of decisions that were not obvious, with the reasoning and the
consequence. Everything here is implemented and covered by the test suite or the
metrics files unless stated otherwise.

## Data and framing

**D1 — Drop `major`.** 11,425 missing values (28.72%) and 5,308 distinct free-text
values. The notebook mode-imputed it, inventing a modal category, and one-hot
encoded it — a wide, unstable dummy block. Dropped from every feature set. This
deviates from the notebook and is disclosed.

**D2 — Adults first.** Primary experiments use respondents aged 18+ (32,499 of
39,775). Ages above 100 (1998, 1996, …) are set to missing before imputation so
they cannot be median-filled into a plausible value. A 12-experiment sensitivity
run on the full sample shows results within ±0.01 macro F1, so the restriction is
not manufactured.

**D3 — Weighting as a full factorial axis.** 96 fits instead of 48. `balanced`
improves macro F1 (up to +0.04) at a 1–3 point accuracy cost; reporting both makes
the trade-off visible instead of asserting a winner.

**D4 — No score or level of any subscale enters X, in any regime.** For `r2` the
other subscales' scores are deterministic functions of its own feature columns
(pure redundancy); for `r1` they would inject a near-target signal (r up to 0.80)
and make the "no questionnaire" baseline meaningless.

**D5 — One split per target, stratified on the 5-class label.** The binary task is
a coarsening of it, so both tasks share rows and are comparable; all 32
configurations per target share the same train/val/test rows. Splits are stored as
row ids and validated against the frame on reload.

**D6 — Two model families, no tuning.** LogisticRegression (`max_iter=1000`) and
HistGradientBoosting (sklearn defaults, `early_stopping=False` for determinism).
A grid of 96 cells is a comparison, not a search; tuning would confound the
comparison. Test-set reuse across the grid is by design and disclosed.

**D7 — Native categoricals for HGB, one-hot for LR.** HGB rejects sparse input
and cannot take NaN or negative codes in categorical columns, hence
`CategoryCodeEncoder` (codes 1..n, 0 = missing/unseen, codebook saved in the
schema). `country` (145 values < 255) is used as a single native categorical
rather than 145 dummies.

## Performance / platform

**E1 — Pin OpenMP to one thread.** On this Windows host one HGB fit took 262 s
with the default 12-thread pool and 3 s with `OMP_NUM_THREADS=1` (thread overhead
dominates for 14-feature tables). Set before sklearn import in `ml/train.py`. The
full 96-fit grid runs in ~7 minutes.

**E2 — No country grouping.** Grouping to top-N was prepared as a cost control,
then unnecessary once E1 was applied; full fidelity kept.

## Retrieval / LLM

**E3 — TF-IDF default, MiniLM optional.** The prototype used
`paraphrase-multilingual-MiniLM-L12-v2` + FAISS, which needs torch (not installed
here, and Python 3.14 has limited wheel support). TF-IDF + IDF-coverage rerank is
deterministic and dependency-light; the MiniLM backend is one env var away and
falls back automatically if the imports fail.

**E4 — Arabic→English glossary expansion.** The corpus is English, so a lexical
retriever cannot match Arabic queries. ~90 term mappings (including Egyptian
colloquial) plus a few ambiguous English phrases. Not translation — a lexical
bridge, unnecessary under MiniLM.

**E5 — IDF-weighted coverage rerank.** Pure cosine put a self-help section on
"warning signs" above the mhGAP suicide content (relevant chunk at rank 13).
Blending cosine with IDF-weighted query-term coverage over the top 60 candidates
fixed it and lifted the retrieval check from 0.867 to 1.000. Rerank weight 0.4.

**E6 — Safety is a rule, not a prompt.** The prototype only asked the model to
take self-harm seriously in its system prompt. `sano/safety.py` screens first:
first-person ideation → fixed emergency response with retrieval and generation
bypassed; self-harm *as a topic* → normal cited answer **plus** a support note
(blocking "what are the warning signs of suicide?" would be wrong); diagnosis or
dose requests → scope notice. No hotline numbers are hard-coded (they vary by
country and cannot be verified here): the response points to local emergency
services and to a person who can be physically present.

**E7 — Route before retrieving (revised after review).** The first version sent
every message through retrieval + generation, so a greeting was answered with
"the sources do not cover this" and an emotional message pulled in
substance-use/psychosis passages. `sano/intent.py` now classifies first:
greeting, small talk, support, knowledge, assessment, unclear (crisis is decided
earlier by `safety.screen`). Greetings and support do not need documents;
knowledge questions do.

**E7b — No extractive fallback as a user-facing answer.** Quoting three source
sentences is not generation and, for an off-topic retrieval, not even an answer.
The class was removed. Without a model, scripted replies cover greeting/support/
clarification and a knowledge question states that generation is unavailable.
The UI and the response `generator` field make the distinction visible.

**E7c — Relevance is topical, not just numeric.** A TF-IDF score does not separate
"What is the capital of France?" (0.135) from a real Arabic question (0.104), so
an absolute threshold alone cannot gate retrieval. `rag/relevance.py` maps each
query to topics (through the Arabic glossary) and only chunks tagged with one of
those topics are eligible; no topic means no sources. The 15-question retrieval
check still reports 1.000.

**E7d — Disclaimers follow the assessment.** The generic disclaimer was appended
to every answer, including greetings. It now appears only in assessment replies,
where a score is actually shown.

**E8 — Provider-agnostic LLM client.** One OpenAI-compatible interface covers the
Freebuff API, Ollama, vLLM and OpenAI; the in-process Qwen3-4B path is kept as
`LocalTransformersClient` for GPU/offline use. Timeouts plus bounded retries on
429/5xx; the notebook's 250-token cap and 0.6 sampling temperature are replaced by
configurable 700 tokens / 0.3 for factual grounding.

**E9 — Direct scoring is separated from model estimates.**
`sano/scoring.py` computes the real DASS-42 scores; the ML service only produces
band *estimates* from held-out items. When a user answers all 42 items, the
pipeline reports the direct score as the primary value and the estimate as a
secondary, clearly-labelled cross-scale check.

**E10 — Support replies are composed, and dialect-aware.** A single paragraph per
language ("شكراً إنك قلت لي ده … أنا معاك") was the wrong shape: it repeated the
user's words, labelled the experience as "إجهاد", and said the same thing every
turn. `sano/conversation.py` now builds the reply from three inputs: the facets
the message describes (anhedonia, exhaustion, sleep, worry, withdrawal,
self-criticism, work pressure, relationship, grief), the register it was written
in (Egyptian / MSA / English, mixed → Arabic), and what this session already said
and asked. It emits one acknowledgement of a specific aspect, an optional
normalising line once, and one facet-specific question, skipping anything already
used. No disorder name, no "stress/burnout" label, no stock openers, no echo of
the message, one question at most. `SUPPORT_PROMPT` carries the same contract for
the model-backed path. `tests/test_conversation_quality.py` covers Egyptian, MSA,
English, mixed, short, ambiguous and four-turn conversations, plus crisis priority
and the untouched knowledge path.

**E10b — Routing recognises MSA and hesitant continuations.** "أشعر بأنني لست
قادراً…" and "مش عارف، يمكن من كام شهر" previously fell to `unclear` and got
"مش فهمت رسالتك". The Arabic distress markers are now matched on folded text
(hamza/ة/ى normalised, diacritics removed) and include MSA phrasings and hesitant
continuations. Genuine knowledge questions and keyboard mash still route as before.

**E11 — One structured state per conversation, not per message.** Routing each
message in isolation answered the same question twice and never connected a
suggestion to its outcome. `sano/state.py` keeps concern, preliminary domain,
symptoms, duration, frequency, intensity, functional impact, triggers,
interventions (with tried/outcome), questionnaire status, safety and questions
already asked. Missing values are stored as `None`/`not_assessed` and sent to the
model as unknown, so it cannot fill them by guessing. `domain` is a retrieval
hint only.

**E12 — The next question is chosen, not scripted.** `next_question()` returns
the first missing dimension for the suspected domain (universal facts first, then
domain-specific: anhedonia/energy/appetite for depression, worry/physical/
avoidance for anxiety, stressors/coping for stress). Consumed keys are recorded,
so a question cannot repeat. The scripted composer keeps its own memory so the
offline path obeys the same rule.

**E13 — Interventions are retrieved, and gated.** `sano/interventions.py` maps
domain → protocol + query, adds the user's symptoms to the query, topic-filters
the search and requires a minimum score. Below it the pipeline asks another
question instead of presenting a technique as evidence-based. The protocol
catalogue is one primary entry per domain, deliberately small.

**E14 — The questionnaire is optional and gated.** It is offered once, only
after ≥3 symptoms plus a duration or functional impact and at least three turns,
explained as a self-report band and not a diagnosis, and declining returns to the
conversation. Scores come only from the user's 42 answers. A severe band adds
referral; a low band is never treated as proof of safety.

**E15 — Evaluation is separate from unit tests.** `sano/conversation_eval.py`
runs 35 multi-turn scenarios with 203 assertions across depression, anxiety,
stress, mixed/unclear, rejection, follow-up, assessment, safety, referral, RAG,
Egyptian/MSA/English/code-switch/spelling and noise. The stub model means it
measures orchestration, not prose; live Qwen transcripts are captured separately
and read by a human. Passing tests is not presented as evidence of conversational
quality.

## Known gaps

* Live generation was exercised against `qwen/qwen3.8-27b` on Groq (see
  `docs/conversation_transcripts.md`), but only for a handful of turns; Arabic
  fluency and empathy are still judged from a small sample, not evaluated.
* `iris.who.int_…content.pdf` has no text layer; it is excluded from the index and
  recorded in the manifest. OCR not implemented.
* Retrieval evaluation is keyword-hit based (15 questions). No human relevance
  labels, so ranking quality beyond gross failures is unmeasured.
* No probability calibration, no subgroup fairness audit.
