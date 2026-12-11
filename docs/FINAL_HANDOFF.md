# SANO — Final Backend Handoff

## 1. Architecture summary

SANO is a Python backend (standard library + numpy/scikit-learn/requests) that
combines a knowledge base (RAG over 14 WHO/NICE documents), a DASS-42
questionnaire scorer + trained severity estimator, a conversation state
machine, an intervention retriever, an independent safety layer, and an
OpenAI-compatible LLM client.

Pipeline order (`sano/pipeline.py:SanoAssistant.respond`):

1. Safety screen (`sano/safety.py:screen`) — runs first, can bypass everything.
2. Conversation state update (`sano/state.py:ConversationState.observe`).
3. Intent routing (`sano/intent.py:route` + `_refine_intent`).
4. Optional DASS-42 scoring + ML severity estimate (`sano/ml_service.py`).
5. Action plan (`ConversationState.plan_action`).
6. RAG retrieval + reranking (`sano/rag/retriever.py`).
7. Intervention selection (`sano/interventions.py:plan_intervention`).
8. LLM generation or scripted fallback (`sano/rag/generate.py`).
9. Grounding/citation filtering (`pipeline.respond`).
10. Structured `SanoResponse` returned to the API.

Components are injectable (retriever, generator, estimator, client, state) so
each is independently testable.

## 2. Root causes of previously observed failures

- Questions repeated because state was not persisted across turns and `asked`
  was not consulted. Fixed: `ConversationState.asked` + `next_question` /
  `_next_key` skip used keys; `answered_questions` tracking added.
- Symptoms/causes invented because extraction was per-message and unstructured.
  Fixed: structured `ConversationState` records only cues actually present;
  "من ساعة اللي حصل" recorded as "important event" without assuming bereavement.
- LLM failures silently became generic answers. Fixed: chat.py catches
  `LLMError`, falls back to scripted path, sets `llm_status="failed"` and
  `fallback_used=True`, never pretends generation succeeded.
- Crisis state cleared by "تمام"/topic change. Fixed: crisis persists until
  `_is_clear_safety_answer` with whole-word matching; recurring/refusal keeps
  crisis active.
- `safety=ok` shown during crisis. Fixed: frontend reads
  `state.safety_status` (safe/concern/crisis); backend sets crisis.
- Repeated explanations. Fixed: `support_state` used-ack tracking + normalise
  once per conversation.

## 3. Files created or modified (this task)

- `sano/pipeline.py` — extended `SanoResponse` with frontend contract fields
  (conversation_id, message_id, safety_status, crisis_mode_active,
  detected_domains, classification, severity_estimate, confidence,
  conversation_stage, intervention, llm_status, fallback_used,
  requires_human_support); populated in both crisis and normal paths.
- `sano/chat.py` — added `/api/health`, `/api/history`, `/api/state`
  endpoints; passes `conversation_id` (sid) to `respond`; LLMError fallback
  sets `llm_status`/`fallback_used` and syncs state.
- `sano/cli.py` — `cmd_ask` catches `LLMError` and uses honest fallback.
- `docs/FINAL_HANDOFF.md` — this document.

Previously completed (per conversation history): `sano/safety.py`,
`sano/state.py`, `sano/replies.py`, `sano/conversation.py`,
`tests/test_crisis_safety.py`, `tests/test_conversation_state.py`,
`docs/crisis_live_transcript.md`.

## 4. Component integration

- LLM: `sano/llm.py:OpenAICompatibleClient` (any OpenAI-compatible endpoint),
  timeouts, bounded retries/backoff, error mapping (401/402/404/429/5xx).
- Classification: `sano/ml_service.py:SeverityEstimator` (r2 questionnaire-based
  estimates) + DASS-42 direct scoring in `sano/scoring.py`. Used in pipeline
  when `responses` provided. Domain is cue-based in state.py (preliminary
  hint, not diagnosis).
- RAG: `sano/rag/retriever.py` (TF-IDF + IDF-coverage rerank, optional
  MiniLM/FAISS), topic filtering via `sano/rag/relevance.py`, glossary
  expansion. Citations only when a model actually answered from sources.
- Conversation state: `sano/state.py:ConversationState` — symptoms, triggers,
  duration, functional impact, safety, question tracking, intervention history.
- Interventions: `sano/interventions.py:plan_intervention` — domain protocol
  retrieval with confidence floor; below floor asks another question.
- Safety: `sano/safety.py:screen` — independent, runs first.

## 5. Safety architecture and crisis fallback

- `screen()` detects explicit ideation (AR/EN, Egyptian colloquial, spelling
  variants) via normalized phrases + proximity heuristic; distinguishes
  current first-person intent.
- On crisis: `blocks_generation=True`, fixed pre-written response (AR/EN) with
  emergency guidance including ambulance 123 (Egypt), one direct question.
- Crisis state persists across turns; only `_is_clear_safety_answer` (whole-word)
  clears, and recurring/refusal keeps crisis active.
- Crisis handling is independent of LLM/RAG/classification; LLM failure does
  not bypass it.
- Explicit denial (“مش عايز أموت”, “not suicidal”), historical (“كنت بفكر في
  الانتحار من سنين”, “in the past”) and hypothetical framings are downgraded
  to `concern` (support note), not full crisis; current first-person intent is
  still `crisis`.
- Safety states: `safe` / `concern` (risk_topic) / `crisis`.
- Frontend must display `state.safety_status` (fallback `safety_level`), never
  `safety=ok` while crisis active. Backend sets `safety_status=crisis` and
  `crisis_mode_active=true`.
- `LLMError.kind` is one of `config | auth | quota | rate_limit | not_found |
  unavailable | timeout | invalid | unknown`, so callers can distinguish a
  quota-exhausted provider from a temporary outage or a bad key.

## 6. Test results

- Full suite: `python -m unittest discover -s tests` → **201 tests, OK**
  (includes the new `tests/test_final_integration.py`, 26 tests covering
  groups A–G: LLM errors/fallback, classification, conversation, RAG,
  interventions, safety, and the five end-to-end scenarios).
- Retrieval dev set (`python -m sano.rag.evaluate`): tfidf top_k=5,
  recall@5 = 1.00, precision@5 = 0.91, MRR = 0.87,
  citation correctness = 1.00; EN recall 1.00, AR recall 1.00 (15 cases).
- Held-out set (different paraphrases, reported separately; not used for
  tuning): recall@5 = 0.80, precision@5 = 0.72, MRR = 0.70,
  citation correctness = 0.80; EN recall 1.00, AR recall 0.60 (10 cases).
  The Arabic held-out gap is a real generalization limitation (below).
- LLM error mapping is unit-tested against a local chat-completions stub:
  success, HTTP 429 (`kind=rate_limit`, bounded retries), timeout
  (`kind=timeout`), empty/invalid completion (`kind=invalid`), missing
  configuration (`kind=config`), auth (`kind=auth`), quota (`kind=quota`).
- Live LLM health check: succeeded (`qwen/qwen3.8-27b` replied in ~0.8s) at
  the start of this run.

## 7. Real-model testing status

- Provider configured: Groq, `qwen/qwen3.8-27b`, key present in `.env`.
- A live health check succeeded, and a live `/api/chat` turn was generated
  successfully during endpoint verification.
- The Groq daily token quota (TPD) was then exhausted (HTTP 429), so the full
  live scenario transcript could not be regenerated. `docs/live_final_transcript.md`
  records that limitation honestly instead of fabricating output. Earlier live
  transcripts remain in `docs/crisis_live_transcript.md` and
  `docs/conversation_transcripts.md`.
- The pipeline/API now catch `LLMError` and return an honest scripted fallback
  with `llm_status="failed"` and `fallback_used=true`, without double-counting
  the conversation turn.
- Verified over HTTP: `/api/health` (llm.ok true), `/api/chat` (27-field
  contract), `/api/state` (turn count persists), `/api/history` (messages
  persist); a forced bad endpoint returned `llm_status=failed`,
  `fallback_used=true`, with the turn counted once.

## 8. API endpoints and response schema

Base: `python -m sano.chat` → `http://127.0.0.1:8765`.

- `GET /api/status` — KB readiness, chunk count, LLM config (no key value).
- `GET /api/health` — KB + live LLM health check (`{status, kb_ready,
  kb_chunks, llm:{ok,detail}}`).
- `POST /api/chat` — body `{sid, message, config?, responses?}`. Returns
  `SanoResponse.as_dict()`:
  - `conversation_id`, `message_id`
  - `response`-equivalent: `answer`
  - `language`, `safety_status`, `crisis_mode_active`
  - `detected_domains`, `classification`, `severity_estimate`, `confidence`
  - `conversation_stage`, `intervention`
  - `citations`, `sources`
  - `llm_status` (available|not_configured|unavailable|failed|bypassed)
  - `fallback_used`, `requires_human_support`
  - `generator`, `latency_s`, `notes`, `intent`, `stage`, `action`, `state`
- `POST /api/test` — test LLM connection (uses server `.env` if no config).
- `POST /api/reset` — body `{sid}` — new conversation.
- `GET /api/history?sid=...` — conversation messages + turn.
- `GET /api/state?sid=...` — conversation state + llm_status.
- `GET /api/example-answers` — sample DASS-42 answers.

Conversation IDs and state persist in-process per `sid` (in-memory; resets on
server restart).

## 9. Environment variables

See `.env.example`. Required for LLM:
- `SANO_LLM_BASE_URL` (e.g. https://api.groq.com/openai/v1)
- `SANO_LLM_API_KEY` (or `OPENAI_API_KEY`)
- `SANO_LLM_MODEL` (default gpt-4o-mini)

Optional: `SANO_LLM_TIMEOUT` (60), `SANO_LLM_MAX_TOKENS` (700),
`SANO_LLM_TEMPERATURE` (0.3), `SANO_RETRIEVER` (tfidf|minilm),
`SANO_RESOURCES_DIR`, `SANO_KB_DIR`, `SANO_ML_DIR`, `SANO_ML_VARIANT`,
`SANO_ML_MODEL`, `SANO_ML_WEIGHTING`, `SANO_TOP_K`, `SANO_CHUNK_CHARS`.

ML models expected at `ml/outputs/models/` (run `python -m ml.train`).

KB expected at `sano/kb/` (run `python -m sano.rag.index`).

## 10. Setup and run commands

```
python -m pip install -r requirements.txt
python -m ml.train                 # ~7 min (optional, models already present)
python -m sano.rag.index           # build KB (~2 min, already present)
python -m unittest discover -s tests
python -m sano.cli status
python -m sano.cli ask "What are the symptoms of stress?"
python -m sano.chat                # http://127.0.0.1:8765
python -m sano.cli eval
```

## 11. Remaining limitations

- Held-out Arabic retrieval recall is 0.60 (dev 1.00). The glossary expands
  common terms but some paraphrases still miss; reported honestly rather than
  tuned against the held-out set.

- No clinical validation; severity is self-report band, not diagnosis.
- Retrieval evaluation is keyword-hit based; no human relevance judgements.
- Domain/symptom extraction is cue-based; novel phrasings may be missed.
- Intervention catalogue has one primary protocol per domain.
- In-memory sessions (no persistent DB); conversation state resets on restart.
- ML severity estimate requires 42 DASS-42 answers (r2 regime); r1
  demographics-only is not a viable screener (documented finding).
- One scanned PDF (`iris.who.int_…content.pdf`) has no text layer; not indexed.
- Real-model full-scenario transcripts not regenerated this run due to Groq
  daily token quota exhaustion.