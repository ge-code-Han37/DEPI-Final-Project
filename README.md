# SANO — AI components

Three separable pieces, wired together and tested:

| Piece | What it does | Where |
|---|---|---|
| **DASS-42 models** | Estimate Depression / Anxiety / Stress severity bands from self-report | `ml/` → `ml/outputs/` |
| **Knowledge base + retrieval** | 14 WHO/NICE/peer-reviewed documents → 4,221 cited chunks | `ai/rag/` → `ai/data/kb/` |
| **Assistant pipeline** | safety screen → conversation state → adaptive action (explore / assess / intervene / follow up) → grounded answer | `sano/pipeline.py` |

The two notebooks (`Untitled9.ipynb`, `CLEANED DATASET NOTEBOOK/…ipynb`) are
**unchanged**. All new work lives in `ml/`, `sano/` and `tests/`; the Cloud
Colab prototype is preserved as the historical reference.

> **Not a medical device.** Every severity number here is a band on a
> self-report questionnaire, and the chat gives general information with
> citations. Neither diagnoses anything, and neither should be presented to a
> user as a diagnosis.

---

## Quick start

```bash
python -m pip install -r requirements.txt

python -m ai.modeling.train              # 96 adult experiments  (~7 min)
python -m ai.modeling.train --sensitivity # 12 full-sample runs  (~1.5 min)
python -m ai.modeling.analyze adults
python -m ai.rag.index        # build the knowledge base (~2 min)
python -m unittest discover -s tests -v
python -m ai.conversation_eval   # 35 multi-turn scenarios, 203 checks
python -m backend.cli status
```

Architecture and state machine: [`docs/CONVERSATION_ARCHITECTURE.md`](docs/CONVERSATION_ARCHITECTURE.md).

## Layout

```
ml/
  config.py        item sets, cutoffs, feature regimes, blacklist, matrix axes
  data.py          load → clean → score → label (reproduces the notebook exactly)
  features.py      LR (one-hot) and HGB (native categorical) pipelines
  train.py         runs the grid, saves models/schemas/metrics/reports
  analyze.py       summary tables + results write-up
  validate_dataset.py  data audit (shape, scoring, labels, leakage scan)
  outputs/         models/ schema/ metrics/ reports/ confusion_matrices/ docs/ splits/

sano/
  config.py        paths + env-var settings
  scoring.py       direct DASS-42 scoring (deterministic reference measure)
  ml_service.py    loads a trained pipeline, returns a band + probabilities
  llm.py           OpenAI-compatible client (+ optional local transformers)
  safety.py        crisis / risk-topic / scope screening
  intent.py        greeting / support / knowledge / assessment / unclear
  conversation.py  support replies: facets, dialect matching, anti-repetition
  state.py         conversation state, adaptive question, action planner
  interventions.py domain → retrieved protocol, with a confidence gate
  replies.py       scripted replies for the non-LLM paths
  pipeline.py      SanoAssistant.respond(): state → action → answer
  conversation_eval.py  35 multi-turn scenarios (offline + live transcripts)
  cli.py           status | ingest | ask | score | severity | eval
  rag/
    extract.py     PDF + DOCX text extraction and cleaning
    chunking.py    paragraph- and sentence-aware chunking
    index.py       ingest → chunks.jsonl + index.joblib + manifest.json
    retriever.py   TF-IDF + IDF-coverage rerank (or MiniLM/FAISS)
    glossary.py    Arabic→English query expansion
    relevance.py   topic vocabulary used to validate retrieved chunks
    generate.py    grounded, support and assessment prompts
    evaluate.py    15-question retrieval check (EN + AR)

tests/  139 tests (state machine, multi-turn scenarios, routing, Arabic
        conversation quality, retrieval relevance, safety, LLM round-trip)
```

## Phase 1 — DASS-42 models

Data: `CLEANED DATASET NOTEBOOK/data (1).csv` (Open Psychometrics export,
39,775 × 172, tab-separated). Validated to reproduce the notebook's scores
exactly (means 21.06 / 16.05 / 21.15; all 15 band counts identical).

**Primary analysis: adults 18+ (32,499 rows).** Invalid ages (>100) are set to
missing before imputation; the full sample is a separate sensitivity run.

**Design:** one stratified 64/16/20 split per target (persisted as row ids), so
every configuration of a target — and both label tasks — share identical rows.

**Matrix (96 fits):** 3 targets × 2 label tasks (5-class / binary) × 2 feature
regimes × 2 models (LR, HistGradientBoosting) × 2 country settings × 2
weightings (balanced / none). No hyperparameter search: the grid *is* the
experiment.

**Feature regimes**
- `r1` demographics only (13 columns + optionally `country`) — the only regime
  that could screen someone who has not answered the questionnaire.
- `r2` demographics + the **28 held-out DASS items** (the other two subscales).
  The target's own 14 items, all `*_Score` / `*_Level` columns, `Age_Group`,
  `QnI`, `QnE`, timing columns, TIPI/VCL and device metadata are hard-excluded —
  `config.assert_no_leakage()` fails the run if any of them reaches the model.

**Headline results** (held-out test, adults, HGB + country, balanced):

| Target | 5-class macro F1 | 5-class AUC | binary macro F1 | binary AUC |
|---|---|---|---|---|
| Depression | 0.453 | 0.799 | 0.807 | 0.910 |
| Anxiety | 0.464 | 0.812 | 0.833 | 0.929 |
| Stress | 0.532 | 0.848 | 0.853 | 0.934 |

Demographic-only (`r1`) stays at macro F1 0.237–0.252 for 5-class and AUC ≈ 0.57
— barely above the 0.20 random level. **Demographics do not support screening.**

Full detail: `ml/outputs/docs/RESULTS_adults.md`, `RESULTS_full.md`,
`metrics/metrics_adults.csv`, per-class reports in `reports/`, confusion
matrices in `confusion_matrices/`.

Two different claims, kept separate in every artifact and in the UI copy:

* **Questionnaire-based severity estimation (`r2`)** — strong, but the user must
  already have answered 28 DASS items, and subscale scores correlate
  r = 0.67–0.80, so part of the skill is cross-subscale consistency.
* **Independent screening (`r1`)** — possible without a questionnaire, and it
  does not work. This is a finding, not a gap to paper over.

See `docs/MODEL_CARD.md`.

## Phase 2 — LLM configuration

The prototype loaded `Qwen/Qwen3-4B` in-process with 4-bit quantization, a
hard-coded 250-token cap, a fixed Arabic system prompt and no retry/timeout/
safety handling. Changes:

* `sano/llm.py` — provider-agnostic client for any **OpenAI-compatible**
  `/chat/completions` endpoint (Freebuff API, Ollama, vLLM, OpenAI), with
  timeouts, bounded retries with backoff on 429/5xx, and usage reporting.
  `LocalTransformersClient` keeps the in-process Qwen path for offline/GPU use.
* `ai/rag/generate.py` — one system prompt with an explicit grounding
  contract (cite `[n]`, never invent sources, never diagnose, answer in the
  user's language, crisis instruction), plus a numbered source block and an
  optional questionnaire block.
* `sano/safety.py` — crisis handling is a **rule**, not a prompt request.

Configure with environment variables, or put them in a git-ignored `.env` at the
project root (see `.env.example`; the real environment always wins over the file):

| Variable | Purpose |
|---|---|
| `SANO_LLM_BASE_URL` | e.g. `http://127.0.0.1:11434/v1` (Ollama) or your API base |
| `SANO_LLM_API_KEY` | bearer token (`OPENAI_API_KEY` is also read; empty is fine for Ollama/LM Studio) |
| `SANO_LLM_MODEL` | model id (default `gpt-4o-mini`) |
| `SANO_LLM_MAX_TOKENS` / `SANO_LLM_TEMPERATURE` | generation limits (700 / 0.3) |

With nothing configured the app runs in deterministic offline mode and says so.
The browser drawer (Settings → Provider) and the `.env` file are both accepted;
`POST /api/test` falls back to the server's `.env`, so "Test connection" checks
the endpoint the CLI uses without retyping it. HTTP 401/404 are reported as a
key/base-URL problem rather than "model offline".

Verified here: request shape, auth header, response parsing and error mapping
against a local OpenAI-compatible stub (`tests/test_llm_integration.py`), the
full path `.env -> client -> pipeline -> citations` through the chat HTTP route,
and that `api.groq.com` is reachable and answers 401 to an invalid key.
**No live model was called** — no provider key and no local model are present on
this machine, so generated Arabic text is still unverified.

## Phase 3 — RAG

Corpus: 14 files in `Resources/` → 2,000 pages → 1,744 with text → **4,221
chunks** (3.76 M chars), 1,100-char targets with 180-char overlap, split on
paragraph/sentence boundaries.

`iris.who.int_…content.pdf` (132 pages) has **no text layer** and contributes
nothing; it is recorded as such in `ai/data/kb/manifest.json`. OCR is not part of
this pipeline.

Retrieval: TF-IDF (word 1–2 grams, sublinear tf) + cosine, reranked by
IDF-weighted query-term coverage, with Arabic→English glossary expansion. The
MiniLM/FAISS backend from the prototype is available via
`SANO_RETRIEVER=minilm` when `sentence-transformers` and `faiss` are installed.

Measured with `python -m ai.rag.evaluate` (15 questions, 10 EN / 5 AR):

| Version | Hit rate | EN | AR |
|---|---|---|---|
| cosine only | 0.867 | 0.80 | 1.00 |
| + IDF-coverage rerank and EN expansion | **1.000** | 1.00 | 1.00 |

That is a keyword-hit check, not nDCG: it catches wrong-topic and
Arabic-returns-nothing failures, not subtle ranking errors.

## Phase 4 — Integration

```bash
python -m backend.cli ask "What are the symptoms of stress?"
python -m backend.cli ask "إيه أعراض التوتر؟" --dass backend/examples/dass_answers_example.json
python -m backend.cli ask "I want to die"          # safety rule, generation bypassed
```

`SanoAssistant.respond()` order: **safety screen → intent router → optional
DASS scoring → retrieval (knowledge and question-shaped support only) →
grounded or conversational generation**. Components are injectable, so each is
testable alone.

Routing runs before retrieval: a greeting never touches the knowledge base, an
emotional message is answered without documents, and a question is only answered
from chunks whose topics match the question (`rag/relevance.py`). A question that
names no known topic gets "my sources don't cover that" rather than the nearest
five chunks.

| intent | path | retrieval |
| --- | --- | --- |
| greeting / small talk | scripted (or the model, if connected) | none |
| support | support prompt, empathy first | only if the message also asks something |
| knowledge | grounded prompt with citations | required, topic-filtered |
| assessment | DASS-42 scoring + estimate, then explanation | none |
| unclear | clarification question | none |
| crisis | fixed safety response, generation bypassed | none |

Safety levels: `crisis` (first-person ideation → fixed emergency response,
retrieval and generation bypassed), `risk_topic` (self-harm discussed as a
topic → normal cited answer **plus** a support note; not blocked), `scope`
(diagnosis/medication request → scope notice prepended), `ok`.

Without an LLM configured there is no generated answer at all. Greetings,
support and clarifications use short scripted replies (labelled `scripted` in the
response), and a knowledge question says generation is unavailable — it never
pastes unrelated document excerpts as if they were an answer. The old
extractive fallback was removed for that reason.

### Conversational quality (scripted support)

Emotional support is composed per message, not one fixed paragraph.
`sano/conversation.py` detects what was described (loss of pleasure, exhaustion,
sleep, worry, withdrawal, self-criticism, work pressure, relationship, grief),
picks the register — Egyptian Arabic for an Egyptian message, MSA for MSA,
English for English, Arabic for mixed — and composes:

1. an acknowledgement of one specific aspect, in its own words;
2. a normalising line once per conversation, when more than one thing is going on;
3. one follow-up question, specific to the facet, and never one already asked.

State (`sano/pipeline.py: support_state`) remembers the acknowledgements and
questions used in the session, so turn two does not repeat turn one; the same
rules are written into `SUPPORT_PROMPT` for the model-backed path, including the
Egyptian/MSA instruction and the banned stock openers.

Same message, before and after:

| | reply |
|---|---|
| before | „شكراً إنك قلت لي ده. الواحد لما يبقى مخنوق ومش قادر يعمل حاجة… ده إجهاد كبير. أنا معاك. إيه أكتر حاجة تقيلة عليك دلوقتي؟“ |
| after | „اللي وصفته مش مجرد تعب عادي — الحاجات اللي كانت بتفرّحك مبقى لها نفس الطعم… ومش لازم تكون عارف تفسّر اللي بيحصل معاك… بقالي فترة دي حالة مستمرة معاك، ولا حصل موقف أو تغيير معين خلاك تحس كده؟“ |

The after reply names the anhedonia specifically, does not label the experience,
and asks about course rather than repeating a generic "what is heaviest".
`tests/test_conversation_quality.py` (32 tests) enforces: no condition names
("depression", "anxiety", "stress", "burnout", „اكتئاب“, „قلق“, „إجهاد“), no stock
openers („أنا معاك“, „شكراً إنك شاركتني“), exactly one question, no echo of the
message, distinct openings and questions across four turns, and no MSA drift for
Egyptian input.

### Conversation state, assessment and interventions

A message is no longer answered in isolation. `sano/state.py` records the main
concern, a preliminary domain, symptoms, duration, functional impact, triggers,
the questionnaire status and every suggestion with its reported outcome.
Missing information stays `unknown`; domain is a retrieval hint, never a
diagnosis.

Each turn takes one action from that state, in this order: crisis → assessment
(if answers or a score request) → questionnaire offer/invite (only after enough
is known, and once) → follow-up on the last suggestion → greeting/small talk →
knowledge → support → intervention. The next question is the first missing
dimension for the suspected domain, and a used question cannot come back.

When enough is understood, `sano/interventions.py` retrieves the protocol for
the domain (behavioural activation, grounding/paced breathing, problem solving,
or a small daily coping plan) together with the user's own symptoms, topic-
filtered and above a confidence floor. Below the floor the pipeline asks another
question instead of recommending. Citations are attached only when the model
wrote the answer from those chunks.

The live transcript in `docs/conversation_transcripts.md` (Qwen 3.8 27B on Groq)
shows the exploration → questionnaire offer → decline → cited behavioural-
activation intervention path, with state-driven questions and a crisis turn that
bypasses generation.

## Web app — accounts, chat history and dashboard

The product-facing application lives in `sano/web.py` with the Sano design
screens under `frontend/webui/`. It keeps one SQLite database for accounts,
sessions, conversations, messages and mood check-ins, and runs the same
assistant pipeline (safety screen, retrieval, grounded generation, citations,
model failover) as the CLI.

```bash
python -m backend.web                 # http://127.0.0.1:8770 (opens a browser)
python -m backend.web --port 9000 --no-browser
```

| Page | What it does |
| --- | --- |
| `/` | Landing page with the calm check-in preview and a floating Sano chatbot |
| `/signup`, `/signin` | Account creation and sign-in (PBKDF2 hashes, HttpOnly session cookie) |
| `/onboarding/support`, `/onboarding/emotional`, `/onboarding/ready` | Three-step onboarding shown after signup: areas of support, emotional baseline and goals, then the personalized care summary |
| `/forgot-password`, `/reset` | Password recovery: single-use reset token, 30-minute expiry, every session signed out afterwards |
| `/chat` | Sano companion chat: private conversation list, citations, crisis resources, export |
| `/dashboard` | Live well-being dashboard: mood tone, stress index, streaks, activity chart, themes, check-ins |
| `/terms`, `/privacy` | Plain-language terms and privacy pages linked from signup and the onboarding footers |

Data is stored in `data/sano.db` (git-ignored; override with `SANO_DB_PATH`).
Every lookup is scoped to the signed-in account, so one user can never read or
delete another user's history. `GET /api/export` downloads the account's own
conversations, moods and summary as JSON.

### Password reset delivery

Without a mail server the app stays usable locally: the reset link is printed
to the terminal running `python -m backend.web`. To email it instead, set
`SANO_SMTP_HOST`, `SANO_SMTP_PORT`, `SANO_SMTP_USER`, `SANO_SMTP_PASSWORD` and
`SANO_SMTP_FROM` (optionally `SANO_SMTP_TLS=0` and `SANO_PUBLIC_URL` for the
link's origin). Reset tokens are stored only as SHA-256 hashes, are single-use,
expire after 30 minutes, and the request endpoint answers the same way whether
or not the email exists.

Sign-in, signup and reset requests are rate-limited per client address. New
accounts are sent to onboarding, and `/chat` redirects there until it is
finished (the header's "Skip for now" completes it immediately).

The pages use the Tailwind CDN and Google Fonts (Plus Jakarta Sans, Material
Symbols), so the first load needs a network connection; the server itself is
standard-library only and needs no Node build.

## Local chat UI

```
python -m backend.chat            # http://127.0.0.1:8765, opens your browser
python -m backend.chat --port 9000 --no-browser
```

Standard library only — nothing to install. Open **Settings** and pick a
provider: Groq and Google AI Studio both issue free keys, Ollama runs locally
with no key at all, and any other OpenAI-compatible endpoint works by editing
the three fields. **Test connection** sends one short prompt and reports the
round trip. With no endpoint set, greetings and support still work through the
scripted replies, while knowledge questions report that generation is
unavailable instead of showing document text.

The key lives in the browser's `localStorage` and is sent only to this local
server. Ticking the DASS-42 box attaches the sample answers, so replies include
the questionnaire bands and model estimates. Each browser session keeps its own
conversation history; changing the model rebuilds the client without losing it.

## Limitations

* No clinical validation, no clinician adjudication, no follow-up outcomes.
* Convenience internet sample, self-selected; demographic codes are unlabelled;
  `country` has 145 values and acts largely as a language/site proxy.
* One test set is reused across the 96-cell grid by design (a benchmark, not a
  model-selection procedure); no configuration was chosen on the test split.
* Adults-only primary analysis excludes 7,269 respondents aged 13–17; the
  sensitivity run shows no material difference (|Δ macro F1| ≤ 0.01).
* Retrieval evaluation is keyword-hit based; no human relevance judgements.
* The 35-scenario evaluation measures orchestration, not prose: the offline
  model is a stub. Live Qwen transcripts are a small human-read sample, not a
  linguistic or clinical evaluation, and free-tier token limits force pacing.
* Domain/symptom extraction is cue-based. Novel phrasings can be missed; inside
  an active conversation they are treated as continuations, not errors.
* The intervention catalogue has one primary protocol per domain. It is a
  starting point, not a treatment plan, and retrieval is topical (TF-IDF), not
  clinically ranked.
* Severity still comes only from the DASS-42 questionnaire. The ML estimates are
  not used to decide risk, and no score is inferred from free text.
