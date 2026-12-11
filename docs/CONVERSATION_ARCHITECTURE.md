# Conversation architecture

SANO used to answer each message on its own: screen it, route it, retrieve for
it, generate from it. That is enough for a question-answering bot and it is why
conversations felt generic — the second turn knew nothing the first turn had
established, so the same question and the same kind of advice came back.

The pipeline now keeps a structured state per conversation and decides an
**action** for each turn from that state.

```
message
  │
  ├─ safety.screen ── crisis? fixed emergency response, stop
  │
  ├─ intent.route (greeting / smalltalk / support / knowledge / assessment / unclear)
  │     └─ pipeline._refine_intent: inside an active conversation a statement is a
  │        continuation; an explicit "what do I do" is a support turn
  │
  ├─ state.ConversationState.observe
  │     concern · preliminary domain · symptoms · duration · frequency ·
  │     intensity · functional impact · triggers · interventions · assessment ·
  │     safety · questions already asked
  │
  └─ state.plan_action  (precedence, first match wins)
        crisis → assessment (answers supplied / score requested →
                 questionnaire offer when enough is known → questionnaire invite
        → follow-up (feedback on the last suggestion) → greeting / smalltalk /
        unclear → knowledge (real question, grounded answer) → support
        (explore) → intervention (enough understanding, RAG protocol)
```

`sano/pipeline.py` executes that action; `sano/state.py` owns the state and the
plan; `sano/interventions.py` retrieves the protocol.

## States

`stage` is reported on every response (`/api/chat` → `stage`) and stored in
`state`. It is descriptive, not a script: any stage can go back to exploring.

| stage | entered when | what the next turn tends to do |
|---|---|---|
| `greeting` | first turn is a greeting | greet, no retrieval |
| `info` | first turn is a knowledge question | answer from sources |
| `disclosure` | first emotional disclosure | acknowledge + one question |
| `exploring` | a second support turn | fill the most useful gap |
| `assessing` | questionnaire offered / accepted | invite answers or continue |
| `assessment_done` | 42 answers scored | explain bands, professional step |
| `intervention` | a protocol was retrieved and suggested | follow up on it |
| `follow_up` | the user reports what happened | adapt, do not repeat |
| `referral` | severe band, worsening, or user asks | professional referral |
| `crisis` | safety screen matched ideation | fixed emergency response only |

## What is stored, and what stays unknown

Every field starts empty. `unknown` / `not_assessed` is a real value and is sent
to the model that way, so it cannot fill the gap by guessing.

| field | source | example |
|---|---|---|
| `concern` | the first support message, verbatim (max 220 chars) | "بقالي شهرين مخنوق…" |
| `domain` | weighted symptom counts + query topics | `depression` / `mixed` / `unclear` |
| `symptoms` | cue match on folded Arabic + English | `["sleep", "anhedonia"]` |
| `duration` | stated unit only ("بقالي 3 أسابيع", "for two months") | `weeks` |
| `duration_vague` | "بقالي فترة" with no length | `true` |
| `frequency` / `intensity` | daily / most days / episodic, mild–severe | `daily` |
| `functional_impact` | explicit "can't go to work / can't study" only | a short description |
| `triggers` | work, relationship, loss, health, money | `["work or study"]` |
| `interventions` | what was suggested, tried, and reported | name, tried, outcome |
| `assessment` | `not_offered` → `offered` → `declined`/`accepted`/`invited` → `completed` | status + direct scores |
| `asked` | question keys already used | prevents repeats |

`domain` is a **preliminary retrieval hint**, never shown to the user as a
condition and never used as a diagnosis.

## Adaptive questioning

`state.next_question()` returns one question, chosen from the first missing
dimension in this order:

1. the concern itself, if it was never stated;
2. duration — or, when the user said "a while" without a length, whether it is
   continuous or triggered;
3. frequency, functional impact;
4. the domain's own dimensions (depression: anhedonia, energy, appetite,
   concentration, withdrawal, self-criticism, sleep; anxiety: worry, physical
   symptoms, avoidance; stress: stressors, coping);
5. triggers, support, coping;
6. a generic question.

Consumed keys are appended to `asked`, so the next call cannot return the same
one. The scripted support composer keeps its own memory
(`sano/conversation.py`) so the offline path also does not repeat.

## Assessment gating

- Offered only after `len(symptoms) >= 3`, a known duration or functional
  impact, and at least three turns — and only once.
- Declining keeps the conversation going; accepting moves to an invitation to
  attach the 42 answers.
- Scores come only from `sano/scoring.py` (the user's own DASS-42 answers).
  Free text never produces a score. `ml_service` estimates remain a separate,
  clearly labelled cross-subscale check.
- Results are framed as a self-report band, not a diagnosis. Severe or extremely
  severe bands add referral guidance — a band is still not proof of safety.

## RAG-driven interventions

`sano/interventions.py` maps the suspected domain to one protocol and a query:

| domain | protocol | query bias |
|---|---|---|
| depression | behavioural activation | activity scheduling, gradual steps |
| anxiety | grounding and paced breathing | panic, worry, relaxation |
| stress | problem solving and stress management | workload, coping plan |
| mixed / unclear | a small daily coping plan | routine, sleep, support |

The query also carries the reported symptoms, so two people with the same domain
retrieve different chunks. Retrieval is topic-filtered (a depression protocol
cannot pull a psychosis passage) and must clear `MIN_INTERVENTION_SCORE` (0.04).
Below it, the pipeline asks another question instead of presenting a technique
as evidence-based.

Citations are attached only when a model wrote the answer from those chunks.
Without a model, the scripted intervention names the protocol and one step and
carries no citations — it does not claim evidence it cannot show.

## Safety integration

The state machine does not touch the safety decision:

- `screen()` runs before routing; first-person ideation returns the fixed
  emergency response and sets `stage = "crisis"`, bypassing retrieval,
  intervention and generation.
- Self-harm as a topic keeps the cited answer and appends the support note.
- Diagnosis/medication requests get the scope notice.
- A low questionnaire band is never treated as proof of safety; a severe band
  adds referral, and a reported worsening adds referral on the first follow-up.

## Follow-up and continuity

When an intervention is suggested, it is recorded. A later message that reports
trying it (or not trying it) is routed to `follow_up`, the outcome is stored as
`better` / `no change` / `worse` / `not tried`, and the reply acknowledges only
what was reported. SANO never says a symptom improved unless the user said so.
After a suggestion, the planner prefers further exploration over repeating the
same protocol; a second round of no improvement adds referral guidance.

## Prompts

`sano/rag/generate.py` sends the model:

- the support contract (`SUPPORT_PROMPT`): no diagnosis, one question, no stock
  phrases, dialect matching;
- a `CONVERSATION STATE` block built from `state.prompt_block()` with unknowns
  explicit;
- `THIS TURN'S TASK` from `state.directive(action)` — explore and ask this
  question, offer the questionnaire, suggest this protocol and this step, or
  follow up without claiming progress;
- retrieved sources numbered `[1]…[n]` when retrieval is used.

## Evaluation

`python -m sano.conversation_eval` runs 35 multi-turn scenarios (203 checks) on
the real index with a stub model, so it measures orchestration, not prose:
state tracking, action sequence, one-question rule, no repeated questions,
citation plumbing, questionnaire gating, follow-up outcome, referral, crisis
bypass and unclear-input handling. `tests/test_conversation_scenarios.py` runs
the same suite inside unittest.

`python -m sano.conversation_eval --live` runs a subset against the configured
model and writes `docs/conversation_transcripts.md`. The transcript in this
repository is from `qwen/qwen3.8-27b` on Groq and shows the exploration →
questionnaire offer → decline → cited behavioural-activation intervention path,
plus a crisis turn that bypasses generation. Free-tier tokens per minute force
pacing between calls.

## Limitations

- Domain and symptom detection are cue-based, bilingual but finite. Novel
  phrasings can still land in `unclear`; inside a conversation they are treated
  as continuations rather than errors, but the extraction may miss them.
- Retrieval is TF-IDF with an Arabic→English glossary, not semantic search.
  Intervention relevance is topical, not clinically ranked.
- Severity comes only from the questionnaire. The ML estimates are not used to
  decide risk, and no free-text score is inferred.
- The offline suite cannot judge empathy or fluency; the live transcripts are a
  small, human-read sample, not a clinical or linguistic evaluation.
- The protocol catalogue is deliberately small (one primary protocol per
  domain). It is a starting point, not a treatment plan.
