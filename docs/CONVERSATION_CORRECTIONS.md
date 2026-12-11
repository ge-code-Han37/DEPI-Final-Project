# SANO Conversation Behavior Corrections

## Priority rules

1. Crisis always wins (safety screen blocks generation).
2. Physical-health urgency (low food/fluid intake, dehydration signs) → medical guidance.
3. Risk-aware safety assessment when multiple concerning symptoms + functional deterioration
   and (self-criticism or physical-wellbeing concerns) → safety question.
4. User-requested explanation → explain_current_understanding.
5. Assessment offer/invite when ready.
6. Intervention only when enough understanding, safety completed/not needed, no physical urgency,
   and no unresolved prior intervention.
7. Otherwise support (one question).

## Safety decisions

- Safety is not keyword-only: state tracks symptom count, functional impairment, self-criticism,
  and physical-wellbeing concerns to trigger a direct, sensitive safety question.
- Vague distress is not treated as confirmed ideation; the question distinguishes passive death
  wishes, thoughts, intent, plan, means, and immediate danger.
- Physical urgency produces medical guidance, not self-help.

## Before/after (short)

Before: repeated empathetic paraphrasing, no safety check, ignored "what is wrong with me",
suggested behavioural activation despite low intake/functioning.

After: brief acknowledgment, adds a question/safety check/next step; safety question triggered;
explains current understanding without diagnosis; defers interventions when priority higher.

## Remaining limitations

- No clinical validation; TF-IDF retrieval; one protocol per domain; small sample of Arabic phrasing.
- Safety assessment still depends on disclosed symptoms; undisclosed risk may be missed.
- LLM output quality depends on model; offline stub does not reflect fluency.