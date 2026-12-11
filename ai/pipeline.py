"""SANO end-to-end pipeline.

    message ──> safety screen ──> crisis? fixed response, stop
                     │
                     └──> conversation state  (concern, domain, symptoms,
                                               duration, impact, interventions)
                              │
                              └──> action plan
                                     ├── greeting / small talk / clarify
                                     ├── knowledge  (retrieval + citations)
                                     ├── support    (one adaptive question)
                                     ├── assessment offer / invite / result
                                     ├── intervention (RAG protocol + one step)
                                     └── follow-up   (what happened last time)

Routing still happens before retrieval, and the safety screen still wins over
everything. What changed is that a message is no longer answered in isolation:
`sano.state.ConversationState` records what earlier turns established, and the
next question, the questionnaire offer, the intervention and the follow-up are
all decided from that state. Missing information stays missing — nothing is
inferred as a diagnosis.

When no model is connected, the scripted replies stay in charge (composed
support text, scripted offers and intervention steps) and the response says so.
"""

import time
import uuid
from dataclasses import dataclass, field, replace

from backend import config
from . import llm, replies
from .conversation import fold
from .intent import asks_question, route
from .interventions import plan_intervention
from .ml_service import ModelNotFound, SeverityEstimator, assess
from .rag.generate import RAGGenerator, SupportGenerator
from .rag.retriever import Retriever
from .safety import screen
from .state import ConversationState

SEVERE_BANDS = ("Severe", "Extremely Severe")


@dataclass
class SanoResponse:
    answer: str
    language: str
    safety_level: str
    citations: list = field(default_factory=list)
    sources: list = field(default_factory=list)
    severity: dict | None = None
    generator: str = ""
    latency_s: float = 0.0
    notes: list = field(default_factory=list)
    intent: str = ""
    intent_category: str = ""
    stage: str = ""
    action: str = ""
    state: dict | None = None
    conversation_id: str | None = None
    message_id: str | None = None
    safety_status: str = "safe"
    crisis_mode_active: bool = False
    detected_domains: list = field(default_factory=list)
    classification: dict | None = None
    severity_estimate: dict | None = None
    confidence: float | None = None
    conversation_stage: str = ""
    intervention: dict | None = None
    llm_status: str = "not_configured"
    fallback_used: bool = False
    requires_human_support: bool = False

    def as_dict(self):
        return {
            "answer": self.answer,
            "language": self.language,
            "safety_level": self.safety_level,
            "citations": self.citations,
            "sources": self.sources,
            "severity": self.severity,
            "generator": self.generator,
            "latency_s": self.latency_s,
            "notes": self.notes,
            "intent": self.intent,
            "intent_category": self.intent_category,
            "stage": self.stage,
            "action": self.action,
            "state": self.state,
            "conversation_id": self.conversation_id,
            "message_id": self.message_id,
            "safety_status": self.safety_status,
            "crisis_mode_active": self.crisis_mode_active,
            "detected_domains": self.detected_domains,
            "classification": self.classification,
            "severity_estimate": self.severity_estimate,
            "confidence": self.confidence,
            "conversation_stage": self.conversation_stage,
            "intervention": self.intervention,
            "llm_status": self.llm_status,
            "fallback_used": self.fallback_used,
            "requires_human_support": self.requires_human_support,
        }


class SanoAssistant:
    def __init__(self, retriever=None, generator=None, estimator=None,
                 client=None, history=None, load_kb=True,
                 allow_env_client=True, state=None,
                 support_state=None, support_turns=0, memory_context=""):
        self.retriever = retriever
        if self.retriever is None and load_kb:
            try:
                self.retriever = Retriever.load()
            except FileNotFoundError as exc:
                self.notes_index = str(exc)
                self.retriever = None

        # allow_env_client=False builds the scripted-only path, which is what
        # the server falls back to when the configured model call fails.
        if (generator is None and client is None and allow_env_client
                and config.llm_configured()):
            client = llm.build_client()
        self.client = client
        self.generator = generator or (RAGGenerator(client) if client else None)
        self.support_generator = SupportGenerator(client) if client else None
        self.estimator = estimator
        self.history = list(history or [])
        # What the scripted support replies already said and asked, so a
        # multi-turn conversation does not repeat the same line or question.
        self.support_state = dict(support_state or {})
        # Set once this conversation has had an emotional-support turn, so a
        # follow-up that mentions no knowledge topic continues the conversation
        # instead of answering "my sources do not cover this".
        self.support_turns = support_turns
        # Structured context across turns: the source of the action plan.
        self.state = state or ConversationState()
        # Short summary of the user's earlier conversations (built by the
        # backend). It is background for the model only; see
        # ConversationState.prompt_block.
        self.memory_context = memory_context or ""
        if self.memory_context:
            self.state.cross_chat_memory = self.memory_context
        self.conversation_id = None
        self._needs_referral = False
        self._last_intervention = None
        self._turn_llm_error_status = None
        self.last_llm_status = (
            "available" if self.client is not None
            else ("not_configured" if not config.llm_configured() else "unavailable")
        )

    def _handle_llm_error(self, exc, language, notes):
        status = llm.status_from_error(exc)
        self._turn_llm_error_status = status
        self.last_llm_status = status
        notes.append(llm.safe_status_message(status, language))
        return status

    # ------------------------------------------------------------------ public
    def respond(self, message, responses=None, demographics=None,
                remember=True, conversation_id=None):
        started = time.perf_counter()
        notes = []
        if conversation_id:
            self.conversation_id = conversation_id
        if self.conversation_id is None:
            self.conversation_id = str(uuid.uuid4())
        self._needs_referral = False
        self._last_intervention = None
        self._turn_llm_error_status = None
        verdict = screen(message)

        # Crisis always wins: no routing, no retrieval, no generation.
        if verdict.blocks_generation:
            self.state.observe(message, None, verdict)
            result = SanoResponse(
                answer=verdict.fixed_response,
                language=verdict.language,
                safety_level="crisis",
                generator="safety-rule",
                notes=["Crisis pattern matched; generation bypassed."],
                intent="crisis",
                intent_category="safety_disclosure",
                stage="crisis",
                action="crisis",
                state=self.state.as_dict(),
                conversation_id=self.conversation_id,
                message_id=str(uuid.uuid4()),
                safety_status="crisis",
                crisis_mode_active=True,
                detected_domains=[self.state.domain] if self.state.domain not in (None, "unclear") else [],
                classification={"domain": self.state.domain, "symptoms": list(self.state.symptoms)},
                severity_estimate=None,
                confidence=None,
                conversation_stage="crisis",
                intervention=None,
                llm_status="bypassed",
                fallback_used=False,
                requires_human_support=True,
            )
            return self._finish(result, message, started, remember)

        intent = route(
            message,
            responses_provided=responses is not None,
            state=self.state,
            verdict=verdict,
        )
        intent = self._refine_intent(message, intent)
        language = intent.language
        self.state.observe(message, intent, verdict)

        severity_payload = None
        needs_referral = False
        if responses is not None:
            severity_payload = self._assess(responses, demographics, notes)
            if severity_payload:
                bands = [info["band"] for info in
                         severity_payload["direct_scores"].values()]
                needs_referral = any(b in SEVERE_BANDS for b in bands)
                self._needs_referral = needs_referral
                self.state.assessment["status"] = "completed"
                self.state.assessment["scores"] = \
                    severity_payload.get("direct_scores")
                self.state.stage = "assessment_done"

        action = self.state.plan_action(message, intent, responses=responses)
        severity_estimates = (severity_payload or {}).get("model_estimates")
        classification_confidence = None
        if severity_estimates:
            try:
                classification_confidence = max(
                    e.get("confidence", 0) for e in severity_estimates
                )
            except Exception:
                classification_confidence = None
        hits, citations, sources = [], [], []
        answer, generator_name = "", "scripted"

        if action == "greeting":
            answer, generator_name = replies.greeting(language, len(message)), \
                "scripted"

        elif action == "smalltalk":
            answer = replies.smalltalk(language, intent.subkind)
            generator_name = "scripted"

        elif action == "unclear":
            answer = replies.clarify(language)
            generator_name = "scripted"

        elif action == "assessment":
            if responses is None:
                answer = replies.no_answers(language)
                generator_name = "scripted"
                notes.append("Assessment requested without questionnaire answers.")
            elif self.support_generator is not None:
                try:
                    obj = self.support_generator.generate(
                        message,
                        severity=severity_estimates,
                        history=self.history,
                        mode="assessment",
                        state=self.state,
                    )
                    answer, generator_name = obj.text, obj.provider
                except llm.LLMError as exc:
                    self._handle_llm_error(exc, language, notes)
                    answer = replies.assessment_summary(severity_payload, language)
                    generator_name = "scripted"
                notes.append(
                    "Severity comes from the user's own DASS-42 answers; not a diagnosis."
                )
            else:
                answer = replies.assessment_summary(severity_payload, language)
                generator_name = "scripted"

        elif action in ("support", "intervention", "assessment_offer",
                        "assessment_invite", "follow_up", "safety_assessment",
                        "medical_urgency", "explain_current_understanding"):
            self.support_turns += 1
            if action == "support":
                if intent.wants_knowledge:
                    hits = self._retrieve(message, intent)
                answer, generator_name = self._support_turn(
                    message, language, hits, severity_estimates, notes,
                    intent=intent,
                )
            elif action == "intervention":
                answer, generator_name, hits = self._intervention_turn(
                    message, language, severity_estimates, notes,
                    intent=intent,
                    classification_confidence=classification_confidence,
                )
            elif action == "assessment_offer":
                self.state.assessment["status"] = "offered"
                self.state.stage = "assessing"
                answer, generator_name = self._directed_turn(
                    message, language, "assessment_offer",
                    self.state.directive("assessment_offer"),
                    fallback=replies.assessment_offer(language),
                    notes=notes,
                )
                notes.append(
                    "Offered the optional DASS-42 questionnaire; no score was invented."
                )
            elif action == "assessment_invite":
                self.state.assessment["status"] = "invited"
                self.state.stage = "assessing"
                answer, generator_name = self._directed_turn(
                    message, language, "assessment_invite",
                    self.state.directive("assessment_invite"),
                    fallback=replies.assessment_invite(language),
                    notes=notes,
                )
            elif action == "safety_assessment":
                self.state.safety_assessment_status = "asked"
                self.state.stage = "assessing"
                answer, generator_name = self._directed_turn(
                    message, language, "safety_assessment",
                    self.state.directive("safety_assessment"),
                    fallback=replies.safety_assessment(language, self.state),
                    notes=notes,
                )
                notes.append("Risk-aware safety assessment triggered.")
            elif action == "medical_urgency":
                self.state.physical_urgency_addressed = True
                self.state.current_priority = "support"
                self.state.stage = "exploring"
                answer, generator_name = self._directed_turn(
                    message, language, "medical_urgency",
                    self.state.directive("medical_urgency"),
                    fallback=replies.medical_urgency(language),
                    notes=notes,
                )
                notes.append("Physical-health urgency guidance provided.")
            elif action == "explain_current_understanding":
                self.state.user_requested_explanation = False
                self.state.explanation_provided = True
                self.state.current_priority = "support"
                self.state.stage = "exploring"
                answer, generator_name = self._directed_turn(
                    message, language, "explain_current_understanding",
                    self.state.directive("explain_current_understanding"),
                    fallback=replies.explain_understanding(language, self.state),
                    notes=notes,
                )
                notes.append("Explained current understanding without diagnosing.")
            else:  # follow_up
                last = self.state.interventions[-1] if self.state.interventions \
                    else {}
                self.state.record_feedback(message)
                progressed = last.get("outcome") == "better"
                attempt = last.get("follow_ups", 1)
                fallback = replies.follow_up(
                    language, last.get("name"),
                    last.get("outcome"), attempt=attempt,
                    progressed=progressed,
                )
                answer, generator_name = self._directed_turn(
                    message, language, "follow_up",
                    self.state.directive("follow_up"), fallback=fallback,
                    notes=notes,
                )
                if (last.get("outcome") == "worse"
                        or (attempt >= 2
                            and last.get("outcome") == "no change")) \
                        and not progressed:
                    answer = f"{answer}\n\n{replies.referral(language)}"
                    self.state.stage = "referral"
                    notes.append("Repeated lack of improvement; referral guidance added.")

            if self.state.wants_referral(message) and action != "follow_up":
                answer = f"{answer}\n\n{replies.referral(language)}"
                self.state.stage = "referral"
                notes.append("User asked for professional help; referral guidance added.")

        else:  # knowledge
            hits = self._retrieve(message, intent)
            if not hits:
                if self.support_turns and self.support_generator is not None:
                    try:
                        obj = self.support_generator.generate(
                            message,
                            severity=severity_estimates,
                            history=self.history,
                            state=self.state,
                            directive=(
                                "No source covers this. Do not invent one. Continue "
                                "the conversation: acknowledge what they said and "
                                "ask one relevant question."
                            ),
                        )
                        answer, generator_name = obj.text, obj.provider
                        notes.append(
                            "Follow-up to a support turn; no source matched, so this "
                            "is conversational, not document-grounded."
                        )
                    except llm.LLMError as exc:
                        self._handle_llm_error(exc, language, notes)
                        answer = replies.support(
                            language, message=message, history=self.history,
                            state=self.support_state, conv_state=self.state,
                            intent=intent,
                        )
                        generator_name = "scripted-support"
                else:
                    answer = replies.no_coverage(language)
                    generator_name = "scripted"
                    notes.append(
                        "No chunk passed the topic and relevance checks."
                    )
            elif self.generator is None:
                answer = replies.unavailable(
                    language, llm_status=self._turn_llm_error_status
                )
                generator_name = "scripted"
                notes.append(
                    self._scripted_note(language)
                    or "Matching sources were not shown as raw extracts."
                )
            else:
                try:
                    obj = self.generator.generate(
                        message,
                        hits,
                        severity=severity_estimates,
                        history=self.history,
                    )
                    answer, generator_name = obj.text, obj.provider
                except llm.LLMError as exc:
                    status = self._handle_llm_error(exc, language, notes)
                    answer = replies.unavailable(language, llm_status=status)
                    generator_name = "scripted"

        if needs_referral and replies.referral(language) not in answer:
            answer = f"{answer}\n\n{replies.referral(language)}"
            if self.state.stage != "follow_up":
                self.state.stage = "referral"
            notes.append(
                "Questionnaire band was Severe/Extremely Severe; referral "
                "guidance added. A band is not a diagnosis."
            )

        # Citations only when a model actually answered from those sources.
        # Never expose an empty citation/source as if it were valid evidence.
        valid_hits = [h for h in (hits or []) if (h.source or h.title) and h.citation]
        if valid_hits and generator_name not in ("scripted", "scripted-support",
                                                "safety-rule"):
            citations = [h.citation for h in valid_hits]
            sources = [
                {"citation": h.citation, "score": round(h.score, 4),
                 "title": h.title or h.source, "page": h.page}
                for h in valid_hits
            ]

        if verdict.level == "scope" and verdict.fixed_response:
            answer = f"{verdict.fixed_response}\n\n{answer}"
            notes.append("Scope-limits notice prepended (diagnosis/medication request).")
        elif verdict.level == "risk_topic" and verdict.fixed_response:
            answer = f"{answer}\n\n{verdict.fixed_response}"
            notes.append("Support note appended (self-harm discussed as a topic).")

        # Keep structured state in sync with the scripted support memory so the
        # model is told which acknowledgements were already used.
        for used in (self.support_state.get("used") or []):
            self.state.record_empathy(used)

        # Track intervention for this turn.
        if action == "intervention" and self._last_intervention is None:
            self._last_intervention = {
                "domain": getattr(self.state, "domain", None),
                "name": None,
            }

        from backend import config as _cfg
        if self._turn_llm_error_status:
            llm_status = self._turn_llm_error_status
            fallback_used = True
        else:
            llm_status = "available" if self.client is not None else (
                "not_configured" if not _cfg.llm_configured()
                else "unavailable"
            )
            fallback_used = (
                self.client is None and generator_name in ("scripted", "scripted-support")
            )
        self.last_llm_status = llm_status
        requires_human = bool(
            self.state.crisis_mode_active
            or self.state.stage == "referral"
            or self._needs_referral
        )
        detected_domains = []
        if self.state.domain and self.state.domain not in ("unclear",):
            detected_domains = [self.state.domain]
        confidence = None
        model_estimates = (severity_payload or {}).get("model_estimates") or []
        if model_estimates:
            try:
                confidence = max(e.get("confidence", 0) for e in model_estimates)
            except Exception:
                confidence = None
        classification = {
            "domain": self.state.domain,
            "symptoms": list(self.state.symptoms),
            "model_estimates": model_estimates,
        }
        severity_estimate = None
        if severity_payload:
            severity_estimate = severity_payload.get("direct_scores")

        result = SanoResponse(
            answer=answer,
            language=language,
            safety_level=("crisis" if getattr(self.state, "crisis_mode_active", False)
                          else verdict.level),
            citations=citations,
            sources=sources,
            severity=severity_payload,
            generator=generator_name,
            notes=notes,
            intent=intent.kind,
            intent_category=getattr(intent, "intent_category", "") or intent.kind,
            stage=self.state.stage,
            action=action,
            state=self.state.as_dict(),
            conversation_id=self.conversation_id,
            message_id=str(uuid.uuid4()),
            safety_status=getattr(self.state, "safety_status", "safe") or "safe",
            crisis_mode_active=bool(getattr(self.state, "crisis_mode_active", False)),
            detected_domains=detected_domains,
            classification=classification,
            severity_estimate=severity_estimate,
            confidence=confidence,
            conversation_stage=self.state.stage,
            intervention=self._last_intervention,
            llm_status=llm_status,
            fallback_used=fallback_used,
            requires_human_support=requires_human,
        )
        return self._finish(result, message, started, remember)

    # ----------------------------------------------------------------- helpers
    def _refine_intent(self, message, intent):
        """Keep an ongoing conversation going.

        Routing works per message, so a symptom the rules do not recognise
        ("ومفيش حاجة بتحمسني") became "unclear" mid-conversation and got a
        clarification request. Inside an active support conversation such a
        message is a continuation, and an explicit request for help is a
        support turn rather than an informational question.
        """
        if "noise" in intent.signals:
            return intent
        mid = self.state.stage in (
            "disclosure", "exploring", "intervention", "follow_up",
            "assessing", "assessment_done",
        )
        if not mid:
            return intent
        folded = fold(message)
        if getattr(intent, "subkind", "") == "talk_or_be_heard":
            return intent
        if getattr(intent, "subkind", "") in ("practical_advice_request", "exercise_request"):
            return intent
        explanation_request = any(cue in folded for cue in (
            "أنا عايز أفهم", "عايز أفهم", "تحليل الحالة", "حلل حالتي",
            "إيه اللي بيحصل", "أفهم اللي بيحصل", "إيه مالي",
        )) or any(cue in folded for cue in \
            __import__("ai.state", fromlist=["_EXPLANATION_REQUEST_CUES"])._EXPLANATION_REQUEST_CUES)
        if explanation_request:
            self.state.user_requested_explanation = True
            self.state.user_preferred_support_type = "explanation"
            return replace(
                intent, kind="support", wants_knowledge=False,
                subkind="explanation_request",
                intent_category="explanation_request",
                signals=intent.signals + ["explanation_request"],
            )
        if self.state.asks_for_help(folded):
            return replace(
                intent, kind="support", wants_knowledge=False,
                subkind="practical_advice_request",
                intent_category="practical_advice_request",
                signals=intent.signals + ["help_request", "practical_advice"],
            )
        if intent.kind == "unclear":
            return replace(
                intent, kind="support",
                subkind="answer_to_previous_question",
                intent_category="answer_to_previous_question",
                signals=intent.signals + ["continuation"],
            )
        # A long statement about the same topic is not a knowledge question.
        # Only a real question keeps the knowledge path mid-conversation.
        if (intent.kind == "knowledge" and self.state.concern
                and not asks_question(message)):
            return replace(
                intent, kind="support", wants_knowledge=False,
                subkind="emotional_disclosure",
                intent_category="emotional_disclosure",
                signals=intent.signals + ["continuation"],
            )
        return intent

    def _support_turn(self, message, language, hits, severity, notes, intent=None):
        subkind = getattr(intent, "subkind", "") or ""
        signals = getattr(intent, "signals", []) or []

        def _offline_support(preselected=None):
            if subkind == "talk_or_be_heard":
                return replies.talk_support(language, self.state)
            if "emotional_difficulty" in signals:
                return replies.emotional_difficulty(language, self.state)
            if subkind in ("practical_advice_request", "exercise_request") \
                    or "practical_advice" in signals:
                return replies.practical_advice(
                    language, self.state, intent=intent
                )
            return replies.support(
                language, message=message, history=self.history,
                state=self.support_state, conv_state=self.state,
                intent=intent, preselected_question=preselected,
            )

        if self.support_generator is None:
            preselected = None
            if subkind not in ("talk_or_be_heard", "practical_advice_request", "exercise_request") \
                    and "emotional_difficulty" not in signals \
                    and "practical_advice" not in signals:
                # Peek only: the scripted composer may answer with its own
                # contextual question (e.g. "what happened?"), and a question
                # that never reached the person must not be recorded as asked.
                preselected = self.state.next_question(record=False)
            answer = _offline_support(preselected=preselected)
            if preselected and preselected[1] and preselected[1] in answer:
                self.state.mark_asked(preselected[0], preselected[1])
            note = self._scripted_note(language)
            if note:
                notes.append(note)
            return answer, "scripted-support"

        preselected = None
        if subkind == "talk_or_be_heard":
            directive = (
                "The user wants to talk and be heard without unsolicited advice. "
                "Respond warmly, invite them to share at their own pace, and do "
                "not push exercises or questionnaires."
            )
        elif "emotional_difficulty" in signals:
            directive = (
                "The user is finding it hard to talk or put feelings into words. "
                "Reassure them there is no rush, acknowledge their context gently, "
                "and do not repeat the duration question."
            )
        elif subkind in ("practical_advice_request", "exercise_request") \
                or "practical_advice" in signals:
            directive = (
                "The user is asking for practical advice or first steps. Offer 2-3 "
                "gentle, context-appropriate steps first (for grief, focus on basic "
                "needs, supportive company, space to grieve without any timeline, "
                "and talking if wished — not productivity push), then at most one "
                "optional gentle question. Never repeat already answered questions."
            )
        else:
            q_key, question = self.state.next_question()
            preselected = (q_key, question)
            if not question:
                directive = (
                    "Continue supportively. Do not ask another question; summarize "
                    "what is already known and offer one gentle next step."
                )
            else:
                directive = self.state.directive("support", question)

        try:
            obj = self.support_generator.generate(
                message,
                hits=hits,
                severity=severity,
                history=self.history,
                state=self.state,
                directive=directive,
            )
            return obj.text, obj.provider
        except llm.LLMError as exc:
            self._handle_llm_error(exc, language, notes)
            return _offline_support(preselected=preselected), "scripted-support"

    def _intervention_turn(self, message, language, severity, notes,
                           intent=None, classification_confidence=None):
        plan = plan_intervention(
            self.state,
            self.retriever,
            intent=intent,
            classification_confidence=classification_confidence,
        )
        self._last_intervention = {
            "domain": plan.domain,
            "name": plan.name(language),
            "name_en": plan.name_en,
            "step": plan.step(language),
            "grounded": plan.grounded,
            "confidence": plan.confidence,
            "user_intent": plan.user_intent,
            "eligible": plan.eligible,
            "classification_confidence": plan.classification_confidence,
            "sources": [h.citation for h in plan.hits],
        }
        subkind = getattr(intent, "subkind", "") or ""
        signals = getattr(intent, "signals", []) or []
        advice_requested = (
            subkind in ("practical_advice_request", "exercise_request")
            or "practical_advice" in signals
            or "help_request" in signals
        )

        if not plan.grounded:
            if advice_requested:
                notes.append(
                    "User requested practical guidance; provided low-risk "
                    "domain-appropriate steps without KB citations (not grounded)."
                )
                fallback_advice = replies.practical_advice(
                    language, self.state, plan=plan, intent=intent
                )
                if self.support_generator is None:
                    return fallback_advice, "scripted-support", []
                directive = (
                    f"The user asked for practical advice (domain: {plan.domain}). "
                    "Offer 2-3 gentle, safe steps appropriate to their situation "
                    "(for grief: basic needs, supportive company, space without "
                    "timeline, talking if wished) without claiming KB citations, "
                    "then at most one optional follow-up question."
                )
                try:
                    obj = self.support_generator.generate(
                        message,
                        severity=severity,
                        history=self.history,
                        state=self.state,
                        directive=directive,
                    )
                    return obj.text, obj.provider, []
                except llm.LLMError as exc:
                    self._handle_llm_error(exc, language, notes)
                    return fallback_advice, "scripted-support", []

            notes.append(
                "No retrieved chunk passed the intervention confidence "
                "threshold; asked another question instead of recommending."
            )
            q_key, question = self.state.next_question()
            if self.support_generator is None:
                answer = replies.support(
                    language, message=message, history=self.history,
                    state=self.support_state, conv_state=self.state,
                    intent=intent, preselected_question=(q_key, question),
                )
                return answer, "scripted-support", []
            try:
                obj = self.support_generator.generate(
                    message,
                    severity=severity,
                    history=self.history,
                    state=self.state,
                    directive=(
                        "You are not ready to suggest a technique. Say briefly that "
                        f"you want to understand more first, then ask: {question}"
                    ),
                )
                return obj.text, obj.provider, []
            except llm.LLMError as exc:
                self._handle_llm_error(exc, language, notes)
                answer = replies.support(
                    language, message=message, history=self.history,
                    state=self.support_state, conv_state=self.state,
                    intent=intent, preselected_question=(q_key, question),
                )
                return answer, "scripted-support", []

        hits = plan.hits
        self.state.record_intervention(
            plan.name_en, sources=[h.citation for h in hits],
            turn=self.state.turn,
        )
        notes.append(
            f"Intervention retrieved for domain '{plan.domain}' "
            f"(confidence {plan.confidence}); stage={self.state.stage}."
        )
        if self.support_generator is None:
            return replies.intervention(language, plan, state=self.state), "scripted", hits

        if plan.domain == "grief":
            directive = (
                "The user is grieving a recent loss. Acknowledge the loss naturally "
                "in their dialect/language without inventing any details. Do NOT "
                "push behavioural activation or productivity tasks, and do NOT "
                "imply grief has a fixed timeline or that two weeks is enough to "
                "recover. Offer 2-3 gentle, optional steps (maintaining basic "
                "needs, supportive company, giving space for grief, talking about "
                "the loss if they wish). Cite supporting numbered sources as [n]. "
                "End with at most one optional gentle question (never repeat "
                "already answered questions)."
            )
            if language == "ar":
                directive += (
                    " اكتب الرد كله بعربي فقط، بدون أي كلمة إنجليزية بين قوسين."
                )
        elif language == "ar":
            # The Arabic protocol name and step are given verbatim: naming the
            # protocol only in English made the model produce word-by-word
            # translations such as "سلوكية التفعيل (Behavioural Activation)".
            directive = (
                f"اقترح بروتوكولاً واحداً فقط: {plan.name_ar}. "
                f"الخطوة الأولى: {plan.step_ar}. "
                "اشرح لماذا يناسب ما وصفه بالتحديد، وامشِ معه في هذه الخطوة "
                "وحدها، واسأل سؤالاً واحداً عن كيف تسير الأمور. اذكر فقط "
                "المصادر المرقّمة التي تدعمه. اكتب اسم البروتوكول بالعربية كما "
                "هو مكتوب هنا، بدون أي كلمة إنجليزية بين قوسين."
            )
        else:
            directive = (
                f"Suggest exactly one protocol: {plan.name_en}. First step: "
                f"{plan.step_en}. Explain why it fits what they described, walk "
                "them through that one step, and ask one question about how it "
                "goes. Cite only the numbered sources that support it."
            )
        try:
            obj = self.support_generator.generate(
                message,
                hits=hits,
                severity=severity,
                history=self.history,
                mode="intervention",
                state=self.state,
                directive=directive,
            )
            return obj.text, obj.provider, hits
        except llm.LLMError as exc:
            self._handle_llm_error(exc, language, notes)
            return replies.intervention(language, plan, state=self.state), "scripted", []

    def _directed_turn(self, message, language, mode, directive, fallback, notes=None):
        if self.support_generator is None:
            return fallback, "scripted"
        try:
            obj = self.support_generator.generate(
                message,
                history=self.history,
                mode=mode,
                state=self.state,
                directive=directive,
            )
            return obj.text, obj.provider
        except llm.LLMError as exc:
            if notes is not None:
                self._handle_llm_error(exc, language, notes)
            return fallback, "scripted"

    def _scripted_note(self, language="en"):
        """Why this reply is scripted, without blaming the wrong cause.

        A quota or outage failure builds the scripted assistant with no client,
        so the old note said "no language model is connected" while a model was
        configured and merely unavailable. The raw provider error stays out of
        the user-facing note.
        """
        if self.client is not None:
            return ""
        if not config.llm_configured():
            return (
                "No language model is configured: this is a fixed supportive "
                "reply, not generated text."
            )
        status = self._turn_llm_error_status or "unavailable"
        tail = ("هذا رد احتياطي مكتوب مسبقاً، وليس نصاً مولّداً."
                if language == "ar" else
                "This reply is scripted, not generated.")
        return f"{llm.safe_status_message(status, language)} {tail}"

    def _finish(self, result, message, started, remember):
        result.latency_s = round(time.perf_counter() - started, 3)
        if remember:
            self._remember(message, result.answer)
        return result

    def _retrieve(self, message, intent):
        if self.retriever is None or not intent.topics:
            return []
        hits = self.retriever.search(message, topics=intent.topics)
        return [h for h in hits if (h.source or h.title) and h.citation]

    def _assess(self, responses, demographics, notes):
        try:
            payload = assess(responses, demographics, estimator=self.estimator)
            if payload.get("estimate_note"):
                notes.append(payload["estimate_note"])
            return payload
        except (ValueError, ModelNotFound) as exc:
            notes.append(f"Questionnaire component unavailable: {exc}")
            return None

    def _remember(self, message, answer):
        self.history.append({"role": "user", "content": message})
        self.history.append({"role": "assistant", "content": answer})
        self.history = self.history[-8:]


def build_default():
    """Convenience factory using environment configuration."""
    return SanoAssistant()
