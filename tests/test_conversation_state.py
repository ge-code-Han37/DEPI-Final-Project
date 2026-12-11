"""Unit tests for the conversation state manager and intervention retrieval.

These check the parts that must be deterministic: what is extracted from a
message, what stays unknown, how the next question is chosen, when an
intervention is allowed, and when retrieval is too weak to recommend anything.
"""

import unittest

from backend import config
from ai.intent import route
from ai.interventions import plan_intervention
from ai.pipeline import SanoAssistant
from ai.rag import relevance
from ai.rag.retriever import Retriever
from ai.state import ConversationState


def observe(state, message):
    intent = route(message)
    state.observe(message, intent)
    return state


class ExtractionTests(unittest.TestCase):
    def test_new_state_invents_nothing(self):
        state = ConversationState()
        data = state.as_dict()
        self.assertIsNone(data["concern"])
        self.assertIsNone(data["duration"])
        self.assertIsNone(data["functional_impact"])
        self.assertEqual(data["domain"], "unclear")
        self.assertEqual(data["symptoms"], [])
        self.assertEqual(data["assessment"]["status"], "not_offered")

    def test_duration_is_read_when_stated(self):
        state = observe(ConversationState(), "بقالي 3 أسابيع مش قادر أنام")
        self.assertEqual(state.duration, "weeks")

    def test_vague_duration_stays_unknown(self):
        state = observe(ConversationState(), "بقالي فترة حاسس إني مخنوق")
        self.assertIsNone(state.duration)
        self.assertTrue(state.duration_vague)

    def test_symptoms_and_triggers_come_from_the_message(self):
        state = observe(
            ConversationState(),
            "بقالي شهرين مش قادر أروح الشغل ومش نايم وبقيت بعيد عن الناس",
        )
        self.assertIn("sleep", state.symptoms)
        self.assertIn("withdrawal", state.symptoms)
        self.assertIn("work or study", state.triggers)
        self.assertIsNotNone(state.functional_impact)

    def test_functional_impact_is_not_assumed(self):
        state = observe(ConversationState(), "حاسس إني مخنوق شوية")
        self.assertIsNone(state.functional_impact)

    def test_domain_is_preliminary_and_bilingual(self):
        depression = observe(ConversationState(),
                             "مخنوق ومفيش حاجة بتحمسني وبقيت بعيد عن الناس")
        self.assertEqual(depression.domain, "depression")
        anxiety = observe(ConversationState(),
                          "قلقان وقلبي بيدق وبرتجف وبفكر زيادة")
        self.assertEqual(anxiety.domain, "anxiety")
        stress = observe(ConversationState(),
                         "الضغط في الشغل ومش قادر أذاكر وبعصب بسرعة")
        self.assertEqual(stress.domain, "stress")

    def test_english_domain_detection(self):
        state = observe(ConversationState(),
                        "I feel low and I don't enjoy anything, I've stopped "
                        "seeing friends")
        self.assertEqual(state.domain, "depression")

    def test_safety_crisis_sets_the_stage_and_stops_extraction(self):
        from ai.safety import screen

        state = ConversationState()
        state.observe("عايز أموت", None, screen("عايز أموت"))
        self.assertEqual(state.stage, "crisis")
        self.assertEqual(state.safety, "crisis")


class QuestionTests(unittest.TestCase):
    def test_next_question_is_consumed_once(self):
        state = observe(ConversationState(), "مخنوق بقالي شهرين ومش نايم")
        first_key, first_text = state.next_question()
        second_key, second_text = state.next_question()
        self.assertNotEqual(first_key, second_key)
        self.assertNotEqual(first_text, second_text)
        self.assertIn(first_key, state.asked)

    def test_questions_follow_the_suspected_domain(self):
        depression = observe(ConversationState(),
                             "مخنوق ومفيش حاجة بتحمسني وبقيت بعيد عن الناس")
        key, text = depression.next_question()
        self.assertNotEqual(key, "generic")
        self.assertIn(key, (
            "duration", "frequency", "functioning", "anhedonia",
            "exhaustion", "appetite", "concentration", "isolation",
            "self_criticism", "sleep", "support", "coping", "trigger",
        ))
        self.assertTrue(text.strip())

    def test_unknown_domain_still_asks_something_relevant(self):
        state = observe(ConversationState(), "في حاجة غلط ومش عارف أوصفها")
        key, text = state.next_question()
        self.assertTrue(text.strip())
        self.assertTrue(key)


class ActionTests(unittest.TestCase):
    def test_no_intervention_on_the_first_disclosure(self):
        state = ConversationState()
        message = ("بقالي شهرين مخنوق ومش طايق أعمل حاجة ومش قادر أروح "
                   "الشغل ومش نايم")
        intent = route(message)
        state.observe(message, intent)
        self.assertFalse(state.has_enough_understanding())
        self.assertEqual(state.plan_action(message, intent), "support")

    def test_intervention_after_exploration(self):
        state = ConversationState(
            concern="ضغط الشغل", domain="stress",
            symptoms=["work_pressure", "sleep"], duration="weeks",
            turn=3, assessment={"status": "declined", "scores": None},
        )
        self.assertTrue(state.has_enough_understanding())
        message = "ومش قادر أذاكر ولا أخلص مهامي"
        self.assertEqual(state.plan_action(message, route(message)),
                         "intervention")

    def test_questionnaire_is_offered_only_after_enough_information(self):
        state = observe(ConversationState(), "مخنوق بقالي شهر")
        self.assertFalse(state.assessment_ready())

    def test_feedback_is_recorded_but_improvement_is_not_assumed(self):
        state = ConversationState()
        state.record_intervention("behavioural activation", ["who.pdf, p. 1"])
        state.record_feedback("جربتها، مفيش تغيير")
        self.assertTrue(state.interventions[-1]["tried"])
        self.assertEqual(state.interventions[-1]["outcome"], "no change")
        self.assertEqual(state.stage, "exploring")

    def test_not_tried_is_distinguished_from_no_change(self):
        state = ConversationState()
        state.record_intervention("grounding", [])
        state.record_feedback("I didn't get a chance to try it")
        self.assertFalse(state.interventions[-1]["tried"])
        self.assertEqual(state.interventions[-1]["outcome"], "not tried")

    def test_prompt_block_keeps_unknowns_unknown(self):
        block = ConversationState().prompt_block()
        self.assertIn("unknown", block)
        self.assertIn("NOT a diagnosis", block)
        self.assertIn("CONVERSATION STATE", block)


@unittest.skipUnless(config.INDEX_PATH.exists(), "knowledge base not built")
class InterventionRetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.retriever = Retriever.load()

    def _state(self, messages):
        state = ConversationState()
        for message in messages:
            state.observe(message, route(message))
        return state

    def test_depression_intervention_is_grounded_and_on_topic(self):
        state = self._state([
            "بقالي شهرين مخنوق ومش قادر أروح الشغل",
            "ومش نايم وبقيت بعيد عن الناس",
            "ومفيش حاجة بتحمسني",
        ])
        plan = plan_intervention(state, self.retriever)
        self.assertEqual(plan.domain, "depression")
        self.assertTrue(plan.grounded)
        self.assertTrue(plan.hits)
        for hit in plan.hits:
            self.assertIn(
                "depression",
                relevance.chunk_topics(hit.text, hit.source, hit.title),
            )

    def test_anxiety_intervention_is_grounded(self):
        state = self._state([
            "قلقان وقلبي بيدق بسرعة وبرتجف",
            "ومش نايم وبفكر زيادة",
        ])
        # Physical-safety guidance is handled first; simulate that it has been
        # addressed before testing the anxiety intervention retrieval.
        state.physical_urgency_addressed = True
        state.current_priority = "support"
        plan = plan_intervention(state, self.retriever)
        self.assertEqual(plan.domain, "anxiety")
        self.assertTrue(plan.grounded)

    def test_low_confidence_is_not_grounded(self):
        class Empty:
            def search(self, *args, **kwargs):
                return []

        plan = plan_intervention(ConversationState(), Empty())
        self.assertFalse(plan.grounded)

    def test_no_retriever_means_no_recommendation(self):
        plan = plan_intervention(ConversationState(), None)
        self.assertFalse(plan.grounded)
        self.assertTrue(plan.name_en)


class PipelineStateTests(unittest.TestCase):
    def test_response_exposes_stage_and_structured_state(self):
        assistant = SanoAssistant(load_kb=False, allow_env_client=False)
        result = assistant.respond("بقالي شهرين مخنوق ومش نايم ومش قادر أشتغل")
        self.assertIn("stage", result.as_dict())
        self.assertIn("action", result.as_dict())
        self.assertIn("state", result.as_dict())
        self.assertEqual(result.state["turn"], 1)
        self.assertEqual(result.safety_level, "ok")

    def test_crisis_state_is_visible_and_not_a_conversation_turn(self):
        assistant = SanoAssistant(load_kb=False, allow_env_client=False)
        result = assistant.respond("عايز أموت")
        self.assertEqual(result.stage, "crisis")
        self.assertEqual(result.action, "crisis")
        self.assertEqual(result.generator, "safety-rule")
        self.assertEqual(len(result.citations), 0)

    def test_severe_dass_band_adds_referral(self):
        assistant = SanoAssistant(load_kb=False, allow_env_client=False)
        result = assistant.respond(
            "How do my answers look?", responses={i: 3 for i in range(1, 43)}
        )
        lowered = result.answer.lower()
        self.assertIn("therapist", lowered)
        self.assertIn("not a clinical diagnosis", lowered)
        self.assertEqual(result.intent, "assessment")


if __name__ == "__main__":
    unittest.main()
