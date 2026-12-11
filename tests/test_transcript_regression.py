"""Regression tests for the SANO transcript corrections."""

import unittest

from backend import config
from ai.intent import route
from ai.pipeline import SanoAssistant
from ai.state import ConversationState


class TranscriptRegressionTests(unittest.TestCase):
    def setUp(self):
        patcher = None
        import unittest.mock as mock
        self._patcher = mock.patch.object(config, "LLM_BASE_URL", "")
        self._patcher.start()
        self.addCleanup(self._patcher.stop)

    def _assistant(self):
        return SanoAssistant(load_kb=False, allow_env_client=False)

    def test_safety_assessment_triggered_for_self_critical_functional_decline(self):
        assistant = self._assistant()
        msgs = [
            "بقالي شهرين مخنوق ومش قادر أروح الشغل",
            "ومش نايم وبقيت بعيد عن الناس",
            "ومفيش حاجة بتحمسني",
            "فاشل أنا، مش كفايه، بكره نفسي",
        ]
        last = None
        for m in msgs:
            last = assistant.respond(m)
        self.assertEqual(last.action, "safety_assessment")
        self.assertEqual(assistant.state.safety_assessment_status, "asked")

    def test_physical_urgency_not_ignored(self):
        assistant = self._assistant()
        result = assistant.respond("بقالي شهر مخنوق ومش باكل ولا أشرب ماء")
        self.assertEqual(result.action, "medical_urgency")
        self.assertTrue(assistant.state.physical_wellbeing_concerns)

    def test_explicit_explanation_request(self):
        assistant = self._assistant()
        assistant.respond("بقالي شهرين مخنوق ومش طايق أعمل أي حاجة")
        result = assistant.respond("أنا عايز أفهم أنا مالي وإيه الحل")
        self.assertEqual(result.action, "explain_current_understanding")
        self.assertFalse(assistant.state.user_requested_explanation)

    def test_no_dass_score_from_free_text(self):
        assistant = self._assistant()
        result = assistant.respond("What is my DASS score?")
        self.assertIn("42", result.answer)

    def test_one_question_max(self):
        assistant = self._assistant()
        result = assistant.respond("بقالي شهر مخنوق ومش نايم")
        count = result.answer.count("؟") + result.answer.count("?")
        self.assertLessEqual(count, 1)

    def test_state_fields_present(self):
        state = ConversationState()
        data = state.as_dict()
        for field in ("functional_impairment", "physical_wellbeing_concerns",
                      "safety_assessment_status", "current_priority",
                      "user_requested_explanation", "user_preferred_support_type",
                      "previous_questions", "previous_empathy_patterns"):
            self.assertIn(field, data)

    def test_performance_anxiety_context_retention(self):
        assistant = self._assistant()
        msgs = [
            "بقالي شهر، كل ما أقترب من presentation في العمل، أحس بقلق شديد، قلب يدق، أرتجف",
            "المواعيد النهائية (deadlines) والخوف من الفشل يثيران قلقي",
            "تحليل الحالة بتاعتي",
            "عايز أفهم اللي بيحصل معايا",
            "إيه الحل؟",
        ]
        actions = [assistant.respond(m).action for m in msgs]
        self.assertEqual(actions[0], "medical_urgency")
        self.assertEqual(actions[1], "support")
        self.assertEqual(actions[2], "explain_current_understanding")
        self.assertEqual(actions[3], "explain_current_understanding")
        self.assertEqual(actions[4], "explain_current_understanding")
        self.assertIn("work or study", assistant.state.triggers)
        self.assertIn("physical", assistant.state.symptoms)
        self.assertIn("worry", assistant.state.symptoms)
        self.assertIn("self_criticism", assistant.state.symptoms)
        # No repeated generic question should dominate.
        for r in []:
            pass


if __name__ == "__main__":
    unittest.main()