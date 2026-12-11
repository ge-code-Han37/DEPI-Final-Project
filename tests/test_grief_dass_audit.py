"""Regression tests for grief, safety, DASS validity, citations, and solutions."""

import unittest

from backend import config
from ai.pipeline import SanoAssistant
from ai.scoring import validate_responses, score_dass42
from ai.replies import ASSESSMENT_OFFER


class GriefDassAuditTests(unittest.TestCase):
    def setUp(self):
        import unittest.mock as mock
        self._patcher = mock.patch.object(config, "LLM_BASE_URL", "")
        self._patcher.start()
        self.addCleanup(self._patcher.stop)

    def _assistant(self):
        return SanoAssistant(load_kb=False, allow_env_client=False)

    def test_a_bereavement_no_functional_impairment(self):
        assistant = self._assistant()
        assistant.respond("فقدت صديقي")
        result = assistant.respond("أفكر فيه كثيرا")
        self.assertTrue(assistant.state.bereavement)
        self.assertFalse(assistant.state.severe_functional_impairment)
        self.assertNotEqual(result.action, "crisis")

    def test_b_bereavement_severe_isolation_anhedonia(self):
        assistant = self._assistant()
        for m in ["فقدت أمي بقالي شهر", "بقيت في البيت", "بعيد عن الناس",
                  "مفيش حاجه بتحمسني"]:
            result = assistant.respond(m)
        self.assertEqual(result.action, "safety_assessment")

    def test_c_bereavement_explicit_safety(self):
        assistant = self._assistant()
        assistant.respond("فقدت أمي")
        assistant.respond("بقيت في البيت")
        result = assistant.respond("أقتل نفسي")
        self.assertEqual(result.action, "crisis")

    def test_d_solutions_without_questionnaire(self):
        assistant = self._assistant()
        assistant.respond("بقالي اسبوعين حزين")
        assistant.respond("بقيت في البيت")
        result = assistant.respond("عايز حلول تحسن من حالتي")
        self.assertNotEqual(result.action, "assessment_offer")
        self.assertIn(result.action, ("explain_current_understanding", "intervention",
                                     "support"))

    def test_e_dass_standard_scoring_and_period(self):
        vals = [1, 2, 3, 4] * 10 + [1, 2]
        self.assertEqual(len(vals), 42)
        validate_responses(vals)
        targets = score_dass42(vals)
        self.assertEqual(set(targets.keys()), {"Depression", "Anxiety", "Stress"})
        self.assertIn("past week", ASSESSMENT_OFFER["en"].lower())
        self.assertIn("أسبوع", ASSESSMENT_OFFER["ar"])
        self.assertNotIn("أسبوعين", ASSESSMENT_OFFER["ar"])
        self.assertNotIn("two weeks", ASSESSMENT_OFFER["en"].lower())

    def test_f_ask_what_dass_contains(self):
        assistant = self._assistant()
        result = assistant.respond("ماذا يحتوي استبيان DASS-42؟")
        self.assertIsNotNone(result.answer)

    def test_g_one_question_at_a_time(self):
        assistant = self._assistant()
        result = assistant.respond("أريد أن تطرح علي أسئلة one at a time")
        self.assertIsNotNone(result.answer)


if __name__ == "__main__":
    unittest.main()
