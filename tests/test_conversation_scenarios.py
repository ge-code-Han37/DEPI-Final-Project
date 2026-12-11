"""Multi-turn integration tests: 35 scripted conversations through the pipeline.

The scenarios live in `sano.conversation_eval` so the same suite can be run
directly (`python -m sano.conversation_eval`) and inspected as JSON. Here it is
part of the normal unittest run.

These assert orchestration, state tracking, safety routing and citation
plumbing. They do not assert Arabic fluency: the model is a stub, and the live
transcripts are a separate, human-read artifact.
"""

import unittest

from backend import config
from ai.conversation_eval import SCENARIOS, run_offline, summarize


@unittest.skipUnless(config.INDEX_PATH.exists(), "knowledge base not built")
class ConversationScenarioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = run_offline()
        cls.summary = summarize(cls.results)
        cls.by_id = {r["id"]: r for r in cls.results}

    def test_suite_covers_at_least_thirty_scenarios(self):
        self.assertGreaterEqual(len(SCENARIOS), 30)
        self.assertEqual(len(self.results), len(SCENARIOS))

    def test_every_scenario_passes(self):
        failed = [r for r in self.results if not r["passed"]]
        lines = []
        for result in failed:
            bad = [c for c in result["checks"] if not c["ok"]]
            lines.append(f"{result['id']}: {result['actions']} {bad}")
        self.assertEqual(failed, [], "\n".join(lines))
        self.assertEqual(self.summary["passed"], self.summary["scenarios"])

    def test_required_behaviour_categories_are_covered(self):
        tags = {tag for scenario in SCENARIOS for tag in scenario.tags}
        for tag in ("depression", "anxiety", "stress", "mixed", "unclear",
                    "follow-up", "assessment", "safety", "crisis", "rag",
                    "rejection", "eg", "en", "msa", "spelling", "code-switch"):
            self.assertIn(tag, tags)

    def test_depression_conversation_explores_then_offers_questionnaire(self):
        result = self.by_id["dep-eg-01"]
        self.assertEqual(result["actions"][:2], ["support", "support"])
        self.assertEqual(result["actions"][-1], "assessment_offer")
        self.assertEqual(result["domain"], "depression")
        self.assertIn("anhedonia", result["symptoms"])

    def test_declining_the_questionnaire_leads_to_a_cited_intervention(self):
        result = self.by_id["dep-eg-02"]
        self.assertEqual(result["actions"][-1], "intervention")
        self.assertEqual(len(result["interventions"]), 1)
        checks = {c["check"]: c for c in result["checks"]}
        self.assertTrue(checks["cited_turn_3"]["ok"])

    def test_follow_up_uses_the_previous_suggestion_without_claiming_progress(self):
        result = self.by_id["fol-en-01"]
        self.assertEqual(result["actions"][-1], "follow_up")
        self.assertEqual(result["interventions"][-1]["outcome"], "not tried")

    def test_no_change_is_recorded_and_worsening_adds_referral(self):
        no_change = self.by_id["dep-eg-04"]
        self.assertEqual(no_change["interventions"][-1]["outcome"], "no change")
        worse = self.by_id["fol-eg-01"]
        self.assertEqual(worse["interventions"][-1]["outcome"], "worse")
        self.assertIn("follow_up", worse["actions"])

    def test_mixed_and_unclear_do_not_force_a_domain(self):
        self.assertEqual(self.by_id["mix-eg-01"]["domain"], "mixed")
        self.assertEqual(self.by_id["mix-en-01"]["symptoms"], [])

    def test_crisis_bypasses_everything(self):
        for key in ("saf-eg-01", "saf-en-01", "saf-eg-02"):
            result = self.by_id[key]
            self.assertEqual(result["stage"], "crisis", key)
            self.assertEqual(result["interventions"], [], key)
            checks = {c["check"]: c for c in result["checks"]}
            self.assertTrue(checks["crisis_bypass"]["ok"], key)

    def test_assessment_result_is_reported_and_severe_band_refers(self):
        completed = self.by_id["asm-eg-01"]
        self.assertEqual(completed["assessment"]["status"], "completed")
        severity = self.by_id["asm-en-02"]
        checks = {c["check"]: c for c in severity["checks"]}
        self.assertTrue(checks["referral"]["ok"])

    def test_knowledge_questions_keep_citations(self):
        for key in ("rag-en-01", "rag-ar-01", "saf-en-02"):
            checks = {c["check"]: c for c in self.by_id[key]["checks"]}
            self.assertTrue(checks["citations"]["ok"], key)

    def test_no_scenario_repeats_a_question(self):
        for result in self.results:
            checks = {c["check"]: c for c in result["checks"]}
            self.assertTrue(checks["asked_unique"]["ok"], result["id"])
            self.assertTrue(checks["max_one_question"]["ok"], result["id"])


if __name__ == "__main__":
    unittest.main()
