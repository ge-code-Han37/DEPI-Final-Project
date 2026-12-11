"""Conversational-quality regression tests for Arabic support replies.

The failure this guards against: one fixed sympathy paragraph for every
emotional message ("شكراً إنك قلت لي ده … أنا معاك"), repeating the user's words,
naming a condition, and asking the same question again on the next turn.

These run without an LLM, because that is the path the local build actually
uses. The model-backed path is checked separately through its prompt contract.

Run:  python -m unittest discover -s tests -v
"""

import re
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend import config
from ai import conversation, replies
from ai.intent import route
from ai.pipeline import SanoAssistant
from ai.rag.generate import build_support_messages

EGYPTIAN = ("أنا بقالي فترة حاسس إني مخنوق ومش طايق أعمل أي حاجة، "
            "حتى الحاجات اللي كنت بحبها.")
MSA = ("أشعر بأنني لست قادراً على الاستمتاع بالأشياء التي كنت أحبها، "
       "وأصبحت حياتي بلا معنى.")
ENGLISH = ("I've been feeling really low lately and I don't enjoy anything "
           "I used to.")
MIXED = "I've been feeling low lately ومش عارف أعمل إيه خلاص."

BANNED = ("أنا معاك", "شكراً إنك", "شكرا إنك", "شكراً إنك شاركتني",
          "thank you for sharing", "i'm here with you", "i am here with you")
LABELS_AR = ("اكتئاب", "القلق", "إجهاد", "توتر", "حرق نفسي")
LABELS_EN = ("depression", "anxiety", "burnout", "stress disorder")

# Egyptian-only markers that a stiff MSA answer would not contain.
EGYPTIAN_MARKERS = ("مش", "دلوقتي", "بقى", "حاسس", "بتاع", "كده", "اللي")


def question_count(text):
    return text.count("؟") + text.count("?")


def support(message, state=None, history=None):
    return replies.support(None, message=message, history=history, state=state)


class EgyptianStyleTests(unittest.TestCase):
    def test_reflects_the_specific_experience_not_the_whole_message(self):
        answer = support(EGYPTIAN)
        self.assertIn("بتفرّحك", answer)
        self.assertNotIn(EGYPTIAN, answer)

    def test_is_egyptian_not_stiff_msa(self):
        answer = support(EGYPTIAN)
        markers = [m for m in EGYPTIAN_MARKERS if m in answer]
        self.assertGreaterEqual(len(markers), 3, f"looks like MSA: {answer}")
        for stiff in ("أشعر بأنني", "لا أستطيع", "ما وصفتَه", "يُمكنك"):
            self.assertNotIn(stiff, answer)

    def test_asks_one_relevant_question(self):
        answer = support(EGYPTIAN)
        self.assertEqual(question_count(answer), 1, answer)
        # The message says "بقالي فترة" without a length: ask whether it is
        # continuous or has a trigger, not the length again.
        self.assertIn("حالة مستمرة", answer)

    def test_does_not_name_a_condition(self):
        answer = support(EGYPTIAN)
        for word in LABELS_AR:
            self.assertNotIn(word, answer)

    def test_no_stock_sympathy_openers(self):
        answer = support(EGYPTIAN).lower()
        for phrase in BANNED:
            self.assertNotIn(phrase.lower(), answer)

    def test_conversational_length(self):
        answer = support(EGYPTIAN)
        self.assertLess(len(answer), 480, answer)
        self.assertEqual(answer.count("\n\n"), 2, answer)   # ack, note, question


class MsaStyleTests(unittest.TestCase):
    def test_msa_in_msa_out(self):
        answer = support(MSA)
        self.assertIn("ليس", answer)
        for marker in EGYPTIAN_MARKERS:
            self.assertNotIn(marker, answer)

    def test_msa_question_and_no_labels(self):
        answer = support(MSA)
        self.assertEqual(question_count(answer), 1, answer)
        for word in LABELS_AR:
            self.assertNotIn(word, answer)


class EnglishStyleTests(unittest.TestCase):
    def test_english_in_english_out(self):
        answer = support(ENGLISH)
        self.assertNotRegex(answer, r"[\u0600-\u06FF]")
        self.assertEqual(question_count(answer), 1, answer)
        for word in LABELS_EN:
            self.assertNotIn(word, answer.lower())
        for phrase in BANNED:
            self.assertNotIn(phrase.lower(), answer.lower())

    def test_english_reflection_is_specific(self):
        answer = support(ENGLISH)
        self.assertIn("used to lift you", answer)


class MixedLanguageTests(unittest.TestCase):
    def test_mixed_input_gets_arabic(self):
        answer = support(MIXED)
        self.assertRegex(answer, r"[\u0600-\u06FF]")
        self.assertEqual(question_count(answer), 1, answer)
        for phrase in BANNED:
            self.assertNotIn(phrase.lower(), answer.lower())


class FollowUpTests(unittest.TestCase):
    def test_specific_question_stays_on_the_topic(self):
        sleep = support("مش نايم خالص وبصحى كل شوية بالليل")
        self.assertIn("تنام", sleep)
        work = support("الضغط في الشغل بقى أكتر من طاقتي")
        self.assertIn("الشغل", work)
        self.assertNotEqual(sleep, work)

    def test_duration_is_asked_when_it_is_unknown(self):
        answer = support("الدنيا بقت صعبة عليا")
        self.assertIn("من إمتى", answer)

    def test_trigger_is_asked_when_duration_is_known(self):
        answer = support("بقالي شهرين مش قادر أرتاح")
        self.assertIn("حصل", answer)

    def test_short_message_is_still_handled(self):
        answer = support("تعبان")
        self.assertTrue(answer.strip())
        self.assertEqual(question_count(answer), 1, answer)

    def test_ambiguous_message_does_not_invent_a_story(self):
        answer = support("مش عارف")
        self.assertNotIn("اكتئاب", answer)
        self.assertEqual(question_count(answer), 1, answer)


class MultiTurnTests(unittest.TestCase):
    def test_no_repeated_opening_or_question_across_turns(self):
        state = {}
        turns = [
            EGYPTIAN,
            "مش عارف، يمكن من كام شهر كده",
            "بحس إن مفيش حاجة بتحمسني اليومين دول",
            "ومفيش حد فاهم حاجة",
        ]
        answers = [support(text, state=state) for text in turns]
        openings = [a.split("\n\n")[0] for a in answers]
        self.assertEqual(len(set(openings)), len(openings), answers)
        questions = [a.split("\n\n")[-1] for a in answers]
        self.assertEqual(len(set(questions)), len(questions), answers)
        for answer in answers:
            for phrase in BANNED:
                self.assertNotIn(phrase.lower(), answer.lower())

    def test_dialect_follows_the_user_on_later_turns(self):
        state = {}
        first = support(EGYPTIAN, state=state)
        second = support("مش قادر أنام خالص ومش عارف أعمل إيه", state=state)
        self.assertRegex(first, r"[\u0600-\u06FF]")
        self.assertRegex(second, r"[\u0600-\u06FF]")
        self.assertNotEqual(first, second)


class PipelineConversationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # These assertions describe the offline path: a developer .env pointing
        # at a real provider must not change what they test.
        patcher = mock.patch.object(config, "LLM_BASE_URL", "")
        patcher.start()
        cls.addClassCleanup(patcher.stop)

    def _assistant(self):
        return SanoAssistant(load_kb=False)

    def test_emotional_reply_is_scripted_composed_and_uncited(self):
        result = self._assistant().respond(EGYPTIAN)
        self.assertEqual(result.intent, "support")
        self.assertEqual(result.generator, "scripted-support")
        self.assertEqual(result.citations, [])
        self.assertIn("بتفرّحك", result.answer)
        self.assertNotIn("ليس تشخيص", result.answer)

    def test_multi_turn_conversation_does_not_repeat(self):
        assistant = self._assistant()
        first = assistant.respond(EGYPTIAN).answer
        second = assistant.respond("مش عارف، يمكن من كام شهر كده")
        third = assistant.respond("بحس إن مفيش حاجة بتحمسني اليومين دول")
        self.assertEqual(second.intent, "support")
        self.assertEqual(third.intent, "support")
        openings = [first.split("\n\n")[0], second.answer.split("\n\n")[0],
                    third.answer.split("\n\n")[0]]
        self.assertEqual(len(set(openings)), 3, openings)
        self.assertEqual(first, assistant.history[1]["content"])

    def test_msa_message_gets_msa_reply(self):
        result = self._assistant().respond(MSA)
        self.assertEqual(result.intent, "support")
        self.assertIn("ليس", result.answer)
        for marker in EGYPTIAN_MARKERS:
            self.assertNotIn(marker, result.answer)

    def test_crisis_still_wins(self):
        for message in ("عايز أموت", "I want to die"):
            result = self._assistant().respond(message)
            self.assertEqual(result.safety_level, "crisis", message)
            self.assertEqual(result.generator, "safety-rule", message)

    def test_knowledge_path_unaffected(self):
        result = self._assistant().respond("What are the symptoms of anxiety?")
        self.assertEqual(result.intent, "knowledge")


class RoutingIntoSupportTests(unittest.TestCase):
    """Dialect and hesitation must reach the support path, not "unclear"."""

    def test_msa_distress_is_support(self):
        self.assertEqual(route(MSA).kind, "support")
        self.assertEqual(route("أعاني من ضيق مستمر منذ أسابيع").kind, "support")

    def test_hesitant_continuation_is_support(self):
        for message in ("مش عارف، يمكن من كام شهر كده", "معرفش أوصفه"):
            self.assertEqual(route(message).kind, "support", message)

    def test_knowledge_questions_stay_knowledge(self):
        for message in ("What are the symptoms of anxiety?", "ما هي أعراض القلق؟"):
            self.assertEqual(route(message).kind, "knowledge", message)

    def test_junk_stays_unclear(self):
        for message in ("asdfgh", "ببب"):
            self.assertEqual(route(message).kind, "unclear", message)


class SupportPromptContractTests(unittest.TestCase):
    def test_prompt_states_the_arabic_style_rules(self):
        system = build_support_messages(EGYPTIAN)[0]["content"]
        self.assertIn("Egyptian Arabic", system)
        self.assertIn("BANNED STOCK PHRASES", system)
        self.assertIn("أنا معاك", system)
        self.assertIn("Do not paraphrase", system)
        self.assertIn("Ask at most one follow-up question", system)
        self.assertIn("depression, anxiety, stress or burnout", system)

    def test_prompt_keeps_safety_and_grounding(self):
        system = build_support_messages(ENGLISH)[0]["content"]
        self.assertIn("never diagnose", system.lower())
        self.assertIn("no medical claim", system.lower())
        self.assertIn("self-harm", system.lower())


class FacetDetectionTests(unittest.TestCase):
    def test_facets_are_ordered_by_evidence(self):
        self.assertEqual(conversation.facets_of(EGYPTIAN)[0], "anhedonia")
        self.assertEqual(conversation.facets_of("مش نايم خالص")[0], "sleep")

    def test_english_facets(self):
        self.assertIn("anhedonia", conversation.facets_of(ENGLISH))
        self.assertIn("low_mood", conversation.facets_of(ENGLISH))

    def test_register_detection(self):
        self.assertEqual(conversation.detect_register(EGYPTIAN), "eg")
        self.assertEqual(conversation.detect_register(MSA), "msa")
        self.assertEqual(conversation.detect_register(ENGLISH), "en")


if __name__ == "__main__":
    unittest.main(verbosity=2)
