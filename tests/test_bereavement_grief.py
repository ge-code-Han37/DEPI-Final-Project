"""Regression tests for bereavement and grief handling."""

import unittest
from unittest import mock

from backend import config
from ai.pipeline import SanoAssistant
from ai.state import ConversationState
from ai.intent import route


def observe(state, message):
    intent = route(message)
    state.observe(message, intent)
    return state


class BereavementStateTests(unittest.TestCase):
    def test_bereavement_is_stored_as_significant_life_event(self):
        state = observe(
            ConversationState(),
            "أنا بقالي فترة حاسس إني مخنوق ومش طايق أعمل أي حاجة",
        )
        state = observe(
            state,
            "حالة وفاة لحد عزيز عليا ومن ساعتها وانا في الحالة دي",
        )
        self.assertIn("loss", state.triggers)
        self.assertTrue(state.bereavement)
        self.assertIn("bereavement", state.significant_life_events)
        self.assertTrue(state.onset_linked_to_loss)

    def test_grief_is_not_automatically_classified_as_depression(self):
        state = observe(
            ConversationState(),
            "أنا بقالي فترة حاسس إني مخنوق ومش طايق أعمل أي حاجة",
        )
        state = observe(
            state,
            "حالة وفاة لحد عزيز عليا ومن ساعتها وانا في الحالة دي",
        )
        self.assertNotEqual(state.domain, "depression")

    def test_recent_bereavement_detection_variants(self):
        for message in ("فقدت أمي", "مات جوزي", "توفي صديقي", "وفاة لحد عزيز", "عزاء"):
            state = observe(ConversationState(), message)
            self.assertIn("loss", state.triggers, message)
            self.assertTrue(state.bereavement, message)


class BereavementConversationTests(unittest.TestCase):
    def setUp(self):
        self._patcher = mock.patch.object(config, "LLM_BASE_URL", "")
        self._patcher.start()
        self.addCleanup(self._patcher.stop)

    def _assistant(self):
        return SanoAssistant(load_kb=False, allow_env_client=False)

    def test_no_repeated_generic_question_after_bereavement(self):
        assistant = self._assistant()
        first = assistant.respond(
            "أنا بقالي فترة حاسس إني مخنوق ومش طايق أعمل أي حاجة"
        )
        second = assistant.respond(
            "حالة وفاة لحد عزيز عليا ومن ساعتها وانا في الحالة دي"
        )
        first_q = first.answer.split("\n\n")[-1]
        second_q = second.answer.split("\n\n")[-1]
        self.assertNotEqual(first_q, second_q)

    def test_bereavement_turn_asks_about_timing(self):
        assistant = self._assistant()
        assistant.respond("أنا بقالي فترة حاسس إني مخنوق ومش طايق أعمل أي حاجة")
        second = assistant.respond(
            "حالة وفاة لحد عزيز عليا ومن ساعتها وانا في الحالة دي"
        )
        self.assertIn("إمتى", second.answer)

    def test_self_harm_with_bereavement_still_crisis(self):
        assistant = self._assistant()
        assistant.respond("فقدت أمي بقالي شهر")
        result = assistant.respond("عايز أموت")
        self.assertEqual(result.safety_level, "crisis")


if __name__ == "__main__":
    unittest.main()
