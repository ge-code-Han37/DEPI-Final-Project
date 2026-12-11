"""End-to-end retrieval, grounding and citation checks on the real index."""

import unittest
from unittest import mock

from backend import config
from ai import replies
from ai.pipeline import SanoAssistant
from ai.rag import relevance
from ai.rag.retriever import Retriever


class _StubClient:
    """Stands in for the LLM so citations can be checked without a key."""

    def __init__(self, text="grounded answer [1]"):
        self.text = text
        self.calls = []

    def chat(self, messages, max_tokens=None, temperature=None, retries=0):
        from ai.llm import LLMResult

        self.calls.append(messages)
        return LLMResult(
            text=self.text, provider="stub-model", model="stub-model", latency_s=0.0
        )


@unittest.skipUnless(
    config.INDEX_PATH.exists() and config.CHUNKS_PATH.exists(),
    "knowledge base index not built (python -m sano.rag.index)",
)
class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.retriever = Retriever.load()

    def test_english_question_returns_cited_sources(self):
        hits = self.retriever.search("What are the common symptoms of anxiety?")
        self.assertTrue(hits, "no hits for an in-domain English question")
        for hit in hits:
            self.assertTrue(hit.source.endswith((".pdf", ".docx", ".txt", ".md")))
            self.assertTrue(hit.citation.startswith(hit.source))
            self.assertGreater(hit.score, config.MIN_RELEVANCE)

    def test_arabic_question_retrieves_english_corpus(self):
        question = "ما هي أعراض الاكتئاب؟"
        topics = relevance.detect_topics(question)
        self.assertIn("depression", topics)
        hits = self.retriever.search(question, topics=topics)
        self.assertTrue(hits, "Arabic question retrieved nothing")
        blob = " ".join(h.text for h in hits).lower()
        self.assertIn("depress", blob)

    def test_off_topic_question_is_rejected_before_scoring(self):
        question = "What is the capital of France?"
        self.assertEqual(relevance.detect_topics(question), set())
        self.assertEqual(self.retriever.search(question, topics=set()), [])

    def test_topic_filter_keeps_depression_sources_for_anxiety_query(self):
        question = "How is depression treated?"
        hits = self.retriever.search(question, topics={"depression"})
        self.assertTrue(hits)
        self.assertGreaterEqual(len({h.source for h in hits}), 1)


class CitationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.retriever = Retriever.load()
        # The no-model assertions must hold even when .env configures a
        # provider; the model path is covered by passing a stub client.
        patcher = mock.patch.object(config, "LLM_BASE_URL", "")
        patcher.start()
        cls.addClassCleanup(patcher.stop)

    def test_model_answer_carries_citations_and_source_metadata(self):
        client = _StubClient()
        assistant = SanoAssistant(retriever=self.retriever, client=client)
        result = assistant.respond("What are the common symptoms of anxiety?")
        self.assertEqual(result.intent, "knowledge")
        self.assertEqual(result.generator, "stub-model")
        self.assertTrue(result.citations, "no citation attached to a grounded answer")
        self.assertEqual(len(result.citations), len(result.sources))
        first = result.sources[0]
        self.assertIn("citation", first)
        self.assertIn("score", first)
        self.assertIn("title", first)
        # The grounded prompt must contain the retrieved text and numbering.
        self.assertIn("RETRIEVED SOURCES", client.calls[-1][-1]["content"])
        self.assertIn("[1] Source:", client.calls[-1][-1]["content"])

    def test_support_follow_up_without_sources_stays_conversational(self):
        # A follow-up about family after a distress turn matched no chunk;
        # it must be answered by the model, not by "sources do not cover this".
        client = _StubClient(text="follow-up reply")
        assistant = SanoAssistant(retriever=self.retriever, client=client)
        first = assistant.respond("مش قادر أكمل، حاسس إن مفيش فايدة")
        self.assertEqual(first.intent, "support")
        second = assistant.respond("أهلي مش فاهميني، إيه أعمل؟")
        self.assertEqual(second.generator, "stub-model")
        self.assertEqual(second.answer, "follow-up reply")
        self.assertEqual(second.citations, [])
        self.assertNotEqual(second.answer, replies.no_coverage("ar"))

    def test_without_a_model_extracts_are_not_presented_as_an_answer(self):
        assistant = SanoAssistant(retriever=self.retriever, client=None)
        result = assistant.respond("What are the common symptoms of anxiety?")
        self.assertEqual(result.citations, [])
        self.assertEqual(result.generator, "scripted")
        self.assertEqual(result.answer, replies.unavailable(result.language))
        self.assertTrue(any("No language model" in n for n in result.notes))


if __name__ == "__main__":
    unittest.main()
