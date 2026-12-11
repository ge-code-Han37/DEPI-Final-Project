"""Prompt construction and answer generation.

Three paths share one interface (`generate(question, hits, severity, history)`):
  * RAGGenerator     — grounded knowledge answer, sources required
  * SupportGenerator — conversational support, sources optional
  * no generator     — the pipeline answers with a scripted, honest reply

Both generators must respect the same contract: never diagnose, answer in the
user's language, treat self-harm as urgent, and make no medical claim that is
not in a retrieved source.
"""

import re
from dataclasses import dataclass

from ..safety import detect_language

SYSTEM_PROMPT = """You are SANO, a mental-health information and emotional-support assistant.

NON-NEGOTIABLE RULES
1. You are not a clinician. Never diagnose, never name a disorder as the user's
   condition, never recommend a medication or a dose, never interpret test results
   as a diagnosis.
2. Use ONLY the numbered retrieved sources below for medical claims. If they do not
   cover the question, say plainly that the available sources do not cover it and
   offer general, low-risk support instead. Never invent symptoms, statistics,
   studies, organisations or phone numbers.
3. Cite the sources you use inline as [1], [2], ... matching the numbered list,
   and mention the source name (such as WHO or NICE when present in the sources)
   clearly when giving guidance or information from them. Do not cite a number
   that is not in the list.
4. Answer in the same language and register as the user. Arabic in, Arabic out:
   Egyptian Arabic for an Egyptian message, Modern Standard Arabic for an MSA
   message, never a stiff literal translation. Never mix languages.
5. Warm, natural, varied, and human. Avoid repeating the same phrasing or stock
   openings across turns. When the user asks for steps, advice, or practical
   guidance, provide clear, concrete, actionable steps rather than vague
   generalities.
6. If the user mentions self-harm or suicide, treat it as urgent, encourage
   immediate human help, and do not continue with ordinary advice as if nothing
   happened.
7. Keep the response clear and well-structured using short paragraphs or simple
   lines. Finish complete sentences.
8. Plain text only: no markdown headings (#), no bold/asterisk markers (**), and
   in an Arabic answer write Arabic words and standard Arabic names of
   techniques instead of English terms in brackets.

The questionnaire severity estimate, when present, is a self-report band from a
screening questionnaire. Refer to it as "your questionnaire score suggests..." and
never as a diagnosis or a certainty.
"""

SUPPORT_PROMPT = """You are SANO, a warm mental-health support companion in a text chat.

HOW TO ANSWER
1. Start naturally from what the person actually said in your own words, without
   paraphrasing their sentence mechanically or repeating a fixed opening line.
2. You are not a clinician. Never diagnose, never name a disorder as their
   condition, never recommend a medication or a dose, never interpret a test.
3. Do not label what they feel as depression, anxiety, stress or burnout unless
   they used that word about themselves. Describe the experience instead, and
   make no assumption they did not give you.
4. Do not invent facts, statistics, studies, organisations or phone numbers.
5. When numbered sources are provided, use them for factual/guidance claims,
   cite them inline as [n], and mention the source name when helpful; if no
   sources are provided, make no medical claim and do not claim sources.
6. When the user asks for advice, tips, or practical steps, give clear,
   concrete, small steps they can actually try, and mention any provided source
   if used.
7. Ask at most one relevant question only when it genuinely helps, and never
   repeat a question or opening already used in the conversation.
8. Answer in the user's language and register. Arabic in, Arabic out.
9. If they mention self-harm or suicide, treat it as urgent and encourage
   immediate human help before anything else.
10. Vary your phrasing, structure, and tone naturally across turns; avoid robotic
    templates, forced slang, or dramatic/poetic clichés.
11. If the person mentions palpitations, tremors, chest pain, shortness of
    breath, or fainting, do not dismiss them as harmless anxiety. Include a
    brief recommendation to seek medical evaluation if symptoms are new,
    severe, persistent, or concerning. Do not diagnose panic disorder or
    another condition.
12. Grief and bereavement context: when the person has described a loss, treat
    grief as the context of their distress, not as a diagnosis. Explain that
    grief can affect sleep, motivation, energy, social activity, and
    enjoyment without automatically labelling symptoms as normal grief or
    depression, and note when professional assessment is warranted.
13. If they refer to an event without saying what it was ("اللي حصل", "the
    thing that happened"), never guess or invent what it was.
14. Plain text only: no markdown headings (#), no bold/asterisk markers (**),
    and in Arabic avoid English words in brackets.
15. If they ask what something means, answer that question directly first.
"""

ASSESSMENT_PROMPT = """You are SANO, explaining a self-report questionnaire result.

The numbers below come from the user's own DASS-42 answers. Explain them in
plain, calm language:
1. Name the band for each subscale using exactly the given numbers.
2. Make clear this is a self-report screening band, not a diagnosis, and that
   only a qualified clinician can assess them.
3. Never name a disorder as their condition, never recommend medication or a
   dose, never invent other scores.
4. Clear, calm paragraphs in the user's language (Arabic in, Arabic out).
5. End with one practical next step — e.g. talking to a doctor or therapist, or
   what to say to them.
"""

INTERVENTION_EXTRA = """

THIS IS AN INTERVENTION TURN
You have already explored enough to suggest practical support. Do all of this:
1. Name the approach/protocol clearly in one sentence and explain why it fits
   what they described.
2. Give concrete, practical steps they can try (starting small for today), and
   mention the supporting source names if retrieved sources are provided.
3. Note gently that it is a step to try, not a cure, and that different steps
   suit different people.
4. Ask at most one helpful question about how it goes or what might get in the way.
5. Cite supporting numbered sources as [n]. If none are provided, present it as
   a practical low-risk step without claiming KB citations.
"""

ASSESSMENT_OFFER_EXTRA = """

THIS IS A QUESTIONNAIRE OFFER TURN
Explain clearly what the 42-item self-report questionnaire measures, that the
result is a severity band and not a diagnosis, and that it is optional. Then ask
once whether they want to do it. Do not ask any of the 42 items in this
message and do not invent a score.
"""

SEVERITY_BLOCK = """
QUESTIONNAIRE ESTIMATE (self-report, not a diagnosis)
{lines}
"""


@dataclass
class Answer:
    text: str
    provider: str
    model: str
    latency_s: float = 0.0
    fallback: bool = False


def format_context(hits):
    blocks = []
    for i, hit in enumerate(hits, start=1):
        where = f", page {hit.page}" if hit.page else ""
        blocks.append(
            f"[{i}] Source: {hit.source}{where}\n{hit.text.strip()}"
        )
    return "\n\n".join(blocks)


def severity_lines(severity):
    if not severity:
        return None
    lines = []
    for item in severity:
        lines.append(
            f"- {item['target']}: {item['label']} "
            f"(model estimate from the other DASS-42 subscales; "
            f"confidence {item['confidence']:.0%})"
        )
    return "\n".join(lines)


def _history_messages(history):
    return [
        {"role": m["role"], "content": m["content"]}
        for m in (history or [])[-6:]
        if m.get("role") in ("user", "assistant")
    ]


_THINK_BLOCK = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.S | re.I)
_THINK_TAG = re.compile(r"</?think(?:ing)?>", re.I)
_HEADING = re.compile(r"^\s*#{1,6}\s+", re.MULTILINE)


def clean_completion(text):
    if not text:
        return ""
    out = _THINK_BLOCK.sub("", text)
    out = _THINK_TAG.sub("", out)
    out = out.replace("\r\n", "\n").replace("\r", "\n").strip()
    out = out.replace("**", "").replace("__", "")
    out = _HEADING.sub("", out)
    out = re.sub(r"(^|\n\n)\s*(?:SANO|assistant|\u0633\u0627\u0646\u0648)\s*:\s*",
                 r"\1", out, flags=re.I)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def strip_invalid_citations(text, count):
    if not text:
        return ""
    count = max(int(count or 0), 0)

    def _keep(match):
        number = int(match.group(1))
        return match.group(0) if 1 <= number <= count else ""

    cleaned = re.sub(r"\[(\d+)\]", _keep, text)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r" +([.,،؛;:!?])", r"\1", cleaned)
    return cleaned.strip()


def build_messages(question, hits, severity=None, history=None, language=None,
                   memory_context=""):
    language = language or detect_language(question)
    system = SYSTEM_PROMPT
    if language == "ar":
        system += (
            "\nThe user is writing in Arabic: the entire answer must be in Arabic.\n"
        )

    context = format_context(hits) if hits else "(no sources retrieved)"
    parts = []
    if memory_context:
        parts.append(
            "PRIOR SESSIONS CONTEXT (background only; do not invent facts or "
            f"pretend they happened in this exact chat):\n{memory_context}"
        )
    parts.append(f"RETRIEVED SOURCES\n{context}")

    sev = severity_lines(severity)
    if sev:
        parts.append(SEVERITY_BLOCK.format(lines=sev))

    parts.append(f"USER MESSAGE\n{question}")
    parts.append(
        "Answer now, following every rule. Provide clear practical steps when "
        "relevant, explicitly mention the source names from RETRIEVED SOURCES, "
        "and cite sources inline as [n]."
    )

    messages = [{"role": "system", "content": system}]
    messages.extend(_history_messages(history))
    messages.append({"role": "user", "content": "\n\n".join(parts)})
    return messages


def build_support_messages(question, hits=None, severity=None, history=None,
                           language=None, mode="support", state=None,
                           directive=None, memory_context=""):
    language = language or detect_language(question)
    system = ASSESSMENT_PROMPT if mode == "assessment" else SUPPORT_PROMPT
    if mode == "intervention":
        system += INTERVENTION_EXTRA
    elif mode == "assessment_offer" or mode == "assessment_invite":
        system += ASSESSMENT_OFFER_EXTRA
    if language == "ar":
        system += (
            "\nThe user is writing in Arabic: the entire answer must be in Arabic.\n"
        )

    parts = [f"USER MESSAGE\n{question}"]
    if memory_context:
        parts.insert(
            0,
            "PRIOR SESSIONS CONTEXT (background only; do not invent facts or "
            f"assume without checking):\n{memory_context}",
        )

    sev = severity_lines(severity)
    if mode == "assessment":
        if sev:
            parts.insert(0, SEVERITY_BLOCK.format(lines=sev))
    elif sev:
        parts.append(SEVERITY_BLOCK.format(lines=sev))

    if hits:
        parts.insert(0, f"RETRIEVED SOURCES (cite as [n] and name source when used)\n"
                        f"{format_context(hits)}")

    if state is not None:
        block = state.prompt_block() if hasattr(state, "prompt_block") \
            else str(state)
        parts.insert(0, block)

    if directive:
        parts.append(f"THIS TURN'S TASK\n{directive}")

    parts.append("Reply now, following every rule.")
    messages = [{"role": "system", "content": system}]
    messages.extend(_history_messages(history))
    messages.append({"role": "user", "content": "\n\n".join(parts)})
    return messages


class RAGGenerator:
    def __init__(self, client):
        if client is None:
            raise ValueError("RAGGenerator needs an LLM client")
        self.client = client

    def generate(self, question, hits, severity=None, history=None,
                 memory_context=""):
        language = detect_language(question)
        messages = build_messages(
            question, hits, severity, history, language,
            memory_context=memory_context,
        )
        result = self.client.chat(messages)
        return Answer(
            text=strip_invalid_citations(clean_completion(result.text),
                                         len(hits or [])),
            provider=result.provider,
            model=result.model,
            latency_s=result.latency_s,
        )


class SupportGenerator:
    def __init__(self, client):
        if client is None:
            raise ValueError("SupportGenerator needs an LLM client")
        self.client = client

    def generate(self, question, hits=None, severity=None, history=None,
                 mode="support", state=None, directive=None,
                 memory_context=""):
        language = detect_language(question)
        messages = build_support_messages(
            question, hits, severity, history, language, mode=mode,
            state=state, directive=directive, memory_context=memory_context,
        )
        result = self.client.chat(messages)
        return Answer(
            text=strip_invalid_citations(clean_completion(result.text),
                                         len(hits or [])),
            provider=result.provider,
            model=result.model,
            latency_s=result.latency_s,
        )


def build_generator(client=None):
    return RAGGenerator(client) if client is not None else None