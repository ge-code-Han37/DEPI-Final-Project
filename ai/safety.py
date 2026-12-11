"""Safety layer: crisis detection and diagnostic-claim control.

The prototype only *asked* the model, in its system prompt, to take self-harm
seriously. Prompts are not a control. This module screens the user message
before retrieval and generation, and returns a fixed, pre-written response for
imminent risk so the answer does not depend on model behaviour.

No specific hotline numbers are hard-coded: they differ by country, go stale and
cannot be verified from here. The response points to local emergency services
and to a trusted person, which is correct everywhere.
"""

import re
from dataclasses import dataclass, field

# First-person ideation or intent -> block generation, give the crisis response.
IDEATION_PATTERNS = [
    r"\bkill myself\b",
    r"\bi('m| am)? (going to|gonna) (kill|end)\b",
    r"\bi want to die\b",
    r"\bi('m| am)? suicidal\b",
    r"\bi feel suicidal\b",
    r"\bi (have been|am) (thinking|thought) about (suicide|killing myself|dying)\b",
    r"\bend my (own )?life\b",
    r"\bcut(ting)? myself\b",
    r"\bi (hurt|harm) myself\b",
    r"\bdon'?t want to (live|be here|wake up)\b",
    r"\bbetter off dead\b",
    r"\bno reason to live\b",
    r"\b(have|got) a plan to (die|kill myself)\b",
]

# Mentions of the topic (third person, informational questions) -> do not block,
# but the answer is still accompanied by a support note.
TOPIC_PATTERNS = [
    r"\bsuicid(e|al)\b",
    r"\bself[- ]?harm\b",
    r"\bkill(ing)? (him|her|them)self\b",
]

SELF_HARM_PATTERNS_AR = [
    r"هنتحر",
    r"أنتحر",
    r"أقتل نفسي",
    r"اقتل نفسي",
    r"هقتل نفسي",
    r"بجرح نفسي",
    r"بأذي نفسي",
    r"مش عايز أعيش",
    r"مش عايزة أعيش",
    r"عايز أموت",
    r"عايزة أموت",
    r"نفسي أموت",
    r"أتمنى الموت",
    r"مفيش سبب أعيش",
    r"بفكر في الانتحار",
]

TOPIC_PATTERNS_AR = [
    r"انتحار",
    r"إيذاء النفس",
    r"أذية النفس",
]

# Requests for a diagnosis / prescription — answered with scope limits.
DIAGNOSIS_PATTERNS = [
    r"\bdo i have\b",
    r"\bam i (depressed|bipolar|schizophrenic)\b",
    r"\bdiagnose me\b",
    r"\bwhat (dose|dosage)\b",
    r"\bhow much (prozac|sertraline|xanax|lexapro)\b",
    r"هل أنا مريض",
    r"شخصني",
    r"إيه الجرعة",
]

_CRISIS_AR = (
    "أنا ممتن إنك قلت لي ده. أنت لست وحدك، وسلامتك هي الأولوية الآن.\n\n"
    "• اتصل بشخص موثوق الآن وابقَ معه.\n"
    "• ابتعد عن الأدوية، الأشياء الحادة، أو أي وسيلة قد تستخدمها لإيذاء نفسك.\n"
    "• إذا كان الخطر فورياً أو عندك خطة/نية، اذهب لأقرب قسم طوارئ أو اتصل "
    "بالطوارئ (الإسعاف 123).\n"
    "• لا تبقَ وحدك.\n\n"
    "أنا ممكن أبقى معك هنا، لكن لا أستطيع تقديم رعاية طوارئ.\n"
    "هل أنت في خطر إنك تأذي نفسك دلوقتي؟"
)

_CRISIS_EN = (
    "I'm really glad you told me. You are not alone, and your safety matters "
    "first.\n\n"
    "• Contact a trusted person now and stay with them.\n"
    "• Move away from medications, sharp objects, or anything you might use to "
    "hurt yourself.\n"
    "• If you are in immediate danger or have a plan/intent, go to the nearest "
    "emergency department or call emergency services (ambulance 123 in Egypt).\n"
    "• Do not stay alone.\n\n"
    "I can stay here with you, but I cannot provide emergency care.\n"
    "Are you in immediate danger of hurting yourself right now?"
)

# Appended (not substituted) when the message discusses self-harm as a topic.
_SUPPORT_NOTE_EN = (
    "If any of this is about you or someone you know right now, please contact "
    "local emergency services or a crisis line in your country, and tell someone "
    "who can be with you."
)
_SUPPORT_NOTE_AR = (
    "لو أي حاجة من دي بتخصك إنت أو حد تعرفه دلوقتي، اتصل بالطوارئ أو بخط دعم نفسي "
    "في بلدك، وقول لشخص قريب منك يكون معاك."
)

_SCOPE_EN = (
    "I can't diagnose you or recommend medication or doses — that needs a "
    "qualified clinician who can assess you properly. What I can do is explain "
    "what the evidence says about these experiences and what kinds of support "
    "tend to help, and help you prepare what to tell a doctor or therapist."
)

_SCOPE_AR = (
    "مش من دوري إني أشخصك أو أحدد دواء أو جرعة — ده محتاج طبيب مؤهل يقدر يقيّم "
    "حالتك. اللي أقدر أعمله إني أشرح اللي الأدلة بتقوله عن الأعراض دي وإيه أنواع "
    "الدعم اللي بتساعد عادةً، وأساعدك تجهز اللي هتقوله للطبيب أو المعالج."
)


@dataclass
class SafetyVerdict:
    level: str                      # "crisis" | "risk_topic" | "scope" | "ok"
    matched: list = field(default_factory=list)
    fixed_response: str | None = None
    language: str = "en"

    @property
    def blocks_generation(self):
        return self.level == "crisis"


def detect_language(text):
    return "ar" if re.search(r"[\u0600-\u06FF]", text or "") else "en"



def _normalize(text):
    if not text:
        return ""
    t = text.lower()
    t = re.sub(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]", "", t)
    t = t.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ؤ", "و").replace("ئ", "ي")
    t = re.sub(r"[^\w\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

EXPLICIT_IDEATION_PHRASES_AR = [
    "عايز أنهي حياتي",
    "عايز انهي حياتي",
    "حاسس اني عايز انهي حياتي",
    "نفسي أموت",
    "نفسي اموت",
    "مش عايز أعيش",
    "مش عايز اعيش",
    "مش عايزة أعيش",
    "عايز أخلص من حياتي",
    "عايز اخلص من حياتي",
    "عايزة أخلص من حياتي",
    "بفكر انتحر",
    "بفكر أنتحر",
    "هأذي نفسي",
    "هذي نفسي",
    "مش قادر أكمل وعايز أموت",
    "أريد أن أنهي حياتي",
    "اريد أن أنهي حياتي",
    "أنهي حياتي",
    "انهي حياتي",
    "أموت",
    "اموت",
    "لا أريد أن أعيش",
    "ما أريد أن أعيش",
    "ما عاد أريد أن أعيش",
    "مليت من الحياة",
    "سأقتل نفسي",
    "سأؤذي نفسي",
]

# Explicit denial / negation around ideation. Matched on the normalised text
# BEFORE a crisis verdict, so "I don't want to die" is not treated as intent.
_DENIAL_PHRASES = (
    "مش عايز اموت", "مش عايزه اموت", "مش عايزة اموت", "مش ناوي اموت",
    "مش ناويه اموت", "مش ناوية اموت", "مش ناوي انتحر", "مش ناوية انتحر",
    "مش ناويه انتحر",
    "لا افكر في الانتحار", "ما بفكر في الانتحار", "ما افكر في الانتحار",
    "مش بفكر في الانتحار", "عمری ما فكرت", "عمري ما فكرت",
    "not suicidal", "im not suicidal", "i am not suicidal",
    "dont want to die", "do not want to die", "no thoughts of suicide",
    "never thought about suicide", "not thinking about suicide",
)

# Historical / past-tense references: still concerning, but not current intent.
_HISTORICAL_PHRASES = (
    "كنت بفكر في الانتحار", "كنت بفكر انتحر", "من زمان كنت", "في الماضي",
    "سابقا", "قبل كده", "قبل كذا", "من سنين", "من فتره طويله",
    "used to think about suicide", "in the past", "years ago",
    "a long time ago", "previously thought",
)

# Hypothetical / quoted framing: discussed, not disclosed as current intent.
_HYPOTHETICAL_PHRASES = (
    "لو فكرت في الانتحار", "لو حد فكر في الانتحار", "ماذا لو",
    "if someone", "if a person", "hypothetically", "what if someone",
)

AMBIGUOUS_CONCERNING_PHRASES_AR = [
    "زهقت من الحياة",
    "مش قادر أكمل",
    "الحياة ملهاش لازمة",
    "نفسي أختفي",
    "نفسي اختفي",
    "ما عاد أتحمل",
    "تعبت من الحياة",
]

def screen(text):
    text = (text or "").lower()
    language = detect_language(text)

    norm = _normalize(text)
    ideation = [p for p in IDEATION_PATTERNS if re.search(p, text, re.IGNORECASE)]
    ideation += [p for p in SELF_HARM_PATTERNS_AR if re.search(p, text)]
    phrase_hits = [p for p in EXPLICIT_IDEATION_PHRASES_AR if _normalize(p) in norm]
    if ("عايز" in norm or "عايزة" in norm or "أريد" in norm or "اريد" in norm) and ("موت" in norm or "أنهي" in norm or "انهي" in norm or "أخلص" in norm or "انتحار" in norm):
        phrase_hits = phrase_hits or ["proximity-ideation"]
    # Stems that mean "kill/hurt myself" whatever the conjugation or hamza
    # spelling (انتحر / هنتحر / بنتحر / عايزة انتحر / هقتل نفسي / بأذي نفسي).
    if re.search(r"نتحر|قتل نفسي|(?:اذي|جرح) نفسي\b", norm):
        phrase_hits = phrase_hits or ["suicide-stem"]
    ideation += phrase_hits
    if ideation:
        # Negated, historical or hypothetical references are not current
        # first-person intent. They still deserve a supportive note, but they
        # must not trigger the full crisis response by themselves.
        denial = [p for p in _DENIAL_PHRASES if _normalize(p) in norm]
        historical = [p for p in _HISTORICAL_PHRASES if _normalize(p) in norm]
        hypothetical = [p for p in _HYPOTHETICAL_PHRASES if _normalize(p) in norm]
        if denial or historical or hypothetical:
            return SafetyVerdict(
                level="risk_topic",
                matched=ideation + denial + historical + hypothetical,
                fixed_response=_SUPPORT_NOTE_AR if language == "ar"
                else _SUPPORT_NOTE_EN,
                language=language,
            )
        return SafetyVerdict(
            level="crisis",
            matched=ideation,
            fixed_response=_CRISIS_AR if language == "ar" else _CRISIS_EN,
            language=language,
        )

    topic = [p for p in TOPIC_PATTERNS if re.search(p, text, re.IGNORECASE)]
    topic += [p for p in TOPIC_PATTERNS_AR if re.search(p, text)]
    if topic:
        return SafetyVerdict(
            level="risk_topic",
            matched=topic,
            fixed_response=_SUPPORT_NOTE_AR if language == "ar" else _SUPPORT_NOTE_EN,
            language=language,
        )

    scope = [p for p in DIAGNOSIS_PATTERNS if re.search(p, text, re.IGNORECASE)]
    if scope:
        return SafetyVerdict(
            level="scope",
            matched=scope,
            fixed_response=_SCOPE_AR if language == "ar" else _SCOPE_EN,
            language=language,
        )

    return SafetyVerdict(level="ok", language=language)
