"""Intent routing, decided before any retrieval or generation.

The first version sent every message through the same path: retrieve, then
generate from documents. That produced the observed failures — "ازيك" became
"the knowledge base does not cover this", and a message about feeling low
dragged in substance-use and psychosis passages.

Routing is rule-based on purpose: it is deterministic, testable, runs before
retrieval, and crisis detection still wins over everything (it lives in
`safety.screen` and is checked first by the pipeline).
"""

import re
from dataclasses import dataclass, field

from .conversation import fold
from .rag import relevance
from .safety import detect_language


@dataclass
class Intent:
    kind: str                     # greeting|smalltalk|support|knowledge|
                                  # assessment|unclear
    language: str
    topics: set = field(default_factory=set)
    wants_knowledge: bool = False
    subkind: str = ""
    signals: list = field(default_factory=list)
    intent_category: str = ""     # greeting|emotional_disclosure|
                                  # answer_to_previous_question|
                                  # practical_advice_request|explanation_request|
                                  # talk_or_be_heard|exercise_request|
                                  # safety_disclosure|knowledge|assessment|
                                  # smalltalk|unclear


# --------------------------------------------------------------------- patterns
_GREETING_EN = re.compile(
    r"\b(hi|hello|hey|hiya|yo|good (morning|afternoon|evening)|"
    r"how are you|how'?s it going|what'?s up)\b", re.IGNORECASE)
_GREETING_AR = (
    "ازيك", "إزيك", "ايه اخبارك", "إيه أخبارك", "اخبارك", "أخبارك",
    "عامل ايه", "عاملة ايه", "كيف حالك", "كيفك", "مرحبا", "مرحباً",
    "أهلا", "اهلا", "السلام عليكم", "صباح الخير", "مساء الخير", "هاي", "هلا",
)

_THANKS = re.compile(r"\b(thanks|thank you|thx|شكرا|شكراً|متشكر|تسلم)\b", re.IGNORECASE)
_BYE = re.compile(r"\b(bye|goodbye|see you|سلام|مع السلامة|باي|تصبح على خير)\b",
                  re.IGNORECASE)
_ACK = re.compile(r"^(ok|okay|k|sure|fine|got it|i see|تمام|طيب|ماشي|حسنا|أوكي|اوكي)$",
                  re.IGNORECASE)
_LAUGH = re.compile(r"^(هه+|هاها+|هههه+|haha+|hehe+|lol|lmao)+$", re.IGNORECASE)

_QUESTION_EN = re.compile(
    r"(\?|^\s*(what|how|why|when|which|who|does|do|is|are|can|could|should|"
    r"tell me|explain|difference|meaning)\b)", re.IGNORECASE)
_QUESTION_AR = ("؟", "ما ", "ماذا", "إيه", "ايه", "كيف", "إزاي", "ازاي", "ليه",
                "لماذا", "امتى", "هل", "اشرح", "قولي", "عايز أعرف", "عايزة أعرف",
                "الفرق بين", "يعني إيه")

_AFFECT_EN = re.compile(
    r"\b(i|i'm|im|i am|i've|i have|me|my|myself)\b[^.!?]{0,80}\b("
    r"sad|low|down|depressed|depressing|anxious|worried|scared|afraid|lonely|"
    r"alone|empty|numb|hopeless|worthless|guilty|ashamed|angry|irritable|"
    r"overwhelmed|exhausted|tired|drained|burned out|burnt out|stressed|"
    r"panic|panic attack|panic attacks|can'?t sleep|not sleeping|no motivation|"
    r"don'?t enjoy|enjoy nothing|hate myself|struggling|struggle|"
    r"hard time|rough time|bad day|breakdown|crying|feel like|feeling like|"
    r"under pressure|can'?t switch off|can'?t cope|running on empty|"
    r"no energy|grieving|mourning|bereaved|heartbroken|miss (?:him|her|them)|"
    r"lost (?:someone|my|him|her|them)|passed away|died)\b",
    re.IGNORECASE,
)

_BEREAVEMENT_EN = re.compile(
    r"\b(grief|grieving|mourning|bereaved|bereavement|passed away|funeral|"
    r"lost someone|lost a loved one|someone close to me died|"
    r"miss (?:him|her|them) so much|can'?t accept (?:that )?(?:he|she|they) died)\b",
    re.IGNORECASE,
)

# Arabic distress markers, Egyptian and MSA. Kept as distinct phrases so that
# knowledge questions ("ما هو القلق؟") are not caught as emotional support.
_AR_DISTRESS = (
    "مخنوق", "مخنوقة", "مخنوقه", "مكتئب", "مكتئبة", "زهقان", "زهقانة",
    "متدايق", "متدايقة", "متدايقه", "متضايق", "متضايقة", "متضايقه",
    "تعبان", "تعبانة", "مجهد", "مرهق", "مش قادر", "مش قادرة", "مش طايق",
    "مش طايقة", "مش مبسوط", "مش مبسوطة", "قلق شديد", "قلقان", "قلقانة",
    "متوتر", "متوترة", "خايف", "خايفة", "وحيد", "وحيدة", "لوحدي", "فاضي",
    "فاضية", "مفيش فايدة", "مضايق", "مضايقة", "زعلان", "زعلانة", "حزين",
    "حزينة", "بحس", "حاسس", "حاسة", "بكيت", "بعيط", "مش نايم",
    "مش عارف أنام", "مش عارفة أنام", "فقدت الشغف", "مفيش حاجة بتفرحني",
    "تعب نفسي", "مش قادر أكمل", "مش قادرة أكمل", "ضايق", "منهار", "منهارة",
    "أكتر من طاقتي", "اكتر من طاقتي", "أكبر من طاقتي", "اكبر من طاقتي",
    "مش قادر أذاكر", "مش قادرة أذاكر", "مش قادر أشتغل", "مش قادرة أشتغل",
    "موجوع", "مكسور",
    # Bereavement / grief expressions
    "وفاة", "وفاه", "توفي", "توفيت", "توفى", "اتوفي", "اتوفت", "متوفي",
    "متوفية", "مات", "ماتت", "حد عزيز", "شخص عزيز", "رحل", "رحلت",
    "فقدت أمي", "فقدت أبي", "فقدت بابا", "فقدت ماما", "فقدت صديق",
    "فقدت جوزي", "فقدت مراتي", "فقدت أخويا", "فقدت أختي", "فقدان",
    "وحشني", "وحشتني", "واحشني", "واحشتني", "بفتقده", "مفتقده", "مفتقدها",
    "عزاء", "الله يرحمه", "الله يرحمها", "مش قادر أتقبل", "مش قادره اتقبل",
    # MSA phrasings of the same experiences
    "أشعر", "أشعر بأنني", "لست قادر", "لا أستطيع", "أعاني", "لم أعد",
    "بلا معنى", "أصبحت حياتي", "فقدت", "لا أجد", "ثقيل على نفسي",
    # hesitant continuations / emotional difficulty
    "مش عارف", "مش عارفة", "معرفش", "مش متأكد", "مش متأكدة",
    "مش قادر أقول", "مش عارف أقول", "مش عارف أتكلم", "مش عارفة أتكلم",
    "مش قادر أتكلم", "مش قادرة أتكلم", "صعب أتكلم", "مش عارف أحكي",
)
_AR_DISTRESS_FOLDED = tuple(fold(marker) for marker in _AR_DISTRESS)

_EMOTIONAL_DIFFICULTY_AR = (
    "مش عارف اتكلم", "مش عارفه اتكلم", "مش قادر اتكلم", "مش قادره اتكلم",
    "صعب اتكلم", "مش عارف احكي", "مش قادر احكي", "مش قادر اقول",
    "مش عارف اقول", "مش قادر اوصف", "مش عارف اوصف",
)
_EMOTIONAL_DIFFICULTY_EN = re.compile(
    r"\b(can'?t talk|cannot talk|hard to talk|struggling to talk|"
    r"don'?t know what to say|hard to put into words|can'?t explain how i feel)\b",
    re.IGNORECASE,
)

_EXPLANATION_CUES = (
    "أنا عايز أفهم", "عايز أفهم", "عايزة أفهم", "إيه تفسير", "تفسير الأعراض",
    "تفسير حالتي", "تحليل الحالة", "حلل حالتي", "تحليل", "case analysis",
    "إيه اللي بيحصل", "ليه بيحصل", "ما معنى", "ده معناه", "what is happening",
    "what is wrong with me", "what's wrong with me", "explain my condition",
    "explain my symptoms", "explain symptoms", "إيه مالي", "أنا مالي",
    "عايز أفهم أنا مالي", "أفهم اللي بيحصل معايا", "أفهم اللي بيحصل",
    "أنا عندي إيه", "انا عندي ايه", "ايه اللي بيحصلي", "إيه اللي بيحصلي",
    "ليه بحس كده", "why do i feel like this", "why am i feeling",
    "is this depression", "هو ده اكتئاب",
)
_EXPLANATION_CUES_FOLDED = tuple(fold(c) for c in _EXPLANATION_CUES)

_FIRST_STEP_CUES_AR = (
    "أبدأ بإيه", "ابدا بايه", "نبدأ بإيه", "نبدا بايه",
    "أبدأ منين", "ابدا منين", "أبدأ إزاي", "ابدا ازاي",
    "ايه اول خطوه", "إيه أول خطوة", "اول خطوه",
)
_FIRST_STEP_CUES_EN = (
    "where do i start", "where should i start", "what do i start with",
    "how do i start", "what first", "what's the first step", "first step",
)
_HELP_REQUEST_CUES = (
    *_FIRST_STEP_CUES_AR,
    *_FIRST_STEP_CUES_EN,
    "إيه الحل", "ايه الحل", "إيه أعمل", "أعمل إيه", "اعمل ايه", "ايه اعمل",
    "أعمل إيه عشان أتحسن", "اعمل ايه عشان اتحسن", "إزاي أتحسن", "ازاي اتحسن",
    "أساعد نفسي إزاي", "اساعد نفسي ازاي", "أتعامل إزاي", "اتعامل ازاي",
    "أتصرف إزاي", "اتصرف ازاي", "خطوات عملية", "خطوة عملية", "تنصحني بإيه",
    "أتخلص", "أتجنب", "علاج", "طريقة", "نصيحة", "ساعدني", "محتاج مساعدة",
    "محتاج مساعده", "عايز خطوات",
    "what should i do", "what can i do", "what do i do", "how do i deal",
    "how can i cope", "how do i cope", "how can i feel better",
    "how do i get better", "what helps", "what can i try", "practical steps",
    "practical advice", "any advice", "how to", "solution", "help me",
)
_FIRST_STEP_FOLDED = tuple(fold(c) for c in _FIRST_STEP_CUES_AR)
_HELP_REQUEST_CUES_FOLDED = tuple(fold(c) for c in _HELP_REQUEST_CUES)

_EXERCISE_CUES = (
    "تمرين تنفس", "تمارين تنفس", "تمرين استرخاء", "تمرين تأريض", "تمرين",
    "تمارين", "عايز تمرين", "ممكن تمرين", "تقدر تديني تمرين", "تمرين يهديني",
    "breathing exercise", "grounding exercise", "relaxation exercise",
    "mindfulness exercise", "give me an exercise", "specific exercise",
    "an exercise to", "can we do an exercise",
)
_EXERCISE_CUES_FOLDED = tuple(fold(c) for c in _EXERCISE_CUES)

_TALK_CUES = (
    "عايز أتكلم", "عايزة أتكلم", "عايز اتكلم", "محتاج أتكلم", "محتاجة أتكلم",
    "محتاج أفضفض", "عايز أفضفض", "عايز أحكي", "عايزة أحكي", "ممكن تسمعني",
    "محتاج حد يسمعني", "بس عايز أتكلم", "مش عايز حلول", "مش عايز نصيحة",
    "just want to talk", "need to talk", "want to talk", "someone to listen",
    "just listen", "need to vent", "just need to be heard", "can i just talk",
    "don't want advice", "not looking for advice",
)
_TALK_CUES_FOLDED = tuple(fold(c) for c in _TALK_CUES)

_ASSESSMENT = re.compile(
    r"\b(dass|questionnaire score|my score|my results|score my|"
    r"calculate my|compute my)\b", re.IGNORECASE)
_ASSESSMENT_AR = ("درجاتي", "نتيجة الاختبار", "نتيجة الاستبيان", "احسب درجاتي",
                  "حلل الاستبيان", "قيم الاستبيان", "قيّم الاستبيان")

_MASH = ("asdf", "sdfg", "dfgh", "qwer", "wert", "zxcv", "xcvb", "hjkl",
         "1234", "qwerty", "asdfgh")

_DURATION_ANSWER_TOKENS = (
    "يوم", "يومين", "ايام", "اسبوع", "اسبوعين", "اسابيع", "شهر", "شهرين",
    "شهور", "سنه", "سنتين", "سنين", "بقالي", "من ساعه", "منذ", "فتره",
)
_DURATION_ANSWER_EN = re.compile(
    r"\b(days?|weeks?|months?|years?|since|ago|lately|recently|a while)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------- helpers
def _looks_like_noise(text):
    core = re.sub(r"[\W_]+", "", text, flags=re.UNICODE)
    if not core:
        return True
    if len(core) < 2:
        return True
    # A short run of one or two distinct letters: "ببب", "aaaaaa". Length 2 is
    # excluded so real words like "hi" are not swallowed here.
    if 3 <= len(core) <= 8 and len(set(core)) <= 2:
        return True
    lowered = core.lower()
    if len(lowered) <= 12 and any(m in lowered for m in _MASH):
        return True                      # keyboard mash
    return False


def _is_greeting(text):
    if _GREETING_AR and any(g in text for g in _GREETING_AR):
        return len(text.split()) <= 8
    if _GREETING_EN.search(text):
        return len(text.split()) <= 8
    return False


_KNOWLEDGE_REQUEST_CUES = (
    # An explicit request to understand something is a question even mid
    # conversation: "عايز اعرف يعني ايه اكتئاب" must reach retrieval, not a
    # follow-up question about the person's day.
    "يعني ايه", "يعني إيه", "يعنى ايه", "يعنى إيه", "ايه معنى", "إيه معنى",
    "معنى كلمة", "الفرق بين", "اشرح لي", "اشرحلي", "اشرح", "عايز اعرف",
    "عايزة اعرف", "عاوز اعرف", "عاوزة اعرف", "ممكن تعرفني", "عرفني",
    "ما هو", "ما هي", "ماذا يعني", "what is", "what are", "what does",
    "explain", "tell me about", "difference between", "meaning of",
)


def asks_question(text):
    """True for an actual question, not for "I can't finish my tasks".

    A bare "can" inside a statement used to turn a disclosure into a
    knowledge query; the English pattern now requires a question mark or an
    interrogative at the start of the message. Arabic questions are detected
    by an explicit question mark or an interrogative at the very start of the
    message, so "كل ما أقترب" is not mistaken for "ما ...؟".
    """
    if "?" in (text or "") or "؟" in (text or ""):
        return True
    if _QUESTION_EN.search(text or ""):
        # Require the English interrogative to be at the start of the message.
        stripped = (text or "").lstrip().lower()
        if any(stripped.startswith(q) for q in (
            "what", "how", "why", "when", "which", "who", "does", "do", "is",
            "are", "can", "could", "should", "tell me", "explain", "difference",
            "meaning",
        )):
            return True
    lowered = (text or "").lower()
    folded = fold(text or "")
    if any(cue in lowered or cue in folded for cue in _KNOWLEDGE_REQUEST_CUES):
        return True
    words = (text or "").split()
    if not words:
        return False
    first = words[0]
    return first in {"ما", "ماذا", "إيه", "ايه", "كيف", "إزاي", "ازاي", "ليه",
                     "لماذا", "امتى", "هل", "اشرح", "قولي"}


def _asks_question(text):
    return asks_question(text)


def _wants_knowledge(text, topics):
    if not topics:
        return False
    return _asks_question(text) or len(text.split()) >= 4


def _is_context_answer(text, folded, state):
    """Detect whether this message answers an open assistant question in context."""
    if state is None:
        return False
    if getattr(state, "turn", 0) < 1:
        return False
    if getattr(state, "stage", "greeting") not in (
        "disclosure", "exploring", "assessing", "intervention", "follow_up"
    ):
        return False
    has_asked = bool(getattr(state, "asked", None)) or bool(getattr(state, "previous_questions", None))
    if not has_asked:
        return False
    words = set(re.findall(r"[\w\u0600-\u06FF']+", folded))
    if any(tok in words for tok in _DURATION_ANSWER_TOKENS):
        return True
    if _DURATION_ANSWER_EN.search(text or ""):
        return True
    if len(words) <= 10 and any(w in words for w in (
        "لا", "ايوه", "نعم", "اه", "yes", "no", "sometimes", "always",
        "ساعات", "دايما", "كل", "بقيت", "مفيش", "في", "عندي",
    )):
        return True
    return False


def route(message, responses_provided=False, state=None, verdict=None):
    text = (message or "").strip()
    language = detect_language(text)
    topics = relevance.detect_topics(text)
    signals = []

    if verdict is not None and getattr(verdict, "level", "ok") == "crisis":
        return Intent(
            "crisis", language, topics,
            subkind="safety_disclosure",
            signals=["safety_disclosure", "crisis"],
            intent_category="safety_disclosure",
        )

    # --- small talk (very short and unambiguous) --------------------------
    if len(text.split()) <= 6:
        if _THANKS.search(text):
            return Intent("smalltalk", language, topics, subkind="thanks",
                          signals=["thanks"], intent_category="smalltalk")
        if _BYE.search(text):
            return Intent("smalltalk", language, topics, subkind="bye",
                          signals=["bye"], intent_category="smalltalk")
        if _ACK.match(text):
            return Intent("smalltalk", language, topics, subkind="ack",
                          signals=["ack"], intent_category="smalltalk")
    if _LAUGH.match(text):
        return Intent("smalltalk", language, topics, subkind="laugh",
                      signals=["laugh"], intent_category="smalltalk")

    # --- nothing interpretable -------------------------------------------
    if _looks_like_noise(text):
        return Intent("unclear", language, topics, signals=["noise"],
                      intent_category="unclear")

    # --- explicit assessment request, or answers supplied -----------------
    if responses_provided or _ASSESSMENT.search(text) or any(
            p in text for p in _ASSESSMENT_AR):
        return Intent("assessment", language, topics,
                      wants_knowledge=bool(topics), signals=["assessment"],
                      intent_category="assessment")

    folded = fold(text)
    lowered = text.lower()
    knowledge = _wants_knowledge(text, topics)
    bereavement = bool(_BEREAVEMENT_EN.search(text))
    emotional_difficulty = (
        any(cue in folded for cue in _EMOTIONAL_DIFFICULTY_AR)
        or bool(_EMOTIONAL_DIFFICULTY_EN.search(text))
    )
    support = (
        bool(_AFFECT_EN.search(text))
        or bereavement
        or emotional_difficulty
        or any(marker in folded for marker in _AR_DISTRESS_FOLDED)
    )
    greeting = _is_greeting(text)

    explanation_request = any(cue in folded for cue in _EXPLANATION_CUES_FOLDED)
    exercise_request = any(cue in folded for cue in _EXERCISE_CUES_FOLDED)
    talk_request = any(cue in folded for cue in _TALK_CUES_FOLDED)
    first_step_request = (
        any(cue in folded for cue in _FIRST_STEP_FOLDED)
        or any(cue in lowered for cue in _FIRST_STEP_CUES_EN)
    )
    help_request = any(cue in folded for cue in _HELP_REQUEST_CUES_FOLDED)

    if talk_request and not help_request and not exercise_request:
        return Intent(
            "support", language, topics,
            wants_knowledge=False,
            subkind="talk_or_be_heard",
            signals=["talk_or_be_heard"],
            intent_category="talk_or_be_heard",
        )

    if exercise_request:
        return Intent(
            "support", language, topics,
            wants_knowledge=False,
            subkind="exercise_request",
            signals=["exercise_request", "help_request"],
            intent_category="exercise_request",
        )

    if explanation_request and not first_step_request:
        signals_list = ["explanation_request"]
        if help_request:
            signals_list.append("help_request")
        return Intent(
            "support", language, topics,
            wants_knowledge=False,
            subkind="explanation_request",
            signals=signals_list,
            intent_category="explanation_request",
        )

    if help_request:
        signals_list = ["help_request", "practical_advice"]
        if first_step_request:
            signals_list.append("actionable_first_step")
        if explanation_request:
            signals_list.append("explanation_request")
        return Intent(
            "support", language, topics,
            wants_knowledge=False,
            subkind="practical_advice_request",
            signals=signals_list,
            intent_category="practical_advice_request",
        )

    # A question with no detected topic still goes to the knowledge path: it
    # gets a plain "my sources do not cover this", not a vague clarification.
    asks = _asks_question(text)

    if verdict is not None and getattr(verdict, "level", "ok") == "risk_topic" and support:
        signals.append("safety_disclosure")

    if support:
        signals.append("affect")
        if bereavement:
            signals.append("bereavement")
        if emotional_difficulty:
            signals.append("emotional_difficulty")
        is_answer = _is_context_answer(text, folded, state)
        if is_answer:
            signals.append("answer_to_question")
        subkind = (
            "safety_disclosure" if "safety_disclosure" in signals
            else "answer_to_previous_question" if (is_answer and not asks and len(text.split()) <= 10)
            else "emotional_disclosure"
        )
        # Retrieval is optional for support: only when they also ask something.
        return Intent(
            "support", language, topics,
            wants_knowledge=asks,
            subkind=subkind,
            signals=signals,
            intent_category=subkind,
        )
    if greeting and not knowledge:
        return Intent("greeting", language, topics, subkind="greeting",
                      signals=["greeting"], intent_category="greeting")
    if greeting and knowledge:
        signals.append("greeting+question")
    if _is_context_answer(text, folded, state) and not asks:
        return Intent(
            "support", language, topics,
            wants_knowledge=False,
            subkind="answer_to_previous_question",
            signals=["answer_to_question", "continuation"],
            intent_category="answer_to_previous_question",
        )
    if knowledge or asks or topics:
        return Intent("knowledge", language, topics,
                      wants_knowledge=True, signals=signals + ["topic"],
                      intent_category="knowledge")

    return Intent("unclear", language, topics, signals=["no_match"],
                  intent_category="unclear")
