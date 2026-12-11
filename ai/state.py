"""Structured conversation state for SANO.

The pipeline used to treat every message independently: route it, answer it,
forget it. That is enough for a question-answering bot and not enough for a
support conversation, where the next useful question depends on what is still
unknown and on what was already suggested.

This module keeps one ``ConversationState`` per conversation:

    turn 1  "بقالي شهرين مش قادر أنام ومش طالع من البيت"
            -> concern, duration=months, symptoms={sleep, withdrawal},
               functional_impact=reported, domain=depression

    turn 2  "ومفيش حاجة بتحمسني"
            -> symptoms += {anhedonia}; next question: appetite?

It only records what the user actually said. Every field starts as
``None`` / ``"not_assessed"``, and nothing is inferred from a single message as
a diagnosis — ``domain`` is a *preliminary* routing hint for retrieval, never
shown to the user as a condition.

Two decisions are made from the state:

  * ``next_question`` — the single missing dimension most worth asking next,
    ordered by the suspected domain (one question, never a questionnaire);
  * ``plan_action`` — what this turn should do: keep exploring, offer the
    optional validated questionnaire, retrieve and guide an intervention, or
    follow up on the previous one.

The safety layer still runs first and still wins: ``stage="crisis"`` bypasses
all of this.
"""

import re
from dataclasses import dataclass, field

from .conversation import QUESTIONS, detect_register, fold
from .safety import detect_language, AMBIGUOUS_CONCERNING_PHRASES_AR

STAGES = (
    "greeting", "info", "disclosure", "exploring", "assessing",
    "assessment_done", "intervention", "follow_up", "referral", "crisis",
)

DOMAINS = ("depression", "anxiety", "stress", "grief", "mixed", "unclear")


# --------------------------------------------------------------------- cues
# All matched against folded text (hamza/ة/ى normalised, diacritics removed).
_SYMPTOM_CUES = {
    "low_mood": ("مخنوق", "مخنوقه", "مضايق", "مضايقه", "متدايق", "متدايقه",
                 "متضايق", "متضايقه", "زعلان", "زعلانه", "حزين", "حزينه",
                 "منهار", "منهاره", "مكتئب", "مكتئبه", "فاضي", "فاضيه",
                 "بلا معني", "مش مبسوط", "مش مبسوطه", "مش كويس", "تعبان نفسيا",
                 "مش عارف", "موجوع", "مكسور", "بعيط", "دموعي",
                 "low", "sad", "down", "empty", "numb", "hopeless", "miserable",
                 "depressed", "heartbroken"),
    "anhedonia": ("مبقتش بستمتع", "مش بستمتع", "مفيش حاجه بتفرحني",
                  "مفيش حاجه بتحمسني", "فقدت الشغف",
                  "مبقيتش بحب حاجه", "مش بحب حاجه", "مبقاش يستمتع",
                  "don't enjoy", "dont enjoy", "lost interest",
                  "no interest", "nothing feels good"),
    "sleep": ("مش نايم", "مش عارف انام", "مش عارفه انام", "مش قادر انام",
              "مش قادره انام", "مش بنام", "بصحى بالليل",
              "بصحى كل شويه", "بنام متاخر", "السهر", "نومي", "can't sleep",
              "cant sleep", "insomnia", "not sleeping", "wake up at night",
              "awake at night"),
    "appetite": ("مش باكل", "مش بكل", "مفيش نفس للاكل", "باكل كتير", "بشراهه",
                 "نفسي مسدوده", "can't eat", "cant eat", "no appetite",
                 "eating too much", "overeating", "lost my appetite"),
    "energy": ("مش طايق", "مفيش طاقه", "مرهق", "مجهد", "مش قادر اقوم",
               "مش قادر اتحرك", "تعبان", "exhausted", "drained", "no energy",
               "so tired", "burned out", "burnt out"),
    "concentration": ("مش قادر اركز", "مش عارف اركز", "مش مركز", "بنسي",
                      "التركيز", "can't focus", "cant focus", "can't concentrate",
                      "brain fog", "forgetful"),
    "withdrawal": ("لوحدي", "وحيد", "بعزل نفسي", "بعتزل", "مش عايز اشوف حد",
                   "بعيد عن الناس", "بعد عن المواقف", "بتجنب", "بتجنبه",
                   "مش قادر اخرج", "مبخرجش",
                   "مش عايزه اشوف حد", "lonely",
                   "alone", "isolating", "avoiding people", "no one to talk"),
    "self_criticism": ("فاشل", "مش كفايه", "بكره نفسي", "مليش لازمه", "مش نافع",
                       "عيب فيا", "failure", "worthless", "hate myself",
                       "not good enough", "خوف من الفشل", "أخاف من الفشل",
                       "أخاف أن أفشل", "fear of failure", "afraid of failing"),
    "avoidance": ("بتجنب", "بتجنبه", "بعد عن المواقف", "اتجنب", "مش بروح",
                  "بطلت اروح", "avoid", "avoiding", "stay away from",
                  "stopped going out"),
    "physical": ("قلبي بيدق", "قلب يدق", "قلبي بيسرع", "قلب يسرع", "برتجف",
                 "ضربات قلب", "ضربات قلبي", "نبض", "تسارع", "ضيق تنفس", "ضيق نفس",
                 "رعشة", "رعشه", "رعدة", "tremor", "shaking", "palpitations",
                 "high heart rate", "heart pounding",
                 "أرتجف", "يرتجف", "بعرق", "مش قادر اتنفس", "ضيق نفس",
                 "صداع", "معدتي", "دوخه", "heart racing", "palpitations",
                 "shaking", "short of breath", "headache", "stomach", "dizzy"),
    "worry": ("قلق", "بقلق", "قلقي", "قلق شديد", "قلقان", "قلقانه", "متوتر", "متوتره", "خايف", "خايفه",
              "توتر", "توتر شديد", "توتر اوفر", "توتر مؤخرا", "overwhelmed", "overstressed",
              "مرعوب", "مش مرتاح", "خوف", "رعب", "مش قادر ابطل تفكير",
              "overthinking", "anxious", "worried", "scared", "panic",
              "racing thoughts", "on edge"),
    "irritability": ("عصبي", "بعصب", "بعصبي", "متضايق من كل حاجه", "بتعصب",
                     "مش متحمل حد", "irritable", "snapping", "snap at",
                     "angry", "short fuse"),
    "work_pressure": ("الشغل", "شغلي", "الامتحانات", "الدراسه", "الجامعه",
                      "المذاكره", "ضغط", "المدير", "deadline", "deadlines",
                      "exams", "my boss", "workload", "university", "study",
                      "presentation", "presentations", "عرض", "تقديم", "مشروع",
                      "project", "evaluation", "تقييم", "مناقشة", "project discussion",
                      "defense", "viva"),
}

_TRIGGER_CUES = {
    "work or study": ("الشغل", "شغلي", "الامتحانات", "الدراسه", "الجامعه",
                      "المذاكره", "المدير", "work", "job", "exam", "study",
                      "university", "deadline", "deadlines", "presentation",
                      "presentations", "عرض", "تقديم", "مشروع", "project",
                      "evaluation", "تقييم", "موعد", "due date", "مناقشة",
                      "project discussion", "defense", "viva"),
    "relationship": ("مراتي", "جوزي", "خطيبتي", "خطيبي", "صحابي", "اهلي",
                     "بابا", "ماما", "سابني", "انفصلت", "بيننا", "partner",
                     "boyfriend", "girlfriend", "husband", "wife", "breakup",
                     "my family", "my friend"),
    "loss": ("مات", "ماتت", "ماته", "وفاه", "وفاة", "فقدان", "رحل", "رحلت",
             "رحل من الدنيا", "مشي من الدنيا", "توفي", "توفيت", "توفى",
             "اتوفي", "اتوفت", "متوفي", "متوفيه",
             "عزاء", "عزى", "عزا", "قبر", "دفن", "حالة وفاة",
             "من ساعة وفاة", "حد عزيز عليا مات", "الله يرحمه", "الله يرحمها",
             "مش قادر اتقبل انه مات", "مش قادره اتقبل",
             "وحشني", "وحشتني", "واحشني", "واحشتني",
             "بفتقده", "مفتقده", "مفتقدها",
             "وفاة لحد", "وفاة شخص", "وفاة عزيز", "وفاة حبيب", "وفاة صديق",
             "فقدت لحد", "فقدت شخص", "فقدت عزيز", "فقدت حبيبي", "فقدت صديقي",
             "فقدت أمي", "فقدت أبي", "فقدت بابا", "فقدت ماما",
             "فقدت جوزي", "فقدت مراتي", "فقدت أخويا", "فقدت أختي",
             "died", "passed away", "funeral", "lost someone", "lost a loved one",
             "someone close to me died", "lost him", "lost her", "lost them",
             "bereavement", "bereaved", "grief", "grieving", "mourning",
             "death of", "miss him", "miss her", "miss them", "missing someone"),
    "health": ("مرض", "التشخيص", "المستشفي", "عمليه", "illness", "diagnosis",
               "hospital", "surgery"),
    "money": ("فلوس", "مصاريف", "الايجار", "مديون", "money", "rent", "debts",
              "bills"),
}

_NON_BEREAVEMENT_LOSS_CUES = (
    "فقدت الشغف", "فقدان الشغف", "فقدت الشهيه", "فقدان الشهيه",
    "فقدت الامل", "فقدان الامل", "فقدت التركيز", "فقدان التركيز",
    "فقدت شغلي", "فقدان الشغل", "lost interest", "lost my appetite",
    "lost appetite", "lost my job", "lost focus", "lost motivation",
)

_BEREAVEMENT_RELATIONSHIPS = (
    ("father", ("والدي", "ابويا", "ابي", "بابا", "my father", "my dad")),
    ("mother", ("والدتي", "امي", "ماما", "my mother", "my mom", "my mum")),
    ("brother", ("اخويا", "اخي", "my brother")),
    ("sister", ("اختي", "my sister")),
    ("husband", ("جوزي", "زوجي", "my husband")),
    ("wife", ("مراتي", "زوجتي", "my wife")),
    ("partner", ("خطيبي", "خطيبتي", "شريكي", "شريكتي", "my partner", "my fiance", "fiancée", "fiance")),
    ("child", ("ابني", "بنتي", "ولدي", "my son", "my daughter", "my child")),
    ("grandparent", ("جدي", "جدتي", "تيتا", "سيدي", "my grandfather", "my grandmother", "my grandpa", "my grandma")),
    ("friend", ("صديقي", "صديقتي", "صاحبي", "صاحبتي", "my friend", "my best friend")),
    ("relative", ("قريبي", "قريبتي", "عمي", "خالي", "عمتي", "خالتي", "ابن عمي", "my uncle", "my aunt", "my cousin", "a relative")),
)

_FUNCTIONAL_CUES = (
    "مش قادر اروح", "مش قادره اروح", "مش قادر اشتغل", "مش قادره اشتغل",
    "مش قادر اذاكر", "مش قادره اذاكر", "مش بذاكر", "بغيبت", "معطل",
    "مش قادر اعمل واجباتي", "مش قادر اخرج", "مبخرجش", "مش قادره اخرج",
    "النهار بيعدي صعب", "can't go to work", "cant go to work",
    "can't function", "cant function", "missing work", "missing class",
    "stopped going", "can't leave the house", "cant leave the house",
    "مش قادر اقوم", "مش قادره اقوم", "مش قادر أقوم", "مش قادره أقوم",
    "مش قادر اقوم من الفراش", "مش قادره اقوم من الفراش",
    "مش قادر أقوم من الفراش", "مش قادره أقوم من الفراش",
    "مش قادر اقوم من النوم", "مش قادره اقوم من النوم",
    "مش قادر أقوم من النوم", "مش قادره أقوم من النوم",
    "basic tasks", "daily tasks", "usual activities", "stopped activities",
    "staying home", "stay home", "بقيت في البيت", "بقيت بالبيت",
    "withdrawing", "stopped usual", "can't get out of bed", "cant get out of bed",
    "unable to get out of bed", "difficulty getting out of bed",
    "can't do basic tasks", "cant do basic tasks",
)


_SEVERE_FUNCTIONAL_CUES = (
    "مبنزلش من البيت", "مبنزل من البيت", "بقيت في البيت", "بقيت بالبيت", "بقي في البيت", "بقي بالبيت",
    "ما أخرج", "ما أخرج من البيت", "لا أخرج", "ما أذهب للعمل",
    "ما أذهب إلى العمل", "stopped going", "staying home", "stayed home",
    "withdrawing", "withdrawn", "لا أدرس", "ما أدرس",
    "مش قادر اقوم", "مش قادره اقوم", "مش قادر أقوم", "مش قادره أقوم",
    "مش قادر اقوم من الفراش", "مش قادره اقوم من الفراش",
    "مش قادر أقوم من الفراش", "مش قادره أقوم من الفراش",
    "مش قادر اقوم من النوم", "مش قادره اقوم من النوم",
    "مش قادر أقوم من النوم", "مش قادره أقوم من النوم",
    "can't get out of bed", "cant get out of bed",
    "unable to get out of bed", "can't do basic tasks", "cant do basic tasks",
    "can't perform basic", "cant perform basic", "cannot perform basic",
    "not eating", "not drinking", "can't eat", "can't drink",
    "unable to eat", "unable to drink",
)


_FREQUENCY_CUES = {
    "daily": ("كل يوم", "طول اليوم", "كل ساعه", "على طول", "every day",
              "all day", "constantly", "all the time"),
    "most days": ("دايما", "دائما", "اغلب الوقت", "معظم الوقت", "most days",
                  "most of the time", "nearly every day"),
    "episodic": ("بترجع", "بتيجي وتروح", "ساعات", "مرات", "مش دايما",
                 "comes and goes", "on and off", "sometimes", "episodes"),
}

_INTENSITY_CUES = {
    "severe": ("شديد", "شديده", "فظيع", "مش متحمل", "مش قادر اكمل",
               "severe", "unbearable", "can't cope", "cant cope"),
    "moderate": ("متوسط", "مقبول", "moderate", "manageable"),
    "mild": ("خفيف", "بسيط", "mild", "a little"),
}

_UNIT_WORDS = (
    ("يومين", "days"), ("اسبوعين", "weeks"), ("شهرين", "months"),
    ("سنتين", "years"), ("يوم", "days"), ("ايام", "days"),
    ("اسبوع", "weeks"), ("اسابيع", "weeks"), ("شهر", "months"),
    ("شهور", "months"), ("سنه", "years"), ("سنين", "years"),
)
_UNIT_EN = re.compile(
    r"for\s+(?:a\s+few|several|a\s+couple\s+of|\d+|two|three|four|five|six|"
    r"seven|eight|nine|ten)?\s*(days?|weeks?|months?|years?)",
    re.IGNORECASE,
)
_DURATION_MARKERS = ("بقالي", "بقالى", "من ", "منذ", "لسه", "خلال")
_VAGUE_DURATION = ("بقالي فتره", "من فتره", "فتره", "لاحق", "a while",
                   "lately", "recently")

_FEEDBACK_TRIED = ("جربت", "جربتها", "عملت", "عملتها", "حاولت", "tried",
                   "did it", "did the", "been doing")
_FEEDBACK_BETTER = ("حسنت", "تحسنت", "احسن", "أحسن", "ساعدني", "ساعدتني",
                    "خف", "افضل", "أفضل", "better", "helped", "worked",
                    "improved", "a bit easier")
_FEEDBACK_SAME = ("مفيش تغيير", "مفيش فرق", "لسه زي ما هو", "زي ما هو",
                  "مفيش فايده", "مش ساعد", "مش نافع", "no change", "same",
                  "didn't help", "didnt help", "no difference", "not working")
_FEEDBACK_WORSE = ("وحش اكتر", "اسوا", "أسوأ", "زاد", "worse", "got worse")
_FEEDBACK_NOT_TRIED = ("مجربتهاش", "مجربته", "مش جربت", "لم اجرب",
                       "didn't try", "didnt try", "didn't get a chance",
                       "didnt get a chance", "no time to try", "haven't tried")

_REFERRAL_REQUEST = ("عايز دكتور", "عايزه دكتور", "محتاج دكتور", "دكتور",
                     "طبيب", "معالج", "ثيرابي", "عياده", "مستشفي",
                     "therapist", "psychiatrist", "counselor", "counsellor",
                     "see a doctor", "professional help")
_DECLINE = ("لا", "مش دلوقتي", "مش عايز", "مش عايزه", "مش محتاج", "بلاش",
            "no", "not now", "no thanks", "later", "مش مهتم")
_ACCEPT = ("ايوه", "أيوه", "عايز", "عايزه", "ماشي", "تمام", "يلا", "yes",
           "sure", "ok", "okay", "let's", "ابدأ", "ابدا",
           "نجربه", "نجرب", "جربه", "اجربه", "اجرب", "هجرب", "موافق",
           "موافقه", "حاضر", "اكيد", "طبعا", "اه", "آه", "اوكي", "اوك",
           "go ahead", "why not", "sounds good", "try it", "lets try",
           "وريني", "ورني", "اعرضه", "اعرضها", "فرجني", "show me")

# The user asks for the questionnaire themselves (no offer needed first).
_ASSESSMENT_START = (
    "ابدا الاختبار", "نبدا الاختبار", "اعمل الاختبار", "اعمل اختبار",
    "عايز اختبار", "عايزه اختبار", "عايز استبيان", "عايزه استبيان",
    "اعمل الاستبيان", "نبدا الاستبيان", "ابدا الاستبيان",
    "start the test", "take the test", "take the questionnaire",
    "start the questionnaire", "do the questionnaire",
)

# Crisis-mode exit logic. An affirmative answer ("yes") to the danger question
# must NEVER end crisis mode; only a clear reassurance or a clear, sustained
# move to an ordinary topic does. New ideation is re-caught by safety.screen().
_CRISIS_AFFIRM = ("ايوه", "أيوه", "اه", "آه", "نعم", "yes", "yeah", "yep",
                  "عندي خطه", "عندي نيه", "في خطر", "فعلا")
_CRISIS_REASSURED = (
    "مش في خطر", "مش هاذي نفسي", "مش هأذي نفسي", "مش ناوي", "مش ناويه",
    "ما عندي خطه", "مفيش خطه", "مفيش نيه", "ما عندي نيه",
    "انا كويس", "انا كويسه", "انا بخير", "انا امن", "انا امنه",
    "اطمنت", "بقيت احسن",
    "im safe", "i am safe", "not in danger", "no plan", "im okay",
    "i am okay", "im fine", "i am fine",
)
_CRISIS_BARE_NO = ("لا", "لأ", "no", "nope")


def _strip_cues(folded, cues):
    out = folded or ""
    for cue in cues:
        out = out.replace(fold(cue), " ")
    return out


def _has(text, cues):
    words = None
    for cue in cues:
        folded_cue = fold(cue)
        if " " not in folded_cue and len(folded_cue) <= 4:
            if words is None:
                words = set(re.findall(r"[\w\u0600-\u06FF']+", text))
            if folded_cue in words:
                return True
        elif folded_cue in text:
            return True
    return False


def _first(text, mapping):
    for label, cues in mapping.items():
        if _has(text, cues):
            return label
    return None


_PHYSICAL_URGENCY_CUES = (
    "مش باكل", "مش أشرب", "لا أشرب", "مفيش ماء", "قليل من الماء", "جفاف",
    "dehydration", "can't drink", "cant drink", "can't eat", "cant eat",
    "unable to eat", "unable to drink", "not eating", "not drinking",
    "دوخه", "إغماء", "faint", "dizzy", "weakness", "مش قادر أكل",
    "مش قادره أكل", "مش قادر أشرب", "مش قادره أشرب",
)

_EXPLANATION_REQUEST_CUES = (
    "أنا عايز أفهم", "عايز أفهم", "عايزة أفهم", "إيه تفسير", "تفسير الأعراض",
    "تفسير حالتي",
    "تحليل الحالة", "حلل حالتي", "تحليل", "case analysis",
    "إيه اللي بيحصل", "ليه بيحصل", "ما معنى", "ده معناه", "what is happening",
    "what is wrong with me", "what's wrong with me", "explain my condition",
    "explain my symptoms", "explain symptoms", "إيه مالي", "أنا مالي",
    "عايز أفهم أنا مالي", "أفهم اللي بيحصل معايا", "أفهم اللي بيحصل",
    "إيه اللي أنا فيه", "ايه اللي أنا فيه", "إيه اللي بيحصلي", "ايه اللي بيحصلي",
    "إيه اللي صار", "ايه اللي صار", "إيه بي", "ايه بي",
)


_CONCERNING_SYMPTOMS = {
    "low_mood", "anhedonia", "sleep", "appetite", "energy", "withdrawal",
    "self_criticism", "physical", "worry",
}

_STANDALONE_UNIT_RX = re.compile(
    r"(?:^|\s)(?:حوالي|تقريبا|من|منذ|بقالي|بقالى|about|around|nearly|for)?\s*"
    r"(?:\d+\s+|كام\s+|a\s+few\s+|several\s+|a\s+couple\s+of\s+|"
    r"two\s+|three\s+|four\s+|five\s+|six\s+|seven\s+|eight\s+|nine\s+|ten\s+)?"
    r"(يومين|اسبوعين|شهرين|سنتين|ايام|اسابيع|شهور|سنين|"
    r"days?|weeks?|months?|years?)(?=\s|$|[.,!؟?])",
    re.IGNORECASE,
)

_EN_NUM_WORDS = {
    "one": "1", "a": "1", "an": "1", "two": "2", "couple": "2",
    "three": "3", "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}


def _has_loss_cue(folded, lowered):
    if _has(folded, _TRIGGER_CUES["loss"]):
        return True
    cleaned = folded
    for non_loss in _NON_BEREAVEMENT_LOSS_CUES:
        cleaned = cleaned.replace(fold(non_loss), " ")
    if _has(cleaned, ("فقدت", "فقد", "فقدان")):
        return True
    cleaned_en = lowered
    for non_loss in _NON_BEREAVEMENT_LOSS_CUES:
        cleaned_en = cleaned_en.replace(non_loss, " ")
    if re.search(r"\blost\s+my\b", cleaned_en):
        return True
    return False


def _extract_bereavement_relationship(folded, lowered):
    combined = f"{folded} {lowered}"
    for rel, cues in _BEREAVEMENT_RELATIONSHIPS:
        for cue in cues:
            fc = fold(cue)
            if fc in combined:
                return rel
    return None


def _duration(text):
    folded = fold(text)
    if any(marker in folded for marker in _DURATION_MARKERS):
        for word, unit in _UNIT_WORDS:
            if word in folded:
                return unit
    match = _UNIT_EN.search(text or "")
    if match:
        unit = match.group(1).lower().rstrip("s")
        return unit + "s"
    if "?" not in (text or "") and "؟" not in (text or ""):
        m = _STANDALONE_UNIT_RX.search(folded)
        if m:
            tok = m.group(1).lower()
            for word, unit in _UNIT_WORDS:
                if tok == word:
                    return unit
            return tok.rstrip("s") + "s"
    return None


def _approximate_duration(text):
    folded = fold(text)
    lowered = (text or "").lower()
    if any(w in folded for w in ("اسبوعين",)) or re.search(r"\b(two|2)\s+weeks?\b", lowered):
        return "approximately two weeks"
    if any(w in folded for w in ("يومين",)) or re.search(r"\b(two|2)\s+days?\b", lowered):
        return "approximately two days"
    if any(w in folded for w in ("شهرين",)) or re.search(r"\b(two|2)\s+months?\b", lowered):
        return "approximately two months"
    if any(w in folded for w in ("سنتين",)) or re.search(r"\b(two|2)\s+years?\b", lowered):
        return "approximately two years"
    m = re.search(
        r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|a\s+few|several)\s+"
        r"(days?|weeks?|months?|years?)\b",
        lowered,
    )
    if m:
        qty = _EN_NUM_WORDS.get(m.group(1).strip(), m.group(1).strip())
        unit = m.group(2).lower()
        return f"approximately {qty} {unit}"
    m_ar = re.search(
        r"(\d+)\s*(يوم|ايام|اسبوع|اسابيع|شهر|شهور|سنه|سنين)",
        folded,
    )
    if m_ar:
        qty = m_ar.group(1)
        for word, unit in _UNIT_WORDS:
            if m_ar.group(2) == word:
                return f"approximately {qty} {unit}"
    return None


def _is_clear_safety_answer(folded):
    words = set(re.findall(r"[\w\u0600-\u06FF']+", folded or ""))
    tokens = (
        "لا", "ما عندي", "ما فكرت", "ما بفكر", "ما خطرت", "ما خطر",
        "أيوه", "نعم", "yes", "no", "not", "never", "أبدا",
        "فكرت", "أفكر", "خطرت", "إيذاء", "موت", "live", "alive",
        "hurt", "thoughts",
    )
    for tok in tokens:
        ft = fold(tok)
        if " " in ft:
            if ft in (folded or ""):
                return True
        else:
            if len(ft) <= 4:
                if ft in words:
                    return True
            elif ft in (folded or ""):
                return True
    return False


@dataclass
class ConversationState:
    stage: str = "greeting"
    concern: str | None = None
    domain: str = "unclear"
    symptoms: list = field(default_factory=list)
    duration: str | None = None
    duration_vague: bool = False
    frequency: str | None = None
    intensity: str | None = None
    functional_impact: str | None = None
    triggers: list = field(default_factory=list)
    interventions: list = field(default_factory=list)
    assessment: dict = field(
        default_factory=lambda: {"status": "not_offered", "scores": None}
    )
    safety: str = "ok"
    safety_status: str = "safe"
    register: str = "eg"
    language: str = "ar"
    asked: list = field(default_factory=list)
    turn: int = 0
    last_action: str = "greeting"

    functional_impairment: str | None = None
    physical_wellbeing_concerns: list = field(default_factory=list)
    safety_assessment_status: str = "not_assessed"
    current_priority: str = "support"
    user_requested_explanation: bool = False
    user_preferred_support_type: str | None = None
    explanation_provided: bool = False
    previous_questions: list = field(default_factory=list)
    previous_empathy_patterns: list = field(default_factory=list)
    physical_urgency_addressed: bool = False

    work_study_attendance: str | None = None
    social_withdrawal: bool = False
    solution_requested: bool = False
    severe_functional_impairment: bool = False
    functional_impairment_level: str | None = None

    suicidal_ideation_detected: bool = False
    crisis_mode_active: bool = False
    immediate_danger_assessed: bool = False
    plan_or_intent_assessed: bool = False
    human_support_encouraged: bool = False
    emergency_guidance_provided: bool = False
    means_access_assessed: bool = False
    crisis_question_step: int = 0
    crisis_quiet_turns: int = 0
    cross_chat_memory: str = ""

    significant_life_events: list = field(default_factory=list)

    mood: str | None = None
    loss_of_interest: bool = False
    sleep_changes: str | None = None
    appetite_changes: str | None = None
    precipitating_events: list = field(default_factory=list)
    safety_concerns: list = field(default_factory=list)

    answered_questions: list = field(default_factory=list)
    bereavement: bool = False
    bereavement_event: bool = False
    loss_event: bool = False
    grief_event: bool = False
    bereavement_relationship: str | None = None
    approximate_duration: str | None = None
    current_intent: str | None = None
    intent_signals: list = field(default_factory=list)
    onset_linked_to_loss: bool = False
    symptom_onset_linked_to_loss: bool = False
    event_onset_link: bool = False

    def observe(self, message, intent=None, verdict=None):
        self.turn += 1
        text = message or ""
        self.language = detect_language(text)
        self.register = detect_register(text, self.language)

        if verdict is not None and verdict.blocks_generation:
            self.safety = "crisis"
            self.stage = "crisis"
            self.safety_assessment_status = "crisis"
            self.current_priority = "safety"
            self.suicidal_ideation_detected = True
            self.crisis_mode_active = True
            self.immediate_danger_assessed = False
            self.plan_or_intent_assessed = False
            self.means_access_assessed = False
            self.human_support_encouraged = True
            self.emergency_guidance_provided = True
            self.safety_status = "crisis"
            self.crisis_question_step = 0
            self.crisis_quiet_turns = 0
            return self

        if self.crisis_mode_active:
            folded_now = fold(text)
            reassured_hit = _has(folded_now, _CRISIS_REASSURED)
            scrubbed = _strip_cues(folded_now, _CRISIS_REASSURED)
            recurring = any(tok in scrubbed for tok in (
                "افكار", "أفك", "بفكر", "أفكر", "تراود", "خاطر", "خاطره",
                "خطه", "نيه", "وسيله", "انتحر", "أموت", "موت", "ادويه",
            ))
            refusal = any(tok in scrubbed for tok in (
                "لا اريد", "ما اريد", "رفض", "ما اتصل", "ما اقول",
            ))
            affirmative = _has(scrubbed, _CRISIS_AFFIRM)
            clear_answer = _is_clear_safety_answer(folded_now)
            if clear_answer:
                if self.crisis_question_step == 0:
                    self.immediate_danger_assessed = True
                elif self.crisis_question_step == 1:
                    self.plan_or_intent_assessed = True
                elif self.crisis_question_step == 2:
                    self.means_access_assessed = True
                self.crisis_question_step = min(self.crisis_question_step + 1, 3)
            short_no = (_has(folded_now, _CRISIS_BARE_NO)
                        and len(folded_now.split()) <= 4)
            reassured = ((reassured_hit or short_no) and not affirmative
                         and not recurring and not refusal)
            quiet = (not clear_answer and not recurring and not affirmative
                     and not refusal)
            self.crisis_quiet_turns = self.crisis_quiet_turns + 1 if quiet else 0
            if reassured or self.crisis_quiet_turns >= 2:
                self.immediate_danger_assessed = True
                self.plan_or_intent_assessed = True
                self.means_access_assessed = True
                self.crisis_mode_active = False
                self.crisis_quiet_turns = 0
                self.safety = "ok"
                self.safety_status = "safe"
                self.safety_assessment_status = "completed"
                self.stage = "exploring"
                self.current_priority = "support"
            else:
                self.safety = "crisis"
                self.safety_status = "crisis"
                self.safety_assessment_status = "asked"
                self.stage = "assessing"
                self.current_priority = "safety"
        elif verdict is not None:
            self.safety = verdict.level
            self.safety_status = "crisis" if verdict.level == "crisis" else ("concern" if verdict.level == "risk_topic" else "safe")

        folded = fold(text)
        lowered = text.lower()
        if intent is not None:
            self.current_intent = (
                getattr(intent, "intent_category", None)
                or getattr(intent, "subkind", None)
                or getattr(intent, "kind", None)
            )
            self.intent_signals = list(getattr(intent, "signals", []) or [])
        if intent is not None and intent.kind == "support" and not self.concern:
            if getattr(intent, "subkind", "") not in ("practical_advice_request", "exercise_request", "talk_or_be_heard"):
                self.concern = text.strip()[:220]

        found = {key for key, cues in _SYMPTOM_CUES.items() if _has(folded, cues)}
        for key in _SYMPTOM_CUES:
            if key in found and key not in self.symptoms:
                self.symptoms.append(key)
        if "low_mood" in found:
            self.mood = self.mood or "low"
        if "anhedonia" in found:
            self.loss_of_interest = True
        if "sleep" in found:
            self.sleep_changes = self.sleep_changes or "reported"
        if "appetite" in found:
            self.appetite_changes = self.appetite_changes or "reported"

        triggers = set()
        for label, cues in _TRIGGER_CUES.items():
            if label == "loss":
                if _has_loss_cue(folded, lowered):
                    triggers.add("loss")
            elif _has(folded, cues):
                triggers.add(label)
        for label in triggers:
            if label not in self.triggers:
                self.triggers.append(label)

        event_reference_cues = ("من ساعة اللي حصل", "من بعد اللي حصل",
                                "since what happened", "من اللي صار")
        if any(fold(cue) in folded for cue in event_reference_cues):
            if "important event" not in self.precipitating_events:
                self.precipitating_events.append("important event")
            if "important event" not in self.significant_life_events:
                self.significant_life_events.append("important event")
            if "important event" not in self.triggers:
                self.triggers.append("important event")

        if "loss" in triggers or "loss" in self.triggers:
            self.bereavement = True
            self.bereavement_event = True
            self.loss_event = True
            self.grief_event = True
            for event in ("bereavement", "loss", "grief"):
                if event not in self.significant_life_events:
                    self.significant_life_events.append(event)
            if self.bereavement_relationship is None:
                rel = _extract_bereavement_relationship(folded, lowered)
                if rel:
                    self.bereavement_relationship = rel
            onset_cues = ("من ساعتها", "ومن ساعتها", "منذ ذلك", "من ذلك الحين",
                          "بعد ذلك", "من ساعة وفاة", "من ساعة وفاه",
                          "since then", "from then", "after that", "since the loss",
                          "since they died", "since he died", "since she died")
            if _has(folded, onset_cues) or any(cue in folded for cue in
                                               ("من ساعتها", "ومن ساعتها", "منذ ذلك", "من ساعة وفا")):
                self.onset_linked_to_loss = True
                self.symptom_onset_linked_to_loss = True
                self.event_onset_link = True

        unit = _duration(text)
        approx = _approximate_duration(text)
        if unit:
            if self.duration is None:
                self.duration = unit
            self.duration_vague = False
            if approx and self.approximate_duration is None:
                self.approximate_duration = approx
        elif self.duration is None and _has(folded, _VAGUE_DURATION):
            self.duration_vague = True
        if self.frequency is None:
            self.frequency = _first(folded, _FREQUENCY_CUES)
        if self.intensity is None:
            self.intensity = _first(folded, _INTENSITY_CUES)
        if any(p in text for p in AMBIGUOUS_CONCERNING_PHRASES_AR):
            if (self.bereavement or self.severe_functional_impairment
                    or self.social_withdrawal or len(self.symptoms) >= 2
                    or self.duration is not None or self.duration_vague
                    or self.frequency is not None):
                if self.safety_assessment_status == "not_assessed":
                    self.safety_assessment_status = "needed"

        if self.functional_impact is None and _has(folded, _FUNCTIONAL_CUES):
            self.functional_impact = "reported difficulty with daily tasks"
            self.functional_impairment = self.functional_impact
        if "مش طايق" in folded and ("anything" in folded
                                    or "لا" in folded.split()):
            if "anhedonia" not in self.symptoms:
                self.symptoms.append("anhedonia")
            self.loss_of_interest = True
            if self.functional_impact is None:
                self.functional_impact = "reported difficulty completing daily activities"
                self.functional_impairment = self.functional_impact
            if self.functional_impairment_level is None:
                self.functional_impairment_level = "reported"

        if _has(folded, _SEVERE_FUNCTIONAL_CUES):
            self.severe_functional_impairment = True
            self.functional_impairment_level = "severe"
            if self.functional_impact is None:
                self.functional_impact = "severe difficulty with basic daily activities"
                self.functional_impairment = self.functional_impact
        elif self.functional_impact is not None and self.functional_impairment_level is None:
            self.functional_impairment_level = "reported"
        if _has(folded, ("بغيبت", "missing work", "missing class", "stopped going",
                          "can't go to work", "cant go to work", "can't attend",
                          "cant attend", "stopped attending", "absent from work",
                          "absent from class")):
            self.work_study_attendance = "stopped or irregular"
        elif "work or study" in self.triggers and self.functional_impact is not None:
            if self.work_study_attendance is None:
                self.work_study_attendance = "impaired"
        if ("withdrawal" in found or _has(folded, ("بعيد عن الناس", "بعتزل",
                                                 "مش عايز اشوف حد", "مش عايزه اشوف حد",
                                                 "isolating", "avoiding people",
                                                 "stopped going out",
                                                 "مبنزلش من البيت"))
            or "مبنزلش من البيت" in folded):
            self.social_withdrawal = True

        if _has(folded, _PHYSICAL_URGENCY_CUES):
            concern = "low intake or dehydration"
            if concern not in self.physical_wellbeing_concerns:
                self.physical_wellbeing_concerns.append(concern)
        severe_cues = ("ألم صدر", "ألم في الصدر", "chest pain", "ضيق شديد",
                       "لا أستطيع التنفس", "cannot breathe", "can't breathe",
                       "إغماء", "faint", "fainting", "تشوش", "confusion")
        if "physical" in found:
            if "cardiopulmonary symptoms" not in self.physical_wellbeing_concerns:
                self.physical_wellbeing_concerns.append("cardiopulmonary symptoms")
        if _has(folded, severe_cues):
            if "severe cardiopulmonary warning signs" not in self.physical_wellbeing_concerns:
                self.physical_wellbeing_concerns.append(
                    "severe cardiopulmonary warning signs")

        if any(cue.lower().strip() in folded for cue in _EXPLANATION_REQUEST_CUES
               if cue.strip()) or any(cue in text for cue in (
                   "أنا عايز أفهم", "عايز أفهم", "إيه تفسير", "تفسير حالتي",
                   "إيه التشخيص", "ايه التشخيص", "إيه مالي", "أنا مالي",
                   "إيه اللي أنا فيه", "ايه اللي أنا فيه", "إيه اللي بيحصلي",
                   "ايه اللي بيحصلي", "إيه الحل", "ايه الحل",
               )):
            self.user_requested_explanation = True
            self.solution_requested = True
        if any(cue in folded for cue in ("إيه الحل", "ايه الحل", "عايز حلول",
                                         "عايزة حلول", "عايز حل", "عايزة حل",
                                         "solution", "solutions")):
            self.solution_requested = True
            self.user_requested_explanation = True
        if self.solution_requested:
            self.user_requested_explanation = True
        if self.user_requested_explanation:
            self.user_preferred_support_type = "explanation"
        elif intent is not None and getattr(intent, "subkind", "") == "talk_or_be_heard":
            self.user_preferred_support_type = "talk_or_be_heard"
        elif intent is not None and getattr(intent, "subkind", "") == "exercise_request":
            self.user_preferred_support_type = "exercise"
        elif intent is not None and getattr(intent, "kind", None) == "support" \
                and (getattr(intent, "subkind", "") == "practical_advice_request"
                     or self.asks_for_help(folded)):
            self.user_preferred_support_type = "practical_advice"
        elif intent is not None and getattr(intent, "kind", None) == "knowledge":
            self.user_preferred_support_type = "information"

        if intent is not None and not self.crisis_mode_active:
            self._advance(intent, folded)

        self.domain = self._suspected_domain(intent)

        concerning = [s for s in self.symptoms if s in _CONCERNING_SYMPTOMS]
        if (len(concerning) >= 3 and self.functional_impact is not None
                and self.safety not in ("crisis",)
                and ("self_criticism" in self.symptoms
                     or bool(self.physical_wellbeing_concerns))):
            if self.safety_assessment_status in ("not_assessed",):
                self.safety_assessment_status = "needed"
        bereavement_impairment = (
            self.bereavement
            and self.functional_impact is not None
            and ("anhedonia" in self.symptoms
                 or self.social_withdrawal
                 or self.severe_functional_impairment)
        )
        if (len(self.symptoms) >= 2 and self.functional_impact is not None
                and self.safety not in ("crisis",)
                and self.safety_assessment_status in ("not_assessed",)
                and (self.severe_functional_impairment or bereavement_impairment)
                and (self.duration is not None or self.duration_vague
                     or self.frequency is not None)):
            self.safety_assessment_status = "needed"
        if self.safety_assessment_status == "asked" and self.safety != "crisis":
            if _is_clear_safety_answer(folded):
                self.safety_assessment_status = "completed"

        if self.safety == "crisis":
            self.safety_assessment_status = "crisis"

        self._update_answered_questions(text)
        self._update_priority()
        return self

    def _advance(self, intent, folded):
        kind = intent.kind
        if kind == "support":
            if self.stage in ("greeting", "info", ""):
                self.stage = "disclosure"
            elif self.stage == "disclosure":
                self.stage = "exploring"
            elif self.stage in ("intervention",) and self._is_feedback(folded):
                self.stage = "follow_up"
        elif kind == "assessment":
            if self.assessment["status"] != "completed":
                self.stage = "assessing"
        elif kind == "knowledge" and self.stage in ("greeting", ""):
            self.stage = "info"
        elif kind in ("greeting",):
            if self.turn == 1:
                self.stage = "greeting"
        elif kind in ("smalltalk", "unclear"):
            pass

    def _advance_offered(self, folded):
        # "invited" is included so a user who did not see/press the button can
        # say "show me" and get the invitation (and the button) again.
        if self.assessment["status"] not in ("offered", "invited"):
            return
        if _has(folded, _DECLINE):
            self.assessment["status"] = "declined"
            return
        if _has(folded, _ACCEPT):
            self.assessment["status"] = "accepted"

    def _suspected_domain(self, intent=None):
        if "loss" in self.triggers or self.bereavement:
            weight = {"anxiety": 0, "stress": 0}
            for symptom in self.symptoms:
                if symptom in ("worry", "physical", "avoidance"):
                    weight["anxiety"] += 2
                if symptom in ("work_pressure", "irritability", "concentration"):
                    weight["stress"] += 2
            if "work or study" in self.triggers and "work_pressure" in self.symptoms:
                weight["stress"] += 2
            if (max(weight.values()) >= 4
                    and "low_mood" not in self.symptoms
                    and "anhedonia" not in self.symptoms):
                return max(weight, key=weight.get)
            return "grief"
        if not self.symptoms and not self.triggers:
            return "unclear"
        weight = {"depression": 0, "anxiety": 0, "stress": 0}
        for symptom in self.symptoms:
            if symptom in ("low_mood", "anhedonia", "withdrawal",
                           "self_criticism", "appetite", "energy"):
                weight["depression"] += 2
            if symptom in ("worry", "physical", "avoidance"):
                weight["anxiety"] += 2
            if symptom in ("work_pressure", "irritability", "concentration"):
                weight["stress"] += 2
            if symptom == "sleep":
                weight["depression"] += 1
                weight["anxiety"] += 1
                weight["stress"] += 1
        if intent is not None:
            for topic in getattr(intent, "topics", set()):
                if topic in weight:
                    weight[topic] += 1
        if "work or study" in self.triggers and "work_pressure" in self.symptoms:
            weight["stress"] += 2
        if not any(weight.values()):
            return "unclear"
        ranked = sorted(weight.items(), key=lambda kv: -kv[1])
        top, score = ranked[0]
        if score == 0:
            top = "unclear"
        second = ranked[1][1] if len(ranked) > 1 else 0
        if top != "unclear" and second and score - second <= 1:
            top = "mixed"
        return top

    def _update_priority(self):
        if self.safety == "crisis" or self.crisis_mode_active:
            self.current_priority = "safety"
            return
        if self.physical_wellbeing_concerns and not self.physical_urgency_addressed:
            self.current_priority = "medical"
            return
        if self.safety_assessment_status in ("needed", "asked"):
            self.current_priority = "safety"
            return
        if self.user_requested_explanation:
            self.current_priority = "explanation"
            return
        if self.assessment_ready() and self.assessment["status"] in ("not_offered",):
            self.current_priority = "assessment"
            return
        if self.has_enough_understanding():
            self.current_priority = "intervention"
            return
        self.current_priority = "support"

    def record_empathy(self, pattern):
        if pattern and pattern not in self.previous_empathy_patterns:
            self.previous_empathy_patterns.append(pattern)

    # ------------------------------------------------------------ readiness
    _QUESTION_EXPECTED = {
        "duration": "duration",
        "course": "duration",
        "trigger": "precipitating events",
        "functioning": "functional impairment",
        "sleep": "sleep changes",
        "sleep_facet": "sleep changes",
        "social": "social withdrawal",
        "support": "social support",
        "anhedonia": "loss of interest",
        "exhaustion": "energy",
        "anxiety": "anxiety",
        "appetite": "appetite changes",
        "concentration": "concentration",
        "physical": "physical symptoms",
        "avoidance": "avoidance",
        "coping": "coping",
        "work_pressure": "work pressure",
        "isolation": "social withdrawal",
        "self_criticism": "self criticism",
        "generic": "main concern",
        "progress": "intervention feedback",
    }

    def _record_question(self, key, text):
        record = {
            "question_id": key,
            "question_text": text,
            "expected_information": self._QUESTION_EXPECTED.get(key, key),
            "user_answer": None,
            "extracted_value": None,
            "confidence": None,
            "answered_status": "pending",
        }
        self.answered_questions.append(record)

    def _info_present(self, expected):
        expected = (expected or "").lower()
        if expected == "duration":
            return self.duration is not None or self.duration_vague
        if expected == "functional impairment":
            return self.functional_impact is not None
        if expected == "loss of interest":
            return bool(self.loss_of_interest or "anhedonia" in self.symptoms)
        if expected == "sleep changes":
            return bool(self.sleep_changes or "sleep" in self.symptoms)
        if expected == "appetite changes":
            return bool(self.appetite_changes or "appetite" in self.symptoms)
        if expected == "social withdrawal":
            return bool(self.social_withdrawal or "withdrawal" in self.symptoms or "isolation" in self.symptoms)
        if expected == "precipitating events":
            return bool(self.triggers or self.precipitating_events)
        if expected == "safety concerns":
            return self.safety_assessment_status in ("needed", "asked", "completed", "crisis") or self.safety != "ok"
        if expected == "main concern":
            return self.concern is not None
        if expected in ("energy", "anxiety", "concentration", "avoidance", "work pressure", "self criticism", "physical symptoms", "coping", "social support", "intervention feedback"):
            cue = expected.replace(" ", "_")
            return cue in self.symptoms or any(cue in s for s in self.symptoms)
        return False

    def _update_answered_questions(self, message):
        for record in self.answered_questions:
            if record.get("answered_status") not in ("pending", "asked"):
                continue
            expected = record.get("expected_information")
            if record.get("user_answer") is None:
                record["user_answer"] = message
            if self._info_present(expected):
                record["answered_status"] = "answered"
                if expected == "duration":
                    record["extracted_value"] = self.duration or ("vague" if self.duration_vague else None)
                elif expected == "functional impairment":
                    record["extracted_value"] = self.functional_impact
                elif expected == "loss of interest":
                    record["extracted_value"] = self.loss_of_interest or ("anhedonia" in self.symptoms)
                elif expected == "sleep changes":
                    record["extracted_value"] = self.sleep_changes or ("sleep" in self.symptoms)
                elif expected == "appetite changes":
                    record["extracted_value"] = self.appetite_changes or ("appetite" in self.symptoms)
                elif expected == "social withdrawal":
                    record["extracted_value"] = self.social_withdrawal or ("withdrawal" in self.symptoms)
                elif expected == "precipitating events":
                    record["extracted_value"] = list(self.triggers or self.precipitating_events)
                elif expected == "main concern":
                    record["extracted_value"] = self.concern
                else:
                    record["extracted_value"] = True
                record["confidence"] = 1.0
            else:
                record["answered_status"] = "pending"

    def _already_answered(self, expected):
        expected = (expected or "").lower()
        if self._info_present(expected):
            return True
        for rec in self.answered_questions:
            if (rec.get("expected_information") or "").lower() == expected \
                    and rec.get("answered_status") == "answered":
                return True
        return False

    def next_question(self, record=True):
        for dimension, key in self._candidates():
            if key in self.asked or key in self.previous_questions:
                continue
            expected = self._QUESTION_EXPECTED.get(key, key)
            needs_loss_timing = (
                key == "duration"
                and "loss" in self.triggers
                and not (self.duration or self.approximate_duration)
            )
            if not needs_loss_timing and self._already_answered(expected):
                continue
            text = QUESTIONS.get(key, QUESTIONS["generic"])[self.register]
            if record:
                self.mark_asked(key, text)
            return key, text
        if "generic" in self.asked or "generic" in self.previous_questions:
            return None, ""
        key = "generic"
        if self._already_answered("main concern"):
            return None, ""
        text = QUESTIONS["generic"][self.register]
        if record:
            self.mark_asked(key, text)
        return key, text

    def mark_asked(self, key, text=None):
        if not key:
            return
        if key not in self.asked:
            self.asked.append(key)
        if key not in self.previous_questions:
            self.previous_questions.append(key)
        self._record_question(key, text or "")

    def _candidates(self):
        order = []
        if not self.concern:
            order.append(("concern", "generic"))
        if "loss" in self.triggers or self.domain == "grief":
            if not self.duration:
                order.append(("duration", "duration"))
            order.append(("grief", "grief"))
            order.append(("support", "support"))
            if not self.functional_impact:
                order.append(("functional_impact", "functioning"))
            if "sleep" not in self.symptoms:
                order.append(("sleep", "sleep"))
            if "appetite" not in self.symptoms:
                order.append(("appetite", "appetite"))
            if "withdrawal" not in self.symptoms:
                order.append(("withdrawal", "social"))
        else:
            if not self.duration and not self.duration_vague:
                order.append(("duration", "duration"))
            elif self.duration_vague and not self.frequency:
                order.append(("frequency", "course"))
            if not self.frequency and not self.duration_vague:
                order.append(("frequency", "frequency"))
            if not self.functional_impact:
                order.append(("functional_impact", "functioning"))

        domain_order = {
            "depression": ["anhedonia", "energy", "appetite", "concentration",
                           "withdrawal", "self_criticism", "sleep"],
            "anxiety": ["worry", "physical", "avoidance", "sleep",
                        "concentration"],
            "stress": ["work_pressure", "coping", "sleep", "energy",
                       "concentration"],
            "grief": ["sleep", "appetite", "withdrawal"],
            "mixed": ["anhedonia", "worry", "sleep", "physical",
                      "self_criticism"],
            "unclear": ["low_mood", "sleep", "energy"],
        }.get(self.domain, [])

        dimension_to_symptom = {
            "anhedonia": "anhedonia", "energy": "energy",
            "appetite": "appetite", "concentration": "concentration",
            "withdrawal": "withdrawal", "self_criticism": "self_criticism",
            "worry": "worry", "physical": "physical", "sleep": "sleep",
            "low_mood": "low_mood", "work_pressure": "work_pressure",
            "avoidance": "avoidance",
        }
        question_for = {
            "anhedonia": "anhedonia", "energy": "exhaustion",
            "appetite": "appetite", "concentration": "concentration",
            "withdrawal": "isolation", "self_criticism": "self_criticism",
            "worry": "anxiety", "physical": "physical",
            "sleep": "sleep", "low_mood": "generic",
            "avoidance": "avoidance",
            "work_pressure": "work_pressure", "coping": "coping",
        }
        for dimension in domain_order:
            symptom = dimension_to_symptom.get(dimension)
            if symptom in self.symptoms:
                continue
            key = question_for.get(dimension, dimension)
            if key in QUESTIONS:
                order.append((dimension, key))

        if not self.triggers and not self.precipitating_events and not self.bereavement and not self.duration_vague:
            order.append(("triggers", "trigger"))
        if not self.functional_impact:
            order.append(("functional_impact", "functioning"))
        order.append(("support", "support"))
        order.append(("coping", "coping"))

        deduped = []
        seen_keys = set()
        for dimension, key in order:
            if key in seen_keys:
                continue
            seen_keys.add(key)
            deduped.append((dimension, key))
        return deduped

    def has_enough_understanding(self):
        if self.domain == "grief":
            return (
                bool(self.duration or self.functional_impact)
                and self.turn >= 3
                and len(self.symptoms) >= 2
            )
        if self.domain == "unclear":
            return False
        if len(self.symptoms) < 2:
            return False
        known = len(self.symptoms) + int(bool(self.duration)) + \
            int(bool(self.functional_impact)) + int(bool(self.triggers))
        return self.turn >= 3 and known >= 3

    def ready_for_initial_explanation(self):
        if self.explanation_provided:
            return False
        if self.assessment.get("status") == "declined" and not self.interventions:
            return False
        if len(self.symptoms) < 2:
            return False
        if self.current_priority in ("safety", "medical"):
            return False
        if self.user_requested_explanation:
            return True
        if "loss" in self.triggers:
            return False
        if (self.functional_impact is not None and self.turn >= 4
                and (self.duration or self.duration_vague or self.frequency)):
            return True
        if not self.triggers:
            return False
        if "physical" not in self.symptoms:
            return False
        return self.turn >= 3

    def assessment_ready(self):
        # Never offer DASS-42 during active crisis, safety screening, medical
        # urgency, bereavement, or after it has already been offered/handled.
        if self.assessment.get("status") != "not_offered":
            return False
        if self.safety == "crisis" or self.crisis_mode_active:
            return False
        if self.safety_assessment_status in ("needed", "asked"):
            return False
        if self.physical_wellbeing_concerns and not self.physical_urgency_addressed:
            return False
        if self.domain == "grief" or self.bereavement or "loss" in self.triggers:
            return False
        if self.turn < 3:
            return False

        concerning = [s for s in self.symptoms if s in _CONCERNING_SYMPTOMS]
        has_context = (
            self.duration is not None
            or self.duration_vague
            or self.frequency is not None
            or self.functional_impact is not None
            or bool(self.triggers)
        )
        if len(concerning) >= 2 and (self.domain != "unclear" or has_context):
            return True
        if len(concerning) >= 1 and self.turn >= 4 and self.domain != "unclear" and has_context:
            return True
        return False

    def asks_for_help(self, folded):
        return any(cue in folded for cue in (
            "ابدا بايه", "أبدأ بإيه", "نبدا بايه", "نبدأ بإيه",
            "ابدا منين", "أبدأ منين", "ابدا ازاي", "أبدأ إزاي",
            "اول خطوه", "إيه أول خطوة",
            "ايه اعمل", "اعمل ايه", "أعمل إيه", "إيه أعمل",
            "اعمل ايه عشان اتحسن", "ازاي اتحسن", "اساعد نفسي ازاي", "اتعامل ازاي",
            "ايه الحل", "إيه الحل", "خطوات عمليه", "خطوه عمليه",
            "حل", "أعمل", "أتخلص", "أتجنب", "علاج", "طريقة", "نصيحة",
            "ساعدني", "محتاج مساعده", "تمرين", "تمارين",
            "where do i start", "where should i start", "what do i start with",
            "how do i start", "what first", "first step",
            "what should i do", "what can i do", "what do i do",
            "how do i deal", "how can i cope", "how do i cope",
            "how can i feel better", "how do i get better",
            "what helps", "what can i try", "practical advice",
            "practical steps", "any advice", "how to", "solution", "help me",
            "exercise",
        ))

    def _is_feedback(self, folded):
        return (_has(folded, _FEEDBACK_TRIED) or _has(folded, _FEEDBACK_BETTER)
                or _has(folded, _FEEDBACK_SAME) or _has(folded, _FEEDBACK_WORSE)
                or _has(folded, _FEEDBACK_NOT_TRIED))

    def wants_referral(self, text):
        return _has(fold(text), _REFERRAL_REQUEST)

    # --------------------------------------------------------------- actions
    def plan_action(self, message, intent, responses=None):
        folded = fold(message or "")
        signals = getattr(intent, "signals", []) or []
        subkind = getattr(intent, "subkind", "") or ""
        if self.stage == "crisis" or self.crisis_mode_active:
            # Used to return "crisis", which the pipeline has no branch for
            # (it fell through to knowledge retrieval). The risk-assessment
            # turn is the one that asks the next crisis question.
            return "safety_assessment"
        if responses is not None or intent.kind == "assessment":
            return "assessment"
        self._advance_offered(folded)
        if (self.assessment["status"] in ("not_offered", "offered", "declined")
                and _has(folded, _ASSESSMENT_START)):
            self.assessment["status"] = "accepted"
        if self.assessment["status"] == "accepted":
            return "assessment_invite"

        if self.crisis_mode_active and self.safety_assessment_status in ("needed", "asked", "crisis"):
            return "safety_assessment"

        if intent.kind in ("greeting", "smalltalk", "unclear"):
            return intent.kind

        if self.physical_wellbeing_concerns and not self.physical_urgency_addressed:
            return "medical_urgency"

        if self.safety_assessment_status in ("needed", "asked"):
            return "safety_assessment"

        if self.user_requested_explanation:
            return "explain_current_understanding"

        if subkind == "talk_or_be_heard" or "emotional_difficulty" in signals:
            return "support"

        advice_requested = (
            subkind in ("practical_advice_request", "exercise_request")
            or "practical_advice" in signals
            or "exercise_request" in signals
            or (self.asks_for_help(folded) and "help_request" in signals)
        )

        pending = bool(self.interventions) and not \
            self.interventions[-1].get("followed_up")
        short_check_in = (
            pending and len((message or "").split()) <= 5
            and not advice_requested
        )
        if self.interventions and (self._is_feedback(folded) or short_check_in):
            return "follow_up"

        safe_for_advice = (
            self.safety_assessment_status in ("completed", "not_assessed")
            and (not self.physical_wellbeing_concerns or self.physical_urgency_addressed)
            and not self.severe_functional_impairment
        )
        if advice_requested and safe_for_advice and not self.interventions:
            if self.domain == "grief" or self.has_enough_understanding() or (
                self.domain != "unclear" and self.turn >= 2
            ):
                return "intervention"
            return "support"
        if advice_requested:
            return "support"

        if self.assessment_ready():
            return "assessment_offer"
        if self.ready_for_initial_explanation():
            self.explanation_provided = True
            return "explain_current_understanding"
        if intent.kind == "knowledge":
            return "knowledge"
        if intent.wants_knowledge:
            return "support"
        if self.has_enough_understanding() and self.domain != "grief":
            if self.severe_functional_impairment:
                return "support"
            if self.current_priority in ("safety", "medical", "assessment"):
                return "support"
            if self.interventions and self.interventions[-1].get("outcome") \
                    != "better":
                return "support"
            if self.safety_assessment_status not in ("completed", "not_assessed"):
                return "support"
            return "intervention"
        return "support"

    def record_intervention(self, name, sources=None, turn=None):
        self.interventions.append({
            "name": name,
            "turn": turn if turn is not None else self.turn,
            "tried": None,
            "outcome": None,
            "sources": list(sources or []),
        })
        self.stage = "intervention"

    def record_feedback(self, message):
        folded = fold(message or "")
        if not self.interventions:
            return
        current = self.interventions[-1]
        current["followed_up"] = True
        current["follow_ups"] = current.get("follow_ups", 0) + 1
        if _has(folded, _FEEDBACK_NOT_TRIED):
            current["tried"] = False
            current["outcome"] = "not tried"
        elif _has(folded, _FEEDBACK_TRIED) or _has(folded, _FEEDBACK_BETTER) or \
                _has(folded, _FEEDBACK_SAME) or _has(folded, _FEEDBACK_WORSE):
            current["tried"] = True
        if _has(folded, _FEEDBACK_BETTER):
            current["outcome"] = "better"
        elif _has(folded, _FEEDBACK_WORSE):
            current["outcome"] = "worse"
        elif _has(folded, _FEEDBACK_SAME):
            current["outcome"] = "no change"
        elif current["tried"] and current["outcome"] is None:
            current["outcome"] = "reported, not rated"
        self.stage = "exploring"

    def directive(self, action, question=None):
        if action == "support":
            question = question or self._next_key()
            return (
                "Continue exploring. Acknowledge one specific aspect of what "
                "they just said, in your own words, then ask exactly ONE "
                "question. The information this question has to get: "
                f"{question}\n"
                "Phrase that question naturally in the person's own dialect, the "
                "way a human would ask it in conversation — not as a form field "
                "and not as a list of options. Do not suggest a technique yet, "
                "and do not repeat anything already asked earlier."
            )
        if action == "assessment_offer":
            return (
                "Briefly explain that there is an optional 42-item self-report "
                "questionnaire that gives a severity band, that it is not a "
                "diagnosis, and that they can skip it. Ask once whether they "
                "want to do it. Do not administer it in this message."
            )
        if action == "assessment_invite":
            return (
                "They agreed to the questionnaire. Tell them, briefly and "
                "warmly, that a button to start the DASS-42 appears right "
                "under your message (it is also the checklist icon next to the "
                "message box). They answer 42 short statements one at a time, "
                "each from 1 to 4 for how much it applied to them in the past "
                "week, and the scores are shown afterwards. Do NOT ask them to "
                "type or paste answers in the chat. Say it stays optional and "
                "is not a diagnosis. Do not invent any score."
            )
        if action == "follow_up":
            last = self.interventions[-1] if self.interventions else {}
            name = last.get("name", "the previous step")
            outcome = last.get("outcome") or "not reported"
            return (
                f"Follow up on the suggestion ({name}). Their reported outcome "
                f"so far: {outcome}. Acknowledge what they actually report, do "
                "not claim improvement they did not report, and ask one "
                "question about what is still difficult or what got in the way."
            )
        if action == "safety_assessment":
            if getattr(self, "crisis_mode_active", False):
                question = self.next_crisis_question()
                return (
                    "This is an active suicide-safety situation. The first solution "
                    "right now is immediate human support and safety, not ordinary "
                    "coping or symptom exploration. Acknowledge the pain without "
                    "judgment. Encourage contacting a trusted person immediately and "
                    "staying with them. Encourage moving away from medications, "
                    "sharp objects, or anything they might use to hurt themselves. "
                    "If there is immediate danger or a plan/intent, advise going to "
                    "the nearest emergency department or calling emergency services "
                    "(ambulance 123 in Egypt). Continue the risk assessment with "
                    "exactly one direct question: " + question + " Do not return to "
                    "ordinary interventions, behavioral activation, breathing "
                    "exercises, DASS questionnaires, or routine RAG suggestions. "
                    "One question only."
                )
            return (
                "Ask directly and sensitively whether they have had thoughts of "
                "hurting themselves or of not being alive. Distinguish passive "
                "death wishes, suicidal thoughts, intent, plan, access to means, "
                "and immediate danger. Do not assume ideation from vague distress. "
                "One question only."
            )
        if action == "medical_urgency":
            return (
                "Give medical-safety guidance for palpitations, shortness of "
                "breath, or tremor: acknowledge anxiety can cause these, but do "
                "not present anxiety as the confirmed cause. Ask whether the "
                "symptoms are happening now and how severe they are, ask about "
                "warning signs, recommend emergency medical help for severe "
                "breathing difficulty, chest pain, fainting, confusion, or "
                "one-sided weakness, and recommend medical evaluation for "
                "recurrent or unexplained symptoms. Do not bury this beneath "
                "ordinary emotional-support questions. One question only."
            )
        if action == "explain_current_understanding":
            symptoms = ", ".join(self.symptoms) or "not yet clear"
            unknowns = []
            if not self.duration:
                unknowns.append("duration")
            if not self.functional_impact:
                unknowns.append("daily functioning")
            if not self.triggers:
                unknowns.append("triggers")
            if not self.frequency:
                unknowns.append("frequency")
            unknown_text = ", ".join(unknowns) or "none major"
            triggers = ", ".join(self.triggers) or "unknown"
            physical_note = ""
            if "physical" in self.symptoms:
                physical_note = (
                    " Include a brief note that palpitations/tremors can have "
                    "medical causes, and recommend medical evaluation if they "
                    "are new, severe, persistent, or concerning; do not "
                    "diagnose."
                )
            performance_note = ""
            if "work or study" in self.triggers:
                performance_note = (
                    " If the context suggests performance/deadline anxiety, "
                    "explain it as a possible stress response (not a "
                    "diagnosis) and prioritize practical strategies: "
                    "preparation, rehearsal, task breakdown, cognitive "
                    "restructuring of fear-of-failure thoughts, and "
                    "breathing/grounding."
                )
            grief_note = ""
            if "loss" in self.triggers:
                grief_note = (
                    " If bereavement is part of the context, acknowledge the "
                    "loss directly and naturally, do not impose a fixed "
                    "timeline for grief, distinguish common grief reactions "
                    "from symptoms that may warrant professional assessment "
                    "(such as severe or persistent functional impairment, "
                    "hopelessness, or self-harm thoughts), and offer only "
                    "supportive, practical steps. Do not present an ML "
                    "severity estimate as a diagnosis."
                )
            return (
                "Explain what you have learned so far. Summarize the symptoms "
                f"actually disclosed: {symptoms}. Summarize the triggers "
                f"actually disclosed: {triggers}. Explain plausible symptom "
                "patterns (for example performance-related anxiety) without "
                "claiming a diagnosis. Clarify what remains "
                f"unknown: {unknown_text}. Explain why professional assessment "
                "may be appropriate." + physical_note + performance_note + grief_note +
                " Give one practical next step. Ask at most one follow-up "
                "question only if needed."
            )
        return ""

    def _next_key(self):
        for dimension, key in self._candidates():
            if key not in self.asked:
                return key
        return "generic"

    def prompt_block(self):
        symptoms = ", ".join(self.symptoms) or "unknown"
        duration = (
            self.duration
            or self.approximate_duration
            or ("vague" if self.duration_vague else "unknown")
        )
        impact = (
            self.functional_impact
            or self.functional_impairment
            or self.functional_impairment_level
            or "unknown"
        )
        if self.severe_functional_impairment:
            impact += " (severe: basic daily activities are hard)"
        if self.work_study_attendance:
            impact += f"; work/study: {self.work_study_attendance}"
        if self.social_withdrawal:
            impact += "; pulled away from people"
        domain = self.domain if self.domain != "unclear" else "unknown"
        lines = [
            "CONVERSATION STATE (structured; 'unknown' means not yet asked, "
            "never assume it)",
            f"- stage: {self.stage}",
            f"- main concern (their words): {self.concern or 'unknown'}",
            f"- symptom pattern, internal reference only (NOT a diagnosis, and "
            f"never name it to the user): {domain}",
            f"- reported symptoms: {symptoms}",
            f"- duration: {duration}",
            f"- frequency: {self.frequency or 'unknown'}",
            f"- functional impact: {impact}",
            f"- events/triggers they mentioned: {', '.join(self.triggers) or 'unknown'}",
        ]
        if self.bereavement or self.bereavement_relationship:
            loss = self.bereavement_relationship or "someone close"
            lines.append(f"- bereavement context: {loss}")
        lines.append(
            f"- physical concerns: "
            f"{', '.join(self.physical_wellbeing_concerns) or 'none reported'}"
        )
        lines.append(f"- safety: {self.safety_status or self.safety}")
        lines.append(f"- current priority: {self.current_priority}")
        lines.append(f"- questionnaire: {self.assessment['status']}")
        if self.interventions:
            last = self.interventions[-1]
            lines.append(
                f"- last suggested step: {last['name']} (tried: "
                f"{last['tried']}, outcome: {last['outcome'] or 'not reported'})"
            )
        else:
            lines.append("- last suggested step: none yet")
        lines.append(
            f"- questions already asked (never ask again): "
            f"{', '.join(self.asked) or 'none'}"
        )
        lines.append(
            "- do not reuse an opening line, empathy phrase or question from "
            "the earlier replies in this conversation"
        )
        if self.cross_chat_memory:
            lines.append(
                "- background from earlier conversations with this same "
                "person (context only: do not quote it, do not bring it up "
                "unless it is clearly relevant, and never treat it as how "
                "they feel now): " + self.cross_chat_memory[:1500]
            )
        return "\n".join(lines)

    def next_crisis_question(self):
        if not self.immediate_danger_assessed:
            return "هل أنت في خطر إنك تأذي نفسك دلوقتي؟"
        if not self.plan_or_intent_assessed:
            return "هل عندك خطة أو نية إنك تنفذ ده؟"
        if not self.means_access_assessed:
            return "هل في وسيلة ممكن تستخدمها متاحة ليك حاليًا؟"
        return "هل أنت لوحدك دلوقتي؟"

    @property
    def question_records(self):
        return self.answered_questions

    @question_records.setter
    def question_records(self, value):
        self.answered_questions = list(value or [])

    @property
    def questions(self):
        return self.answered_questions

    @questions.setter
    def questions(self, value):
        self.answered_questions = list(value or [])

    @property
    def question_history(self):
        return self.answered_questions

    @question_history.setter
    def question_history(self, value):
        self.answered_questions = list(value or [])

    @property
    def question_log(self):
        return self.answered_questions

    @question_log.setter
    def question_log(self, value):
        self.answered_questions = list(value or [])

    @property
    def tracked_questions(self):
        return self.answered_questions

    @tracked_questions.setter
    def tracked_questions(self, value):
        self.answered_questions = list(value or [])

    def as_dict(self):
        return {
            "stage": self.stage,
            "concern": self.concern,
            "domain": self.domain,
            "symptoms": list(self.symptoms),
            "duration": self.duration,
            "approximate_duration": self.approximate_duration,
            "duration_vague": self.duration_vague,
            "frequency": self.frequency,
            "intensity": self.intensity,
            "functional_impact": self.functional_impact,
            "functional_impairment": self.functional_impairment,
            "functional_impairment_level": self.functional_impairment_level,
            "severe_functional_impairment": self.severe_functional_impairment,
            "work_study_attendance": self.work_study_attendance,
            "social_withdrawal": self.social_withdrawal,
            "solution_requested": self.solution_requested,
            "physical_wellbeing_concerns": list(self.physical_wellbeing_concerns),
            "triggers": list(self.triggers),
            "interventions": [dict(item) for item in self.interventions],
            "assessment": dict(self.assessment),
            "safety": self.safety,
            "safety_status": self.safety_status,
            "safety_assessment_status": self.safety_assessment_status,
            "suicidal_ideation_detected": self.suicidal_ideation_detected,
            "crisis_mode_active": self.crisis_mode_active,
            "immediate_danger_assessed": self.immediate_danger_assessed,
            "plan_or_intent_assessed": self.plan_or_intent_assessed,
            "human_support_encouraged": self.human_support_encouraged,
            "emergency_guidance_provided": self.emergency_guidance_provided,
            "means_access_assessed": self.means_access_assessed,
            "crisis_question_step": self.crisis_question_step,
            "current_priority": self.current_priority,
            "user_requested_explanation": self.user_requested_explanation,
            "user_preferred_support_type": self.user_preferred_support_type,
            "explanation_provided": self.explanation_provided,
            "turn": self.turn,
            "asked": list(self.asked),
            "mood": self.mood,
            "loss_of_interest": self.loss_of_interest,
            "sleep_changes": self.sleep_changes,
            "appetite_changes": self.appetite_changes,
            "precipitating_events": list(self.precipitating_events),
            "safety_concerns": list(self.safety_concerns),
            "answered_questions": [dict(item) for item in self.answered_questions],
            "question_records": [dict(item) for item in self.answered_questions],
            "question_tracking": [dict(item) for item in self.answered_questions],
            "previous_questions": list(self.previous_questions),
            "previous_empathy_patterns": list(self.previous_empathy_patterns),
            "significant_life_events": list(self.significant_life_events),
            "bereavement": self.bereavement,
            "bereavement_event": self.bereavement_event,
            "loss_event": self.loss_event,
            "grief_event": self.grief_event,
            "bereavement_relationship": self.bereavement_relationship,
            "current_intent": self.current_intent,
            "intent_signals": list(self.intent_signals),
            "onset_linked_to_loss": self.onset_linked_to_loss,
            "symptom_onset_linked_to_loss": self.symptom_onset_linked_to_loss,
            "event_onset_link": self.event_onset_link,
        }