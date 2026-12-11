"""Conversational replies for emotional support, without an LLM."""

import re

from .safety import detect_language

_TASHKEEL = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")


def fold(text):
    """Normalise Arabic for matching only (never for display)."""
    text = _TASHKEEL.sub("", text or "")
    text = (text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
                .replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و")
                .replace("ئ", "ي"))
    return re.sub(r"\s+", " ", text).strip()


_EGYPTIAN = ("مش", "حاسس", "حاسه", "ده", "دي", "اللي", "بقالي", "دلوقتي",
             "طايق", "خالص", "كده", "بقى", "عشان", "مبقتش", "بتاع", "ازاي",
             "إزاي", "ليه", "فين", "يعني", "شوية", "أوي", "اوي", "هو")
_MSA = ("اشعر", "لست", "لا استطيع", "اعاني", "اود", "باني", "بأنني", "جدا",
        "الذي", "التي", "حياتي", "نفسي", "اصبح", "اشعر انني", "لم اعد",
        "هذه", "هذا", "كانت", "يكون", "مما", "عليه", "فيه")


def detect_register(text, language=None):
    """Return the Arabic register to answer in: eg | msa | en."""
    language = language or detect_language(text)
    if language != "ar":
        return "en"
    folded = fold(text)
    eg = sum(1 for m in _EGYPTIAN if m in folded.split() or m in folded)
    msa = sum(1 for m in _MSA if m in folded)
    if eg and eg >= msa:
        return "eg"
    if msa:
        return "msa"
    return "eg"


_FACET_CUES = {
    "anhedonia": {
        "ar": ("الحاجات اللي كنت بحبها", "مبقتش بستمتع", "مش بستمتع",
               "مفيش حاجه بتفرحني", "فقدت الشغف", "مبقاش يستمتع",
               "مبقيتش بحب حاجه", "مش بحب حاجه", "ملل من كل حاجه",
               "الاستمتاع", "لم اعد استمتع", "بقيت مش مبسوط بحاجه"),
        "en": (r"don'?t enjoy", r"nothing (?:feels|is) (?:good|fun)",
               r"no (?:interest|pleasure)", r"lost interest", r"used to (?:love|enjoy)"),
    },
    "exhaustion": {
        "ar": ("مش طايق", "مش قادر اعمل", "مش قادره اعمل", "مفيش طاقه",
               "تعبان", "مرهق", "مجهد", "مش قادر اقوم", "مش قادره اقوم",
               "بصحى تعبان", "مش قادر اتحرك"),
        "en": (r"exhausted", r"drained", r"no energy", r"so tired",
               r"can'?t get out of bed", r"burn(?:ed|t) out"),
    },
    "sleep": {
        "ar": ("مش نايم", "مش عارف انام", "مش عارفه انام", "مش بنام",
               "بصحى بالليل", "السهر", "بنام متاخر", "نومي"),
        "en": (r"can'?t sleep", r"not sleeping", r"insomnia", r"awake at night",
               r"wake up at night"),
    },
    "anxiety": {
        "ar": ("قلقان", "قلقانه", "متوتر", "متوتره", "خايف", "خايفه",
               "مرعوب", "قلبي بيدق", "مش مرتاح", "حاسس بخوف", "رعب"),
        "en": (r"anxious", r"worried", r"scared", r"on edge", r"panic",
               r"racing thoughts", r"nervous"),
    },
    "low_mood": {
        "ar": ("مخنوق", "مخنوقه", "زهقان", "زهقانه", "مضايق", "مضايقه",
               "متدايق", "متدايقه", "متضايق", "متضايقه", "موجوع", "مكسور",
               "زعلان", "زعلانه", "حزين", "حزينه", "منهار", "فاضي", "فاضيه",
               "تايه", "مش مبسوط", "مش كويس", "بلا معني", "لم اعد"),
        "en": (r"feel(?:ing)? (?:really |very |so )?low", r"really down",
               r"feel(?:ing)? (?:really |very |so )?empty", r"numb", r"sad",
               r"miserable", r"hopeless", r"heartbroken"),
    },
    "isolation": {
        "ar": ("لوحدي", "وحيد", "وحيده", "بعزل نفسي", "بعتزل",
               "مش عايز اشوف حد", "مش عايزه اشوف حد", "ببعد عن الناس",
               "مفيش حد"),
        "en": (r"lonely", r"alone", r"isolat", r"avoid(?:ing)? people",
               r"no one to talk"),
    },
    "self_criticism": {
        "ar": ("فاشل", "فاشله", "مش كفايه", "بكره نفسي", "مليش لازمه",
               "مش نافع", "مش قدها", "عيب فيا"),
        "en": (r"failure", r"worthless", r"hate myself", r"not good enough",
               r"my fault"),
    },
    "work_pressure": {
        "ar": ("الشغل", "شغلي", "الامتحانات", "الدراسه", "الجامعه",
               "المذاكره", "ضغط", "البدجت", "المدير"),
        "en": (r"\bwork\b", r"exams?", r"deadline", r"study", r"university",
               r"my boss"),
    },
    "relationship": {
        "ar": ("مراتي", "جوزي", "خطيبتي", "خطيبي", "صحابي", "اهلي",
               "بابا", "ماما", "سابني", "انفصلت", "خلفه", "بيننا"),
        "en": (r"partner", r"boyfriend", r"girlfriend", r"husband", r"wife",
               r"breakup", r"broke up", r"my family", r"my friend"),
    },
    "grief": {
        "ar": ("مات", "ماتت", "ماته", "وفاه", "وفاة", "فقدان", "مشي من الدنيا",
               "رحل", "رحلت", "توفي", "توفيت", "توفى", "اتوفي", "اتوفت",
               "الله يرحمه", "الله يرحمها", "عزاء", "وحشني", "وحشتني",
               "واحشني", "واحشتني", "مش قادر اتقبل انه مات",
               "فقدت امي", "فقدت ابي", "فقدت بابا", "فقدت ماما",
               "فقدت صديقي", "فقدت شخص", "فقدت لحد", "فقدت عزيز"),
        "en": (r"\bdied\b", r"passed away", r"funeral",
               r"lost (?:someone|a loved one|him|her|them|my (?:father|dad|mother|mom|brother|sister|husband|wife|friend|partner))",
               r"\b(?:grief|grieving|mourning|bereaved|bereavement)\b",
               r"miss (?:him|her|them)"),
    },
}

_FACET_ORDER = ("anhedonia", "exhaustion", "low_mood", "anxiety", "sleep",
                "isolation", "self_criticism", "grief", "relationship",
                "work_pressure")


def _facet_hits(text):
    folded = fold(text)
    lowered = (text or "").lower()
    scores = {}
    for facet in _FACET_ORDER:
        cues = _FACET_CUES[facet]
        hits = sum(1 for cue in cues["ar"] if fold(cue) in folded)
        hits += sum(1 for rx in cues["en"] if re.search(rx, lowered))
        if facet == "grief" and not hits:
            cleaned = folded
            for non_loss in ("فقدت الشغف", "فقدان الشغف", "فقدت الشهيه", "فقدت شغلي"):
                cleaned = cleaned.replace(fold(non_loss), " ")
            if "فقدت" in cleaned:
                hits += 1
        if hits:
            scores[facet] = hits
    return scores


def facets_of(text):
    """Detected facets, most evidence first (ties by _FACET_ORDER)."""
    scores = _facet_hits(text)
    return sorted(scores, key=lambda f: (-scores[f], _FACET_ORDER.index(f)))


ACKS = {
    "anhedonia": {
        "eg": (
            "اللي وصفته مش مجرد تعب عادي — الحاجات اللي كانت بتفرّحك مبقى "
            "ليها طعم، وده بيخلي اليوم كله يبان باهت.",
            "لما حاجة إنت بتحبها تفضل موجودة وإنت مش حاسس بيها، ده إحساس غريب "
            "وموحش، ومش حاجة سهلة تتجاهلها.",
        ),
        "msa": (
            "ما وصفتَه ليس مجرد تعب عابر؛ أن تفقد الأشياء التي كانت تُسعدك "
            "طعمَها يجعل اليوم كله يبدو باهتاً.",
            "أن تبقى الأشياء المحبوبة موجودة دون أن تشعر بها إحساسٌ غريب وموحش، "
            "ولا يمكن تجاهله.",
        ),
        "en": (
            "What you're describing isn't just tiredness — the things that used "
            "to lift you don't any more, and that makes the whole day feel flat.",
            "When something you love is still there but you can't feel it, that's "
            "a strange and lonely thing to carry.",
        ),
    },
    "exhaustion": {
        "eg": (
            "لما أبسط حاجة تبقى شغل كبير، ده مش كسل — الطاقة ببساطة مش موجودة، "
            "وكل حاجة بتاخد منك أكتر من طاقتك.",
            "اللي بتحكيه عن إنك مش قادر تعمل أي حاجة مش ضعف منك؛ إنت بتشتغل "
            "بطاقة شبه خلصت من زمان.",
        ),
        "msa": (
            "أن تصبح أبسط الأمور جهداً كبيراً ليس كسلاً؛ إنها طاقة غائبة أكثر "
            "مما هي إرادة غائبة.",
            "ما تصفه من عجز عن إنجاز أي شيء ليس ضعفاً فيك؛ أنت تعمل بطاقة "
            "شبه منتهية.",
        ),
        "en": (
            "When even small things take everything you have, that's not "
            "laziness — the energy simply isn't there.",
            "Doing anything at all taking this much out of you isn't weakness; "
            "you're running on empty.",
        ),
    },
    "sleep": {
        "eg": (
            "لما النوم ما يجيش والتفكير يفضل شغال بالليل، الصبح بيبقى أصعب قبل "
            "ما يبدأ أصلاً.",
            "قلة النوم بتخلي كل حاجة تانية تقيلة، فشكلك بتدخل يومك وإنت مستنزف "
            "من الليلة اللي فاتت.",
        ),
        "msa": (
            "حين لا يأتي النوم ويبقى التفكير مستمراً ليلاً، يصبح الصباح أثقل قبل "
            "أن يبدأ.",
            "قلة النوم تجعل كل شيء آخر أثقل، فتبدأ يومك مستنزفاً مما سبقه.",
        ),
        "en": (
            "When your head won't switch off at night, the morning gets harder "
            "before it even starts.",
            "Not sleeping makes everything else heavier — you're starting each "
            "day already spent.",
        ),
    },
    "anxiety": {
        "eg": (
            "إنك تكون في حالة ترقب طول الوقت، وكأن حاجة وحشة مستنية، ده بيسحب "
            "من العقل أكتر من أي مجهود بدني.",
            "الإحساس ده مش خوف من حاجة معينة بس؛ أكتر من إن جسمك مش بياخد "
            "إجازة، وده مرهق على المدى الطويل.",
        ),
        "msa": (
            "أن تعيش في حالة ترقّب دائمة، وكأن شيئاً سيئاً ينتظر، يُنهك الذهن "
            "أكثر من أي جهد بدني.",
            "هذا الإحساس ليس خوفاً من شيء محدد فقط؛ يبدو أن جسمك لا يأخذ "
            "استراحة، وذلك مُرهق على المدى الطويل.",
        ),
        "en": (
            "Being on edge all the time, as if something bad is waiting, wears "
            "your mind down faster than physical effort does.",
            "It isn't only fear of one specific thing — your body never seems to "
            "stand down, and that's exhausting over time.",
        ),
    },
    "low_mood": {
        "eg": (
            "الضيق والخَنقة اللي حاسس بيهم دلوقتي إحساس تقيل، ومش حاجة سهلة "
            "تعدّي كده وخلاص.",
            "إنك تكون مخنوق كده من غير ما تبقى فاهم ليه، ده إحساس بيبقى تقيل "
            "على القلب.",
        ),
        "msa": (
            "ذلك الضيق والانقباض الذي تشعر به إحساسٌ ثقيل، وليس أمراً عابراً "
            "يُستهان به.",
            "أن تشعر بهذا الانقباض إحساس يبقى ثقيلاً على النفس ويجعل اليوم "
            "أصعب.",
        ),
        "en": (
            "That heavy, closed-in feeling isn't something to brush off — it "
            "makes sense that it feels like a lot right now.",
            "Feeling this low carries a real weight, and it's hard to carry it "
            "all by yourself.",
        ),
    },
    "isolation": {
        "eg": (
            "إنك تسحب نفسك من الناس مش دايماً اختيار؛ أحياناً بيبقى أسهل من إنك "
            "تشرح أو تتصرف بشكل طبيعي.",
            "القعدة لوحدك بتبان أريح في وقت زي ده، لكنها كمان بتخلي الحمل "
            "أتقل، لأن مفيش حد يشاركك فيه.",
        ),
        "msa": (
            "انسحابك من الناس ليس دائماً اختياراً؛ أحياناً يكون أسهل من الشرح "
            "أو التصنّع.",
            "قد تبدو الوحدة أريح في وقت كهذا، لكنها تجعل الحمل أثقل لأن لا أحد "
            "يشاركك فيه.",
        ),
        "en": (
            "Pulling away from people isn't always a choice — sometimes it's "
            "easier than explaining or pretending.",
            "Being alone can feel safer right now, but it also makes the weight "
            "heavier when nobody shares it.",
        ),
    },
    "self_criticism": {
        "eg": (
            "إنك تكون قاسي على نفسك بالشكل ده بيستهلك طاقة كبيرة، والكلام اللي "
            "بتقوله لنفسك غالباً أقسى من الحقيقة.",
            "واضح إن في صوت جواك بيحاسبك على كل حاجة، وده تعب إضافي فوق اللي "
            "إنت فيه أصلاً.",
        ),
        "msa": (
            "قسوتك على نفسك تستهلك طاقة كبيرة، وغالباً ما يكون ما تقوله لنفسك "
            "أقسى من الواقع.",
            "يبدو أن هناك صوتاً داخلياً يحاسبك على كل شيء، وهذا تعب إضافي فوق "
            "ما أنت فيه.",
        ),
        "en": (
            "Being this hard on yourself takes a lot of energy, and what you tell "
            "yourself is usually harsher than the truth.",
            "There seems to be a voice inside keeping score of everything — "
            "that's extra weight on top of what you're already carrying.",
        ),
    },
    "work_pressure": {
        "eg": (
            "الضغط الجاي من الشغل أو الدراسة بيسحب من الواحد أكتر مما بيبان، "
            "خصوصاً لو مفيش وقت حقيقي للراحة.",
            "إنك تفضل شايل كل ده لوحدك وبتحاول تكمّل، ده مجهود كبير حتى لو "
            "محدش شايفه.",
        ),
        "msa": (
            "ضغط العمل أو الدراسة يستنزف أكثر مما يبدو، خصوصاً مع غياب وقت "
            "حقيقي للراحة.",
            "أن تحمل كل هذا وحدك وتحاول الاستمرار جهد كبير، حتى إن لم يره أحد.",
        ),
        "en": (
            "Pressure from work or study drains more than it looks like, "
            "especially with no real time to recover.",
            "Carrying all of it while trying to keep going is a lot, even if "
            "nobody sees it.",
        ),
    },
    "relationship": {
        "eg": (
            "الموضوع مش خلاف عادي؛ الحاجات اللي بتحصل مع الناس القريبين مننا "
            "بتسيب أثر أعمق بكتير.",
            "لما حد قريب منك يبقى مصدر وجع، ده بيلخبط أكتر من المشاكل العادية، "
            "لأنك مش مستني منه ده.",
        ),
        "msa": (
            "الأمر ليس خلافاً عادياً؛ ما يحدث مع المقرّبين يترك أثراً أعمق بكثير.",
            "حين يصبح شخص قريب مصدر ألم، يكون ذلك أكثر إرباكاً من المشكلات "
            "العادية لأنك لا تتوقعه منه.",
        ),
        "en": (
            "This isn't just an ordinary disagreement — things with the people "
            "close to us land much deeper.",
            "When someone close becomes the source of hurt, it's more confusing "
            "than an ordinary problem, because you didn't expect it from them.",
        ),
    },
    "grief": {
        "eg": (
            "البقاء لله — فقدان حد قريب منك وجعه تقيل، وطبيعي ياخد منك وقت "
            "ومش سهل يتوصف.",
            "فقدان حد عزيز بيفضل مع الواحد ومش بيمشي في خط مستقيم؛ أيام بتعدي "
            "وأيام الحزن بيرجع فيها كأنه لسه حاصل.",
        ),
        "msa": (
            "البقاء لله — فقدان شخص عزيز ألمٌ ثقيل، ولا يُتوقع من الحزن أن "
            "ينتهي بسرعة أو يسير في خط مستقيم.",
            "الحزن على من رحل يبقى مع المرء بطريقة غير مرتّبة، وقد يعود ثقله "
            "في أوقات غير متوقعة.",
        ),
        "en": (
            "I'm very sorry for your loss — grieving someone close carries real "
            "weight, and it doesn't follow any neat timeline.",
            "Grief doesn't move in a straight line — some moments feel steadier, "
            "and others hit just as hard as the beginning.",
        ),
    },
    "generic": {
        "eg": (
            "اللي بتحكيه مش كلام بسيط، وشكلك شايله لوحدك فترة.",
            "واضح إن في حاجة تقيلة شاغلة بالك، ومش لازم تكون مرتبة في دماغك "
            "عشان تتكلم عنها.",
        ),
        "msa": (
            "ما تحكيه ليس أمراً بسيطاً، ويبدو أنك تحمله وحدك منذ فترة.",
            "من الواضح أن هناك ما يثقل بالك، ولا يلزم أن يكون مرتّباً في ذهنك "
            "لتتحدث عنه.",
        ),
        "en": (
            "What you're describing isn't small, and it sounds like you've been "
            "carrying it alone.",
            "Something is clearly weighing on you, and it doesn't have to be "
            "sorted out in your head before you talk about it.",
        ),
    },
}

NORMALISE = {
    "eg": "ومش لازم تكون عارف تفسّر اللي بيحصل معاك، ولا ترتب كلامك قبل ما تحكي.",
    "msa": "ولا يلزم أن تعرف تفسير ما يحدث لك، ولا أن ترتّب كلامك قبل أن تحكي.",
    "en": "You don't have to explain it perfectly or have it sorted before you talk.",
}

QUESTIONS = {
    "duration": {
        "eg": "من إمتى والحكاية دي معاك — أيام، أسابيع، ولا أطول من كده؟",
        "msa": "منذ متى وأنت تشعر بذلك — أيام، أسابيع، أم أطول من ذلك؟",
        "en": "How long has this been going on — days, weeks, longer?",
    },
    "course": {
        "eg": "بقالي فترة دي حالة مستمرة معاك، ولا حصل موقف أو تغيير معين خلاك "
              "تحس كده؟",
        "msa": "هل هذه الحالة مستمرة معك، أم حدث موقف أو تغيّر معيّن جعلك تشعر "
               "بذلك؟",
        "en": "Has this been continuous, or did something happen that changed how "
              "you feel?",
    },
    "trigger": {
        "eg": "في حاجة معينة حصلت قبله، ولا الإحساس ده جالك من غير سبب واضح؟",
        "msa": "هل حدث شيء معيّن قبله، أم جاء هذا الإحساس دون سبب واضح؟",
        "en": "Did something happen before it started, or did it come on without a "
              "clear reason?",
    },
    "functioning": {
        "eg": "النهار بيعدي إزاي معاك دلوقتي — بتقدر تخلّص شغلك وواجباتك، ولا بقى "
              "صعب؟",
        "msa": "كيف يمر يومك الآن — هل تستطيع إنجاز عملك وواجباتك، أم صار ذلك "
               "صعباً؟",
        "en": "How are your days actually going — can you get through work and "
              "daily tasks, or has that gotten hard?",
    },
    "sleep": {
        "eg": "النوم عامل معاك إيه الفترة دي — بتنام، ولا بتفضل صاحي تفكر؟",
        "msa": "كيف نومك هذه الفترة — هل تنام، أم تبقى مستيقظاً تفكّر؟",
        "en": "How's sleep been — are you getting any, or lying awake thinking?",
    },
    "social": {
        "eg": "بتشوف أصحابك أو حد من أهلك الفترة دي، ولا بتميل تقعد لوحدك أكتر؟",
        "msa": "هل ترى أصدقاءك أو أحداً من أهلك هذه الفترة، أم تميل إلى العزلة "
               "أكثر؟",
        "en": "Are you seeing friends or family these days, or leaning toward "
              "keeping to yourself?",
    },
    "support": {
        "eg": "في حد قريب منك يعرف إنك حاسس كده، ولا لسه محتفظ بيه لنفسك؟",
        "msa": "هل يعرف أحد قريب منك أنك تشعر بذلك، أم ما زلت تحتفظ به لنفسك؟",
        "en": "Does anyone close to you know how you've been feeling, or have you "
              "kept it to yourself?",
    },
    "anhedonia": {
        "eg": "الحاجات اللي كانت بتفرّحك — لسه بتعملها أحياناً، ولا بقيت بعيد "
              "عنها خالص؟",
        "msa": "الأشياء التي كانت تُسعدك — هل ما زلت تفعلها أحياناً، أم ابتعدت "
               "عنها تماماً؟",
        "en": "The things that used to lift you — are you still doing any of them, "
              "or have you drifted away from all of it?",
    },
    "exhaustion": {
        "eg": "التعب ده ثابت معاك، ولا في أوقات بيخف فيها شوية؟",
        "msa": "هل هذا التعب ثابت معك، أم يخفّ قليلاً في بعض الأوقات؟",
        "en": "Is the tiredness constant, or does it lift a little at times?",
    },
    "anxiety": {
        "eg": "الإحساس ده بييجي في أوقات معينة، ولا معاك طول اليوم؟",
        "msa": "هل يأتي هذا الإحساس في أوقات معيّنة، أم يرافقك طول اليوم؟",
        "en": "Does it come in certain situations, or is it with you most of the "
              "day?",
    },
    "sleep_facet": {
        "eg": "إيه أكتر حاجة بتخليك مش قادر تنام — التفكير، ولا جسمك مش مرتاح؟",
        "msa": "ما أكثر ما يمنعك من النوم — التفكير، أم عدم راحة الجسم؟",
        "en": "What keeps you awake most — your thoughts, or your body not "
              "settling?",
    },
    "isolation": {
        "eg": "بعدك عن الناس ده جديد عليك، ولا بقى طبع فيك من زمان؟",
        "msa": "هل هذا البعد عن الناس جديد عليك، أم أصبح عادة قديمة؟",
        "en": "Is pulling away new for you, or has it been like this for a long "
              "time?",
    },
    "self_criticism": {
        "eg": "الكلام القاسي ده على نفسك — إنت اللي بتقوله، ولا حاسس إنه جاي من "
              "حواليك؟",
        "msa": "هذا الكلام القاسي على نفسك — هل تقوله أنت، أم تشعر أنه يأتي من "
               "محيطك؟",
        "en": "That harsh voice — is it yours, or does it feel like it comes from "
              "around you?",
    },
    "work_pressure": {
        "eg": "الضغط كله جاي من الشغل أو الدراسة، ولا في حاجات تانية بتزيده؟",
        "msa": "هل الضغط كله من العمل أو الدراسة، أم هناك أمور أخرى تزيده؟",
        "en": "Is the pressure all from work or study, or is something else adding "
              "to it?",
    },
    "relationship": {
        "eg": "الموقف ده لسه شغال، ولا خلص وبقالك وقت بتفكر فيه؟",
        "msa": "هل الموقف ما زال قائماً، أم انتهى وبقيت تفكر فيه؟",
        "en": "Is the situation still going on, or is it over and you're left "
              "thinking about it?",
    },
    "grief": {
        "eg": "تحب تحكيلي عن الشخص اللي فقدته، ولا إيه أكتر حاجة تقيلة عليك اليومين دول؟",
        "msa": "هل تود التحدث عمّن فقدته، أم ما أكثر ما يثقل عليك هذه الأيام؟",
        "en": "Would you like to talk about who you lost, or what feels heaviest right now?",
    },
    "frequency": {
        "eg": "الإحساس ده بيجيلك كل يوم، ولا بييجي ويروح؟",
        "msa": "هل يأتيك هذا الإحساس كل يوم، أم يجيء ويذهب؟",
        "en": "Is this with you most days, or does it come and go?",
    },
    "appetite": {
        "eg": "الأكل عامل معاك إيه الفترة دي — نفسك مسدودة، ولا بتاكل أكتر من "
              "العادي؟",
        "msa": "كيف حال أكلك هذه الفترة — هل انسدّت شهيتك، أم تأكل أكثر من "
               "المعتاد؟",
        "en": "How's eating been — has your appetite dropped, or are you eating "
              "more than usual?",
    },
    "concentration": {
        "eg": "بتقدر تركّز في حاجة، ولا دماغك مش ماسكة أي حاجة الفترة دي؟",
        "msa": "هل تستطيع التركيز، أم ذهنك لا يستقر على شيء هذه الفترة؟",
        "en": "Can you concentrate on anything, or does your head slip off "
              "everything these days?",
    },
    "physical": {
        "eg": "في حاجة في جسمك مع الإحساس ده — زي دقة قلب سريعة، أو شدّ في "
              "الصدر، أو صداع؟",
        "msa": "هل يصاحب هذا الإحساس شيء في جسدك — تسارع في القلب، أو شدّ في "
               "الصدر، أو صداع؟",
        "en": "Does anything happen in your body with it — racing heart, tight "
              "chest, headaches?",
    },
    "avoidance": {
        "eg": "في مواقف بتحاول تتجنبها بسبب الإحساس ده؟",
        "msa": "هل تتجنّب مواقف معيّنة بسبب هذا الإحساس؟",
        "en": "Are there situations you've started avoiding because of it?",
    },
    "coping": {
        "eg": "لما الإحساس ده يزيد، بتعمل إيه عادةً عشان تعدّي؟",
        "msa": "حين يشتد هذا الإحساس، ماذا تفعل عادةً لتتجاوزه؟",
        "en": "When it gets stronger, what do you usually do to get through it?",
    },
    "progress": {
        "eg": "جرّبت الحاجة اللي اتكلمنا عنها؟ وإيه اللي حصل معاك؟",
        "msa": "هل جرّبت ما تحدثنا عنه؟ وماذا حدث معك؟",
        "en": "Did you get a chance to try what we talked about — how did it go?",
    },
    "generic": {
        "eg": "تحب تحكيلي إيه أكتر حاجة تقيلة عليك دلوقتي؟",
        "msa": "ما أثقل شيء عليك الآن، إن أردت أن تحكي؟",
        "en": "What's weighing on you most right now?",
    },
}

_FACET_QUESTION = {
    "anhedonia": "anhedonia",
    "exhaustion": "exhaustion",
    "anxiety": "anxiety",
    "sleep": "sleep_facet",
    "isolation": "isolation",
    "self_criticism": "self_criticism",
    "work_pressure": "work_pressure",
    "relationship": "relationship",
    "grief": "grief",
}

_DURATION_CUES = ("بقالي", "من فتره", "فتره", "اسبوع", "اسبوعين", "اسابيع",
                  "شهر", "شهرين", "شهور", "سنه", "سنتين", "سنين", "يومين",
                  "كام يوم", "من زمان", "لسه", "طول")
_VAGUE_DURATION = ("بقالي فتره", "من فتره", "فتره")
_DURATION_CUES_EN = (r"(?:for\s+)?(?:a few |several |some |two |three |\d+ )?(?:days|weeks|months|years)",
                     r"lately", r"recently", r"since ")


def _said(text, cues):
    folded = fold(text)
    return any(fold(c) in folded for c in cues)


def _mentions_duration(text, language):
    if language == "ar":
        return _said(text, _DURATION_CUES)
    lowered = (text or "").lower()
    return any(re.search(rx, lowered) for rx in _DURATION_CUES_EN)


def _vague_duration(text):
    return _said(text, _VAGUE_DURATION)


def _history_text(history):
    return " ".join(
        (m.get("content") or "") for m in (history or [])
        if m.get("role") == "assistant"
    )


def _pick_ack(facets, register, used, said_before):
    candidates = (["grief"] if "grief" in facets else []) + [f for f in facets if f != "grief"] + ["generic"]
    for facet in candidates:
        options = ACKS.get(facet, ACKS["generic"]).get(register) or ACKS["generic"]["en"]
        for index, option in enumerate(options):
            key = f"ack:{facet}:{index}"
            if key in used or option[:24] in said_before:
                continue
            return key, option
    continuity = {
        "eg": "لسه فاكر اللي حكيته قبل كده، ومش محتاج تعيده.",
        "msa": "ما زلت أتذكّر ما حكيته سابقاً، ولا حاجة لإعادة ذكره.",
        "en": "I still remember what you said earlier — you don't need to repeat it.",
    }
    return "ack:continuity", continuity[register]


def _pick_question(facets, register, text, language, asked):
    vague = _vague_duration(text)
    long_enough = _mentions_duration(text, language)

    order = []
    if "grief" in facets and not long_enough and "duration" not in asked:
        order.append("duration")
    if vague and "course" not in asked and "grief" not in facets:
        order.append("course")
    for facet in facets:
        key = _FACET_QUESTION.get(facet)
        if key:
            order.append(key)
    if not long_enough:
        order.append("duration")
    order.extend(["trigger", "course", "duration", "functioning", "sleep",
                  "social", "support", "generic"])

    for key in order:
        if key in asked:
            continue
        planted = QUESTIONS.get(key)
        if planted:
            return key, planted[register]
    return None, None


def _grief_ack_for_turn(text, register, used, said_before, conv_state):
    folded = fold(text)
    lowered = (text or "").lower()
    mentions_two_weeks = (
        "اسبوعين" in folded
        or bool(re.search(r"\b(?:two|2)\s+weeks?\b", lowered))
    )
    if mentions_two_weeks and "ack:grief:two_weeks" not in used:
        opts = {
            "eg": "البقاء لله — فقدان حد قريب وجعه تقيل، وأسبوعين وقت قصير جداً على وجع زي ده.",
            "msa": "البقاء لله — فقدان شخص عزيز ألمٌ ثقيل، وأسبوعان مدة قصيرة جداً أمام وجع كهذا.",
            "en": "I'm very sorry for your loss — two weeks is still very early, and grief doesn't follow any fixed timeline.",
        }
        return "ack:grief:two_weeks", opts[register]
    return None, None


def compose_support(message, language=None, history=None, state=None,
                    conv_state=None, intent=None, preselected_question=None):
    """Compose one support reply; `state` and `conv_state` persist across turns."""
    text = message or ""
    language = language or detect_language(text)
    register = (
        getattr(conv_state, "register", None)
        or detect_register(text, language)
    )
    state = state if state is not None else {}
    used = set(state.get("used") or [])
    if conv_state is not None:
        used |= set(getattr(conv_state, "previous_empathy_patterns", []) or [])
    said_before = _history_text(history)

    folded = fold(text)
    if any(fold(cue) in folded for cue in ("من ساعة اللي حصل", "من بعد اللي حصل")):
        ack = "واضح إن اللي حصل ساب أثر كبير عليك."
        question = "لو مرتاح تحكيلي، إيه اللي حصل؟"
        state["used"] = sorted(used | {"event:ack"})
        state["asked"] = sorted(set(state.get("asked") or []) | {"event"})
        return f"{ack}\n\n{question}"

    facets = facets_of(text)
    if conv_state is not None and getattr(conv_state, "bereavement", False) \
            and "grief" not in facets and not facets:
        facets = ["grief"]

    ack_key, ack = (None, None)
    if "grief" in facets:
        ack_key, ack = _grief_ack_for_turn(text, register, used, said_before, conv_state)
    if ack is None:
        ack_key, ack = _pick_ack(facets, register, used, said_before)
    used.add(ack_key)

    parts = [ack]
    first_support_turn = not state.get("normalised")
    if first_support_turn and (len(facets) >= 2 or _vague_duration(text)):
        parts.append(NORMALISE[register])
        state["normalised"] = True

    asked = set(state.get("asked") or [])
    if conv_state is not None:
        asked |= set(getattr(conv_state, "asked", []) or [])
        asked |= set(getattr(conv_state, "previous_questions", []) or [])

    q_key, question = None, None
    if preselected_question is not None:
        cand_key, cand_q = preselected_question
        if cand_q and cand_key not in asked and cand_q not in said_before:
            q_key, question = cand_key, cand_q

    if question is None:
        if conv_state is not None:
            q_key, question = conv_state.next_question()
        else:
            q_key, question = _pick_question(facets, register, text, language, asked)

    if q_key is not None:
        asked.add(q_key)
    if question and question not in said_before:
        parts.append(question)

    state["used"] = sorted(used)
    state["asked"] = sorted(asked)
    state["register"] = register
    return "\n\n".join(parts)