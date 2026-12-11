"""Scripted replies used where generation is not appropriate or not available.

Greetings, small talk and clarifications are fixed strings. Emotional support
is *composed* per message by `conversation.compose_support` (facet detection,
dialect matching, and a memory of what was already said and asked) instead of
one paragraph repeated verbatim to everyone.

None of these strings makes a medical claim, so nothing here needs citing.
"""

from .conversation import compose_support

GREETINGS = {
    "en": [
        "Hey — good to see you. I'm here to talk about how you're doing, or to "
        "explain mental-health topics from vetted sources. How are you feeling today?",
        "Hello. I'm SANO. We can talk about whatever is going on, or I can look "
        "something up for you. What's on your mind?",
    ],
    "ar": [
        "أهلاً بيك. أنا سانو — ممكن نتكلم عن اللي حاسس بيه، أو أشرح لك موضوع نفسي "
        "من مصادر موثوقة. عامل إيه النهاردة؟",
        "أهلاً. أنا سانو. تحب نتكلم عن يومك، ولا عندك سؤال معين؟",
    ],
}

SMALLTALK = {
    ("en", "thanks"): "You're welcome. I'm here whenever you feel like talking.",
    ("ar", "thanks"): "العفو. أنا هنا وقت ما تحب تتكلم.",
    ("en", "bye"): "Take care of yourself — come back any time.",
    ("ar", "bye"): "خلي بالك من نفسك، وارجع أي وقت.",
    ("en", "ack"): "Okay. What would you like to talk about?",
    ("ar", "ack"): "تمام. تحب نتكلم عن إيه؟",
    ("en", "laugh"): "I'm here when you want to talk.",
    ("ar", "laugh"): "أنا هنا لو حبيت تتكلم.",
}

CLARIFY = {
    "en": "I didn't catch that — could you tell me a bit more about what you're "
          "feeling, or what you'd like to know?",
    "ar": "مش فهمت رسالتك دي. ممكن تقولي أكتر إنت حاسس بإيه، أو عايز تعرف إيه؟",
}



NO_COVERAGE = {
    "en": "My sources don't cover that, so I'd rather not guess. Tell me a bit "
          "more and I can try a different angle — or we can just talk about how "
          "you're doing.",
    "ar": "المصادر اللي عندي مش بتغطي الموضوع ده، ومش عايز أجاوب من غير مصدر. "
          "لو توضح لي أكتر ممكن أدور من زاوية تانية، أو نتكلم عن اللي حاسس بيه.",
}

UNAVAILABLE = {
    "en": "I found sources for this, but I can't turn them into an answer "
          "because no language model is connected to this build. Rather than "
          "paste raw document excerpts as if they were an answer: connect a "
          "model in Settings → Test connection, then ask again.",
    "ar": "لقيت مصادر مناسبة، لكن مش قادر أحوّلها لإجابة لأن مفيش موديل لغوي "
          "متوصل بالنسخة دي. مش هعرض مقتطفات خام كأنها إجابة — وصّل موديل من "
          "الإعدادات وبعدها اسأل تاني.",
}

NO_ANSWERS = {
    "en": "Scores come from the DASS-42 questionnaire itself: tap the "
          "checklist icon next to the message box, answer the 42 statements, "
          "and I'll show your bands. Severity can't be estimated from a "
          "normal message.",
    "ar": "الدرجات بتتحسب من استبيان DASS-42 نفسه: اضغط على أيقونة الاختبار "
          "جنب مربع الكتابة وجاوب على الـ42 جملة، وبعدها أعرض لك الدرجات. "
          "مش ممكن أقدّر الشدة من رسالة عادية.",
}


def greeting(language, variant=0):
    options = GREETINGS.get(language, GREETINGS["en"])
    return options[variant % len(options)]


def smalltalk(language, subkind):
    return SMALLTALK.get((language, subkind)) or SMALLTALK[("en", "ack")]


def clarify(language):
    return CLARIFY.get(language, CLARIFY["en"])


def support(language, message=None, history=None, state=None,
            conv_state=None, intent=None, preselected_question=None):
    """Compose a support reply for this message, this dialect, this turn."""
    return compose_support(
        message or "", language=language, history=history, state=state,
        conv_state=conv_state, intent=intent,
        preselected_question=preselected_question,
    )


def no_coverage(language):
    return NO_COVERAGE.get(language, NO_COVERAGE["en"])


UNAVAILABLE_BY_STATUS = {
    "daily_quota_exhausted": {
        "en": (
            "I found relevant sources for this, but the configured language "
            "model has exhausted its daily usage quota, so I can't generate a "
            "full answer right now. You can try again after the quota resets "
            "or switch to another endpoint/model in Settings."
        ),
        "ar": (
            "لقيت مصادر مناسبة للموضوع ده، لكن الموديل اللغوي خلّص حصته "
            "اليومية دلوقتي، فمش قادر أكتب إجابة كاملة منه حالياً. تقدر تجرب "
            "تاني بعد ما الحصة تتجدد أو تختار موديل تاني من الإعدادات."
        ),
    },
    "rate_limited": {
        "en": (
            "I found relevant sources for this, but the language model is "
            "temporarily rate-limited right now. Please wait a moment and ask "
            "again."
        ),
        "ar": (
            "لقيت مصادر مناسبة للموضوع ده، لكن الموديل اللغوي عليه ضغط طلبات "
            "مؤقت دلوقتي. جرب تسأل تاني بعد لحظة."
        ),
    },
    "authentication_failed": {
        "en": (
            "I found relevant sources for this, but authentication with the "
            "configured language model failed. Check the API key in Settings."
        ),
        "ar": (
            "لقيت مصادر مناسبة للموضوع ده، لكن تعذر التحقق من مفتاح الموديل "
            "اللغوي. راجع المفتاح في الإعدادات."
        ),
    },
    "provider_outage": {
        "en": (
            "I found relevant sources for this, but the language model provider "
            "is temporarily unreachable right now. Please try again shortly."
        ),
        "ar": (
            "لقيت مصادر مناسبة للموضوع ده، لكن مزود الموديل اللغوي غير متاح "
            "مؤقتاً دلوقتي. جرب تاني بعد شوية."
        ),
    },
}


def unavailable(language, llm_status=None):
    if llm_status in UNAVAILABLE_BY_STATUS:
        by_lang = UNAVAILABLE_BY_STATUS[llm_status]
        return by_lang.get(language, by_lang["en"])
    return UNAVAILABLE.get(language, UNAVAILABLE["en"])


def no_answers(language):
    return NO_ANSWERS.get(language, NO_ANSWERS["en"])


ASSESSMENT_OFFER = {
    "ar": (
        "في استبيان قصير معتمد (DASS-42، 42 سؤال) بيقيس شدة الأعراض في آخر "
        "أسبوع، ونتيجته تقدير ذاتي مش تشخيص. اختياري تماماً، ومش لازم تعمله "
        "عشان نكمل كلام.\n\nتحب نعمله؟"
    ),
    "en": (
        "There's a short validated questionnaire (DASS-42, 42 items) that "
        "measures how strong these experiences have been over the past week. "
        "It gives a self-report severity band, not a diagnosis, and it's "
        "completely optional — we can keep talking either way.\n\nWould you "
        "like to do it?"
    ),
}

ASSESSMENT_INVITE = {
    "ar": (
        "تمام. هيظهر لك تحت الرسالة دي زرار «ابدأ اختبار DASS-42»، وفي "
        "أيقونة الاختبار جنب مربع الكتابة كمان. هتجاوب على 42 جملة واحدة "
        "واحدة، كل جملة من 1 لـ4 حسب انطباقها عليك في آخر أسبوع، وبعدها "
        "أعرض لك الدرجات. ولو غيرت رأيك في أي وقت، عادي — نكمل كلام."
    ),
    "en": (
        "Okay. A \"Take the DASS-42\" button will appear right under this "
        "message (and there's a checklist icon next to the message box too). "
        "You'll answer 42 short statements one at a time, each from 1 to 4 "
        "for how much it applied to you in the past week, and then I'll show "
        "your scores. If you change your mind at any point, that's fine — we "
        "just keep talking."
    ),
}

INTERVENTION_UNAVAILABLE = {
    "ar": (
        "محتاج أفهم أكتر عن اللي بتحس بيه قبل ما أقترح حاجة محددة، عشان مش "
        "عايز أرمي اقتراح عام مش مناسب لحالتك."
    ),
    "en": (
        "I want to understand this a bit better before suggesting something "
        "specific — I'd rather not hand you a generic tip that doesn't fit."
    ),
}

REFERRAL = {
    "ar": (
        "وخد في اعتبارك إن الكلام مع طبيب أو معالج نفسي مؤهل خطوة عملية، مش "
        "آخر حل. لو حبيت، أقدر أساعدك تجهز اللي هتقوله: إيه أكتر حاجة مضايقاك، "
        "من إمتى، وإيه اللي جرّبته."
    ),
    "en": (
        "Talking to a qualified doctor or therapist is a practical step, not a "
        "last resort. If it helps, I can help you prepare what to say: what's "
        "bothering you most, how long it's been going on, and what you've "
        "already tried."
    ),
}


def assessment_offer(language):
    return ASSESSMENT_OFFER.get(language, ASSESSMENT_OFFER["en"])


def assessment_invite(language):
    return ASSESSMENT_INVITE.get(language, ASSESSMENT_INVITE["en"])


def intervention_unavailable(language):
    return INTERVENTION_UNAVAILABLE.get(language, INTERVENTION_UNAVAILABLE["en"])


def referral(language):
    return REFERRAL.get(language, REFERRAL["en"])


def talk_support(language, state=None):
    """Natural response when the user asks simply to talk or be heard."""
    register = getattr(state, "register", None) or ("en" if language != "ar" else "eg")
    bereavement = bool(getattr(state, "bereavement", False))
    if register == "eg":
        if bereavement:
            return (
                "مش لازم تدور على حلول أو كلام مرتب دلوقتي — خد راحتك واتكلم عن "
                "اللي حاسس بيه أو عن الشخص اللي فقدته بالطريقة اللي تريحك، وأنا "
                "سامعك."
            )
        return (
            "أكيد — مش لازم ندور على حلول دلوقتي ولا ترتب كلامك. احكيلي اللي "
            "في بالك براحتك، وأنا سامعك."
        )
    if register == "msa":
        if bereavement:
            return (
                "لا حاجة لأن تبحث عن حلول الآن أو ترتّب كلماتك؛ خذ وقتك "
                "وتحدّث عمّا تشعر به أو عمّن فقدته كما تشاء."
            )
        return (
            "بالتأكيد — لا يلزم أن نبحث عن حلول الآن. تحدّث عمّا يدور في "
            "ذهنك بحرية، وأنا أصغي إليك."
        )
    if bereavement:
        return (
            "You don't have to look for solutions or organize your thoughts "
            "right now. Take your time and talk about what you're feeling or "
            "the person you lost in whatever way feels easiest."
        )
    return (
        "Of course — we don't have to jump to advice or fix anything right now. "
        "Say whatever is on your mind at your own pace."
    )


def emotional_difficulty(language, state=None):
    """Response when the user says they find it hard to talk or find words."""
    register = getattr(state, "register", None) or ("en" if language != "ar" else "eg")
    bereavement = bool(getattr(state, "bereavement", False))
    if register == "eg":
        if bereavement:
            return (
                "طبيعي جداً إن الكلام يبقى صعب بعد فقدان حد قريب، ومش مطلوب "
                "منك تشرح كل حاجة دلوقتي. لو حابب تقعد ساكت شوية أو تكتب كلمة "
                "أو اتنين عن اللي تقيل عليك النهاردة، أنا موجود ومفيش أي استعجال."
            )
        return (
            "عادي جداً إن الكلام يقف أو يبقى صعب أحياناً — مش لازم ترتب كل "
            "حاجة أو تحكي بالتفصيل دلوقتي. خد وقتك، ولما تحس إنك قادر تكتب "
            "حتى جملة بسيطة، نكمّل منها."
        )
    if register == "msa":
        if bereavement:
            return (
                "من الطبيعي تماماً أن يصعب الكلام بعد فقدان شخص عزيز، ولا يلزم "
                "أن تشرح كل شيء الآن. خذ وقتك، واكتب فقط ما تستطيعه متى شعرت "
                "بالاستعداد."
            )
        return (
            "من الطبيعي أن يثقل الكلام أحياناً؛ لا يلزم أن ترتّب كل شيء أو "
            "تشرحه الآن. خذ وقتك، ويمكننا المتابعة متى أردت."
        )
    if bereavement:
        return (
            "It's completely understandable that words feel hard to find after "
            "a loss — you don't have to explain everything at once. Take your "
            "time, and share only as much or as little as feels manageable."
        )
    return (
        "It's completely okay if it's hard to put things into words right now. "
        "There's no rush to explain everything — you can say just a little, or "
        "take a breather and come back when it feels easier."
    )


def _grief_advice_reply(register, state=None):
    """Gentle, evidence-informed grief practical guidance without productivity push."""
    asked = set(getattr(state, "asked", []) or [])
    approx = getattr(state, "approximate_duration", None)
    if register == "eg":
        intro = (
            "بعد فقدان حد عزيز، مفيش خطوات سريعة تمسح الوجع — والحزن طبيعي "
            "ياخد وقته ومفيش جدول زمني محدد يخليه يخلص"
            + (" (أسبوعين لسه وقت قريب جداً)." if approx == "approximately two weeks" else ".")
            + " بس لو عايز حاجات هادية وبسيطة تسندك اليومين دول من غير ضغط:"
        )
        steps = (
            "• ركّز على الأساسيات البسيطة: اشرب مية كويس، كل حاجة خفيفة حتى لو مفيش نفس، وخد راحة على قد ما تقدر.\n"
            "• متشيلش ده لوحدك: قرّب من حد قريب بترتاحله من أهلك أو صحابك حتى لو مجرد وجوده معاك من غير كلام كتير.\n"
            "• ادي لنفسك مساحة تحس بالحزن وقت ما ييجي من غير ما تستعجل على نفسك؛ ولو حابب تحكي عن الشخص اللي فقدته، اتكلم عنه وقت ما تحب."
        )
        follow = (
            "لو تحب، إيه أكتر حاجة من دول تحس إنها ممكنة النهاردة — ولا في حد قريب جنبك الأيام دي؟"
            if "support" not in asked
            else "لو تحب، أي خطوة من دول تحس إنها أخف عليك تبدأ بيها النهاردة؟"
        )
        return f"{intro}\n\n{steps}\n\n{follow}"
    if register == "msa":
        intro = (
            "بعد فقدان شخص عزيز، لا توجد خطوات سريعة تُنهي الألم، ولا يسير "
            "الحزن وفق جدول زمني محدد"
            + (" — وأسبوعان ما زالا وقتاً مبكراً جداً." if approx == "approximately two weeks" else ".")
            + " لكن هذه خطوات هادئة واختيارية قد تسندك الآن دون ضغط:"
        )
        steps = (
            "• حافظ على الأساسيات البسيطة: شرب الماء، وجبة خفيفة حتى مع ضعف الشهية، والراحة قدر الإمكان.\n"
            "• لا تبقَ وحدك طوال الوقت: اقضِ وقتاً مع شخص تثق به من الأهل أو الأصدقاء، ولو بصمت مريح.\n"
            "• امنح نفسك مساحة للحزن دون استعجال، وتحدّث عمّن فقدته متى رغبت في ذلك."
        )
        follow = (
            "أيٌّ من هذه الخطوات البسيطة يبدو أقرب لقدرتك اليوم؟"
        )
        return f"{intro}\n\n{steps}\n\n{follow}"
    intro = (
        "After losing someone close, there's no quick fix — and grief doesn't "
        "follow a fixed timeline"
        + (" (two weeks is still very early)." if approx == "approximately two weeks" else ".")
        + " If you'd like a few gentle, optional ways to take care of yourself right now:"
    )
    steps = (
        "• Keep basic needs simple: drink water, have something light to eat even if your appetite is low, and rest when you can.\n"
        "• Lean on supportive company: spend time around someone you trust, even if you don't feel like talking much.\n"
        "• Give yourself room to grieve without rushing yourself, and talk about the person you lost whenever you want to."
    )
    follow = (
        "Do you have someone close around you right now, or which of those feels easiest today?"
        if "support" not in asked
        else "Which of those gentle steps feels most doable today?"
    )
    return f"{intro}\n\n{steps}\n\n{follow}"


def practical_advice(language, state=None, plan=None, intent=None):
    """Domain-aware practical steps when the user asks what to do / where to start."""
    from .interventions import CATALOGUE

    register = getattr(state, "register", None) or ("en" if language != "ar" else "eg")
    domain = getattr(plan, "domain", None) or getattr(state, "domain", None) or "unclear"
    if getattr(state, "bereavement", False) or domain == "grief":
        return _grief_advice_reply(register, state=state)

    entry = CATALOGUE.get(domain) or CATALOGUE["unclear"]
    if register == "eg":
        steps = entry.get("steps_ar") or [entry["step_ar"]]
        bullets = "\n".join(f"• {s}" for s in steps[:3])
        if domain == "anxiety" or domain == "performance_anxiety":
            intro = "عشان تهدّي التوتر والقلق دلوقتي، خلّينا نبدأ بخطوات بسيطة وواضحة:"
        elif domain == "stress":
            intro = "لما الضغط يزيد، أفضل بداية إننا نخفف الحمل لخطوات صغيرة:"
        elif domain == "depression":
            intro = "لما الطاقة تبقى قليلة، مفيش داعي لخطة كبيرة — خلّينا نبدأ بحاجة بسيطة:"
        else:
            intro = "من غير ما تضغط على نفسك بخطة كبيرة، دي خطوات بسيطة تقدر تبدأ بيها دلوقتي:"
        follow = "تحب تجرب خطوة واحدة من دول النهاردة، ولا في حاجة معينة حاسس إنها أصعب عليك؟"
        return f"{intro}\n\n{bullets}\n\n{follow}"

    if register == "msa":
        steps = entry.get("steps_msa") or entry.get("steps_ar") or [entry["step_ar"]]
        bullets = "\n".join(f"• {s}" for s in steps[:3])
        intro = "إليك خطوات عملية بسيطة وهادئة يمكنك البدء بإحداها الآن:"
        follow = "أي خطوة من هذه الخطوات تشعر أنها الأنسب لك لتجربتها اليوم؟"
        return f"{intro}\n\n{bullets}\n\n{follow}"

    steps = entry.get("steps_en") or [entry["step_en"].capitalize()]
    bullets = "\n".join(f"• {s}" for s in steps[:3])
    if domain in ("anxiety", "performance_anxiety"):
        intro = "To help your body and mind settle right now, here are a few simple places to start:"
    elif domain == "stress":
        intro = "When pressure piles up, starting small helps more than trying to fix everything at once:"
    elif domain == "depression":
        intro = "When energy is low, you don't need a big plan — here are a few gentle starting points:"
    else:
        intro = "Without putting pressure on yourself for a huge plan, here are a few practical places to start:"
    follow = "Would one of those feel doable today, or is something specific getting in the way?"
    return f"{intro}\n\n{bullets}\n\n{follow}"


def intervention(language, plan, state=None):
    """Explain one retrieved protocol and practical first step(s).

    The protocol name and steps come from the retrieved material's catalogue
    entry; the caller attaches citations only when a model wrote the answer
    from those chunks. Without a model this is a scripted suggestion, not an
    evidence claim.
    """
    register = getattr(state, "register", None) or ("en" if language != "ar" else "eg")
    if getattr(plan, "domain", None) == "grief":
        return _grief_advice_reply(register, state=state)
    if language == "ar":
        steps = plan.steps(language, register=register) if hasattr(plan, "steps") else []
        if len(steps) >= 2 and getattr(plan, "user_intent", None) in (
            "practical_advice_request", "exercise_request"
        ):
            bullets = "\n".join(f"• {s}" for s in steps[:3])
            return (
                f"من اللي حكيته، نقدر نبدأ بحاجة مناسبة لحالتك زي {plan.name_ar}:\n\n"
                f"{bullets}\n\n"
                "مش مطلوب تعمل كل حاجة مرة واحدة — خطوة واحدة كفاية للبداية. "
                "أي واحدة تحس إنها أنسب ليك النهاردة؟"
            )
        return (
            "من اللي حكيته، أنسب حاجة نبدأ بيها هي "
            f"{plan.name_ar}.\n\n{plan.step_ar}.\n\n"
            "مش مطلوب تعمل كل حاجة مرة واحدة — خطوة واحدة كفاية للبداية. "
            "تحب تجربها وتقوللي حصل إيه؟"
        )
    steps = plan.steps(language, register=register) if hasattr(plan, "steps") else []
    if len(steps) >= 2 and getattr(plan, "user_intent", None) in (
        "practical_advice_request", "exercise_request"
    ):
        bullets = "\n".join(f"• {s}" for s in steps[:3])
        return (
            f"From what you've described, {plan.name_en} is a fitting place to start:\n\n"
            f"{bullets}\n\n"
            "You don't have to do all of it at once — one step is enough to start. "
            "Which one feels easiest to try today?"
        )
    return (
        f"From what you've described, the most fitting place to start is "
        f"{plan.name_en}.\n\n{plan.step_en.capitalize()}.\n\n"
        "You don't have to do all of it at once — one step is enough to start. "
        "Would you try it and tell me how it goes?"
    )


def follow_up(language, intervention_name=None, outcome=None, attempt=1,
              progressed=False):
    """Acknowledge only the outcome the user actually reported."""
    if language == "ar":
        if outcome == "better":
            head = ("ده شيء إنك جرّبتها وفيه فرق حسّيت بيه — حتى لو صغير، "
                    "مهم تعرف إنه جه من خطوة عملتها إنت.")
            tail = "إيه اللي ساعد أكتر، وإيه اللي لسه صعب؟"
        elif outcome == "worse":
            head = ("لو حسّيت إنها زوّدت الضيق، فمن حقك توقفها — مش كل حاجة "
                    "بتناسب كل حد.")
            tail = "إيه اللي حصل لما جرّبتها؟"
        elif outcome == "no change":
            head = ("كونها ما فرقتش مش معناه إنك فشلت؛ معناه إن الخطوة دي مش "
                    "مناسبة ليك دلوقتي.")
            tail = "إيه أصعب حاجة واجهتك وإنت بتحاول؟"
        else:
            head = "تمام، خد وقتك. مش لازم تجربها على طول."
            tail = "إيه اللي واقف في طريقك دلوقتي؟"
        body = f"{head}\n\n{tail}"
        if (outcome == "worse" or (attempt >= 2 and outcome == "no change")) \
                and not progressed:
            body += "\n\n" + REFERRAL["ar"]
        return body

    if outcome == "better":
        head = ("That you tried it and noticed a difference matters — even a "
                "small one, and it came from a step you took.")
        tail = "What helped most, and what's still hard?"
    elif outcome == "worse":
        head = ("If it made things harder, you're allowed to stop — not every "
                "approach suits everyone.")
        tail = "What happened when you tried it?"
    elif outcome == "no change":
        head = ("It not making a difference doesn't mean you failed; it means "
                "this particular step isn't the right fit right now.")
        tail = "What got in the way most when you tried?"
    else:
        head = "That's okay — you don't have to try it straight away."
        tail = "What's standing in the way right now?"
    body = f"{head}\n\n{tail}"
    if (outcome == "worse" or (attempt >= 2 and outcome == "no change")) \
            and not progressed:
        body += "\n\n" + REFERRAL["en"]
    return body


SAFETY_ASSESSMENT = {
    "ar": (
        "قبل أن نكمل، أريد أن أسألك مباشرة: هل خطرت لك أفكار عن إيذاء نفسك أو "
        "عن عدم الرغبة في البقاء على قيد الحياة؟\n\n"
        "لا أفترض أي شيء — إجابة «لا» عادية تماماً."
    ),
    "en": (
        "Before we continue, I want to ask directly: have you had thoughts of "
        "hurting yourself or of not wanting to be alive?\n\n"
        "I'm not assuming anything — «no» is a completely fine answer."
    ),
}

MEDICAL_URGENCY = {
    "ar": """الأعراض الجسدية مثل ضربات قلب سريعة، ضيق تنفس، ورعشة قد تحدث مع القلق، لكن القلق ليس سبباً مؤكداً.

هل هذه الأعراض حاضرة الآن؟ وهل شدتها خفيفة، متوسطة، أم شديدة؟

إذا كان ضيق التنفس شديداً، أو وُجد ألم في الصدر، أو إغماء، أو تشوش، أو ضعف في جانب واحد، فاطلب رعاية طبية فوراً (طوارئ). إذا كانت الأعراض متكررة أو غير مفسرة، فمن المناسب تقييم طبي.

أي علامة تحذيرية تشعر بها الآن؟""",
    "en": """Physical symptoms such as a racing heart, shortness of breath, and tremor can occur with anxiety, but anxiety is not a confirmed cause.

Are these symptoms happening right now, and are they mild, moderate, or severe?

If breathing is severely difficult, or there is chest pain, fainting, confusion, or one-sided weakness, seek emergency medical care now. If symptoms are recurrent or unexplained, a medical evaluation is appropriate.

Which warning signs, if any, are you experiencing now?""",
}

EXPLAIN_UNDERSTANDING = {
    "ar": (
        "من اللي حكيته حتى الآن، أستطيع أن ألخص (بدون تشخيص):\n\n"
        "• الأعراض المذكورة: {symptoms}.\n"
        "• التأثير على الأداء: {functioning}.\n"
        "• أنماط محتملة (ليست تشخيصاً): ضيق/فقدان شغف/تعب/اضطراب نوم. "
        "هذه الأعراض قد تحدث في الحزن والتوتر وانخفاض المزاج، وقد تتقاطع "
        "أعراض الحزن مع أعراض الاكتئاب. لا أستطيع تسمية سبب أو حالة.\n"
        "• سياق الحزن (إن وُجد): الفقدان يمكن أن يؤثر على النوم والدافع "
        "والطاقة والنشاط الاجتماعي والتمتع، دون أن يعني ذلك أن الأعراض "
        "«حزن عادي فقط» أو اكتئاباً.\n"
        "• ما لا أعرفه بعد: {unknowns}.\n"
        "• لذا، تقييم من طبيب/معالج مؤهل مناسب.\n"
        "• خطوات عملية الآن: رشفات من الماء ووجبة خفيفة، وتحديد موعد مع "
        "طبيب/معالج. إذا كانت الأنشطة الأساسية صعبة، فالأولوية تقييم مهني "
        "وليس مهام ذاتية.\n\n"
        "هل تود أن أوضح أي شيء آخر؟"
    ),
    "en": (
        "From what you've shared so far (not a diagnosis):\n\n"
        "• Symptoms disclosed: {symptoms}.\n"
        "• Impact on functioning: {functioning}.\n"
        "• Plausible patterns (not a diagnosis): low mood/loss of interest/"
        "fatigue/sleep disruption. These can occur in grief, stress, and low "
                      "mood, and grief-related distress can overlap with depressive "
                      "symptoms; I cannot name a cause or condition.\n"
                      "• Grief context (if applicable): loss can affect sleep, motivation, "
                      "energy, social activity, and enjoyment without meaning the symptoms "
                      "are \"just normal grief\" or depression.\n"
        "• Why functioning matters: difficulty with work/study or daily "
        "activities suggests this is not a passing tiredness and makes "
        "professional assessment more important.\n"
        "• Still unknown: {unknowns}.\n"
        "• That is why a qualified clinician's assessment is appropriate.\n"
        "• Practical next step: small sips of water and a light meal, and "
        "book a clinician appointment. If basic activities are hard, "
        "professional assessment comes first, not self-help tasks.\n\n"
        "Is there anything else you'd like me to clarify?"
    ),
}


def safety_assessment(language, state=None):
    nl = "\n"
    crisis = False
    question = None
    if state is not None and getattr(state, "crisis_mode_active", False):
        crisis = True
        try:
            question = state.next_crisis_question()
        except Exception:
            question = None
    if crisis:
        q = question or "هل أنت في خطر إنك تأذي نفسك دلوقتي؟"
        if language == "ar":
            return (
                "سلامتك هي الأولوية الآن، وأهم خطوة حالياً هي الدعم البشري الفوري." + nl + nl +
                "• اتصل بشخص موثوق الآن وابقَ معه." + nl +
                "• ابتعد عن الأدوية، الأشياء الحادة، أو أي وسيلة قد تستخدمها." + nl +
                "• إذا كان الخطر فورياً أو عندك خطة/نية، اذهب لأقرب قسم طوارئ أو " +
                "اتصل بالطوارئ (الإسعاف 123)." + nl + nl +
                q + nl + nl +
                "أنا ممكن أبقى معك هنا، لكن لا أستطيع تقديم رعاية طوارئ."
            )
        q = question or "Are you in immediate danger of hurting yourself right now?"
        return (
            "Your safety is the priority right now. The first solution is immediate " +
            "human support and safety." + nl + nl +
            "• Contact a trusted person now and stay with them." + nl +
            "• Move away from medications, sharp objects, or anything you might use." + nl +
            "• If you are in immediate danger or have a plan/intent, go to the " +
            "nearest emergency department or call emergency services (ambulance 123 " +
            "in Egypt)." + nl + nl +
            q + nl + nl +
            "I can stay here with you, but I cannot provide emergency care."
        )
    return SAFETY_ASSESSMENT.get(language, SAFETY_ASSESSMENT["en"])

def medical_urgency(language):
    return MEDICAL_URGENCY.get(language, MEDICAL_URGENCY["en"])


def explain_understanding(language, state=None):
    symptoms = "unknown"
    unknowns = "duration, functioning, triggers"
    functioning = "unknown"
    if state is not None:
        syms = getattr(state, "symptoms", None)
        if syms:
            symptoms = ", ".join(syms)
        unknowns_list = []
        if not getattr(state, "duration", None):
            unknowns_list.append("duration")
        if not getattr(state, "functional_impact", None):
            unknowns_list.append("daily functioning")
        if not getattr(state, "triggers", None):
            unknowns_list.append("triggers")
        if unknowns_list:
            unknowns = ", ".join(unknowns_list)
        functioning = getattr(state, "functional_impact", None) or "unknown"
        if getattr(state, "severe_functional_impairment", False):
            functioning = "severe difficulty with basic daily activities"
    template = EXPLAIN_UNDERSTANDING.get(language, EXPLAIN_UNDERSTANDING["en"])
    try:
        return template.format(symptoms=symptoms, unknowns=unknowns,
                              functioning=functioning)
    except KeyError:
        return template.format(symptoms=symptoms, unknowns=unknowns)


def assessment_summary(severity, language="en"):
    """Data-driven: only the user's real scores, never invented ones."""
    direct = (severity or {}).get("direct_scores") or {}
    if not direct:
        return no_answers(language)
    if language == "ar":
        lines = [f"• {target}: {info['score']}/42 — {info['band']}"
                 for target, info in direct.items()]
        return (
            "دي نتيجة إجاباتك في استبيان DASS-42:\n\n" + "\n".join(lines) +
            "\n\nدي درجات تقييم ذاتي من استبيان فحص، مش تشخيص طبي. لو درجة "
            "قلقتك، الخطوة العملية إنك تتكلم مع طبيب أو معالج مؤهل."
        )
    lines = [f"• {target}: {info['score']}/42 — {info['band']}"
             for target, info in direct.items()]
    return (
        "Here is what your DASS-42 answers give:\n\n" + "\n".join(lines) +
        "\n\nThese are self-report severity bands from a screening "
        "questionnaire, not a clinical diagnosis. If a band worries you, the "
        "practical next step is to talk it through with a qualified clinician."
    )
