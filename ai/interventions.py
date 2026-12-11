"""Retrieve evidence-based interventions, not just informational paragraphs.

The knowledge path answers "what is depression?"; this module answers "what can
I do about *this*, given what the conversation has established".

For each preliminary domain there is one protocol the retrieved guidelines
actually support, plus a query that biases retrieval toward it:

    grief       -> gentle grief support (basic needs, supportive company, space)
    depression  -> behavioural activation / activity scheduling
    anxiety     -> grounding and paced breathing
    stress      -> problem solving and stress management
    mixed       -> the protocol for the strongest symptom, else general coping

The query also carries the user's reported symptoms, so two people with the
same domain but different difficulties retrieve different chunks.

Two rules keep this honest:

  * retrieval is topic-filtered and must clear a minimum score; below it the
    result is ``grounded=False`` and the pipeline asks another question instead
    of presenting a technique as evidence-based (or gives low-risk practical
    guidance without claiming citations when the user explicitly asked for help);
  * citations are attached by the caller only when a model actually wrote the
    answer from those chunks. No source, no "evidence shows".
"""

from dataclasses import dataclass, field

from .rag import relevance

# domain -> the protocol, its query, and concrete, low-risk optional steps.
# Steps describe non-clinical self-care / coping options, never medical advice.
CATALOGUE = {
    "grief": {
        "name_en": "gentle grief support",
        "name_ar": "دعم هادئ في وقت الحزن والفقد",
        "query": (
            "grief loss bereavement mourning emotional pain social support "
            "basic needs adjustment rituals"
        ),
        "step_en": (
            "keep up with basic daily needs (water, a light meal, and rest), "
            "lean on someone you trust even without needing to talk much, and "
            "give yourself room to grieve without rushing"
        ),
        "step_ar": (
            "اهتم بالأساسيات البسيطة النهاردة زي شرب المية وأكل خفيف والراحة، "
            "وقرّب من حد بترتاحله حتى لو من غير كلام كتير، وادي لنفسك مساحة "
            "للحزن من غير ما تستعجل على نفسك"
        ),
        "steps_en": [
            "Keep basic needs simple today: drink water, eat something light even if your appetite is low, and rest when you can.",
            "Stay near someone you trust (family or a close friend) so you don't carry this alone — you don't have to talk a lot if you don't feel up to it.",
            "Give yourself space to feel the grief as it comes, without forcing yourself onto a timeline, and talk about the person you lost whenever you want.",
        ],
        "steps_ar": [
            "خلّي تركيزك الأول على الأساسيات البسيطة: اشرب مية، كل حاجة خفيفة حتى لو مفيش نفس، وخد قسط راحة على قد ما تقدر من غير ضغط.",
            "متقعدش شايل ده لوحدك — لو في حد قريب بترتاحله خليه جنبك أو اتكلم معاه، حتى لو مجرد وجوده معاك من غير كلام كتير.",
            "ادي لنفسك مساحة تحس بالحزن على مهلك من غير ما تستعجل على نفسك أو تحس إن مفروض تكون بقيت أحسن؛ ولو حابب تحكي عن الشخص اللي فقدته أو اللي تاعبك النهاردة، ده متاح وقت ما تحب.",
        ],
        "steps_msa": [
            "ركّز أولاً على الاحتياجات الأساسية البسيطة: شرب الماء، وجبة خفيفة حتى مع ضعف الشهية، والراحة قدر الإمكان دون ضغط.",
            "لا تحمل هذا وحدك — اقضِ وقتاً قرب شخص تثق به من الأهل أو الأصدقاء، حتى وإن اكتفيت بوجوده دون كلام كثير.",
            "امنح نفسك مساحة للحزن دون استعجال أو جدول زمني ثابت، وتحدّث عمّن فقدته متى رغبت في ذلك.",
        ],
        "topics": {"wellbeing", "relationships", "depression", "stress", "treatment"},
    },
    "depression": {
        "name_en": "behavioural activation",
        "name_ar": "التنشيط السلوكي",
        "query": (
            "behavioural activation activity scheduling depression gradual "
            "small steps routine self-help"
        ),
        "step_en": (
            "choose one small activity that used to matter to you, put it at a "
            "fixed time today or tomorrow, and treat doing it as the goal — "
            "not feeling better while doing it"
        ),
        "step_ar": (
            "اختار نشاط صغير كان له معنى عندك زمان، وحدد له وقت ثابت النهاردة "
            "أو بكره، وخلّي هدفك إنك تعمله — مش إنك تحس بتحسن وإنت بتعمله"
        ),
        "steps_en": [
            "Pick one tiny, manageable action for today (e.g. a 5–10 minute walk or stepping outside for fresh air) rather than waiting for motivation first.",
            "Anchor one basic routine — a consistent wake time or one regular meal.",
            "Stay connected with one trusted person with a short message instead of pulling away completely.",
        ],
        "steps_ar": [
            "اختار خطوة واحدة صغيرة تقدر تعملها النهاردة (زي مشي 10 دقايق أو تفتح الشباك وتشم هوا) من غير ما تستنى الحماس ييجي الأول.",
            "ثبّت حاجة بسيطة في يومك زي ميعاد أكل أو ميعاد نوم، ومش مطلوب تغير كل حاجة مرة واحدة.",
            "لو قدرت تبعت رسالة قصيرة لحد قريب بترتاحله بدل ما تقعد لوحدك خالص، ده بيساعد يخفف الحمل.",
        ],
        "steps_msa": [
            "اختر خطوة صغيرة واحدة يمكنك القيام بها اليوم (مثل المشي لعشر دقائق) دون انتظار عودة الحماس أولاً.",
            "ثبّت ركيزة بسيطة في يومك كموعد وجبة أو وقت استيقاظ، ولا تحاول تغيير كل شيء دفعة واحدة.",
            "تواصل ولو برسالة قصيرة مع شخص قريب تثق به بدلاً من البقاء في عزلة تامة.",
        ],
        "topics": {"depression"},
    },
    "anxiety": {
        "name_en": "grounding and paced breathing",
        "name_ar": "تمارين التأريض والتنفس البطيء",
        "query": (
            "grounding techniques paced breathing relaxation anxiety panic "
            "worry self-help"
        ),
        "step_en": (
            "when the worry spikes, slow your breathing so the out-breath is a "
            "little longer than the in-breath for about a minute, and name five "
            "things you can see and hear around you"
        ),
        "step_ar": (
            "لما القلق يزيد، بطّأ نفسك وخلي الزفير أطول شوية من الشهيق لمدة "
            "دقيقة تقريباً، وسمّي خمس حاجات شايفها وسامعها حواليك"
        ),
        "steps_en": [
            "Slow your breathing for one minute: breathe in gently for 4 seconds and exhale slowly for 6 seconds.",
            "Ground yourself in the room: quietly name 5 things you can see, 4 you can feel, and 3 you can hear.",
            "If thoughts keep racing, write down the single worry on your mind right now and one small thing within your control today.",
        ],
        "steps_ar": [
            "بطّأ نفسك لمدة دقيقة: خد شهيق هادي في 4 ثواني وطلّع الزفير بالراحة في 6 ثواني.",
            "رجّع تركيزك للحظة دلوقتي: سمّي في سرك 5 حاجات شايفها، 4 حاجات لامسها، و3 أصوات سامعها حواليك.",
            "لو الأفكار بتلف في دماغك، اكتب أكتر فكرة شغلاك دلوقتي وحاجة واحدة صغيرة في إيدك تعملها النهاردة.",
        ],
        "steps_msa": [
            "أبطئ تنفسك لدقيقة واحدة: شهيق هادئ لأربع ثوانٍ وزفير بطيء لست ثوانٍ.",
            "ثبّت انتباهك في اللحظة الحالية: سمِّ خمسة أشياء تراها، وأربعة تلمسها، وثلاثة أصوات تسمعها حولك.",
            "إن تلاحقت الأفكار، دوّن أكثر ما يشغلك الآن وحدد أمراً صغيراً واحداً يقع ضمن سيطرتك اليوم.",
        ],
        "topics": {"anxiety"},
    },
    "stress": {
        "name_en": "problem solving and stress management",
        "name_ar": "حل المشكلات وإدارة الضغط",
        "query": (
            "stress management problem solving coping plan workload relaxation "
            "practical strategies"
        ),
        "step_en": (
            "write down the single pressure that is taking the most out of you, "
            "split it into what you can change this week and what you cannot, "
            "and pick one changeable piece to act on"
        ),
        "step_ar": (
            "اكتب أكبر ضغط بيسحب منك، وقسّمه لحاجة تقدر تغيرها الأسبوع ده "
            "وحاجة مش في إيدك، واختار جزء واحد قابل للتغيير وتحرك فيه"
        ),
        "steps_en": [
            "Write down the top pressure draining you right now and separate what is in your control today from what isn't.",
            "Break the next task into a 15-minute first piece instead of looking at the whole mountain.",
            "Take a brief deliberate pause away from screens or work to let your nervous system settle.",
        ],
        "steps_ar": [
            "اكتب أكبر ضغط تاعبك دلوقتي، وافصل بين اللي تقدر تغيره النهاردة واللي مش في إيدك.",
            "قسّم أقرب مهمة لجزء صغير ياخد 15 دقيقة بس بدل ما تبص للحمل كله مرة واحدة.",
            "خد فصلة قصيرة بعيد عن الموبايل أو الشغل حتى لو 5 دقايق عشان جسمك يهدى شوية.",
        ],
        "steps_msa": [
            "اكتب أبرز مصدر للضغط الآن، وافصل بين ما يمكنك تغييره اليوم وما هو خارج سيطرتك.",
            "قسّم المهمة التالية إلى خطوة صغيرة تستغرق 15 دقيقة فقط بدلاً من النظر إلى العبء كله دفعة واحدة.",
            "خذ استراحة قصيرة ومقصودة بعيداً عن الشاشات أو العمل لتهدئة توترك.",
        ],
        "topics": {"stress"},
    },
    "mixed": {
        "name_en": "a small daily coping plan",
        "name_ar": "خطة يومية صغيرة للتعامل",
        "query": (
            "coping strategies daily routine sleep physical activity social "
            "support self-help mental health"
        ),
        "step_en": (
            "pick one anchor for the day — a fixed wake time, one meal, or a "
            "short walk — and keep only that one, instead of changing everything"
        ),
        "step_ar": (
            "اختار نقطة ثابتة في يومك — معاد صحيان ثابت، أو وجبة، أو مشي "
            "قصير — والتزم بيها هي بس، بدل ما تغير كل حاجة مرة واحدة"
        ),
        "steps_en": [
            "Pick one steady anchor for today — drinking enough water, one proper meal, or a short walk.",
            "Slow your breathing for one minute when tension builds up.",
            "Reach out to one person you trust so you aren't carrying everything alone.",
        ],
        "steps_ar": [
            "اختار نقطة ارتكاز واحدة النهاردة — شرب مية كويس، وجبة، أو مشي قصير — ومتضغطش على نفسك بأكتر من كده.",
            "لما التوتر يزيد، خد دقيقة نفس هادي بإن الزفير يكون أطول من الشهيق.",
            "اتكلم مع حد قريب بترتاحله بدل ما تشيل كل ده لوحدك.",
        ],
        "steps_msa": [
            "اختر نقطة ارتكاز واحدة لليوم — كوجبة منتظمة أو مشي قصير — دون إثقال نفسك بأكثر من ذلك.",
            "عندما يشتد التوتر، خذ دقيقة للتنفس البطيء مع إطالة الزفير.",
            "تواصل مع شخص قريب تثق به حتى لا تحمل كل هذا وحدك.",
        ],
        "topics": {"depression", "anxiety", "stress", "wellbeing"},
    },
    "performance_anxiety": {
        "name_en": "performance anxiety coping plan",
        "name_ar": "خطة للتعامل مع قلق الأداء",
        "query": (
            "performance anxiety public speaking presentation deadline fear of "
            "failure exposure rehearsal cognitive restructuring preparation "
            "task breakdown breathing grounding"
        ),
        "step_en": (
            "break the presentation into small preparation steps, rehearse "
            "once or twice, challenge the thought that failure is likely or "
            "catastrophic, and use slow breathing before speaking"
        ),
        "step_ar": (
            "قسّم العرض إلى خطوات تحضير صغيرة، ومرّن مرة أو مرتين، وتحدّ "
            "فكرة أن الفشل محتمل أو كارثة، واستخدم تنفساً بطيئاً قبل "
            "التحدث"
        ),
        "steps_en": [
            "Break the task or presentation into 2–3 small preparation steps and start with only the outline.",
            "Do one calm rehearsal out loud without aiming for perfection.",
            "Use paced breathing right before starting to steady your physical symptoms.",
        ],
        "steps_ar": [
            "قسّم العرض أو المهمة لخطوتين أو تلاتة صغيرين وابدأ بالعناوين الرئيسية بس.",
            "اعمل بروفة هادية مرة واحدة بصوت عالي من غير ما تطلب من نفسك الكمال.",
            "استخدم تنفس بطيء قبل ما تبدأ عشان تهدّي دقات القلب أو الرعشة.",
        ],
        "steps_msa": [
            "قسّم العرض إلى خطوات تحضير صغيرة وابدأ بالعناصر الأساسية فقط.",
            "تدرّب بهدوء مرة أو مرتين دون اشتراط الكمال.",
            "استخدم تنفساً بطيئاً قبل البدء لتهدئة الأعراض الجسدية.",
        ],
        "topics": {"anxiety", "stress", "work", "treatment"},
    },
    "unclear": {
        "name_en": "gentle first steps",
        "name_ar": "خطوات أولية بسيطة",
        "query": "coping strategies mental health self-help daily routine",
        "step_en": (
            "start with one small, gentle step today — check in on your basic "
            "needs (water, food, rest) and slow your breathing for a minute"
        ),
        "step_ar": (
            "ابدأ بحاجة بسيطة وهادية النهاردة — اهتم بالأساسيات (مية، أكل خفيف، "
            "وراحة) وخد دقيقة نفس هادي لو حاسس بضغط"
        ),
        "steps_en": [
            "Take a brief pause and check basic needs first: a glass of water, a light meal, and a little rest.",
            "Slow your breathing for a minute (gentle inhale, longer exhale) to ease immediate tension.",
            "Pick one small, low-pressure thing for the next hour instead of trying to solve everything at once.",
        ],
        "steps_ar": [
            "خد وقفة بسيطة واطمن على الأساسيات الأول: كوباية مية، أكل خفيف، وراحة شوية.",
            "بطّأ نفسك لدقيقة (شهيق هادي وزفير أطول شوية) عشان الضغط يخف.",
            "ركز في حاجة واحدة بسيطة للساعة الجاية بس، بدل ما تحاول تحل كل حاجة مرة واحدة.",
        ],
        "steps_msa": [
            "توقف قليلاً واهتم بالاحتياجات الأساسية أولاً: كوب ماء ووجبة خفيفة وقسط من الراحة.",
            "أبطئ تنفسك لدقيقة واحدة لتخفيف التوتر الآني.",
            "ركز على خطوة بسيطة واحدة للساعة القادمة بدلاً من محاولة حل كل شيء دفعة واحدة.",
        ],
        "topics": {"wellbeing", "treatment"},
    },
}

# English phrases used to build the retrieval query from recorded symptoms.
SYMPTOM_QUERY = {
    "low_mood": "low mood sadness",
    "anhedonia": "loss of interest pleasure",
    "sleep": "sleep problems insomnia",
    "appetite": "appetite change eating",
    "energy": "fatigue low energy",
    "concentration": "concentration attention",
    "withdrawal": "social withdrawal isolation",
    "self_criticism": "self criticism shame",
    "physical": "physical symptoms tension",
    "worry": "worry rumination",
    "irritability": "irritability anger",
    "work_pressure": "work stress workload",
}

MIN_INTERVENTION_SCORE = 0.04


@dataclass
class InterventionPlan:
    domain: str
    name_en: str
    name_ar: str
    step_en: str
    step_ar: str
    hits: list = field(default_factory=list)
    confidence: float = 0.0
    user_intent: str | None = None
    eligible: bool = True
    classification_confidence: float | None = None
    steps_en: list = field(default_factory=list)
    steps_ar: list = field(default_factory=list)
    steps_msa: list = field(default_factory=list)

    @property
    def grounded(self):
        return bool(self.hits) and self.confidence >= MIN_INTERVENTION_SCORE

    def name(self, language="en"):
        return self.name_ar if language == "ar" else self.name_en

    def step(self, language="en"):
        return self.step_ar if language == "ar" else self.step_en

    def steps(self, language="en", register="eg"):
        if language == "ar":
            if register == "msa" and self.steps_msa:
                return list(self.steps_msa)
            return list(self.steps_ar or ([self.step_ar] if self.step_ar else []))
        return list(self.steps_en or ([self.step_en] if self.step_en else []))


def _query_for(state, entry):
    parts = [entry["query"]]
    for symptom in state.symptoms:
        phrase = SYMPTOM_QUERY.get(symptom)
        if phrase:
            parts.append(phrase)
    if state.triggers:
        parts.append(" ".join(state.triggers))
    return " ".join(parts)


def plan_intervention(state, retriever, intent=None, classification_confidence=None):
    """Retrieve the protocol for this conversation's suspected domain.

    Distinguishes:
      * conversation domain (retains ``grief`` when bereavement is known)
      * user intent (e.g. ``practical_advice_request`` vs exploratory)
      * intervention eligibility (deferred for safety/medical/severe impairment)
      * classification confidence (stays None unless ML classifier had evidence)
    """
    user_intent = None
    if intent is not None:
        user_intent = (
            getattr(intent, "intent_category", None)
            or getattr(intent, "subkind", None)
            or getattr(intent, "kind", None)
        )
    elif state is not None:
        user_intent = getattr(state, "current_intent", None)

    priority = getattr(state, "current_priority", "support")
    safety_status = getattr(state, "safety_assessment_status", "not_assessed")
    physical = getattr(state, "physical_wellbeing_concerns", []) or []
    addressed = getattr(state, "physical_urgency_addressed", False)
    severe_impairment = getattr(state, "severe_functional_impairment", False)

    domain = getattr(state, "domain", "unclear")
    triggers = getattr(state, "triggers", []) or []
    bereavement = getattr(state, "bereavement", False)
    if (bereavement or "loss" in triggers) and domain in ("unclear", "depression"):
        domain = "grief"
    if domain == "anxiety" and "work or study" in triggers:
        domain = "performance_anxiety"

    if (priority in ("safety", "medical")
            or safety_status in ("needed", "asked")
            or (physical and not addressed)
            or severe_impairment):
        entry = CATALOGUE.get(domain) or CATALOGUE["unclear"]
        return InterventionPlan(
            domain=domain,
            name_en=entry["name_en"],
            name_ar=entry["name_ar"],
            step_en=entry["step_en"],
            step_ar=entry["step_ar"],
            user_intent=user_intent,
            eligible=False,
            classification_confidence=classification_confidence,
            steps_en=list(entry.get("steps_en") or []),
            steps_ar=list(entry.get("steps_ar") or []),
            steps_msa=list(entry.get("steps_msa") or []),
        )

    entry = CATALOGUE.get(domain) or CATALOGUE["unclear"]
    eligible = domain != "unclear" or user_intent in ("practical_advice_request", "exercise_request")
    plan = InterventionPlan(
        domain=domain,
        name_en=entry["name_en"],
        name_ar=entry["name_ar"],
        step_en=entry["step_en"],
        step_ar=entry["step_ar"],
        user_intent=user_intent,
        eligible=eligible,
        classification_confidence=classification_confidence,
        steps_en=list(entry.get("steps_en") or []),
        steps_ar=list(entry.get("steps_ar") or []),
        steps_msa=list(entry.get("steps_msa") or []),
    )
    if retriever is None:
        return plan

    query = _query_for(state, entry)
    topics = set(entry["topics"])
    # Restrict to what the guidelines actually cover for this domain.
    topics &= set(relevance.TOPIC_TERMS)
    hits = retriever.search(query, topics=topics) if topics else []
    plan.hits = [h for h in hits if (h.source or h.title) and h.citation]
    plan.confidence = round(max((h.score for h in hits), default=0.0), 4)
    return plan
