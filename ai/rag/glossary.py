"""Bilingual lexical bridge for retrieval.

The corpus is English; the prototype's known failure was that Arabic questions
retrieved poorly. A lexical retriever cannot match Arabic words to English text,
so queries are expanded with the English equivalents of common mental-health
terms before scoring. This is a lexical bridge, not translation — the MiniLM
backend (`SANO_RETRIEVER=minilm`) makes it unnecessary because that model is
multilingual.
"""

import re

_ARABIC = re.compile(r"[\u0600-\u06FF]")

# Arabic (and Egyptian colloquial) term -> English retrieval terms.
TERMS = {
    "اكتئاب": "depression depressed mood",
    "مكتئب": "depression depressed mood",
    "زعلان": "depression sadness low mood",
    "حزن": "sadness grief loss",
    "حزين": "sadness grief",
    "وفاة": "bereavement grief loss mourning",
    "فقدان": "bereavement grief loss",
    "مات": "bereavement grief death loss",
    "توفي": "bereavement grief death loss",
    "عزاء": "bereavement mourning grief",
    "قلق": "anxiety anxious worry",
    "توتر": "stress tension anxiety",
    "متوتر": "stress anxiety tension",
    "خوف": "fear anxiety phobia",
    "رهاب": "phobia panic social anxiety",
    "هلع": "panic attack",
    "نوبة": "panic attack",
    "وسواس": "obsessive compulsive",
    "ضغط": "stress pressure",
    "إجهاد": "stress burnout exhaustion",
    "ارهاق": "fatigue exhaustion burnout",
    "إرهاق": "fatigue exhaustion tiredness",
    "نوم": "sleep insomnia",
    "أرق": "insomnia sleep",
    "شهية": "appetite eating weight",
    "أكل": "appetite eating",
    "غضب": "anger irritability",
    "عصبي": "irritability anger",
    "تركيز": "concentration attention focus",
    "ذاكرة": "memory concentration",
    "وحدة": "loneliness isolation social support",
    "وحيد": "loneliness isolation",
    "علاقات": "relationships interpersonal",
    "زواج": "marriage relationship",
    "طلاق": "divorce separation loss",
    # Deliberately not the bare "عمل": it is a substring of "أعمل" (I do),
    # which made "مش طايق أعمل أي حاجة" look like a work question.
    "العمل": "work occupational",
    "الشغل": "work employment",
    "شغل": "work employment",
    "وظيفة": "work employment",
    "دراسة": "academic study exam",
    "امتحان": "exam academic stress",
    "امتحانات": "exam academic stress",
    "طلاب": "students adolescents academic",
    "أطفال": "children adolescents",
    "حمل": "pregnancy perinatal",
    "ولادة": "postpartum perinatal",
    "إدمان": "substance use addiction alcohol",
    "مخدرات": "substance use drugs",
    "تدخين": "smoking tobacco",
    "صدمة": "trauma post-traumatic",
    "تنمر": "bullying",
    "انتحار": "suicide self-harm",
    "إيذاء": "self-harm suicide",
    "أذي نفسي": "self-harm",
    "علاج": "treatment therapy intervention",
    "دواء": "medication antidepressant",
    "أدوية": "medication antidepressant",
    "معالج": "psychotherapy therapist counselling",
    "نفسية": "mental health psychological",
    "صحة": "health",
    "أعراض": "symptoms signs",
    "عرض": "symptom",
    "تشخيص": "diagnosis assessment screening",
    "وقاية": "prevention",
    "تمارين": "exercise physical activity",
    "رياضة": "exercise physical activity",
    "تنفس": "breathing relaxation",
    "استرخاء": "relaxation mindfulness",
    "تأمل": "mindfulness meditation",
    "دعم": "support social support",
    "مساعدة": "help support",
    "طبيب": "doctor primary care",
    "مستشفى": "hospital care",
    "حياة": "life wellbeing",
    "سعادة": "wellbeing happiness",
    "ثقة": "self-esteem confidence",
    "تقدير": "self-esteem",
    "خجل": "shyness social anxiety",
    "امتحان قلق": "test anxiety",
}


# English phrases that are ambiguous for a lexical retriever. "warning signs"
# appears throughout self-help material, so a question about suicide warning
# signs ranks the wrong section without help.
EN_TERMS = {
    "warning signs": "risk factors suicidal ideation",
    "suicide": "suicidal self-harm",
    "self-harm": "suicide self-harm",
    "panic attack": "panic disorder",
}


def contains_arabic(text):
    return bool(_ARABIC.search(text or ""))


def expand_query(text):
    """Return the query plus English equivalents of any Arabic terms present."""
    additions = []
    for term, english in TERMS.items():
        if term in text:
            additions.append(english)
    for phrase, extra in EN_TERMS.items():
        if phrase in text.lower():
            additions.append(extra)
    if not additions:
        return text
    return text + " " + " ".join(dict.fromkeys(additions))
