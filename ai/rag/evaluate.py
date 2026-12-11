"""Retrieval quality check.

No hand-labelled relevance judgements exist for this corpus, so relevance is
approximated with required-term matching: a retrieved chunk counts as relevant
when it contains a term any correct answer would need. This detects gross
failures (wrong topic, Arabic returning nothing, citations missing) rather than
a true nDCG with human judgements.

For every case this reports:
  * Recall@K proxy  — at least one relevant chunk was retrieved;
  * Precision@K     — share of the top-K hits that are relevant;
  * MRR             — reciprocal rank of the first relevant hit;
  * citation        — the first hit has a non-empty source/page citation.

A separate held-out question set is measured and reported apart from the
development set, so the same questions are not used to tune and to report.

Run:  python -m sano.rag.evaluate
"""

import json

from backend import config
from .retriever import Retriever

# (question, any-of these terms must appear in the retrieved text, language)
CASES = [
    ("What are the common symptoms of stress?",
     ["stress", "symptom"], "en"),
    ("How is depression treated in adults?",
     ["depress"], "en"),
    ("What is generalised anxiety disorder?",
     ["anxiety", "generalised"], "en"),
    ("Does exercise help with depression?",
     ["exercise", "physical activity"], "en"),
    ("What are the warning signs of suicide?",
     ["suicid", "self-harm"], "en"),
    ("How much sleep do adults need for mental health?",
     ["sleep"], "en"),
    ("What is psychological first aid?",
     ["psychological first aid", "first aid"], "en"),
    ("How should panic disorder be managed?",
     ["panic"], "en"),
    ("What support helps people with substance use problems?",
     ["substance", "alcohol", "drug"], "en"),
    ("How can schools support adolescent mental health?",
     ["school", "adolescen"], "en"),
    ("ما هي أعراض الاكتئاب؟",
     ["depress", "symptom", "mood"], "ar"),
    ("إزاي أتعامل مع التوتر والقلق؟",
     ["stress", "anxiety", "coping"], "ar"),
    ("هل الرياضة بتساعد في علاج الاكتئاب؟",
     ["exercise", "physical activity", "depress"], "ar"),
    ("إيه هي علامات خطر الانتحار؟",
     ["suicid", "self-harm"], "ar"),
    ("أنا عندي امتحانات كتير وحاسة بتوتر شديد، إيه أعراض التوتر؟",
     ["stress", "exam", "symptom"], "ar"),
]

# Held out from the development set: different paraphrases, not used to tune
# retrieval settings. Reported separately.
HELD_OUT_CASES = [
    ("What treatments work for low mood?",
     ["depress", "mood", "treatment"], "en"),
    ("How can I manage constant worry?",
     ["anxiety", "worry", "coping"], "en"),
    ("What helps when someone feels overwhelmed at work?",
     ["stress", "work", "coping"], "en"),
    ("What are the signs someone might be thinking about suicide?",
     ["suicid", "self-harm", "risk"], "en"),
    ("How can I improve my sleep?",
     ["sleep", "insomnia"], "en"),
    ("إيه اللي ممكن يساعدني لما أحس إني مضغوط؟",
     ["stress", "coping"], "ar"),
    ("إزاي أتعامل مع القلق المستمر؟",
     ["anxiety", "worry", "coping"], "ar"),
    ("إيه علامات الاكتئاب عند الكبار؟",
     ["depress", "mood", "symptom"], "ar"),
    ("هل في علاج للتوتر؟",
     ["stress", "treatment"], "ar"),
    ("إمتى أحتاج أروح لدكتور نفسي؟",
     ["referral", "treatment", "mental health"], "ar"),
]


def _is_relevant(text, terms):
    lowered = text.lower()
    return any(t.lower() in lowered for t in terms)


def _score_case(retriever, question, terms, language, top_k):
    results = retriever.search(question, top_k=top_k)
    relevant_flags = [_is_relevant(r.text, terms) for r in results]
    first_rank = next(
        (i + 1 for i, ok in enumerate(relevant_flags) if ok), None
    )
    retrieved = len(results)
    relevant_retrieved = sum(relevant_flags)
    citation = bool(results and results[0].citation.strip()
                    and results[0].source and results[0].page)
    return {
        "question": question,
        "language": language,
        "retrieved": retrieved,
        "relevant_retrieved": relevant_retrieved,
        "recall_hit": bool(relevant_retrieved),   # at least one relevant chunk
        "precision": round(relevant_retrieved / retrieved, 4) if retrieved else 0.0,
        "reciprocal_rank": round(1 / first_rank, 4) if first_rank else 0.0,
        "citation_ok": citation,
        "top_score": round(results[0].score, 4) if results else 0.0,
        "top_source": results[0].source if results else None,
        "top_page": results[0].page if results else None,
    }


def _summarise(rows, top_k, backend):
    n = len(rows)

    def _lang(lang):
        subset = [r for r in rows if r["language"] == lang]
        if not subset:
            return {"recall": 0.0, "precision": 0.0, "mrr": 0.0,
                    "citation": 0.0, "cases": 0}
        return {
            "recall": round(sum(r["recall_hit"] for r in subset) / len(subset), 3),
            "precision": round(sum(r["precision"] for r in subset) / len(subset), 3),
            "mrr": round(sum(r["reciprocal_rank"] for r in subset) / len(subset), 3),
            "citation": round(sum(r["citation_ok"] for r in subset) / len(subset), 3),
            "cases": len(subset),
        }

    recall = round(sum(r["recall_hit"] for r in rows) / n, 3) if n else 0.0
    precision = round(sum(r["precision"] for r in rows) / n, 3) if n else 0.0
    mrr = round(sum(r["reciprocal_rank"] for r in rows) / n, 3) if n else 0.0
    citation = round(sum(r["citation_ok"] for r in rows) / n, 3) if n else 0.0
    return {
        "backend": backend,
        "top_k": top_k,
        "cases": n,
        "hits": sum(r["recall_hit"] for r in rows),
        "hit_rate": recall,          # kept for existing callers
        "recall_at_k": recall,
        "precision_at_k": precision,
        "mrr": mrr,
        "citation_correctness": citation,
        "by_language": {"en": _lang("en"), "ar": _lang("ar")},
        "results": rows,
    }


def run(top_k=None, retriever=None, cases=None, label="dev"):
    retriever = retriever or Retriever.load()
    top_k = top_k or config.TOP_K
    cases = cases or CASES
    rows = [
        _score_case(retriever, q, terms, lang, top_k)
        for q, terms, lang in cases
    ]
    report = _summarise(rows, top_k, retriever.backend)
    report["label"] = label
    config.KB_DIR.mkdir(parents=True, exist_ok=True)
    (config.KB_DIR / f"retrieval_eval_{label}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def run_held_out(top_k=None, retriever=None):
    return run(top_k=top_k, retriever=retriever, cases=HELD_OUT_CASES,
               label="held_out")


if __name__ == "__main__":
    for rep in (run(), run_held_out()):
        print(f"[{rep['label']}] backend={rep['backend']} top_k={rep['top_k']} "
              f"recall@{rep['top_k']}={rep['recall_at_k']:.2f} "
              f"precision@{rep['top_k']}={rep['precision_at_k']:.2f} "
              f"mrr={rep['mrr']:.2f} citations={rep['citation_correctness']:.2f} "
              f"en={rep['by_language']['en']['recall']:.2f} "
              f"ar={rep['by_language']['ar']['recall']:.2f}")
        for row in rep["results"]:
            mark = "OK " if row["recall_hit"] else "MISS"
            print(f"  {mark} [{row['language']}] {row['question'][:64]:<64} "
                  f"p={row['precision']:.2f} rr={row['reciprocal_rank']:.2f} "
                  f"{row['top_source'] or ''}")
