"""Bilingual topic vocabulary used to validate retrieval.

A TF-IDF score alone does not tell relevance: "What is the capital of France?"
scores about as high as a real Arabic question, because both match a few common
words. So a query is first mapped to mental-health topics, and a chunk is only
eligible if it belongs to one of them — the document name, title and text all
count, since a chunk from a depression guideline is on-topic even when the
chunk itself is a table.

No topic detected means the question is outside the knowledge base.
"""

import re

from .glossary import expand_query

# Topic -> English substrings that mark it. Matched case-insensitively.
TOPIC_TERMS = {
    "depression": ["depress", "low mood", "sadness", "anhedonia", "melanchol", "mdd"],
    "anxiety": ["anxiet", "anxious", "worry", "panic", "phobia", "gad", "nervous"],
    "stress": ["stress", "burnout", "burn-out", "pressure", "tension", "coping"],
    "sleep": ["sleep", "insomnia", "nightmare", "night terror"],
    "suicide": ["suicid", "self-harm", "self harm", "selfharm"],
    "substance": ["substance", "alcohol", "drug", "addiction", "addict",
                  "smoking", "tobacco", "opioid"],
    "psychosis": ["psychos", "schizophren", "hallucinat", "delusion"],
    "bipolar": ["bipolar", "mania", "manic", "mood stabil"],
    "eating": ["eating disorder", "anorexia", "bulimia", "binge eating",
               "body image"],
    "trauma": ["trauma", "ptsd", "post-traumatic", "posttraumatic"],
    "treatment": ["treatment", "therap", "psychotherap", "counsel", "cbt",
                  "medication", "antidepress", "intervention", "referral"],
    "relationships": ["relationship", "family", "carer", "caregiver",
                      "social support", "loneliness", "interpersonal", "marital"],
    "children": ["child", "adolescen", "youth", "school", "student",
                 "paediatric", "pediatric"],
    "work": ["workplace", "occupational", "employment", "work-related", "job"],
    "pregnancy": ["pregnan", "perinatal", "postpartum", "postnatal", "maternal"],
    "assessment": ["screening", "assessment", "diagnos", "questionnaire",
                   "dass", "phq", "gad-7"],
    "wellbeing": ["mental health", "mental disorder", "well-being", "wellbeing",
                  "psychological", "psychiatric", "distress"],
}

_RX = {
    topic: re.compile(r"\b(?:" + "|".join(re.escape(t) for t in terms) + ")")
    for topic, terms in TOPIC_TERMS.items()
}


def detect_topics(query):
    """Topics named by a user question, after Arabic->English expansion."""
    if not query or not query.strip():
        return set()
    expanded = expand_query(query).lower()
    return {topic for topic, rx in _RX.items() if rx.search(expanded)}


def chunk_topics(text, source="", title=""):
    """Topics a chunk can answer. Doc name/title are part of the signal."""
    haystack = f"{source} {title} {text}".lower()
    return {topic for topic, rx in _RX.items() if rx.search(haystack)}
