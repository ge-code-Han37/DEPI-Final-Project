"""Command line entry point for the SANO AI components.

    python -m sano.cli status
    python -m sano.cli ingest [--backend tfidf|minilm]
    python -m sano.cli ask "question" [--dass answers.json] [--json]
    python -m sano.cli score answers.json
    python -m sano.cli severity answers.json [--model hgb|lr]
    python -m sano.cli eval
"""

import argparse
import copy
import json
import sys

from . import config
from ai import llm
from ai.ml_service import ModelNotFound, SeverityEstimator
from ai.pipeline import SanoAssistant
from ai.rag import evaluate as retrieval_eval
from ai.rag.index import ingest
from ai.rag.retriever import Retriever
from ai.scoring import score_dass42


def _load_answers(path):
    data = json.loads(open(path, encoding="utf-8").read())
    if isinstance(data, dict) and "responses" in data:
        data = data["responses"]
    return data


def cmd_status(_):
    print("SANO status")
    print(f"  knowledge base : {config.KB_DIR}")
    print(f"    chunks file  : {config.CHUNKS_PATH.exists()}")
    print(f"    index file   : {config.INDEX_PATH.exists()}")
    if config.MANIFEST_PATH.exists():
        manifest = json.loads(config.MANIFEST_PATH.read_text(encoding="utf-8"))
        print(f"    documents    : {manifest['documents']}")
        print(f"    chunks       : {manifest['chunks']}")
        print(f"    backend      : {manifest['backend']}")
    print(f"  LLM configured : {config.llm_configured()}"
          f" ({config.LLM_MODEL} @ {config.LLM_BASE_URL or '—'})")
    try:
        est = SeverityEstimator()
        print(f"  ML models      : {len(est.available())} for "
              f"{est.variant}/{est.model}/{est.weighting} "
              f"({', '.join(est.available()) or 'none'})")
    except Exception as exc:                       # pragma: no cover - diagnostics
        print(f"  ML models      : unavailable ({exc})")


def cmd_ingest(args):
    info = ingest(backend=args.backend)
    print(f"indexed {info['documents']} documents, {info['chunks']} chunks "
          f"({info['chars_total']:,} chars) in {info['build_seconds']}s "
          f"[{info['backend']}]")


def cmd_ask(args):
    responses = _load_answers(args.dass) if args.dass else None
    client = llm.build_client("none" if args.no_llm else "auto")
    assistant = SanoAssistant(
        client=client, history=[],
        allow_env_client=not args.no_llm,
    )
    pristine_state = copy.deepcopy(assistant.state)
    try:
        result = assistant.respond(args.question, responses=responses)
    except llm.LLMError as exc:
        status = llm.status_from_error(exc)
        fallback = SanoAssistant(
            retriever=assistant.retriever, history=list(assistant.history),
            allow_env_client=False, state=pristine_state,
        )
        # Tell the scripted path why it is answering, so its note names the real
        # cause instead of claiming no model is connected. The raw provider
        # response (quota counters, organisation ids) never reaches the user.
        fallback._turn_llm_error_status = status
        result = fallback.respond(args.question, responses=responses)
        result.llm_status = status
        result.fallback_used = True
        assistant.history = fallback.history
    if args.json:
        print(json.dumps(result.as_dict(), indent=2, ensure_ascii=False))
        return
    print(result.answer)
    if result.citations:
        print("\nSources:")
        for i, (src, hit) in enumerate(zip(result.citations, result.sources), 1):
            print(f"  [{i}] {src}  (score {hit['score']:.3f})")
    if result.severity:
        print("\nQuestionnaire:")
        for target, direct in result.severity["direct_scores"].items():
            print(f"  {target:<11} score {direct['score']:>2}/42 → {direct['band']}")
        for est in result.severity["model_estimates"]:
            print(f"  {est['target']:<11} model estimate: {est['label']} "
                  f"({est['confidence']:.0%}) — not a diagnosis")
    print(f"\n[{result.generator}, {result.latency_s}s, safety={result.safety_level},"
          f" intent={result.intent}]")
    for note in result.notes:
        print(f"note: {note}")


def cmd_score(args):
    print(json.dumps(score_dass42(_load_answers(args.file)),
                     indent=2, ensure_ascii=False))


def cmd_severity(args):
    est = SeverityEstimator(model=args.model or config.ML_PREFERRED_MODEL)
    responses = _load_answers(args.file)
    for target in est.available():
        result = est.estimate(responses, target)
        probs = ", ".join(f"{k}={v:.2f}" for k, v in result["probabilities"].items())
        print(f"{target:<11} {result['label']:<18} conf={result['confidence']:.2f}  "
              f"[{probs}]")
    print("\nThese are questionnaire-based severity estimates, not a diagnosis.")


def cmd_eval(args):
    report = retrieval_eval.run(top_k=args.top_k)
    print(f"hit rate {report['hit_rate']:.2f} "
          f"(en {report['by_language']['en']:.2f}, ar {report['by_language']['ar']:.2f})"
          f" with {report['backend']}, top_k={report['top_k']}")


def main(argv=None):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    parser = argparse.ArgumentParser(prog="sano")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status").set_defaults(func=cmd_status)

    p_ingest = sub.add_parser("ingest")
    p_ingest.add_argument("--backend", choices=["tfidf", "minilm"], default=None)
    p_ingest.set_defaults(func=cmd_ingest)

    p_ask = sub.add_parser("ask")
    p_ask.add_argument("question")
    p_ask.add_argument("--dass", help="JSON file with 42 answers (1..4)")
    p_ask.add_argument("--json", action="store_true")
    p_ask.add_argument("--no-llm", action="store_true",
                       help="force the deterministic extractive fallback")
    p_ask.set_defaults(func=cmd_ask)

    p_score = sub.add_parser("score")
    p_score.add_argument("file")
    p_score.set_defaults(func=cmd_score)

    p_sev = sub.add_parser("severity")
    p_sev.add_argument("file")
    p_sev.add_argument("--model", choices=["hgb", "lr"])
    p_sev.set_defaults(func=cmd_severity)

    p_eval = sub.add_parser("eval")
    p_eval.add_argument("--top-k", type=int, default=None)
    p_eval.set_defaults(func=cmd_eval)

    args = parser.parse_args(argv)
    return args.func(args) or 0


if __name__ == "__main__":
    sys.exit(main())
