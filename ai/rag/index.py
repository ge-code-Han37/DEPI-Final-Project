"""Knowledge-base ingestion: extract -> chunk -> embed -> persist.

Artifacts (all under `sano/kb/`):
  chunks.jsonl   one JSON object per chunk (text + citation metadata)
  index.joblib   backend payload (TF-IDF matrix or embeddings) + chunk list
  manifest.json  corpus counts, per-document text coverage, params, hashes

Run:  python -m sano.rag.index
"""

import hashlib
import json
import time
from pathlib import Path

import joblib

from backend import config
from . import extract
from .chunking import build_chunks

MANIFEST_VERSION = 1


def _doc_summary(pages):
    coverage = extract.coverage_report(pages)
    return {
        name: {
            **stats,
            "chars_per_page": round(stats["chars"] / max(stats["pages"], 1)),
            "has_text_layer": stats["chars"] >= 200 * max(stats["pages"], 1)
            or stats["chars"] > 2000,
        }
        for name, stats in sorted(coverage.items())
    }


def _build_tfidf(chunks):
    from sklearn.feature_extraction.text import TfidfVectorizer

    texts = [c.text for c in chunks]
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.6,
        sublinear_tf=True,
        strip_accents="unicode",
    )
    matrix = vectorizer.fit_transform(texts)
    return {"backend": "tfidf", "vectorizer": vectorizer, "matrix": matrix}


def _build_minilm(chunks):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(config.MINILM_MODEL)
    embeddings = model.encode(
        [c.text for c in chunks],
        convert_to_numpy=True,
        normalize_embeddings=True,
        batch_size=32,
        show_progress_bar=False,
    )
    return {"backend": "minilm", "model_name": config.MINILM_MODEL,
            "embeddings": embeddings.astype("float32")}


def ingest(resources_dir=None, backend=None, force=True):
    resources_dir = Path(resources_dir or config.RESOURCES_DIR)
    backend = backend or config.RETRIEVER_BACKEND

    started = time.time()
    pages = extract.extract_all(resources_dir)
    chunks = build_chunks(
        pages,
        chunk_chars=config.CHUNK_CHARS,
        overlap_chars=config.CHUNK_OVERLAP_CHARS,
        min_chars=config.MIN_CHUNK_CHARS,
    )
    if not chunks:
        raise RuntimeError(
            f"No chunks produced from {resources_dir}. Are the PDFs text-based?"
        )

    config.KB_DIR.mkdir(parents=True, exist_ok=True)

    if force or not config.CHUNKS_PATH.exists():
        with config.CHUNKS_PATH.open("w", encoding="utf-8") as fh:
            for chunk in chunks:
                fh.write(json.dumps(chunk.as_dict(), ensure_ascii=False) + "\n")

    try:
        payload = _build_tfidf(chunks) if backend == "tfidf" else _build_minilm(chunks)
    except ImportError:
        if backend == "minilm":
            print("sentence-transformers unavailable; falling back to tfidf")
            payload = _build_tfidf(chunks)
            backend = "tfidf"
        else:
            raise

    payload["chunks"] = [c.as_dict() for c in chunks]
    joblib.dump(payload, config.INDEX_PATH, compress=3)

    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "build_seconds": round(time.time() - started, 1),
        "resources_dir": resources_dir.name,
        "documents": len({p.source for p in pages}),
        "pages_extracted": len(pages),
        "pages_with_text": sum(1 for p in pages if len(p.text) >= config.MIN_CHUNK_CHARS),
        "chunks": len(chunks),
        "chars_total": sum(len(c.text) for c in chunks),
        "backend": payload["backend"],
        "params": {
            "chunk_chars": config.CHUNK_CHARS,
            "chunk_overlap": config.CHUNK_OVERLAP_CHARS,
            "min_chunk_chars": config.MIN_CHUNK_CHARS,
            "top_k": config.TOP_K,
            "minilm_model": (config.MINILM_MODEL
                             if payload["backend"] == "minilm" else None),
        },
        "corpus_sha256": hashlib.sha256(
            "".join(c.text for c in chunks).encode("utf-8")
        ).hexdigest(),
        "documents_detail": _doc_summary(pages),
    }
    config.MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


if __name__ == "__main__":
    import sys

    chosen = sys.argv[1] if len(sys.argv) > 1 else None
    info = ingest(backend=chosen)
    print(json.dumps(
        {k: info[k] for k in ("documents", "pages_extracted", "pages_with_text",
                              "chunks", "chars_total", "backend", "build_seconds")},
        indent=2,
    ))
    print("\nper-document coverage:")
    for name, stats in info["documents_detail"].items():
        print(f"  {name[:60]:<60} pages={stats['pages']:<4} "
              f"chars={stats['chars']:<8} empty={stats['empty_pages']}")
