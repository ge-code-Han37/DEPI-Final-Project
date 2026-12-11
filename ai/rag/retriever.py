"""Retrieval over the ingested knowledge base.

Two backends, same interface:
  * "tfidf"  — scikit-learn TF-IDF (word 1-2 grams) + cosine similarity.
               Default: no torch/GPU needed, deterministic, fast.
  * "minilm" — sentence-transformers paraphrase-multilingual-MiniLM-L12-v2
               (the model the Colab prototype used), FAISS if installed else
               exact numpy dot product on normalized vectors.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

from backend import config
from .glossary import expand_query


@dataclass
class Hit:
    text: str
    score: float
    source: str
    title: str
    page: int | None
    doc_type: str
    chunk_id: str

    @property
    def citation(self):
        base = (self.source or self.title or "").strip()
        where = f", p. {self.page}" if self.page else ""
        return f"{base}{where}".strip()


class Retriever:
    _TOKEN = re.compile(r"[a-z][a-z0-9\-]{2,}")

    def __init__(self, payload, min_score=None, max_per_page=2, hybrid_weight=0.4,
                 candidate_pool=60):
        self.payload = payload
        self.backend = payload["backend"]
        self.chunks = payload["chunks"]
        self.min_score = config.MIN_RELEVANCE if min_score is None else min_score
        self.max_per_page = max_per_page
        self.hybrid_weight = hybrid_weight
        self.candidate_pool = candidate_pool
        self._model = None
        self._faiss = None
        self._lowered = None
        self._topic_map = None

    # -- construction -------------------------------------------------------
    @classmethod
    def load(cls, index_path=None, **kwargs):
        index_path = Path(index_path or config.INDEX_PATH)
        if not index_path.exists():
            raise FileNotFoundError(
                f"{index_path} not found. Run `python -m sano.rag.index` first."
            )
        return cls(joblib.load(index_path), **kwargs)

    # -- scoring ------------------------------------------------------------
    def _scores_tfidf(self, query):
        vectorizer = self.payload["vectorizer"]
        q = vectorizer.transform([expand_query(query)])
        # Both sides are L2-normalized by TfidfVectorizer, so the dot product
        # is the cosine similarity.
        return np.asarray((self.payload["matrix"] @ q.T).todense()).ravel()

    def _scores_minilm(self, query):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.payload["model_name"])
        q = self._model.encode(
            [expand_query(query)], convert_to_numpy=True, normalize_embeddings=True
        ).astype("float32")
        emb = self.payload["embeddings"]
        if self._faiss is None:
            try:
                import faiss
                self._faiss = faiss.IndexFlatIP(emb.shape[1])
                self._faiss.add(emb)
            except ImportError:
                self._faiss = "numpy"
        if isinstance(self._faiss, str):
            return (emb @ q.T).ravel()
        scores, indices = self._faiss.search(q, len(emb))
        out = np.zeros(len(emb), dtype=np.float32)
        for s, i in zip(scores[0], indices[0]):
            if i >= 0:
                out[i] = s
        return out

    def _weights(self, query):
        """IDF weight per query term, so rare terms count more than boilerplate."""
        vectorizer = self.payload["vectorizer"]
        vocab, idf = vectorizer.vocabulary_, vectorizer.idf_
        weights = {}
        for token in self._TOKEN.findall(query.lower()):
            j = vocab.get(token)
            if j is not None:
                weights[token] = float(idf[j])
        return weights

    def _coverage(self, weights, indices):
        """Fraction of the query's IDF mass present in each candidate chunk."""
        if not weights:
            return np.zeros(len(indices))
        total = sum(weights.values())
        if self._lowered is None:
            self._lowered = [c["text"].lower() for c in self.chunks]
        out = np.zeros(len(indices))
        for row, idx in enumerate(indices):
            text = self._lowered[int(idx)]
            out[row] = sum(w for t, w in weights.items() if t in text) / total
        return out

    def scores(self, query):
        if self.backend == "minilm":
            return self._scores_minilm(query)
        cosine = self._scores_tfidf(query)
        if not self.hybrid_weight:
            return cosine

        # Pure vector similarity lets a repeated boilerplate phrase outrank the
        # one rare term that decides the answer (e.g. "warning signs" vs
        # "suicide"). Blend the top candidates with IDF-weighted term coverage.
        pool = min(self.candidate_pool, len(cosine))
        top = np.argpartition(-cosine, pool - 1)[:pool]
        blended = cosine.astype(np.float64).copy()
        weights = self._weights(query)
        coverage = self._coverage(weights, top)
        blended[top] = (
            (1 - self.hybrid_weight) * cosine[top]
            + self.hybrid_weight * coverage * cosine[top].max()
        )
        return blended

    def _topics_of_chunks(self):
        """Topic tags per chunk, computed once (document name + title + text)."""
        if self._topic_map is None:
            from . import relevance
            self._topic_map = [
                relevance.chunk_topics(c["text"], c.get("source", ""),
                                       c.get("title", ""))
                for c in self.chunks
            ]
        return self._topic_map

    # -- public -------------------------------------------------------------
    def search(self, query, top_k=None, min_score=None, topics=None):
        """Retrieve hits. With `topics`, only chunks on those topics qualify.

        Domain filtering is what stops an emotional message or an off-topic
        question from pulling in substance-use or psychosis passages: a chunk
        that matches none of the query's topics is never returned.
        """
        top_k = top_k or config.TOP_K
        min_score = self.min_score if min_score is None else min_score
        if not (query or "").strip():
            return []

        # topics=None means "no filter" (used by the retrieval benchmark);
        # topics=set() means "the question named no known topic", which is a
        # hard miss: nothing is on-topic.
        allowed = None
        if topics is not None:
            wanted = set(topics)
            if not wanted:
                return []
            allowed = {
                i for i, tags in enumerate(self._topics_of_chunks())
                if tags & wanted
            }
            if not allowed:
                return []

        scores = self.scores(query)
        order = np.argsort(-scores)
        hits, per_page = [], {}
        for idx in order:
            score = float(scores[idx])
            if score <= min_score:
                break
            if allowed is not None and int(idx) not in allowed:
                continue
            meta = self.chunks[int(idx)]
            key = (meta["source"], meta["page"])
            if per_page.get(key, 0) >= self.max_per_page:
                continue
            per_page[key] = per_page.get(key, 0) + 1
            hits.append(
                Hit(
                    text=meta["text"],
                    score=score,
                    source=meta["source"],
                    title=meta["title"],
                    page=meta["page"],
                    doc_type=meta["doc_type"],
                    chunk_id=meta["chunk_id"],
                )
            )
            if len(hits) >= top_k:
                break
        return hits

    def __len__(self):
        return len(self.chunks)
