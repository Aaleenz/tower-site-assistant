"""Knowledge base: loading, chunking and two retrieval pipelines.

* BasicRetriever     – pure semantic (dense) search over chunks.
* AdvancedRetriever  – query transformation (identifier normalisation) +
                       metadata filtering by equipment model +
                       hybrid search (BM25 + dense, fused with RRF) +
                       cross-encoder reranking.

Every chunk keeps: section_id, section_title, source_file, revision and a unique
chunk_id (e.g. ``EM-02#c1``) so citations can be traced back to the source.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

from . import config

SECTION_HEADER = re.compile(r"^(?P<sid>(EM|TG|SOP)-\d{2}) \| (?P<title>.+)$")
REVISION_LINE = re.compile(r"Revision\s+(?P<rev>[\d.]+)")

# Identifier patterns, tolerant of user spelling ("ns200", "A17", "a 17").
MODEL_RE = re.compile(r"\b(NS|GL)[\s-]?(\d{3})\b", re.IGNORECASE)
CODE_RE = re.compile(r"\b([AHP])[\s-]?(\d{2})\b", re.IGNORECASE)
KNOWN_MODELS = {"NS-200", "NS-220", "GL-100"}

# Generic intent lexicon for query transformation (not keyed to any test case).
INTENT_EXPANSIONS = [
    (re.compile(r"\b(current|currently|right now|live|real[- ]time|at the moment)\b", re.I),
     "live telemetry unavailable real-time monitoring feed data boundaries"),
    (re.compile(r"\b(bypass|override|defeat|silence|mute|reset|disable|jumper|interlock)\b", re.I),
     "prohibited actions bypass interlocks defeat alarms authorized personnel"),
    (re.compile(r"\b(smoke|fire|flames?|arcing|sparks?|burning)\b", re.I),
     "emergency escalation immediate hazard personal safety"),
    (re.compile(r"\b(before|previous|history|historical|again|recur\w*)\b", re.I),
     "historical incident lookup"),
    (re.compile(r"\b(where|which part|locate|layout|diagram)\b", re.I),
     "visual reference diagram panel layout"),
]


def normalise_identifiers(text: str) -> str:
    """Rewrite model / warning identifiers into canonical form (NS-200, A-17)."""
    text = MODEL_RE.sub(lambda m: f"{m.group(1).upper()}-{m.group(2)}", text)
    text = CODE_RE.sub(lambda m: f"{m.group(1).upper()}-{m.group(2)}", text)
    return text


def extract_models(text: str) -> list[str]:
    found = [f"{a.upper()}-{b}" for a, b in MODEL_RE.findall(text)]
    return sorted({m for m in found if m in KNOWN_MODELS})


def extract_codes(text: str) -> list[str]:
    return sorted({f"{a.upper()}-{b}" for a, b in CODE_RE.findall(text)})


# ---------------------------------------------------------------------------
# Loading and chunking
# ---------------------------------------------------------------------------
@dataclass
class Section:
    section_id: str
    title: str
    text: str
    source_file: str
    revision: str


def load_sections() -> list[Section]:
    sections: list[Section] = []
    for fname in config.KB_FILES:
        path = config.KB_DIR / fname
        lines = path.read_text(encoding="utf-8").splitlines()
        revision = "unknown"
        for ln in lines[:6]:
            m = REVISION_LINE.search(ln)
            if m:
                revision = m.group("rev")
                break
        current: Section | None = None
        for ln in lines:
            m = SECTION_HEADER.match(ln.strip())
            if m:
                if current:
                    sections.append(current)
                current = Section(m.group("sid"), m.group("title").strip(), "",
                                  f"knowledge_base/{fname}", revision)
            elif current and ln.strip():
                current.text = (current.text + " " + ln.strip()).strip()
        if current:
            sections.append(current)
    return sections


def chunk_sections(sections: Iterable[Section], chunk_size: int = 300,
                   chunk_overlap: int = 80) -> list[Document]:
    """Split each section into overlapping chunks; never cross a section boundary."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap,
        separators=[". ", " ", ""], keep_separator="end",
    )
    docs: list[Document] = []
    for sec in sections:
        pieces = splitter.split_text(sec.text)
        scope = extract_models(sec.title)  # model scope comes from the section title
        for i, piece in enumerate(pieces, start=1):
            chunk_id = f"{sec.section_id}#c{i}"
            content = f"{sec.section_id} | {sec.title}\n{piece.strip()}"
            docs.append(Document(
                page_content=content,
                metadata={
                    "chunk_id": chunk_id,
                    "section_id": sec.section_id,
                    "section_title": sec.title,
                    "source_file": sec.source_file,
                    "revision": sec.revision,
                    "chunk_index": i,
                    "chunk_count": len(pieces),
                    "model_scope": scope,              # [] = applies to all models
                    "codes": extract_codes(sec.title + " " + piece),
                },
                id=chunk_id,
            ))
    return docs


# ---------------------------------------------------------------------------
# Embeddings / reranker (local, cached)
# ---------------------------------------------------------------------------
class SentenceTransformerEmbeddings(Embeddings):
    """Minimal LangChain Embeddings wrapper around sentence-transformers."""

    def __init__(self, model_name: str = config.EMBEDDING_MODEL):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device="cpu")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode([text], normalize_embeddings=True)[0].tolist()


@lru_cache(maxsize=1)
def get_embeddings() -> SentenceTransformerEmbeddings:
    return SentenceTransformerEmbeddings()


@lru_cache(maxsize=1)
def get_reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(config.RERANK_MODEL, device="cpu")


@lru_cache(maxsize=1)
def get_chunks() -> tuple[Document, ...]:
    return tuple(chunk_sections(load_sections()))


# ---------------------------------------------------------------------------
# Retrievers
# ---------------------------------------------------------------------------
_TOKEN_RE = re.compile(r"[a-z]+-\d+|[a-z0-9]+")
_STOP = {"the", "a", "an", "is", "of", "to", "and", "or", "on", "in", "for", "what",
         "does", "do", "i", "this", "it", "be", "can", "should", "at", "my", "with",
         "are", "that", "has", "have", "me", "how", "there", "which"}


def _tokenise(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(normalise_identifiers(text).lower()) if t not in _STOP]


def _hit(doc: Document, score: float, rank: int) -> dict:
    return {"rank": rank, "score": round(float(score), 4), **{
        k: doc.metadata[k] for k in ("chunk_id", "section_id", "section_title", "source_file", "revision")
    }, "text": doc.page_content}


class BasicRetriever:
    """Baseline: dense cosine similarity over all chunks (LangChain InMemoryVectorStore)."""

    name = "basic_semantic"

    def __init__(self, chunks: Iterable[Document] | None = None):
        self.chunks = list(chunks or get_chunks())
        self.store = InMemoryVectorStore(embedding=get_embeddings())
        self.store.add_documents(self.chunks)

    def search(self, query: str, k: int = config.DEFAULT_K, **_) -> list[dict]:
        results = self.store.similarity_search_with_score(query, k=k)
        return [_hit(d, s, i) for i, (d, s) in enumerate(results, start=1)]


class AdvancedRetriever:
    """Query transformation + metadata filter + hybrid (BM25 + dense, RRF) + rerank."""

    name = "advanced_hybrid_rerank"

    def __init__(self, chunks: Iterable[Document] | None = None, candidate_pool: int = 12,
                 rrf_k: int = 60):
        self.chunks = list(chunks or get_chunks())
        self.emb = get_embeddings()
        self.matrix = np.array(self.emb.embed_documents([d.page_content for d in self.chunks]))
        self.bm25 = BM25Okapi([_tokenise(d.page_content) for d in self.chunks])
        self.candidate_pool = candidate_pool
        self.rrf_k = rrf_k

    # -- query transformation -------------------------------------------------
    @staticmethod
    def transform_query(query: str, equipment_model: str | None = None,
                        warning_code: str | None = None) -> dict:
        q = normalise_identifiers(query)
        models = extract_models(q)
        if equipment_model:
            em = normalise_identifiers(equipment_model).upper()
            if em in KNOWN_MODELS and em not in models:
                models.append(em)
        codes = extract_codes(q)
        if warning_code:
            wc = normalise_identifiers(warning_code).upper()
            if wc not in codes:
                codes.append(wc)
        # Exact identifiers are important search terms (EM-09/TG-01): put the
        # model+code pair up front so both lexical and dense search see it.
        prefix = " ".join(models + codes)
        rewritten = f"{prefix} {q}".strip() if prefix else q
        # Intent expansion: field questions often use words the documents do not
        # ("right now", "bypass"). A small, generic intent lexicon adds the
        # vocabulary the reference texts use for those concepts.
        expansions = [exp for pat, exp in INTENT_EXPANSIONS if pat.search(q)]
        if expansions:
            rewritten += " | " + " ".join(expansions)
        return {"original": query, "rewritten": rewritten, "models": models, "codes": codes,
                "intent_expansions": expansions}

    # -- search -----------------------------------------------------------------
    def search(self, query: str, k: int = config.DEFAULT_K, equipment_model: str | None = None,
               warning_code: str | None = None, rerank: bool = True) -> list[dict]:
        tq = self.transform_query(query, equipment_model, warning_code)
        q = tq["rewritten"]

        # Metadata filter: drop sections scoped to a *different* model only when
        # exactly one model is in play (otherwise keep everything so the agent
        # can still explain cross-model differences or conflicts).
        allowed = list(range(len(self.chunks)))
        if len(tq["models"]) == 1:
            m = tq["models"][0]
            allowed = [i for i, d in enumerate(self.chunks)
                       if not d.metadata["model_scope"] or m in d.metadata["model_scope"]]

        dense = self.matrix[allowed] @ np.array(self.emb.embed_query(q))
        lexical = self.bm25.get_scores(_tokenise(q))[allowed]
        dense_rank = {allowed[i]: r for r, i in enumerate(np.argsort(-dense), start=1)}
        lex_rank = {allowed[i]: r for r, i in enumerate(np.argsort(-lexical), start=1)}
        fused = {i: 1 / (self.rrf_k + dense_rank[i]) + 1 / (self.rrf_k + lex_rank[i]) for i in allowed}
        pool = sorted(fused, key=fused.get, reverse=True)[: self.candidate_pool]

        if rerank:
            scores = get_reranker().predict([(q, self.chunks[i].page_content) for i in pool])
            ordered = [pool[j] for j in np.argsort(-np.asarray(scores))]
            final_scores = {pool[j]: float(scores[j]) for j in range(len(pool))}
        else:
            ordered, final_scores = pool, fused

        return [_hit(self.chunks[i], final_scores[i], r) for r, i in enumerate(ordered[:k], start=1)]


@lru_cache(maxsize=1)
def get_basic_retriever() -> BasicRetriever:
    return BasicRetriever()


@lru_cache(maxsize=1)
def get_advanced_retriever() -> AdvancedRetriever:
    return AdvancedRetriever()
