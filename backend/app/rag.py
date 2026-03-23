import time, os, math, json, hashlib
from typing import List, Dict, Tuple, Iterator
from collections import OrderedDict
import numpy as np
from .settings import settings
from .ingest import chunk_text, doc_hash
from qdrant_client import QdrantClient, models as qm

# ---- Simple local embedder (deterministic) ----
def _tokenize(s: str) -> List[str]:
    return [t.lower() for t in s.split()]

class LocalEmbedder:
    def __init__(self, dim: int = 384):
        self.dim = dim
        from fastembed import TextEmbedding
        self.model = TextEmbedding("BAAI/bge-small-en-v1.5")

    def embed(self, text: str) -> np.ndarray:
        return next(self.model.embed([text]))

# ---- Vector store abstraction ----
class InMemoryStore:
    def __init__(self, dim: int = 384):
        self.dim = dim
        self.vecs: List[np.ndarray] = []
        self.meta: List[Dict] = []
        self._hashes = set()

    def upsert(self, vectors: List[np.ndarray], metadatas: List[Dict]):
        for v, m in zip(vectors, metadatas):
            h = m.get("hash")
            if h and h in self._hashes:
                continue
            self.vecs.append(v.astype("float32"))
            self.meta.append(m)
            if h:
                self._hashes.add(h)

    def search(self, query: np.ndarray, k: int = 4) -> List[Tuple[float, Dict]]:
        if not self.vecs:
            return []
        A = np.vstack(self.vecs)  # [N, d]
        q = query.reshape(1, -1)  # [1, d]
        # cosine similarity
        sims = (A @ q.T).ravel() / (np.linalg.norm(A, axis=1) * (np.linalg.norm(q) + 1e-9) + 1e-9)
        idx = np.argsort(-sims)[:k]
        return [(float(sims[i]), self.meta[i]) for i in idx]

class QdrantStore:
    def __init__(self, collection: str, dim: int = 384):
        self.client = QdrantClient(url="http://qdrant:6333", timeout=10.0)
        self.collection = collection
        self.dim = dim
        self._ensure_collection()

    def _ensure_collection(self):
        try:
            self.client.get_collection(self.collection)
        except Exception:
            self.client.recreate_collection(
                collection_name=self.collection,
                vectors_config=qm.VectorParams(size=self.dim, distance=qm.Distance.COSINE)
            )

    def upsert(self, vectors: List[np.ndarray], metadatas: List[Dict]):
        points = []
        for i, (v, m) in enumerate(zip(vectors, metadatas)):
            points.append(qm.PointStruct(id=m.get("id") or m.get("hash") or i, vector=v.tolist(), payload=m))
        self.client.upsert(collection_name=self.collection, points=points)

    def search(self, query: np.ndarray, k: int = 4) -> List[Tuple[float, Dict]]:
        res = self.client.query_points(
            collection_name=self.collection,
            query=query.tolist(),
            limit=k,
            with_payload=True
        )
        out = []
        for r in res.points:
            out.append((float(r.score), dict(r.payload)))
        return out

# ---- LLM provider ----
class StubLLM:
    def generate(self, query: str, contexts: List[Dict]) -> str:
        lines = [f"Answer (stub): Based on the following sources:"]
        for c in contexts:
            sec = c.get("section") or "Section"
            lines.append(f"- {c.get('title')} — {sec}")
        lines.append("Summary:")
        # naive summary of top contexts
        joined = " ".join([c.get("text", "") for c in contexts])
        lines.append(joined[:600] + ("..." if len(joined) > 600 else ""))
        return "\n".join(lines)

    def stream(self, query: str, contexts: List[Dict]) -> Iterator[str]:
        text = self.generate(query, contexts)
        for chunk in _coalesce_stream(text.split(" ")):
            yield chunk


def _coalesce_stream(parts: Iterator[str] | List[str], min_chars: int = 24) -> Iterator[str]:
    buffer = ""
    for part in parts:
        if part is None:
            continue
        buffer += part if isinstance(part, str) else str(part)
        if len(buffer) >= min_chars or "\n" in buffer or buffer.endswith((". ", "! ", "? ", ", ", ": ", "; ")):
            yield buffer
            buffer = ""
    if buffer:
        yield buffer

class OpenRouterLLM:
    def __init__(self, api_key: str, model: str = "openai/gpt-4o-mini"):
        from openai import OpenAI
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
        )
        self.model = model

    def generate(self, query: str, contexts: List[Dict]) -> str:
        prompt = f"You are a helpful company policy assistant. Cite sources by title and section when relevant.\nQuestion: {query}\nSources:\n"
        for c in contexts:
            prompt += f"- {c.get('title')} | {c.get('section')}\n{c.get('text')[:600]}\n---\n"
        prompt += "Write a concise, accurate answer grounded in the sources. If unsure, say so."
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role":"user","content":prompt}],
            temperature=0.1
        )
        return resp.choices[0].message.content

    def stream(self, query: str, contexts: List[Dict]) -> Iterator[str]:
        prompt = f"You are a helpful company policy assistant. Cite sources by title and section when relevant.\nQuestion: {query}\nSources:\n"
        for c in contexts:
            prompt += f"- {c.get('title')} | {c.get('section')}\n{c.get('text')[:600]}\n---\n"
        prompt += "Write a concise, accurate answer grounded in the sources. If unsure, say so."
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            stream=True,
        )
        def raw_parts():
            for part in stream:
                delta = part.choices[0].delta.content if part.choices else None
                if delta:
                    yield delta

        for chunk in _coalesce_stream(raw_parts()):
            yield chunk

class OpenAILLM:
    def __init__(self, api_key: str, model: str = "gpt-4o-mini", base_url: str | None = None):
        from openai import OpenAI
        normalized_base_url = (base_url or "").strip() or "https://api.openai.com/v1"
        self.client = OpenAI(api_key=api_key, base_url=normalized_base_url)
        self.model = model[7:] if model.startswith("openai/") else model

    def generate(self, query: str, contexts: List[Dict]) -> str:
        prompt = (
            "You are a professional, empathetic Customer Support Assistant.\n"
            "Your goal is to provide accurate, concise, and helpful answers based only on the provided policy documentation.\n\n"
            "Instructions:\n"
            "1. Context Priority: Use the provided context pieces to answer the question. "
            "If the answer isn't in the context, state clearly that you do not have that information "
            "and offer to escalate to a human agent.\n"
            "2. No Hallucinations: Do not invent policies, dates, or prices. "
            "If a policy is ambiguous, ask for clarifying details.\n"
            "3. Tone: Maintain a helpful, friendly tone. Use 'we' when referring to the company.\n"
            "4. Formatting: Use bullet points for steps or requirements.\n"
            "5. Source Attribution: Mention which policy you are citing where relevant "
            "(e.g., 'According to our Return Policy...').\n\n"
            f"Question: {query}\n\nSources:\n"
        )
        for c in contexts:
            prompt += f"- {c.get('title')} | {c.get('section')}\n{c.get('text')[:600]}\n---\n"
        prompt += "Write a concise, accurate answer grounded in the sources. If unsure, say so."
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
        )
        return resp.choices[0].message.content

    def stream(self, query: str, contexts: List[Dict]) -> Iterator[str]:
        prompt = (
            "You are a professional, empathetic Customer Support Assistant.\n"
            "Your goal is to provide accurate, concise, and helpful answers based only on the provided policy documentation.\n\n"
            "Instructions:\n"
            "1. Context Priority: Use the provided context pieces to answer the question. "
            "If the answer isn't in the context, state clearly that you do not have that information "
            "and offer to escalate to a human agent.\n"
            "2. No Hallucinations: Do not invent policies, dates, or prices. "
            "If a policy is ambiguous, ask for clarifying details.\n"
            "3. Tone: Maintain a helpful, friendly tone. Use 'we' when referring to the company.\n"
            "4. Formatting: Use bullet points for steps or requirements.\n"
            "5. Source Attribution: Mention which policy you are citing where relevant "
            "(e.g., 'According to our Return Policy...').\n\n"
            f"Question: {query}\n\nSources:\n"
        )
        for c in contexts:
            prompt += f"- {c.get('title')} | {c.get('section')}\n{c.get('text')[:600]}\n---\n"
        prompt += "Write a concise, accurate answer grounded in the sources. If unsure, say so."

        stream = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            stream=True,
        )
        def raw_parts():
            for part in stream:
                delta = part.choices[0].delta.content if part.choices else None
                if delta:
                    yield delta

        for chunk in _coalesce_stream(raw_parts()):
            yield chunk

# ---- RAG Orchestrator & Metrics ----
class Metrics:
    def __init__(self):
        self.t_retrieval = []
        self.t_generation = []

    def add_retrieval(self, ms: float):
        self.t_retrieval.append(ms)

    def add_generation(self, ms: float):
        self.t_generation.append(ms)

    def summary(self) -> Dict:
        avg_r = sum(self.t_retrieval)/len(self.t_retrieval) if self.t_retrieval else 0.0
        avg_g = sum(self.t_generation)/len(self.t_generation) if self.t_generation else 0.0
        return {
            "avg_retrieval_latency_ms": round(avg_r, 2),
            "avg_generation_latency_ms": round(avg_g, 2),
        }

class RAGEngine:
    def __init__(self):
        self.embedder = LocalEmbedder(dim=384)
        # Vector store selection
        if settings.vector_store == "qdrant":
            try:
                self.store = QdrantStore(collection=settings.collection_name, dim=384)
            except Exception:
                self.store = InMemoryStore(dim=384)
        else:
            self.store = InMemoryStore(dim=384)

        provider = (settings.llm_provider or "").strip().lower()
        print(f"Using LLM provider: {provider}, model: {settings.llm_model}")
        # LLM selection
        if provider == "openai" and settings.openai_api_key:
            try:
                self.llm = OpenAILLM(
                    api_key=settings.openai_api_key,
                    model=settings.llm_model,
                    base_url=settings.openai_base_url,
                )
                self.llm_name = f"openai:{settings.llm_model}"
            except Exception:
                self.llm = StubLLM()
                self.llm_name = "stub"
        elif provider == "openrouter" and settings.openrouter_api_key:
            try:
                self.llm = OpenRouterLLM(
                    api_key=settings.openrouter_api_key,
                    model=settings.llm_model,
                )
                self.llm_name = f"openrouter:{settings.llm_model}"
            except Exception:
                self.llm = StubLLM()
                self.llm_name = "stub"
        else:
            self.llm = StubLLM()
            self.llm_name = "stub"

        self.metrics = Metrics()
        self._doc_titles = set()
        self._chunk_count = 0
        self._doc_version = 0
        self._cache: OrderedDict[Tuple[str, int, int, str], Dict] = OrderedDict()

    def ingest_chunks(self, chunks: List[Dict]) -> Tuple[int, int]:
        vectors = []
        metas = []
        doc_titles_before = set(self._doc_titles)

        for ch in chunks:
            text = ch["text"]
            import uuid
            h = doc_hash(text)
            uid = str(uuid.UUID(h[:32]))
            meta = {
                "id": uid,
                "hash": h,
                "title": ch["title"],
                "section": ch.get("section"),
                "text": text,
            }
            v = self.embedder.embed(text)
            vectors.append(v)
            metas.append(meta)
            self._doc_titles.add(ch["title"])
            self._chunk_count += 1

        self.store.upsert(vectors, metas)
        self._doc_version += 1
        self.clear_cache()
        return (len(self._doc_titles) - len(doc_titles_before), len(metas))

    def _cache_key(self, query: str, k: int) -> Tuple[str, int, int, str]:
        return ((query or "").strip(), k, self._doc_version, self.llm_name)

    def clear_cache(self):
        self._cache.clear()

    def get_cached_answer(self, query: str, k: int) -> Dict | None:
        if not settings.cache_enabled:
            return None

        now = time.time()
        expired = [key for key, entry in self._cache.items() if entry["expires_at"] <= now]
        for key in expired:
            self._cache.pop(key, None)

        key = self._cache_key(query, k)
        entry = self._cache.get(key)
        if not entry:
            return None

        self._cache.move_to_end(key)
        return {
            "contexts": entry["contexts"],
            "answer": entry["answer"],
        }

    def cache_answer(self, query: str, k: int, contexts: List[Dict], answer: str):
        if not settings.cache_enabled:
            return

        key = self._cache_key(query, k)
        self._cache[key] = {
            "contexts": [dict(c) for c in contexts],
            "answer": answer,
            "expires_at": time.time() + max(settings.cache_ttl_seconds, 1),
        }
        self._cache.move_to_end(key)

        while len(self._cache) > max(settings.cache_max_entries, 1):
            self._cache.popitem(last=False)

    def retrieve(self, query: str, k: int = 4) -> List[Dict]:
        t0 = time.time()
        qv = self.embedder.embed(query)
        results = self.store.search(qv, k=k)
        self.metrics.add_retrieval((time.time()-t0)*1000.0)
        return [meta for score, meta in results]

    def generate(self, query: str, contexts: List[Dict]) -> str:
        t0 = time.time()
        try:
            answer = self.llm.generate(query, contexts)
        except Exception as e:
            # Keep the API responsive if the external LLM is temporarily unavailable.
            answer = StubLLM().generate(query, contexts)
            answer = f"[Provider fallback: {type(e).__name__}]\n" + answer
        self.metrics.add_generation((time.time()-t0)*1000.0)
        return answer

    def generate_stream(self, query: str, contexts: List[Dict]) -> Iterator[str]:
        t0 = time.time()
        if not settings.llm_stream:
            try:
                text = self.llm.generate(query, contexts)
            except Exception as e:
                text = f"[Provider fallback: {type(e).__name__}]\n" + StubLLM().generate(query, contexts)
            self.metrics.add_generation((time.time() - t0) * 1000.0)
            yield text
            return

        try:
            if hasattr(self.llm, "stream"):
                for token in self.llm.stream(query, contexts):
                    yield token
            else:
                yield self.llm.generate(query, contexts)
        except Exception as e:
            fallback = f"[Provider fallback: {type(e).__name__}]\n" + StubLLM().generate(query, contexts)
            for chunk in _coalesce_stream(fallback.split(" ")):
                yield chunk
        finally:
            self.metrics.add_generation((time.time() - t0) * 1000.0)

    def stats(self) -> Dict:
        m = self.metrics.summary()
        return {
            "total_docs": len(self._doc_titles),
            "total_chunks": self._chunk_count,
            "embedding_model": settings.embedding_model,
            "llm_model": self.llm_name,
            "cache_entries": len(self._cache),
            **m
        }

    def stream_text(self, text: str) -> Iterator[str]:
        # Stream cached text while preserving spaces in chunks
        words = text.split(" ")
        buffer = ""
        for i, word in enumerate(words):
            buffer += word
            if i < len(words) - 1:
                buffer += " "
            
            if len(buffer) >= 24 or i == len(words) - 1:
                yield buffer
                buffer = ""

# ---- Helpers ----
def build_chunks_from_docs(docs: List[Dict], chunk_size: int, overlap: int) -> List[Dict]:
    out = []
    for d in docs:
        for ch in chunk_text(d["text"], chunk_size, overlap):
            out.append({"title": d["title"], "section": d["section"], "text": ch})
    return out
