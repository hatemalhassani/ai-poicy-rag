from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
import json
from typing import List
from .models import IngestResponse, AskRequest, AskResponse, MetricsResponse, Citation, Chunk
from .settings import settings
from .ingest import load_documents
from .rag import RAGEngine, build_chunks_from_docs

app = FastAPI(title="AI Policy & Product Helper")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = RAGEngine()

@app.get("/api/health")
def health():
    return {"status": "ok"}

@app.get("/api/metrics", response_model=MetricsResponse)
def metrics():
    s = engine.stats()
    return MetricsResponse(**s)

@app.post("/api/ingest", response_model=IngestResponse)
def ingest():
    docs = load_documents(settings.data_dir)
    chunks = build_chunks_from_docs(docs, settings.chunk_size, settings.chunk_overlap)
    new_docs, new_chunks = engine.ingest_chunks(chunks)
    return IngestResponse(indexed_docs=new_docs, indexed_chunks=new_chunks)

@app.post("/api/ask", response_model=AskResponse)
def ask(req: AskRequest):
    k = req.k or 4
    cached = engine.get_cached_answer(req.query, k)
    if cached:
        ctx = cached["contexts"]
        answer = cached["answer"]
    else:
        ctx = engine.retrieve(req.query, k=k)
        answer = engine.generate(req.query, ctx)
        engine.cache_answer(req.query, k, ctx, answer)
    citations = [Citation(title=c.get("title"), section=c.get("section")) for c in ctx]
    chunks = [Chunk(title=c.get("title"), section=c.get("section"), text=c.get("text")) for c in ctx]
    stats = engine.stats()
    return AskResponse(
        query=req.query,
        answer=answer,
        citations=citations,
        chunks=chunks,
        metrics={
            "retrieval_ms": stats["avg_retrieval_latency_ms"],
            "generation_ms": stats["avg_generation_latency_ms"],
        }
    )


@app.post("/api/ask/stream")
def ask_stream(req: AskRequest):
    k = req.k or 4
    cached = engine.get_cached_answer(req.query, k)
    if cached:
        ctx = cached["contexts"]
        cached_answer = cached["answer"]
    else:
        ctx = engine.retrieve(req.query, k=k)
        cached_answer = None
    citations = [{"title": c.get("title"), "section": c.get("section")} for c in ctx]
    chunks = [
        {"title": c.get("title"), "section": c.get("section"), "text": c.get("text")}
        for c in ctx
    ]

    def sse_event(event_type: str, payload: dict) -> str:
        return (
            f"event: {event_type}\n"
            f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
        )

    def event_generator():
        yield sse_event("meta", {
            "type": "meta",
            "query": req.query,
            "citations": citations,
            "chunks": chunks,
            "cached": cached_answer is not None,
        })
        try:
            if cached_answer is not None:
                for token in engine.stream_text(cached_answer):
                    yield sse_event("token", {"type": "token", "content": token})
            else:
                answer_parts = []
                for token in engine.generate_stream(req.query, ctx):
                    answer_parts.append(token)
                    yield sse_event("token", {"type": "token", "content": token})
                engine.cache_answer(req.query, k, ctx, "".join(answer_parts))
            stats = engine.stats()
            yield sse_event("done", {
                "type": "done",
                "metrics": {
                    "retrieval_ms": stats["avg_retrieval_latency_ms"],
                    "generation_ms": stats["avg_generation_latency_ms"],
                },
            })
        except Exception as e:
            yield sse_event("error", {"type": "error", "message": str(e)})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
