"""FastAPI app: start/stop sessions, stream transcripts live (SSE), ask questions."""
import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager
from typing import Callable, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import qa
from .config import Settings, settings as default_settings
from .pipeline import Manager
from .store import Store

STATIC = os.path.join(os.path.dirname(__file__), "static")
log = logging.getLogger(__name__)


class StartRequest(BaseModel):
    source: str = Field(..., min_length=1, description="YouTube/stream URL or local file path")
    pace_realtime: bool = Field(False, description="play recorded media at real speed")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)


def create_app(settings: Settings = default_settings, store: Optional[Store] = None,
               manager: Optional[Manager] = None,
               llm: Optional[Callable[[str, str], str]] = None) -> FastAPI:
    store = store or Store(settings.db_path)
    manager = manager or Manager(store, settings)

    # Sessions left "running" by a previous server process were interrupted.
    for s in store.list_sessions():
        if s.status in ("starting", "running"):
            store.update_session(s.id, status="stopped")

    @asynccontextmanager
    async def lifespan(_app):
        yield
        manager.stop_all()

    app = FastAPI(title="Live News Tracker", lifespan=lifespan)
    app.state.store, app.state.manager = store, manager

    def get_llm():
        if llm is not None:
            return llm
        if not settings.gemini_api_key:
            raise HTTPException(503, "GEMINI_API_KEY is not set. Add it to .env and restart.")
        if not hasattr(app.state, "llm"):
            app.state.llm = qa.gemini_llm(settings.gemini_api_key, settings.gemini_model)
        return app.state.llm

    def session_or_404(session_id: int):
        s = store.get_session(session_id)
        if s is None:
            raise HTTPException(404, "no such session")
        return s

    @app.get("/api/health")
    def health():
        t = manager._transcriber
        return {"gemini_configured": bool(settings.gemini_api_key or llm),
                "gemini_model": settings.gemini_model,
                "whisper_model": settings.whisper_model,
                "whisper_device": getattr(t, "device", None)}

    @app.get("/api/sessions")
    def list_sessions():
        return [s.to_dict() for s in store.list_sessions()]

    @app.post("/api/sessions", status_code=201)
    def start(req: StartRequest):
        sid = manager.start(req.source.strip(), req.pace_realtime)
        return store.get_session(sid).to_dict()

    @app.get("/api/sessions/{session_id}")
    def get_session(session_id: int):
        return session_or_404(session_id).to_dict()

    @app.post("/api/sessions/{session_id}/stop")
    def stop(session_id: int):
        session_or_404(session_id)
        manager.stop(session_id)
        return {"ok": True}

    @app.delete("/api/sessions/{session_id}")
    def delete(session_id: int):
        session_or_404(session_id)
        manager.stop(session_id)
        store.delete_session(session_id)
        return {"ok": True}

    @app.get("/api/sessions/{session_id}/segments")
    def segments(session_id: int, since_id: int = 0):
        session_or_404(session_id)
        return [s.to_dict() for s in store.segments(session_id, since_id)]

    @app.get("/api/sessions/{session_id}/search")
    def search(session_id: int, q: str):
        session_or_404(session_id)
        return sorted((s.to_dict() for s in store.search(session_id, q)),
                      key=lambda d: d["t_start"])

    @app.post("/api/sessions/{session_id}/ask")
    def ask(session_id: int, req: AskRequest):
        session_or_404(session_id)
        try:
            return qa.answer(store, session_id, req.question, get_llm(),
                             settings.full_context_chars)
        except HTTPException:
            raise
        except Exception as e:
            log.exception("ask failed")
            raise HTTPException(502, f"Gemini request failed: {e}")

    @app.get("/api/sessions/{session_id}/events")
    async def events(session_id: int):
        session_or_404(session_id)
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()

        def listener(ev: dict):
            if ev.get("session_id") == session_id:
                loop.call_soon_threadsafe(queue.put_nowait, ev)

        manager.subscribe(listener)

        async def gen():
            try:
                yield "retry: 2000\n\n"
                while True:
                    try:
                        ev = await asyncio.wait_for(queue.get(), timeout=15)
                        yield f"data: {json.dumps(ev)}\n\n"
                    except asyncio.TimeoutError:
                        yield ": keep-alive\n\n"
            finally:
                manager.unsubscribe(listener)

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache"})

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    def index():
        return FileResponse(os.path.join(STATIC, "index.html"))

    return app
