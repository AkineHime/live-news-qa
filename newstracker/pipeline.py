"""One background worker per session: audio -> transcript segments -> store + live subscribers."""
import logging
import threading
import time
from typing import Callable, Dict, List, Optional

import numpy as np

from .ingest import SAMPLE_RATE, AudioReader, find_ffmpeg, resolve
from .store import Segment, Store
from .transcriber import Transcriber, split_committed

log = logging.getLogger(__name__)

GUARD_SECONDS = 1.5      # don't trust words this close to the end of the buffer
MAX_BUFFER_FACTOR = 2.5  # force-commit if the buffer grows past chunk * this


class Worker(threading.Thread):
    def __init__(self, session_id: int, source: str, store: Store,
                 get_transcriber: Callable[[], Transcriber], on_event: Callable[[dict], None],
                 chunk_seconds: float, ffmpeg: str, pace_realtime: bool):
        super().__init__(daemon=True, name=f"session-{session_id}")
        self.session_id = session_id
        self.source = source
        self.store = store
        self.get_transcriber = get_transcriber
        self.on_event = on_event
        self.chunk_seconds = chunk_seconds
        self.ffmpeg = ffmpeg
        self.pace_realtime = pace_realtime
        self.reader: Optional[AudioReader] = None
        self._stop = threading.Event()

    def stop(self):
        self._stop.set()
        if self.reader:
            self.reader.stop()

    def _status(self, status: str, **extra):
        self.store.update_session(self.session_id, status=status, **extra)
        self.on_event({"type": "status", "session_id": self.session_id, "status": status, **extra})

    def run(self):
        try:
            src = resolve(self.source)
            self.store.update_session(self.session_id, title=src.title, is_live=int(src.is_live))
            self.on_event({"type": "meta", "session_id": self.session_id,
                           "title": src.title, "is_live": src.is_live})
            transcriber = self.get_transcriber()
            self.reader = AudioReader(src, find_ffmpeg(self.ffmpeg), self.pace_realtime)
            self._status("running", started_at=time.time())
            self._loop(self.reader, transcriber, time.time())
            if self._stop.is_set():
                self._status("stopped")
            elif self.reader.returncode:
                self._status("error", error=self.reader.stderr_tail.strip()[-500:] or
                             f"ffmpeg exited with code {self.reader.returncode}")
            else:
                self._status("finished")
        except Exception as e:
            log.exception("session %s failed", self.session_id)
            self._status("error", error=str(e)[:500])

    def _loop(self, reader, transcriber: Transcriber, t0_wall: float):
        buf: List[np.ndarray] = []
        buf_len = 0.0     # seconds of audio in buf
        buf_start = 0.0   # stream offset of buf[0]
        for block in reader.blocks(1.0):
            buf.append(block)
            buf_len += len(block) / SAMPLE_RATE
            if buf_len >= self.chunk_seconds:
                buf, buf_len, buf_start = self._flush(
                    transcriber, buf, buf_len, buf_start, t0_wall,
                    force=buf_len >= self.chunk_seconds * MAX_BUFFER_FACTOR)
        if buf_len > 0.3 and not self._stop.is_set():
            self._flush(transcriber, buf, buf_len, buf_start, t0_wall, force=True)

    def _flush(self, transcriber, buf, buf_len, buf_start, t0_wall, force):
        audio = np.concatenate(buf)
        pieces = transcriber.transcribe(audio)
        done, drop = split_committed(pieces, buf_len, GUARD_SECONDS, force)
        for p in done:
            seg = self.store.add_segment(self.session_id, buf_start + p.start,
                                         buf_start + p.end, t0_wall + buf_start + p.start, p.text)
            self.on_event({"type": "segment", **seg.to_dict()})
        keep = audio[int(drop * SAMPLE_RATE):]
        return ([keep] if len(keep) else []), len(keep) / SAMPLE_RATE, buf_start + drop


class Manager:
    """Owns the shared Whisper model and the running workers."""

    def __init__(self, store: Store, settings, transcriber_factory=None):
        self.store = store
        self.settings = settings
        self._factory = transcriber_factory or (lambda: Transcriber(
            settings.whisper_model, settings.whisper_device, settings.whisper_language))
        self._transcriber: Optional[Transcriber] = None
        self._model_lock = threading.Lock()
        self.workers: Dict[int, Worker] = {}
        self._listeners: List[Callable[[dict], None]] = []

    def transcriber(self) -> Transcriber:
        with self._model_lock:
            if self._transcriber is None:
                self._transcriber = self._factory()
            return self._transcriber

    def subscribe(self, fn: Callable[[dict], None]):
        self._listeners.append(fn)

    def unsubscribe(self, fn):
        if fn in self._listeners:
            self._listeners.remove(fn)

    def _emit(self, event: dict):
        for fn in list(self._listeners):
            try:
                fn(event)
            except Exception:
                log.exception("listener failed")

    def start(self, source: str, pace_realtime: bool = False) -> int:
        session = self.store.create_session(source)
        w = Worker(session.id, source, self.store, self.transcriber, self._emit,
                   self.settings.chunk_seconds, self.settings.ffmpeg_path, pace_realtime)
        self.workers[session.id] = w
        w.start()
        return session.id

    def stop(self, session_id: int):
        w = self.workers.get(session_id)
        if w:
            w.stop()

    def stop_all(self):
        for w in self.workers.values():
            w.stop()
