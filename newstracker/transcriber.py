"""Streaming speech-to-text with faster-whisper (CUDA float16 when available, else CPU int8)."""
import glob
import logging
import os
import sys
import threading
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from .ingest import SAMPLE_RATE

log = logging.getLogger(__name__)


@dataclass
class Piece:
    start: float  # seconds, relative to the audio passed in
    end: float
    text: str


def _add_cuda_dlls() -> None:
    """On Windows, make the cuBLAS / cuDNN DLLs from the nvidia-* pip wheels loadable."""
    if os.name != "nt":
        return
    for site in sys.path:
        for d in glob.glob(os.path.join(site, "nvidia", "*", "bin")):
            os.add_dll_directory(d)
            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")


class Transcriber:
    def __init__(self, model_size: str = "small", device: str = "auto", language: str = ""):
        _add_cuda_dlls()
        from faster_whisper import WhisperModel

        self.language = language or None
        self._lock = threading.Lock()  # one decode at a time on the shared model
        attempts = [("cuda", "float16"), ("cpu", "int8")]
        if device == "cpu":
            attempts = [("cpu", "int8")]
        elif device == "cuda":
            attempts = [("cuda", "float16")]
        last_err = None
        for dev, ctype in attempts:
            try:
                self.model = WhisperModel(model_size, device=dev, compute_type=ctype)
                # A tiny warm-up decode proves the CUDA libraries actually load.
                list(self.model.transcribe(np.zeros(SAMPLE_RATE, np.float32), language="en")[0])
                self.device = f"{dev}/{ctype}"
                log.info("whisper %s on %s", model_size, self.device)
                return
            except Exception as e:  # missing CUDA libs, no GPU, out of memory...
                log.warning("whisper on %s failed: %s", dev, e)
                last_err = e
        raise RuntimeError(f"could not load whisper model: {last_err}")

    def transcribe(self, audio: np.ndarray) -> List[Piece]:
        with self._lock:
            segments, _info = self.model.transcribe(
                audio, language=self.language, beam_size=1, vad_filter=True,
                condition_on_previous_text=False, word_timestamps=True)
            out = []
            for s in segments:
                if not s.text.strip():
                    continue
                # word timings are much tighter than segment timings, and the buffer is
                # cut at these times, so use them when available
                start, end = (s.words[0].start, s.words[-1].end) if s.words else (s.start, s.end)
                out.append(Piece(start, end, s.text.strip()))
            return out


def split_committed(pieces: List[Piece], buffer_seconds: float, guard: float,
                    force: bool, min_gap: float = 0.3) -> Tuple[List[Piece], float]:
    """Decide which pieces of a buffer transcription are final.

    Pieces ending within `guard` seconds of the buffer end may be cut mid-word, so
    they are held back and re-transcribed with the next audio. The buffer is only
    ever cut in the middle of a pause of at least `min_gap` seconds: cutting where
    speech is continuous makes Whisper hear the tail of the last word twice.
    Returns (committed pieces, seconds of audio to drop from the buffer front).
    With `force` (end of stream, or the buffer grew too long) everything commits.
    """
    if force:
        return pieces, buffer_seconds
    if not pieces:  # silence / music: nothing to wait for, keep only the tail
        return [], max(0.0, buffer_seconds - guard)
    limit = buffer_seconds - guard
    n_ready = sum(1 for p in pieces if p.end <= limit)
    for k in range(n_ready - 1, -1, -1):
        gap_end = pieces[k + 1].start if k + 1 < len(pieces) else limit
        if gap_end - pieces[k].end >= min_gap:
            return pieces[:k + 1], (pieces[k].end + gap_end) / 2
    return [], 0.0
