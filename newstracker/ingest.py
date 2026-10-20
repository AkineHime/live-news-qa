"""Turn a source (YouTube / any yt-dlp URL, direct stream URL, or local file) into
a stream of 16 kHz mono float32 audio blocks via ffmpeg."""
import os
import shutil
import subprocess
import threading
from dataclasses import dataclass, field
from typing import Dict, Iterator, Optional

import numpy as np

SAMPLE_RATE = 16_000
_BYTES_PER_SAMPLE = 2  # s16le


@dataclass
class ResolvedSource:
    media_url: str               # what ffmpeg should open
    title: str
    is_live: bool
    headers: Dict[str, str] = field(default_factory=dict)


def resolve(source: str) -> ResolvedSource:
    """Local files pass straight through; URLs go through yt-dlp to find the audio stream."""
    if os.path.exists(source):
        return ResolvedSource(source, os.path.basename(source), is_live=False)

    import yt_dlp  # imported lazily: only needed for URLs

    opts = {"quiet": True, "no_warnings": True, "noplaylist": True,
            "format": "bestaudio/best"}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(source, download=False)
    if info.get("_type") == "playlist" and info.get("entries"):
        info = info["entries"][0]
    url = info.get("url")
    if not url and info.get("requested_formats"):
        url = info["requested_formats"][0]["url"]
    if not url:
        raise RuntimeError("yt-dlp found no playable audio stream for this URL")
    return ResolvedSource(
        media_url=url,
        title=info.get("title") or source,
        is_live=bool(info.get("is_live")),
        headers=dict(info.get("http_headers") or {}),
    )


def find_ffmpeg(configured: str = "ffmpeg") -> str:
    found = shutil.which(configured)
    if found:
        return found
    # winget installs ffmpeg under %LOCALAPPDATA%\Microsoft\WinGet; a shell opened before
    # the install won't have it on PATH yet.
    root = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "WinGet")
    for base in (os.path.join(root, "Links"), os.path.join(root, "Packages")):
        for dirpath, _dirs, files in os.walk(base):
            if "ffmpeg.exe" in files:
                return os.path.join(dirpath, "ffmpeg.exe")
    raise FileNotFoundError("ffmpeg not found: install it or set FFMPEG_PATH")


class AudioReader:
    """Runs ffmpeg and yields float32 audio blocks of `block_seconds` until EOF or stop()."""

    def __init__(self, src: ResolvedSource, ffmpeg: str, pace_realtime: bool = False):
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin"]
        if src.media_url.startswith(("http://", "https://")):
            cmd += ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "5"]
            if src.headers:
                cmd += ["-headers", "".join(f"{k}: {v}\r\n" for k, v in src.headers.items())]
        if pace_realtime and not src.is_live:
            cmd += ["-re"]  # play recorded media at real speed so it behaves like a live feed
        cmd += ["-i", src.media_url, "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
                "-f", "s16le", "pipe:1"]
        self._cmd = cmd
        self._proc: Optional[subprocess.Popen] = None
        self._stopped = threading.Event()
        self.stderr_tail = ""

    def blocks(self, block_seconds: float = 1.0) -> Iterator[np.ndarray]:
        n_bytes = int(block_seconds * SAMPLE_RATE) * _BYTES_PER_SAMPLE
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self._proc = subprocess.Popen(self._cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                      creationflags=flags)
        threading.Thread(target=self._drain_stderr, daemon=True).start()
        try:
            while not self._stopped.is_set():
                buf = self._proc.stdout.read(n_bytes)
                if not buf:
                    break
                buf = buf[: len(buf) - len(buf) % _BYTES_PER_SAMPLE]
                yield np.frombuffer(buf, dtype="<i2").astype(np.float32) / 32768.0
        finally:
            self.stop()

    def _drain_stderr(self):
        for line in self._proc.stderr:
            self.stderr_tail = (self.stderr_tail + line.decode(errors="replace"))[-2000:]

    def stop(self):
        self._stopped.set()
        if self._proc and self._proc.poll() is None:
            self._proc.kill()
            self._proc.wait(timeout=5)

    @property
    def returncode(self) -> Optional[int]:
        return self._proc.returncode if self._proc else None
