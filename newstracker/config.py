"""Runtime settings, read from environment variables (and a local .env file)."""
import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()
# Windows without Developer Mode can't symlink the HF cache; that is harmless.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def _env(name: str, default: str) -> str:
    v = os.getenv(name)
    return v if v not in (None, "") else default


@dataclass(frozen=True)
class Settings:
    # Gemini
    gemini_api_key: str = field(default_factory=lambda: _env("GEMINI_API_KEY", ""))
    gemini_model: str = field(default_factory=lambda: _env("GEMINI_MODEL", "gemini-2.5-flash"))

    # Whisper
    whisper_model: str = field(default_factory=lambda: _env("WHISPER_MODEL", "small"))
    whisper_device: str = field(default_factory=lambda: _env("WHISPER_DEVICE", "auto"))  # auto|cuda|cpu
    whisper_language: str = field(default_factory=lambda: _env("WHISPER_LANGUAGE", ""))  # "" = detect

    # Streaming
    chunk_seconds: float = field(default_factory=lambda: float(_env("CHUNK_SECONDS", "12")))
    ffmpeg_path: str = field(default_factory=lambda: _env("FFMPEG_PATH", "ffmpeg"))

    # Storage / QA
    db_path: str = field(default_factory=lambda: _env("DB_PATH", "data/newstracker.db"))
    # Transcripts shorter than this are sent to Gemini whole; longer ones are retrieved.
    full_context_chars: int = field(default_factory=lambda: int(_env("FULL_CONTEXT_CHARS", "400000")))


settings = Settings()
