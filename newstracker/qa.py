"""Answer questions about a session's transcript with Gemini, citing timestamps."""
from typing import Callable, List, Optional

from .store import Segment, Store

SYSTEM_PROMPT = """You answer questions about a live news broadcast using ONLY its transcript.
The transcript comes from automatic speech recognition, so names and numbers may be misheard.

Rules:
- Base every claim on the transcript. If it doesn't cover the question, say so plainly.
- Cite the moment you rely on with its timestamp in square brackets, exactly as shown in
  the transcript, e.g. [00:14:32]. Cite after each claim, not in a list at the end.
- Prefer the most recent statement when the broadcast updates or corrects itself.
- Keep answers short and factual; use bullet points for several items.
"""

RECENT_SECONDS = 15 * 60  # always include the last 15 minutes when retrieving


def fmt_ts(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def render_transcript(segments: List[Segment]) -> str:
    return "\n".join(f"[{fmt_ts(s.t_start)}] {s.text}" for s in segments)


def select_context(store: Store, session_id: int, question: str, budget_chars: int) -> List[Segment]:
    """Whole transcript if it fits the budget; otherwise keyword hits plus the recent window."""
    everything = store.segments(session_id)
    if sum(len(s.text) + 12 for s in everything) <= budget_chars:
        return everything
    # Search hits first (best-ranked first), then recent material newest-first,
    # until the budget is spent. Older recent lines go before relevant hits do.
    candidates = store.search(session_id, question, limit=60) + \
        list(reversed(store.recent(session_id, RECENT_SECONDS)))
    picked, used = {}, 0
    for s in candidates:
        cost = len(s.text) + 12
        if s.id in picked or used + cost > budget_chars:
            continue
        picked[s.id] = s
        used += cost
    return sorted(picked.values(), key=lambda s: s.t_start)


def build_prompt(title: Optional[str], segments: List[Segment], question: str,
                 full: bool) -> str:
    scope = "full transcript" if full else "transcript excerpts (search hits + the latest 15 minutes)"
    return (f"Broadcast: {title or 'unknown'}\n"
            f"Below is the {scope}, one line per spoken segment, prefixed with "
            f"[hh:mm:ss] from the start of the stream.\n\n"
            f"<transcript>\n{render_transcript(segments)}\n</transcript>\n\n"
            f"Question: {question}")


def gemini_llm(api_key: str, model: str) -> Callable[[str, str], str]:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)

    def ask(system: str, prompt: str) -> str:
        resp = client.models.generate_content(
            model=model, contents=prompt,
            config=types.GenerateContentConfig(system_instruction=system, temperature=0.2))
        return resp.text or ""

    return ask


def answer(store: Store, session_id: int, question: str, llm: Callable[[str, str], str],
           budget_chars: int) -> dict:
    session = store.get_session(session_id)
    if session is None:
        raise KeyError(session_id)
    segs = select_context(store, session_id, question, budget_chars)
    if not segs:
        return {"answer": "Nothing has been transcribed yet. Give the stream a few seconds.",
                "segments_used": 0, "full_transcript": True}
    full = len(segs) == len(store.segments(session_id))
    text = llm(SYSTEM_PROMPT, build_prompt(session.title, segs, question, full))
    return {"answer": text.strip(), "segments_used": len(segs), "full_transcript": full}
