import numpy as np
import pytest

from newstracker import qa
from newstracker.ingest import SAMPLE_RATE
from newstracker.pipeline import Worker
from newstracker.store import Store
from newstracker.transcriber import Piece, split_committed


@pytest.fixture
def store():
    return Store(":memory:")


def _fill(store, texts, step=5.0):
    s = store.create_session("test://feed")
    for i, t in enumerate(texts):
        store.add_segment(s.id, i * step, i * step + step - 0.5, 1000 + i * step, t)
    return s.id


# ---------------------------------------------------------------- store
def test_segments_search_recent_delete(store):
    sid = _fill(store, ["The prime minister arrived in Delhi",
                        "Markets rallied after the announcement",
                        "Heavy rain is expected in Chennai tomorrow"])
    assert [s.text.split()[0] for s in store.segments(sid)] == ["The", "Markets", "Heavy"]
    assert [s.t_start for s in store.segments(sid, since_id=1)] == [5.0, 10.0]
    assert store.search(sid, "what about rain in chennai?")[0].text.startswith("Heavy")
    assert store.search(sid, "?!") == []
    assert len(store.recent(sid, 6)) == 2
    store.delete_session(sid)
    assert store.get_session(sid) is None
    assert store.search(sid, "rain") == []


def test_search_is_scoped_to_session(store):
    a = _fill(store, ["cricket score update"])
    b = _fill(store, ["cricket world cup final"])
    assert {s.session_id for s in store.search(a, "cricket")} == {a}
    assert {s.session_id for s in store.search(b, "cricket")} == {b}


# ---------------------------------------------------------------- commit logic
def test_split_committed_only_cuts_inside_pauses():
    # a | pause | b, c  (b->c continuous speech) | d near the buffer end
    pieces = [Piece(0, 4, "a"), Piece(4.6, 7, "b"), Piece(7.05, 9, "c"), Piece(9.1, 11.8, "d")]
    done, drop = split_committed(pieces, 12.0, guard=1.5, force=False)
    assert [p.text for p in done] == ["a"] and drop == pytest.approx(4.3)
    done, drop = split_committed(pieces, 12.0, guard=1.5, force=True)
    assert len(done) == 4 and drop == 12.0
    # trailing silence after the last ready piece counts as a pause
    done, drop = split_committed([Piece(0, 3, "x")], 12.0, guard=1.5, force=False)
    assert [p.text for p in done] == ["x"] and drop == pytest.approx(6.75)
    assert split_committed([], 12.0, 1.5, False) == ([], 10.5)            # silence: drop most
    assert split_committed([Piece(11, 11.9, "x")], 12.0, 1.5, False) == ([], 0.0)  # wait
    continuous = [Piece(0, 5, "p"), Piece(5.05, 11.9, "q")]                 # no pause yet
    assert split_committed(continuous, 12.0, 1.5, False) == ([], 0.0)


class FakeReader:
    """Yields 1 s blocks; every sample's value is its absolute stream time in seconds."""
    def __init__(self, seconds):
        self.seconds = seconds
        self.returncode = 0
        self.stderr_tail = ""

    def blocks(self, block_seconds=1.0):
        for k in range(self.seconds):
            yield (k + np.arange(SAMPLE_RATE) / SAMPLE_RATE).astype(np.float32)

    def stop(self):
        pass


class FakeTranscriber:
    """Hears one word per stream second k, spoken from k+0.1 to k+0.6 (then a pause),
    but only if that whole word is inside the audio it is given."""
    def transcribe(self, audio):
        t0, t1 = float(audio[0]), float(audio[-1])
        out = []
        for k in range(int(t0), int(t1) + 1):
            if t0 <= k + 0.1 and k + 0.6 <= t1:
                out.append(Piece(k + 0.1 - t0, k + 0.6 - t0, f"w{k}"))
        return out


def test_worker_streams_every_second_exactly_once_in_order(store):
    s = store.create_session("fake")
    events = []
    w = Worker(s.id, "fake", store, FakeTranscriber, events.append,
               chunk_seconds=5, ffmpeg="ffmpeg", pace_realtime=False)
    w._loop(FakeReader(23), FakeTranscriber(), t0_wall=1000.0)
    segs = store.segments(s.id)
    assert [x.text for x in segs] == [f"w{k}" for k in range(23)]
    assert [x.t_start for x in segs] == pytest.approx([k + 0.1 for k in range(23)], abs=1e-3)
    assert segs[3].wall_time == pytest.approx(1003.1, abs=1e-3)
    assert sum(e["type"] == "segment" for e in events) == 23


# ---------------------------------------------------------------- QA
def test_fmt_ts():
    assert qa.fmt_ts(0) == "00:00:00"
    assert qa.fmt_ts(3725.9) == "01:02:05"


def test_select_context_full_when_it_fits_else_retrieves(store):
    texts = [f"filler sentence number {i}" for i in range(400)]
    texts[3] = "The finance minister announced a new budget"
    sid = _fill(store, texts, step=5.0)
    assert len(qa.select_context(store, sid, "budget", 10**6)) == 400
    small = qa.select_context(store, sid, "what did the finance minister announce?", 6000)
    assert any("finance minister" in s.text for s in small)
    assert small[-1].text == texts[-1]  # latest material is kept
    assert sum(len(s.text) + 12 for s in small) <= 6000


def test_answer_uses_llm_with_timestamped_transcript(store):
    sid = _fill(store, ["Floods hit Assam", "Rescue teams were deployed"])
    seen = {}

    def fake_llm(system, prompt):
        seen["system"], seen["prompt"] = system, prompt
        return "Floods hit Assam [00:00:00]."

    r = qa.answer(store, sid, "What happened?", fake_llm, 10**6)
    assert r == {"answer": "Floods hit Assam [00:00:00].", "segments_used": 2, "full_transcript": True}
    assert "[00:00:05] Rescue teams were deployed" in seen["prompt"]
    assert "Question: What happened?" in seen["prompt"]
    assert "timestamp" in seen["system"]


def test_answer_with_empty_transcript_does_not_call_llm(store):
    sid = store.create_session("x").id
    r = qa.answer(store, sid, "anything?", lambda *_: pytest.fail("llm called"), 1000)
    assert r["segments_used"] == 0
