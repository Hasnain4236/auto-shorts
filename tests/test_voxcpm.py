"""VoxCPM2 voice: take checks, word placement, tempo fit, and falling back to Edge.
Never starts llama.cpp."""
import subprocess

import pytest

from pipeline import align, tts, voxcpm
from pipeline.media import ffmpeg_bin, probe


def test_script_words_follow_the_heard_rhythm():
    heard = [{"text": "तुम्हें", "start": 0.2, "end": 0.6}, {"text": "eclipse", "start": 0.6, "end": 1.4},
             {"text": "दिखेगा?", "start": 2.0, "end": 2.6}]   # a pause before the last word
    words = align.place(["तुम्हें", "eclipse", "दिखेगा?"], heard, 3.0)
    assert [w["text"] for w in words] == ["तुम्हें", "eclipse", "दिखेगा?"]   # the script's words, not Whisper's
    assert words[0]["start"] == pytest.approx(0.2) and words[-1]["end"] <= 2.6
    assert words[2]["start"] == pytest.approx(1.4, abs=0.05)                   # lands after the pause starts
    assert all(a["start"] <= b["start"] for a, b in zip(words, words[1:]))


def test_words_spread_evenly_without_whisper():
    words = align.place(["a", "bb", "c"], [], 2.0)
    assert words[0]["start"] == pytest.approx(0.05) and words[-1]["end"] <= 2.0
    assert align.place([], [], 2.0) == []


def test_take_check_catches_runaway_and_cutoff():
    assert voxcpm.take_ok(6.0, 15)
    assert not voxcpm.take_ok(30.0, 15)    # repeated words
    assert not voxcpm.take_ok(1.0, 15)     # cut off


def test_reference_voices_ship_with_the_repo():
    assert voxcpm.reference("man").exists() and voxcpm.reference("woman").exists()
    with pytest.raises(voxcpm.VoxError):
        voxcpm.reference("robot")


def test_tempo_fit_speeds_up_a_long_take(tmp_path):
    seg = tmp_path / "hook.mp3"
    subprocess.run([ffmpeg_bin(), "-loglevel", "error", "-f", "lavfi", "-i", "sine=f=300:d=6", str(seg)], check=True)
    assert tts.fit_tempo([{"name": "hook"}], tmp_path, 38.0, 30, 40) == 1.0         # already fits
    factor = tts.fit_tempo([{"name": "hook"}], tmp_path, 42.0, 30, 40)
    assert factor == pytest.approx(42 / 35, abs=0.01) and probe(seg).duration == pytest.approx(6 / factor, abs=0.1)
    assert tts.fit_tempo([{"name": "hook"}], tmp_path, 90.0, 30, 40) == tts.MAX_TEMPO  # never sounds chipmunked


def test_voxcpm_failure_falls_back_to_edge(monkeypatch, tmp_path):
    def broken(segs, voice, work):
        raise voxcpm.VoxError("llama-server not found")

    monkeypatch.setattr(voxcpm, "synthesise", broken)
    monkeypatch.setattr(tts, "_edge_with_retry", lambda text, voice, rate, out, waits=(): [{"text": text}])
    engine, voice, _ = tts.synthesise([{"name": "hook", "text": "नमस्ते"}], ["voxcpm:woman", "hi-IN-SwaraNeural"],
                                      20, tmp_path)
    assert (engine, voice) == ("edge-tts", "hi-IN-SwaraNeural")
