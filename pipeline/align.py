"""Word timings for a voice that doesn't give them: the script's own words, timed to the audio.

Captions must show the words the script says (a Whisper transcript of Hindi gets words wrong),
so Whisper is used only for the rhythm: its words give a map from "how far through the text"
(by characters) to "how far through the audio", and each script word is placed on that map.
"""
from __future__ import annotations

import bisect
import logging
from pathlib import Path
from typing import Any

from pipeline.media import probe

log = logging.getLogger(__name__)


def _weight(word: str) -> int:
    return max(1, len(word.strip(".,!?।;:\"'“”‘’()-")))


def place(script_words: list[str], heard: list[dict[str, Any]], duration: float) -> list[dict[str, Any]]:
    """Script words with start/end, placed by character share on the heard words' timeline.
    No heard words -> spread evenly over the clip."""
    if not script_words:
        return []
    pts = [(0.0, heard[0]["start"])] if heard else [(0.0, 0.05)]
    if heard:
        total = sum(_weight(w["text"]) for w in heard)
        acc = 0
        for w in heard:
            acc += _weight(w["text"])
            pts.append((acc / total, float(w["end"])))
    else:
        pts.append((1.0, max(0.1, duration - 0.05)))
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]

    def at(frac: float) -> float:
        i = min(max(bisect.bisect_left(xs, frac), 1), len(xs) - 1)
        x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
        return y0 if x1 == x0 else y0 + (y1 - y0) * (frac - x0) / (x1 - x0)

    total = sum(_weight(w) for w in script_words)
    out, acc = [], 0
    for w in script_words:
        a, acc = acc, acc + _weight(w)
        start, end = at(a / total), at(acc / total)
        out.append({"text": w, "start": round(start, 3), "end": round(max(end - 0.02, start + 0.05), 3)})
    return out


class Aligner:
    def __init__(self, language: str):
        from faster_whisper import WhisperModel

        self.language = language
        self.model = WhisperModel("base", device="cpu", compute_type="int8")

    def heard(self, audio: Path) -> list[dict[str, Any]]:
        segments, _ = self.model.transcribe(str(audio), word_timestamps=True, language=self.language)
        return [{"text": w.word.strip(), "start": w.start, "end": w.end}
                for seg in segments for w in (seg.words or []) if w.word.strip()]

    def segment_words(self, text: str, audio: Path) -> list[dict[str, Any]]:
        try:
            heard = self.heard(audio)
        except Exception as e:
            log.warning("align: whisper failed on %s (%s); spreading words evenly", audio.name, e)
            heard = []
        return place(text.split(), heard, probe(audio).duration)
