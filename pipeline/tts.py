"""Stage: tts — voiceover, one synthesis per segment (hook, beats, cta).

Synthesising each segment separately gives exact segment timings, so video cuts
land precisely on beat boundaries. edge-tts also returns word timings, which the
captions stage uses directly (faster-whisper is only needed for the offline fallback).

If the total length falls outside video.duration_s, the speaking rate is adjusted
and the voice re-synthesised (max 2 retries).

Voices named "voxcpm:<name>" use VoxCPM2 on the CPU (pipeline/voxcpm.py), cloning
assets/voices/voxcpm_<name>.wav. It has no rate setting and no word timings, so the length is
fitted with a tempo change and the script's words are timed against the audio (pipeline/align.py).

Outputs: voice.mp3 (loudness-normalised to -16 LUFS), timing.json
"""
from __future__ import annotations

import asyncio
import logging
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from pipeline import experiment, hinglish
from pipeline.media import MediaError, probe, run_ffmpeg
from pipeline.stages import StageContext
from pipeline.state import atomic_write_json, read_json

log = logging.getLogger(__name__)

GAP_AFTER_HOOK = 0.30
GAP_BETWEEN = 0.18


def segments_from_script(script: dict[str, Any]) -> list[dict[str, str]]:
    segs = [{"name": "hook", "text": script["hook"].strip()}]
    segs += [{"name": f"beat{i}", "text": b["narration"].strip()} for i, b in enumerate(script["beats"], start=1)]
    segs.append({"name": "cta", "text": script["cta"].strip().lstrip(".… ").strip()})
    return segs


def _rate_str(pct: int) -> str:
    return f"{'+' if pct >= 0 else ''}{pct}%"


async def _edge_segment(text: str, voice: str, rate_pct: int, out: Path) -> list[dict[str, Any]]:
    import edge_tts

    comm = edge_tts.Communicate(text, voice, rate=_rate_str(rate_pct), boundary="WordBoundary")
    words: list[dict[str, Any]] = []
    with out.open("wb") as f:
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                f.write(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                start = chunk["offset"] / 1e7
                words.append({"text": chunk["text"], "start": start, "end": start + chunk["duration"] / 1e7})
    if out.stat().st_size == 0:
        raise MediaError("edge-tts returned no audio")
    return words


def _piper_segment(text: str, out: Path) -> list[dict[str, Any]]:
    """Offline fallback: needs the `piper` binary and PIPER_MODEL (path to a .onnx voice)."""
    model = os.environ.get("PIPER_MODEL")
    if not (model and shutil.which("piper")):
        raise MediaError("Piper fallback unavailable (install piper and set PIPER_MODEL)")
    wav = out.with_suffix(".wav")
    subprocess.run(["piper", "--model", model, "--output_file", str(wav)], input=text, text=True, check=True,
                   capture_output=True)
    run_ffmpeg(["-i", str(wav), "-c:a", "libmp3lame", "-b:a", "128k", str(out)], desc="piper->mp3")
    return []  # no word timings; captions will run whisper


EDGE_WAITS_S = (5, 15, 40)   # the online voice drops connections now and then; give it time


def _edge_with_retry(text: str, voice: str, rate_pct: int, out: Path, waits: tuple[float, ...] = EDGE_WAITS_S
                     ) -> list[dict[str, Any]]:
    for attempt in range(len(waits) + 1):
        try:
            return asyncio.run(_edge_segment(text, voice, rate_pct, out))
        except Exception as e:
            if attempt == len(waits):
                raise
            log.warning("edge-tts error (%s); retrying in %ss", e, waits[attempt])
            time.sleep(waits[attempt])
    raise AssertionError("unreachable")


def synthesise(segs: list[dict[str, str]], voices: list[str], rate_pct: int, work: Path
               ) -> tuple[str, str, list[list[dict[str, Any]]]]:
    """Synthesise every segment to work/<name>.mp3; returns (engine, voice, per-segment word timings).

    edge-tts is an unofficial client of Microsoft's free online voice. If a voice keeps failing
    the next one is tried (the ledger records the voice actually used); then offline Piper.
    Every segment uses the same voice.
    """
    for voice in voices:
        if voice.startswith("voxcpm:"):
            from pipeline import voxcpm

            try:
                return "voxcpm", voice, voxcpm.synthesise(segs, voice.split(":", 1)[1], work)
            except Exception as e:
                log.error("VoxCPM2 failed with %s (%s)", voice, e)
            continue
        try:
            return "edge-tts", voice, [_edge_with_retry(s["text"], voice, rate_pct, work / f"{s['name']}.mp3")
                                       for s in segs]
        except Exception as e:
            log.error("edge-tts failed with %s (%s)", voice, e)
    log.error("edge-tts unavailable; falling back to offline Piper")
    return "piper", voices[0], [_piper_segment(s["text"], work / f"{s['name']}.mp3") for s in segs]


MAX_TEMPO, MIN_TEMPO = 1.3, 0.9   # beyond these a tempo change starts to sound unnatural


def fit_tempo(segs: list[dict[str, str]], work: Path, dur: float, min_s: float, max_s: float) -> float:
    """For a voice without a rate setting: speed every segment up (or down a little) so the
    total lands in the duration window. Returns the factor used (1.0 = untouched)."""
    if min_s <= dur <= max_s - 0.5:
        return 1.0
    factor = round(min(MAX_TEMPO, max(MIN_TEMPO, dur / ((min_s + max_s) / 2))), 3)
    for s in segs:
        path = work / f"{s['name']}.mp3"
        tmp = path.with_name(path.stem + ".tempo.mp3")
        run_ffmpeg(["-i", str(path), "-filter:a", f"atempo={factor}", "-c:a", "libmp3lame", "-b:a", "192k", str(tmp)],
                   desc="voice tempo")
        tmp.replace(path)
    return factor


def assemble(segs: list[dict[str, str]], seg_words: list[list[dict[str, Any]]], work: Path, out: Path) -> dict[str, Any]:
    """Concatenate segments with short gaps, normalise loudness, and compute absolute timings."""
    inputs: list[str] = []
    filters: list[str] = []
    timeline: list[dict[str, Any]] = []
    words: list[dict[str, Any]] = []
    t = 0.0
    for i, seg in enumerate(segs):
        path = work / f"{seg['name']}.mp3"
        dur = probe(path).duration
        gap = GAP_AFTER_HOOK if seg["name"] == "hook" else (0.0 if i == len(segs) - 1 else GAP_BETWEEN)
        inputs += ["-i", str(path)]
        filters.append(f"[{i}:a]aresample=44100,aformat=channel_layouts=mono,apad=pad_dur={gap}[a{i}]")
        timeline.append({**seg, "start": round(t, 3), "end": round(t + dur, 3), "slot_end": round(t + dur + gap, 3)})
        if i < len(seg_words):
            words += [{**w, "start": round(w["start"] + t, 3), "end": round(w["end"] + t, 3), "segment": seg["name"]}
                      for w in seg_words[i]]
        t += dur + gap
    concat = "".join(f"[a{i}]" for i in range(len(segs)))
    filters.append(f"{concat}concat=n={len(segs)}:v=0:a=1,loudnorm=I=-16:TP=-1.5:LRA=11,aresample=44100[out]")
    run_ffmpeg([*inputs, "-filter_complex", ";".join(filters), "-map", "[out]", "-c:a", "libmp3lame",
                "-b:a", "192k", str(out)], desc="voice assemble")
    return {"segments": timeline, "words": words, "duration": round(probe(out).duration, 3)}


def run(ctx: StageContext) -> list[Path]:
    cfg = ctx.config
    script = read_json(ctx.path("script.json"))
    voices = cfg.get("video.voice", "en-IN-NeerjaNeural")
    # several voices: the learning loop tests which one gets more views
    voice = experiment.choice(ctx, "voice", voices) if isinstance(voices, list) else voices
    rate = int(cfg.get("video.voice_rate_pct", 8))
    min_s, max_s = experiment.length_settings(ctx)["duration_s"]
    target = (min_s + max_s) / 2
    segs = segments_from_script(script)
    work = ctx.path("tts_parts")
    work.mkdir(exist_ok=True)
    out = ctx.path("voice.mp3")

    # the chosen voice first, then the others as fallbacks if the service won't speak it
    candidates = [voice] + [v for v in (voices if isinstance(voices, list) else []) if v != voice]
    for attempt in range(3):
        engine, voice, seg_words = synthesise(segs, candidates, rate, work)
        candidates = [voice] + [v for v in candidates if v != voice]   # keep the voice that worked
        timing = assemble(segs, seg_words, work, out)
        dur = timing["duration"]
        log.info("tts: %.1fs at rate %s via %s", dur, _rate_str(rate), engine)
        if min_s <= dur <= max_s - 0.5 or engine != "edge-tts":
            break
        # speech time scales ~inversely with rate; aim for the middle of the window
        new_rate = round((1 + rate / 100) * dur / target * 100 - 100)
        rate = max(-10, min(35, new_rate))
        log.info("tts: outside %s–%ss, retrying at %s", min_s, max_s, _rate_str(rate))

    if engine == "voxcpm":
        from pipeline.align import Aligner

        tempo = fit_tempo(segs, work, dur, min_s, max_s)
        aligner = Aligner("hi" if hinglish.is_hinglish(cfg) else cfg.get("channel.language", "en"))
        seg_words = [aligner.segment_words(s["text"], work / f"{s['name']}.mp3") for s in segs]
        timing = assemble(segs, seg_words, work, out)
        log.info("tts: VoxCPM2 %.1fs after tempo x%s, %d words timed", timing["duration"], tempo, len(timing["words"]))
        rate = 0
    timing.update(engine=engine, voice=voice, rate=_rate_str(rate))
    tpath = ctx.path("timing.json")
    atomic_write_json(tpath, timing)
    return [out, tpath]
