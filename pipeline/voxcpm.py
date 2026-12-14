"""VoxCPM2 voice (OpenBMB, Apache-2.0) through llama.cpp's server, on the CPU.

The channel voices in assets/voices were designed by VoxCPM2 itself; every segment clones one,
so each video sounds the same. llama.cpp (LLAMA_SERVER; CI installs a pinned release) loads the
8-bit model once per video and each segment is posted to its /tts endpoint.

VoxCPM2 has no speaking-rate setting and no word timings: tts.py fits the length with a tempo
change, and pipeline/align.py times the script's own words against the audio.
"""
from __future__ import annotations

import base64
import logging
import os
import shutil
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import requests

from pipeline.media import probe, run_ffmpeg

log = logging.getLogger(__name__)

MODEL = "ggml-org/VoxCPM2-GGUF:Q8_0"
VOICES_DIR = Path(__file__).resolve().parent.parent / "assets" / "voices"
SEEDS = (11, 23, 37)          # a take that runs on or cuts off is redone with the next seed
SEC_PER_WORD = (0.18, 0.8)    # sane Hindi pace; outside it the take repeated or dropped words


class VoxError(RuntimeError):
    pass


def model_args() -> list[str]:
    """Local model files when CI has them (VOXCPM_MODEL / VOXCPM_MMPROJ, kept in the Actions
    cache); otherwise llama.cpp downloads them from Hugging Face."""
    m, mm = os.environ.get("VOXCPM_MODEL", ""), os.environ.get("VOXCPM_MMPROJ", "")
    if m and mm and Path(m).exists() and Path(mm).exists():
        return ["-m", m, "-mm", mm]
    return ["-hf", MODEL]


def server_exe() -> str | None:
    return os.environ.get("LLAMA_SERVER") or shutil.which("llama-server")


def reference(voice: str) -> Path:
    ref = VOICES_DIR / f"voxcpm_{voice}.wav"
    if not ref.exists():
        raise VoxError(f"no reference voice {ref.name}")
    return ref


@contextmanager
def server(log_path: Path, port: int = 8089, timeout_s: float = 1500) -> Iterator[str]:
    """llama-server with VoxCPM2 loaded (downloads the model into LLAMA_CACHE the first time)."""
    exe = server_exe()
    if not exe:
        raise VoxError("llama-server not found (set LLAMA_SERVER)")
    with log_path.open("w", encoding="utf-8") as logf:
        proc = subprocess.Popen([exe, *model_args(), "--host", "127.0.0.1", "--port", str(port),
                                 "-t", str(os.cpu_count() or 4)], stdout=logf, stderr=subprocess.STDOUT)
        base = f"http://127.0.0.1:{port}"
        try:
            deadline = time.monotonic() + timeout_s
            while True:
                if proc.poll() is not None:
                    raise VoxError(f"llama-server exited ({proc.returncode}); see {log_path.name}")
                try:
                    if requests.get(f"{base}/health", timeout=5).status_code == 200:
                        break
                except requests.RequestException:
                    pass
                if time.monotonic() > deadline:
                    raise VoxError("llama-server did not become ready")
                time.sleep(3)
            yield base
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()


def speak(base: str, text: str, ref: Path, out: Path, seed: int) -> Path:
    r = requests.post(f"{base}/tts", timeout=1800, json={
        "input": text, "seed": seed, "speaker_ref_b64": base64.b64encode(ref.read_bytes()).decode()})
    if r.status_code != 200 or not r.content.startswith(b"RIFF"):
        raise VoxError(f"/tts HTTP {r.status_code}: {r.text[:200] if r.status_code != 200 else 'not a wav'}")
    out.write_bytes(r.content)
    return out


def take_ok(seconds: float, words: int) -> bool:
    lo, hi = SEC_PER_WORD
    return lo * words <= seconds <= hi * words + 1.5


def synthesise(segs: list[dict[str, str]], voice: str, work: Path) -> list[list[dict[str, Any]]]:
    """Every segment to work/<name>.mp3 in the cloned voice. Returns empty word lists (no timings)."""
    ref = reference(voice)
    t0 = time.monotonic()
    with server(work / "llama-server.log") as base:
        log.info("tts: VoxCPM2 ready in %.0fs", time.monotonic() - t0)
        for s in segs:
            words = max(1, len(s["text"].split()))
            wav = work / f"{s['name']}.wav"
            for seed in SEEDS:
                t = time.monotonic()
                speak(base, s["text"], ref, wav, seed)
                dur = probe(wav).duration
                log.info("tts: %s %.1fs of speech in %.0fs (seed %d)", s["name"], dur, time.monotonic() - t, seed)
                if take_ok(dur, words):
                    break
                log.warning("tts: %s take is %.1fs for %d words; trying another seed", s["name"], dur, words)
            run_ffmpeg(["-i", str(wav), "-c:a", "libmp3lame", "-b:a", "192k", str(work / f"{s['name']}.mp3")],
                       desc=f"voxcpm {s['name']}")
    return [[] for _ in segs]
