"""Make the same Hinglish line with open voice models and send each sample to Telegram, with how
long it took on this machine (a GitHub runner, the same CPU the daily videos are made on).

    python scripts/voice_test.py <engine>     # edge | kokoro | chatterbox | voxcpm | omnivoice

Run it from GitHub: Actions -> "Voice test" -> Run workflow (one job per engine). All of these
models allow commercial use: Kokoro, VoxCPM2, OmniVoice (Apache-2.0), Chatterbox (MIT).
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import requests

# A real line from a channel Short (hook + first beat), as the script writer produces them.
TEXT = ("तुम्हें eclipse दिखेगा या miss होगा? साइंटिस्ट्स सालों पहले डिसाइड कर लेते हैं कि मून की शैडो "
        "तुम्हारी एक्जैक्ट लोकेशन पे पड़ेगी या नहीं। ये कैलकुलेशन इतनी प्रेसाइस होती है कि तुम अपने घर की "
        "बालकनी से देख सकते हो।")
OUT = Path("voice_samples")


def edge():
    import asyncio

    import edge_tts

    for v in ("hi-IN-MadhurNeural", "hi-IN-SwaraNeural"):
        p = OUT / f"edge_{v}.mp3"
        asyncio.run(edge_tts.Communicate(TEXT, v, rate="+15%").save(str(p)))
        yield f"Edge {v.split('-')[2].removesuffix('Neural')} (the voice used now)", p


def kokoro():
    import numpy as np
    import soundfile as sf
    from kokoro import KPipeline

    pipe = KPipeline(lang_code="h")
    for v in ("hm_omega", "hf_alpha"):
        audio = np.concatenate([np.asarray(a) for _, _, a in pipe(TEXT, voice=v)])
        p = OUT / f"kokoro_{v}.wav"
        sf.write(p, audio, 24000)
        yield f"Kokoro {v}", p


def chatterbox():
    import torchaudio as ta
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS

    try:
        m = ChatterboxMultilingualTTS.from_pretrained(device="cpu", t3_model="v3")
    except TypeError:   # the released package may not have the v3 option yet
        m = ChatterboxMultilingualTTS.from_pretrained(device="cpu")
    wav = m.generate(TEXT, language_id="hi")
    p = OUT / "chatterbox.wav"
    ta.save(str(p), wav, m.sr)
    yield "Chatterbox Multilingual v3 (its default voice)", p


def voxcpm():
    import soundfile as sf
    from voxcpm import VoxCPM

    m = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
    for name, desc in (("man", "A young Indian man, energetic and confident YouTube science narrator"),
                       ("woman", "A young Indian woman, lively and clear YouTube science narrator")):
        wav = m.generate(text=f"({desc}){TEXT}", cfg_value=2.0, inference_timesteps=10)
        p = OUT / f"voxcpm_{name}.wav"
        sf.write(p, wav, m.tts_model.sample_rate)
        yield f"VoxCPM2 voice designed from a description: {name}", p


def voxcpm_cpp():
    """VoxCPM2 through llama.cpp (8-bit, no PyTorch), cloning the reference voices in assets/voices."""
    tts = os.environ.get("LLAMA_TTS", "llama-tts")
    for name in ("man", "woman"):
        p = OUT / f"voxcpm_cpp_{name}.wav"
        subprocess.run([tts, "-hf", "ggml-org/VoxCPM2-GGUF:Q8_0", "--tts-speaker-file",
                        f"assets/voices/voxcpm_{name}.wav", "-p", TEXT, "--output", str(p),
                        "-t", str(os.cpu_count() or 4)], check=True)
        yield f"VoxCPM2 fast build (llama.cpp), same {name} voice", p


def pipeline():
    """The exact code the daily videos run: pipeline/voxcpm.py (llama-server, cloned voice, seed
    retries) and pipeline/align.py (the script's words timed to the audio)."""
    import json

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from pipeline import voxcpm
    from pipeline.align import Aligner

    hook, rest = TEXT.split("? ", 1)
    segs = [{"name": "hook", "text": hook + "?"}, {"name": "beat1", "text": rest}]
    for name in ("woman", "man"):
        work = OUT / f"pipeline_{name}"
        work.mkdir(parents=True, exist_ok=True)
        voxcpm.synthesise(segs, name, work)
        aligner = Aligner("hi")
        words = [w for s in segs for w in aligner.segment_words(s["text"], work / f"{s['name']}.mp3")]
        print(json.dumps(words[:8], ensure_ascii=False))
        out = OUT / f"pipeline_{name}.mp3"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(work / "hook.mp3"), "-i", str(work / "beat1.mp3"),
                        "-filter_complex", "[0:a][1:a]concat=n=2:v=0:a=1", "-b:a", "128k", str(out)], check=True)
        yield f"VoxCPM2 via the daily-video code ({name}), {len(words)} words timed", out


def omnivoice():
    import soundfile as sf
    import torch
    from omnivoice import OmniVoice

    m = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cpu", dtype=torch.float32)
    for name, instruct in (("man", "male, young adult, moderate pitch"),
                           ("woman", "female, young adult, moderate pitch")):
        audio = m.generate(text=TEXT, instruct=instruct, num_step=16)
        p = OUT / f"omnivoice_{name}.wav"
        sf.write(p, audio[0], 24000)
        yield f"OmniVoice voice designed from attributes: {name}", p


ENGINES = {"edge": edge, "kokoro": kokoro, "chatterbox": chatterbox, "voxcpm": voxcpm, "voxcpm_cpp": voxcpm_cpp,
           "pipeline": pipeline,
           "omnivoice": omnivoice}


def seconds(path: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def telegram(method: str, data: dict, files: dict | None = None) -> None:
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        print("(no Telegram secrets; not sent)")
        return
    for attempt in range(3):   # Telegram sometimes resets the connection; never fail the test over it
        try:
            for f in (files or {}).values():
                f[1].seek(0)
            r = requests.post(f"https://api.telegram.org/bot{token}/{method}", data={"chat_id": chat, **data},
                              files=files, timeout=120)
            if r.status_code == 200:
                return
            print(f"Telegram {method} failed: HTTP {r.status_code}")
        except requests.RequestException as e:
            print(f"Telegram {method} failed: {type(e).__name__}")
        time.sleep(5 * (attempt + 1))


def main() -> int:
    engine = sys.argv[1]
    OUT.mkdir(exist_ok=True)
    t = time.monotonic()
    try:
        for i, (label, path) in enumerate(ENGINES[engine]()):
            took, t = time.monotonic() - t, time.monotonic()
            mp3 = path.with_suffix(".mp3") if path.suffix != ".mp3" else path
            if mp3 != path:
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-b:a", "128k", str(mp3)], check=True)
            dur = seconds(mp3)
            note = " incl. downloading/loading the model" if i == 0 and engine != "edge" else ""
            caption = f"🎙 {label}\n{dur:.1f} s of speech, made in {took:.0f} s on the GitHub machine{note}"
            print(caption)
            with mp3.open("rb") as f:
                telegram("sendAudio", {"caption": caption, "title": label, "performer": "Voice test"},
                         files={"audio": (mp3.name, f, "audio/mpeg")})
    except Exception as e:
        msg = f"❌ Voice test: {engine} failed: {type(e).__name__}: {str(e)[:300]}"
        print(msg)
        telegram("sendMessage", {"text": msg})
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
