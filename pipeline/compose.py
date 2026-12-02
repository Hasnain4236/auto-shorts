"""Stage: compose — assemble final.mp4 with FFmpeg.

1. Each shot is rendered to exactly its frame count (cumulative frame boundaries,
   so cuts never drift from the voice): stock clips are scaled/centre-cropped to
   1080x1920 (looped if short); text cards get a slow push-in.
2. Shots are joined (stream copy) into one silent video.
3. Captions are burned in; music from assets/music is looped under the voice and
   ducked with a sidechain compressor keyed on the voice.

Outputs: final.mp4 (H.264 veryfast CRF 23, AAC 128k), thumb.jpg, compose.json
"""
from __future__ import annotations

import hashlib
import logging
import shutil
from pathlib import Path
from typing import Any

from pipeline.media import font_path, probe, run_ffmpeg
from pipeline.stages import StageContext
from pipeline.state import atomic_write_json, read_json
from pipeline.thumbnail import make_thumbnail

log = logging.getLogger(__name__)

MUSIC_EXT = {".mp3", ".m4a", ".wav", ".ogg", ".flac", ".aac"}
MUSIC_LUFS = -24


def music_attribution(music: Path | None) -> str | None:
    """Credit line from assets/music/tracks.json (CC-BY tracks need one in the description)."""
    if not music:
        return None
    manifest = music.parent / "tracks.json"
    if not manifest.exists():
        return None
    for t in read_json(manifest):
        if t.get("file") == music.name:
            return t.get("attribution")
    return None
SCALE_CROP = "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,setsar=1"


def pick_music(music_dir: Path, run_id: str) -> Path | None:
    tracks = sorted(p for p in music_dir.glob("*") if p.suffix.lower() in MUSIC_EXT) if music_dir.exists() else []
    if not tracks:
        return None
    return tracks[int(hashlib.sha1(run_id.encode()).hexdigest(), 16) % len(tracks)]


def render_shot(shot: dict[str, Any], src: Path, frames: int, fps: int, out: Path) -> None:
    common = ["-frames:v", str(frames), "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
              "-pix_fmt", "yuv420p", "-r", str(fps), str(out)]
    need = frames / fps
    tall = shot.get("height", 0) >= 1.25 * shot.get("width", 1)
    if shot["kind"] == "card" or (shot["kind"] == "photo" and tall):
        vf = f"{SCALE_CROP},zoompan=z='min(zoom+0.0009,1.15)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s=1080x1920:fps={fps},format=yuv420p"
        run_ffmpeg(["-loop", "1", "-i", str(src), "-vf", vf, *common], desc=f"{shot['kind']} {shot['slot']}")
        return
    if shot["kind"] == "photo":
        run_ffmpeg(["-loop", "1", "-framerate", str(fps), "-i", str(src), "-filter_complex",
                    photo_filter(need, pan_right=sum(map(ord, shot["slot"])) % 2 == 0,
                                 band=photo_band(shot.get("width", 0), shot.get("height", 0))), *common],
                   desc=f"photo {shot['slot']}")
        return
    clip_len = probe(src).duration
    skip = 0.4 if clip_len > need + 1.0 else 0.0  # skip fade-ins at the very start of stock clips
    # A slow push-in (to 108%) keeps even a static stock shot moving.
    vf = (f"{SCALE_CROP},fps={fps},scale=w='trunc(1080*(1+0.08*t/{need:.2f})/2)*2':h=-2:eval=frame,"
          f"crop=1080:1920,setsar=1,format=yuv420p")
    run_ffmpeg(["-stream_loop", "-1", "-ss", f"{skip}", "-i", str(src), "-vf", vf, *common], desc=f"shot {shot['slot']}")


PHOTO_H = 1180   # least height of the photo band; it sits on a blurred copy of itself


def photo_band(width: int, height: int) -> int:
    """Band height: at least PHOTO_H, and tall enough that a near-square photo fills the width."""
    need = -(-1080 * height // width) if width else PHOTO_H
    return min(1600, max(PHOTO_H, need + need % 2))


def photo_filter(seconds: float, pan_right: bool = True, band: int = PHOTO_H) -> str:
    """A wide photo on a vertical screen: a blurred, darkened copy fills the frame and the photo
    itself (cropped to the screen width) pans slowly across, so the whole picture gets seen."""
    progress = f"min(t/{seconds:.2f},1)"
    x = f"(iw-ow)*{progress}" if pan_right else f"(iw-ow)*(1-{progress})"
    return (f"[0]{SCALE_CROP},gblur=sigma=40,eq=brightness=-0.15[bg];"
            f"[0]scale=-2:{band},crop=w='min(iw,1080)':h={band}:x='{x}':y=0[fg];"
            f"[bg][fg]overlay=x=(W-w)/2:y=(H-h)/2-80,setsar=1,format=yuv420p")


def run(ctx: StageContext) -> list[Path]:
    cfg = ctx.config
    fps = int(cfg.get("video.fps", 30))
    timing = read_json(ctx.path("timing.json"))
    shots = read_json(ctx.path("footage.json"))["shots"]
    script = read_json(ctx.path("script.json"))
    total = timing["duration"]
    work = ctx.path("compose_parts")
    work.mkdir(exist_ok=True)

    # 1. shots at exact frame boundaries
    list_lines = []
    for i, shot in enumerate(shots):
        f0 = round(shot["start"] * fps)
        f1 = round(total * fps) if i == len(shots) - 1 else round(shot["end"] * fps)
        out = work / f"shot_{i:02d}.mp4"
        render_shot(shot, ctx.path("clips") / shot["file"], max(1, f1 - f0), fps, out)
        list_lines.append(f"file '{out.name}'")
    (work / "shots.txt").write_text("\n".join(list_lines) + "\n", encoding="utf-8")

    # 2. join
    video = work / "video.mp4"
    run_ffmpeg(["-f", "concat", "-safe", "0", "-i", "shots.txt", "-c", "copy", video.name], cwd=work, desc="concat")

    # 3. captions + audio mix. Relative paths with cwd=run_dir avoid Windows drive-letter
    #    escaping problems inside the subtitles filter.
    fonts_dir = ctx.path("fonts")
    fonts_dir.mkdir(exist_ok=True)
    font = font_path(cfg)
    shutil.copyfile(font, fonts_dir / font.name)

    music = pick_music(cfg.root / cfg.get("video.music_dir", "assets/music"), ctx.state.run_id)
    inputs = ["-i", f"compose_parts/{video.name}", "-i", "voice.mp3"]
    vf = "[0:v]subtitles=captions.ass:fontsdir=fonts[v]"
    fade_out = max(0.0, total - 0.6)
    if music:
        inputs += ["-stream_loop", "-1", "-i", str(music.resolve())]
        af = (
            "[1:a]aresample=44100,asplit=2[vo][key];"
            # level every track to the same loudness first, so any file dropped into assets/music
            # sits at the same place under the -16 LUFS voice; the voice then ducks it ~10 dB.
            f"[2:a]loudnorm=I={MUSIC_LUFS}:TP=-3:LRA=11,aresample=44100,"
            f"afade=t=in:d=0.8,afade=t=out:st={fade_out:.2f}:d=0.6[mus];"
            "[mus][key]sidechaincompress=threshold=0.03:ratio=6:attack=20:release=400[duck];"
            "[vo][duck]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.89[a]"
        )
        log.info("compose: music %s", music.name)
    else:
        af = "[1:a]aresample=44100[a]"
        log.warning("compose: no tracks in %s, video will have voice only", cfg.get("video.music_dir"))

    final = ctx.path("final.mp4")
    run_ffmpeg([
        *inputs, "-filter_complex", f"{vf};{af}", "-map", "[v]", "-map", "[a]", "-t", f"{total:.3f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", "-r", str(fps),
        "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-movflags", "+faststart", final.name,
    ], cwd=ctx.run_dir, desc="final render")

    thumb = make_thumbnail(video, script["title"], ctx.path("thumb.jpg"), font)
    meta = ctx.path("compose.json")
    atomic_write_json(meta, {"music": music.name if music else None, "music_attribution": music_attribution(music),
                             "shots": len(shots), "duration": total})
    log.info("compose: final.mp4 %.1fs, %.1f MB", total, final.stat().st_size / 1e6)
    return [final, thumb, meta]
