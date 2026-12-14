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
    reused = bool(shot.get("variant"))   # another shot's visual, reused: frame it differently
    if shot["kind"] == "ai":
        label = src.parent / shot["label"] if shot.get("label") else None
        vf = ai_filter(frames, fps, push_in=(sum(map(ord, shot["slot"])) % 2 == 0) != reused)
        if label and label.exists():
            run_ffmpeg(["-loop", "1", "-i", str(src), "-i", str(label), "-filter_complex",
                        f"[0]{vf}[v];[v][1]overlay=x=36:y=150,format=yuv420p", *common], desc=f"ai {shot['slot']}")
        else:
            run_ffmpeg(["-loop", "1", "-i", str(src), "-vf", f"{vf},format=yuv420p", *common], desc=f"ai {shot['slot']}")
        return
    if shot["kind"] == "photo" and reused:
        # full screen, starting close in and slowly pulling out
        vf = (f"{SCALE_CROP},zoompan=z='if(eq(on,0),1.35,max(zoom-0.0015,1.12))':x='iw/2-(iw/zoom/2)':"
              f"y='ih/3-(ih/zoom/3)':d={frames}:s=1080x1920:fps={fps},format=yuv420p")
        run_ffmpeg(["-loop", "1", "-i", str(src), "-vf", vf, *common], desc=f"photo again {shot['slot']}")
        return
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
    zoom_from, zoom_by = 1.0, 0.08   # a slow push-in (to 108%) keeps even a static stock shot moving
    if reused:
        # a later part of the clip, framed tighter, so it doesn't read as a repeat
        skip = max(skip, min(clip_len - need - 0.2, clip_len / 2)) if clip_len > need + 0.5 else skip
        zoom_from, zoom_by = 1.22, 0.1
    vf = (f"{SCALE_CROP},fps={fps},scale=w='trunc(1080*({zoom_from}+{zoom_by}*t/{need:.2f})/2)*2':h=-2:eval=frame,"
          f"crop=1080:1920,setsar=1,format=yuv420p")
    run_ffmpeg(["-stream_loop", "-1", "-ss", f"{skip}", "-i", str(src), "-vf", vf, *common], desc=f"shot {shot['slot']}")


def ai_filter(frames: int, fps: int, push_in: bool = True) -> str:
    """Full-screen AI picture with a steady push-in, or a pull-out that drifts upward. Zoomed on
    a 2x copy so zoompan's whole-pixel steps don't make the picture shimmer."""
    p = f"on/{max(frames - 1, 1)}"
    if push_in:
        z, y = f"1.0+0.16*{p}", "ih/2-(ih/zoom/2)"
    else:
        z, y = f"1.2-0.16*{p}", f"(ih-ih/zoom)*(0.65-0.3*{p})"
    return ("scale=2160:3840:force_original_aspect_ratio=increase:flags=lanczos,crop=2160:3840,setsar=1,"
            f"zoompan=z='{z}':x='iw/2-(iw/zoom/2)':y='{y}':d={frames}:s=1080x1920:fps={fps}")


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


WHOOSH_S = 0.35
SFX_DB = -20   # under the voice: felt more than heard


def make_cut_sfx(cuts: list[float], total: float, out: Path) -> Path | None:
    """One audio track with a short filtered-noise whoosh peaking on each cut (made by FFmpeg
    itself, so there is no sound-effect file to license)."""
    cuts = [c for c in cuts if 0.3 < c < total - 0.2]
    if not cuts:
        return None
    lead = WHOOSH_S * 0.6   # the whoosh swells into the cut
    whoosh = (f"anoisesrc=d={WHOOSH_S}:c=pink:a=0.6:r=44100,highpass=f=500,lowpass=f=6000,"
              f"afade=t=in:d={lead:.2f},afade=t=out:st={lead:.2f}:d={WHOOSH_S - lead:.2f},volume={SFX_DB}dB")
    n = len(cuts)
    parts = [f"{whoosh},asplit={n}" + "".join(f"[w{i}]" for i in range(n))]
    parts += [f"[w{i}]adelay={max(0, int((c - lead) * 1000))}:all=1[d{i}]" for i, c in enumerate(cuts)]
    parts.append("".join(f"[d{i}]" for i in range(n))
                 + f"amix=inputs={n}:normalize=0:duration=longest,apad=whole_dur={total:.3f}[out]")
    # -t as well: an open-ended pad never ends on its own (the render hung there)
    run_ffmpeg(["-filter_complex", ";".join(parts), "-map", "[out]", "-ac", "1", "-t", f"{total:.3f}", str(out)],
               desc="cut sfx")
    return out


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
    # A soft whoosh on every cut: makes the edit feel deliberate instead of a slideshow.
    cuts = [s["start"] for s in shots[1:]] if cfg.get("video.cut_sfx", True) else []
    sfx = make_cut_sfx(cuts, total, work / "sfx.wav") if cuts else None
    if sfx:
        inputs += ["-i", f"compose_parts/{sfx.name}"]
    sfx_in = "[2:a]" if not music else "[3:a]"
    if music:
        inputs[4:4] = ["-stream_loop", "-1", "-i", str(music.resolve())]   # music is input 2, sfx 3
        af = (
            "[1:a]aresample=44100,asplit=2[vo][key];"
            # level every track to the same loudness first, so any file dropped into assets/music
            # sits at the same place under the -16 LUFS voice; the voice then ducks it ~10 dB.
            f"[2:a]loudnorm=I={MUSIC_LUFS}:TP=-3:LRA=11,aresample=44100,"
            f"afade=t=in:d=0.8,afade=t=out:st={fade_out:.2f}:d=0.6[mus];"
            "[mus][key]sidechaincompress=threshold=0.03:ratio=6:attack=20:release=400[duck];"
            + (f"{sfx_in}aresample=44100[fx];[vo][duck][fx]amix=inputs=3" if sfx else "[vo][duck]amix=inputs=2")
            + ":duration=first:normalize=0,alimiter=limit=0.89[a]"
        )
        log.info("compose: music %s", music.name)
    else:
        af = (f"[1:a]aresample=44100[vo];{sfx_in}aresample=44100[fx];[vo][fx]amix=inputs=2:duration=first:"
              "normalize=0,alimiter=limit=0.89[a]") if sfx else "[1:a]aresample=44100[a]"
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
