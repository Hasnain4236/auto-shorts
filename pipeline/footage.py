"""Stage: footage — a shot list aligned to the voice, with one stock clip per shot.

Slots come from timing.json: the hook, each beat (the cta rides on the last beat).
Beats longer than SPLIT_OVER_S get two shots (cut at the word nearest the middle)
using different keywords, a pattern interrupt every ~3–4 s to hold attention.

Search: Pexels (portrait filter) + Pixabay build a candidate pool; a vision model
(Gemini, free) looks at the top thumbnails next to the narration for that moment and
picks the best fit or rejects them all (stock tags alone are too loose: a "sparks"
query returns dogs in sweaters). No vision model -> tag matching. Nothing fits -> text card.
Clips are downloaded into a shared cache; attribution is stored per shot.

Graphics (video.graphics): a beat the writer gave a "graphic" (a number, comparison or
process) gets an animated graphic instead of stock, on the shot where the number is spoken
(pipeline/graphics.py).

AI pictures (images.enabled, pipeline/imagegen.py): each shot also gets one FLUX picture of
exactly what is said, judged by the vision model next to the stock candidates. Videos with and
without them are an experiment arm (ai_images), so the learning loop sees which gets more views.

Outputs: clips/ (shot media), footage.json
"""
from __future__ import annotations

import logging
import re
import shutil
from pathlib import Path
from typing import Any

from pipeline import experiment, graphics, http, imagegen
from pipeline.cards import render_card
from pipeline.config import env
from pipeline.llm import LLMError
from pipeline.media import black_segments, font_path, run_ffmpeg
from pipeline.stages import StageContext
from pipeline.state import atomic_write_json, read_json

log = logging.getLogger(__name__)

SPLIT_OVER_S = 5.5
PREFERRED_MAX_BYTES = 40_000_000
MAX_DOWNLOAD_BYTES = 150_000_000


NUMBER_WORDS = {"half", "double", "twice", "hundred", "thousand", "million", "billion", "trillion", "percent"}


def _number_word(words: list[dict[str, Any]], segment: str) -> dict[str, Any] | None:
    """The first spoken word in a beat that carries a number (digits or a number word)."""
    for w in words:
        token = re.sub(r"[^\w.]", "", str(w.get("text", "")).lower())
        if w.get("segment") == segment and (any(ch.isdigit() for ch in token) or token in NUMBER_WORDS):
            return w
    return None


def _attach_graphic(beat_shots: list[dict[str, Any]], graphic: dict[str, Any], segment: str,
                    words: list[dict[str, Any]]) -> None:
    """Put the beat's graphic on the shot where its number is spoken, and start the count there
    (early enough that the ~1.1 s count-up still finishes inside the shot). Steps have no number
    to wait for: they start the beat."""
    w = _number_word(words, segment) if graphic.get("type") != "steps" else None
    shot = next((s for s in beat_shots if w and s["start"] <= w["start"] < s["end"]), beat_shots[0])
    shot["graphic"] = graphic
    if w and shot["start"] <= w["start"] < shot["end"]:
        latest = max(0.2, shot["end"] - shot["start"] - 1.3)
        shot["graphic_at"] = round(min(max(0.2, w["start"] - shot["start"] - 0.1), latest), 2)
    else:
        shot["graphic_at"] = 0.3


def build_shots(script: dict[str, Any], timing: dict[str, Any], graphics: bool = False) -> list[dict[str, Any]]:
    segs = {s["name"]: s for s in timing["segments"]}
    words = timing.get("words", [])
    beats = script["beats"]
    total = timing["duration"]
    shots: list[dict[str, Any]] = []

    hook_kw = (beats[0].get("visual_keywords") or [script["hook"]])
    shots.append({"slot": "hook", "start": 0.0, "end": segs["hook"]["slot_end"],
                  "keywords": hook_kw[::-1], "on_screen_text": script["hook"]})
    for i, b in enumerate(beats, start=1):
        seg = segs[f"beat{i}"]
        start = seg["start"]
        end = total if i == len(beats) else seg["slot_end"]  # the cta rides on the last beat
        kws = list(b.get("visual_keywords") or [b.get("on_screen_text", "science")])
        first = len(shots)
        if end - start > SPLIT_OVER_S and len(kws) >= 2:
            mid = (start + end) / 2
            seg_words = [w for w in words if w["segment"] == f"beat{i}" and start + 1.5 < w["start"] < end - 1.5]
            cut = min(seg_words, key=lambda w: abs(w["start"] - mid))["start"] if seg_words else mid
            shots.append({"slot": f"beat{i}a", "start": start, "end": cut, "keywords": kws, "on_screen_text": b.get("on_screen_text", "")})
            shots.append({"slot": f"beat{i}b", "start": cut, "end": end, "keywords": kws[1:] + kws[:1], "on_screen_text": b.get("on_screen_text", "")})
        else:
            shots.append({"slot": f"beat{i}", "start": start, "end": end, "keywords": kws, "on_screen_text": b.get("on_screen_text", "")})
        if graphics and isinstance(b.get("graphic"), dict):
            _attach_graphic(shots[first:], b["graphic"], f"beat{i}", words)
    for s in shots:
        s["start"], s["end"] = round(s["start"], 3), round(s["end"], 3)
    return shots


# ---------------------------------------------------------------------------
# Providers: each returns candidates {id, provider, url, width, height, duration, page_url, author}
# ---------------------------------------------------------------------------

def search_pexels(query: str) -> list[dict[str, Any]]:
    key = env("PEXELS_API_KEY", required=False)
    if not key:
        return []
    r = http.session().get("https://api.pexels.com/videos/search", timeout=http.TIMEOUT,
                           headers={"Authorization": key},
                           params={"query": query, "orientation": "portrait", "per_page": 15, "size": "medium"})
    r.raise_for_status()
    out = []
    for v in r.json().get("videos", []):
        files = [f for f in v.get("video_files", []) if f.get("file_type") == "video/mp4" and f.get("height")]
        if not files:
            continue
        # smallest file that is at least 1080 wide in portrait, else the largest available
        good = [f for f in files if min(f["width"], f["height"]) >= 1080]
        f = min(good, key=lambda f: f["width"] * f["height"]) if good else max(files, key=lambda f: f["width"] * f["height"])
        # Pexels has no tags field; its page URL slug describes the clip ("/video/fireworks-at-night-123/")
        slug = (v.get("url") or "").rstrip("/").rsplit("/", 1)[-1].replace("-", " ")
        out.append({"id": f"pexels_{v['id']}_{f['width']}x{f['height']}", "provider": "pexels", "url": f["link"],
                    "width": f["width"], "height": f["height"], "duration": v.get("duration", 0),
                    "page_url": v.get("url", ""), "author": (v.get("user") or {}).get("name", ""), "tags": slug,
                    "thumb": v.get("image", "")})
    return out


def search_pixabay(query: str) -> list[dict[str, Any]]:
    key = env("PIXABAY_API_KEY", required=False)
    if not key:
        return []
    data = http.get_json("https://pixabay.com/api/videos/", {
        "key": key, "q": query[:100], "per_page": 20, "safesearch": "true", "video_type": "film"})
    out = []
    for h in data.get("hits", []):
        vids = h.get("videos", {})
        # 'large' is often 4K (100 MB+); take it only if reasonably small, else 'medium' (1080p)
        options = [vids[k] for k in ("large", "medium") if vids.get(k, {}).get("url") and vids[k].get("height", 0) >= 720]
        f = next((o for o in options if 0 < o.get("size", 0) <= PREFERRED_MAX_BYTES), options[-1] if options else None)
        if not f:
            continue
        out.append({"id": f"pixabay_{h['id']}_{f['width']}x{f['height']}", "provider": "pixabay", "url": f["url"],
                    "width": f["width"], "height": f["height"], "duration": h.get("duration", 0),
                    "page_url": h.get("pageURL", ""), "author": h.get("user", ""), "tags": h.get("tags", ""),
                    "thumb": f.get("thumbnail") or (vids.get("small") or {}).get("thumbnail", "")})
    return out


# Still photos of the exact thing being named (a real satellite, a real gecko foot), shown with
# slow motion in compose. Stock video sites have almost none of these, which is why shots of
# named things used to get a loosely related clip or a plain text card.
# Only licences that allow reuse on a monetised channel; NC / ND and unclear ones are skipped.
_FREE_LICENCE = re.compile(r"^(cc0( [\d.]+)?|cc[ -]by(-sa)?( [\d.]+)?|public domain|pdm(-owner)?|pd)$", re.I)
PHOTO_MIN_PX = 1000
_NOT_A_PHOTO = re.compile(r"diagram|chart|graph|map\b|scheme|schema|plot|logo|illustration|drawing|"
                          r"infographic|figure|fig\.|table|poster|cover|page|stamp|coat of arms", re.I)


def _plain(html: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html or "")).strip()


def search_wikimedia(query: str) -> list[dict[str, Any]]:
    data = http.get_json("https://commons.wikimedia.org/w/api.php", {
        "action": "query", "format": "json", "generator": "search", "gsrnamespace": 6, "gsrlimit": 12,
        "gsrsearch": f"filetype:bitmap {query}", "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata", "iiurlwidth": 1600})
    out = []
    for page in ((data or {}).get("query") or {}).get("pages", {}).values():
        info = (page.get("imageinfo") or [{}])[0]
        meta = info.get("extmetadata") or {}
        licence = _plain((meta.get("LicenseShortName") or {}).get("value", ""))
        w, h = info.get("width", 0), info.get("height", 0)
        name = page.get("title", "").removeprefix("File:").rsplit(".", 1)[0]
        # Photographs only: PNG/GIF on Commons are mostly diagrams, charts and maps, which
        # look like a textbook page on a phone.
        if (not _FREE_LICENCE.match(licence) or max(w, h) < PHOTO_MIN_PX or not info.get("thumburl")
                or info.get("mime") != "image/jpeg" or _NOT_A_PHOTO.search(name)):
            continue
        desc = _plain((meta.get("ImageDescription") or {}).get("value", ""))[:200]
        out.append({"id": f"wikimedia_{page.get('pageid')}_{w}x{h}", "provider": "wikimedia", "kind": "photo",
                    "url": info["thumburl"], "width": w, "height": h, "duration": 999,
                    "page_url": info.get("descriptionurl", ""), "licence": licence,
                    "author": _plain((meta.get("Artist") or {}).get("value", ""))[:80] or "Wikimedia Commons",
                    "tags": f"{name} {desc}", "thumb": info["thumburl"].replace("/1600px-", "/400px-")})
    return out


def search_pixabay_photos(query: str) -> list[dict[str, Any]]:
    """Pixabay's photo library (same free key as its videos): polished, often vertical shots."""
    key = env("PIXABAY_API_KEY", required=False)
    if not key:
        return []
    data = http.get_json("https://pixabay.com/api/", {
        "key": key, "q": query[:100], "image_type": "photo", "per_page": 12, "safesearch": "true",
        "min_width": 1080})
    out = []
    for h in data.get("hits", []):
        w, hh = h.get("imageWidth", 0), h.get("imageHeight", 0)
        if not h.get("largeImageURL"):
            continue
        # largeImageURL is at most 1280 px on its long side
        scale = min(1.0, 1280 / max(w, hh, 1))
        out.append({"id": f"pixabayphoto_{h['id']}_img", "provider": "pixabay", "kind": "photo",
                    "url": h["largeImageURL"], "width": round(w * scale), "height": round(hh * scale),
                    "duration": 999, "page_url": h.get("pageURL", ""), "licence": "Pixabay Content License",
                    "author": h.get("user", ""), "tags": h.get("tags", ""), "thumb": h.get("webformatURL", "")})
    return out


def search_nasa(query: str) -> list[dict[str, Any]]:
    """NASA's image library: no key, and NASA's own photos are public domain."""
    data = http.get_json("https://images-api.nasa.gov/search", {"q": query, "media_type": "image", "page_size": 12})
    out = []
    for item in ((data or {}).get("collection") or {}).get("items", [])[:12]:
        d = (item.get("data") or [{}])[0]
        thumb = next((l.get("href", "") for l in item.get("links", []) if l.get("render") == "image"), "")
        if not thumb or "~thumb" not in thumb:
            continue
        nid = d.get("nasa_id", "")
        out.append({"id": f"nasa_{nid}_img", "provider": "nasa", "kind": "photo",
                    "url": thumb.replace("~thumb", "~large"), "width": 1600, "height": 1200, "duration": 999,
                    "page_url": f"https://images.nasa.gov/details/{nid}", "licence": "Public domain (NASA)",
                    "author": "NASA", "tags": f"{d.get('title', '')} {' '.join(d.get('keywords') or [])}",
                    "thumb": thumb})
    return out


_STOP = {"a", "an", "the", "of", "in", "on", "and", "with", "for", "to", "at", "by", "close", "up", "shot", "view"}


def _terms(text: str) -> set[str]:
    words = re.findall(r"[a-z]+", text.lower())
    return {w.rstrip("s") for w in words if w not in _STOP and len(w) > 2}


def relevance(query: str, c: dict[str, Any]) -> float:
    """Share of query terms found in the clip's tags / page slug. Stock search is loose
    (a 'sparks' query can return a dog in a sweater), so off-topic hits are rejected."""
    q = _terms(query)
    return len(q & _terms(c.get("tags", ""))) / len(q) if q else 0.0


def choose(cands: list[dict[str, Any]], query: str, need_s: float, used: set[str],
           min_relevance: float = 0.5) -> dict[str, Any] | None:
    def score(c: dict[str, Any]) -> float:
        s = 4.0 * c["relevance"]
        s += 2.0 if c["height"] > c["width"] else 0.0
        s += 1.0 if c["duration"] >= need_s else -1.5
        return s + min(c["height"], 1920) / 1920

    fresh = []
    for c in cands:
        if c["id"].rsplit("_", 1)[0] in used:
            continue
        c["relevance"] = relevance(query, c)
        if c["relevance"] >= min_relevance:
            fresh.append(c)
    return max(fresh, key=score) if fresh else None


def check_photo(path: Path) -> tuple[int, int]:
    """Real size of a downloaded photo; raises if it is too small or too dark to use."""
    from PIL import Image, ImageStat
    with Image.open(path) as im:
        w, h = im.size
        if max(w, h) < 900:
            raise ValueError(f"photo too small ({w}x{h})")
        if ImageStat.Stat(im.convert("L").resize((64, 64))).mean[0] < 25:
            raise ValueError("photo is nearly black")
    return w, h


def download(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(".part")
    with http.session().get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        size = 0
        with tmp.open("wb") as f:
            for chunk in r.iter_content(1 << 20):
                size += len(chunk)
                if size > MAX_DOWNLOAD_BYTES:
                    raise ValueError("clip too large")
                f.write(chunk)
    tmp.replace(dest)
    return dest


VISION_PROMPT = """You choose B-roll for a vertical science explainer short titled "{title}".
The attached images are thumbnails of candidate stock videos, in the order listed below.

{shots}

For EACH shot, pick the one image that best illustrates what the narrator says at that
moment, literally or as an obvious visual metaphor. Images marked (photo) are real still
photos (shown with slow movement); when the narrator names a specific real thing (a
satellite, an animal, a machine, a place), a photo of that exact thing beats a loosely
related video. Diagrams, maps, charts, scanned pages and dull documentary snapshots are
poor picks. Score high only when the image shows the video's actual subject (from the
title) or exactly what the narrator describes; an image that merely matches a side word
("balcony", "scientist", "clock") while the video is about something else scores 5 or less.
Reject close-ups of people's bodies, generic lab/office stock and staged lifestyle shots.
Images marked (AI image) were drawn for that exact shot. Prefer the AI image over any stock
video or photo that only matches a side word or shows a generic scene. A real photo beats it
only when it shows the specific real thing named (that satellite, animal, place, instrument);
a real video beats it only when it shows the subject itself just as clearly (motion holds
viewers, which matters most in the opening shot). Score an AI image 4 or less if it is
scientifically wrong, has garbled text, extra fingers/limbs, melted or impossible shapes, or
looks fake.
Reject images that are unrelated, mostly
text/logos/watermarks, nearly black or blank, show a recognisable real person or celebrity,
or are distressing. Do not pick the same image for two shots.

Return JSON: {{"picks": [{{"shot": <shot number>, "best": <image number or null>,
"score": <0-10 fit>, "reason": "<few words>"}}]}}
Use null when no candidate for that shot scores at least 7. A clean text card is better than a loosely related clip."""

SHORTLIST = 4
SHOTS_PER_VISION_CALL = 6


def shot_narration(shot: dict[str, Any], words: list[dict[str, Any]]) -> str:
    return " ".join(w["text"] for w in words if shot["start"] - 0.05 <= w["start"] < shot["end"])


def gather_pool(ctx: StageContext, queries: list[str], used: set[str], need: float,
                photos: bool = True) -> list[dict[str, Any]]:
    pool: list[dict[str, Any]] = []
    seen: set[str] = set()
    searches = (search_pexels, search_pixabay) + (
        (search_pixabay_photos, search_wikimedia, search_nasa) if photos else ())
    for kw in queries:
        for search in searches:
            try:
                results = search(kw)
                ctx.state.add_quota(f"footage.{search.__name__.removeprefix('search_')}")
            except Exception as e:
                log.warning("footage: %s failed for '%s': %s", search.__name__, kw, e)
                continue
            for c in results:
                base = c["id"].rsplit("_", 1)[0]
                if base in used or base in seen:
                    continue
                seen.add(base)
                c["query"], c["relevance"] = kw, relevance(kw, c)
                pool.append(c)
    pool.sort(key=lambda c: (-c["relevance"], -(c["height"] > c["width"]), -(c["duration"] >= need)))
    return mix_shortlist(pool)


def mix_shortlist(pool: list[dict[str, Any]], photos: int = 2) -> list[dict[str, Any]]:
    """Make sure the vision model sees up to `photos` matching photos among the first SHORTLIST
    candidates, so a real photo of the named thing can win over a loosely related video."""
    pics = [c for c in pool if c.get("kind") == "photo" and c["relevance"] > 0][:photos]
    vids = [c for c in pool if c not in pics]
    head = vids[: SHORTLIST - len(pics)] + pics
    return head + [c for c in pool if c not in head]


def _thumb_bytes(c: dict[str, Any]) -> bytes | None:
    if c.get("thumb_path"):   # an AI picture on disk: send a small copy
        try:
            import io

            from PIL import Image

            with Image.open(c["thumb_path"]) as im:
                im = im.convert("RGB")
                im.thumbnail((360, 640))
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=80)
            return buf.getvalue()
        except Exception:
            return None
    return _fetch_thumb(c["thumb"]) if c.get("thumb") else None


def _fetch_thumb(url: str) -> bytes | None:
    try:
        r = http.session().get(url, timeout=15)
        r.raise_for_status()
        return r.content
    except Exception:
        return None


def vision_pick_batch(ctx: StageContext, items: list[dict[str, Any]], title: str) -> dict[int, dict[str, Any] | None]:
    """items: [{idx, narration, headline, cands}] -> {idx: chosen candidate or None}.
    One vision call per SHOTS_PER_VISION_CALL shots. Raises LLMError if no vision model works."""
    picks: dict[int, dict[str, Any] | None] = {}
    for b in range(0, len(items), SHOTS_PER_VISION_CALL):
        chunk = items[b : b + SHOTS_PER_VISION_CALL]
        images: list[bytes] = []
        owners: list[tuple[int, dict[str, Any]]] = []   # image number -> (shot idx, candidate)
        lines = []
        for it in chunk:
            nums = []
            for c in it["cands"][:SHORTLIST]:
                data = _thumb_bytes(c)
                if data:
                    mark = {"photo": " (photo)", "ai": " (AI image)"}.get(c.get("kind"), "")
                    nums.append(f"{len(images)}{mark}")
                    images.append(data)
                    owners.append((it["idx"], c))
            opening = " (the opening shot)" if it.get("opening") else ""
            lines.append(f'Shot {it["idx"]}{opening}: narrator says "{it["narration"]}" (headline: "{it["headline"]}"). '
                         f'Candidate images: {", ".join(nums) or "none"}')
        if not images:
            raise LLMError("no candidate thumbnails could be fetched")
        assigned: set[int] = set()
        result = ctx.llm_for("vision").complete_json(VISION_PROMPT.format(title=title, shots="\n".join(lines)),
                                       images=images, temperature=0.1)
        for pk in (result.get("picks", []) if isinstance(result, dict) else []):
            try:
                shot_i, best, score = int(pk.get("shot")), pk.get("best"), float(pk.get("score") or 0)
            except (TypeError, ValueError):
                continue
            # The model may pick an image fetched for a neighbouring shot (e.g. any fireworks clip
            # fits several beats). That's fine as long as no two shots get the same image.
            if (isinstance(best, int) and 0 <= best < len(owners) and score >= 7
                    and best not in assigned and shot_i in {it["idx"] for it in chunk}):
                assigned.add(best)
                cand = dict(owners[best][1])
                cand["vision"] = {"score": score, "reason": pk.get("reason", "")}
                picks[shot_i] = cand
        raw = result.get("picks", []) if isinstance(result, dict) else []
        accepted = sum(1 for it in chunk if picks.get(it["idx"]))
        log.info("footage: vision chunk %d shots, %d images -> %d accepted; raw: %s", len(chunk), len(images),
                 accepted, [(p.get("shot"), p.get("best"), p.get("score")) for p in raw if isinstance(p, dict)])
        for it in chunk:
            picks.setdefault(it["idx"], None)
    return picks


def with_ai(pool: list[dict[str, Any]], ai: dict[str, Any] | None) -> list[dict[str, Any]]:
    """The shot's AI picture goes into the shortlist the vision model sees."""
    if not ai:
        return pool
    return pool[: SHORTLIST - 1] + [ai] + pool[SHORTLIST - 1:]


def select_footage(ctx: StageContext, shots: list[dict[str, Any]], words: list[dict[str, Any]],
                   title: str, ai: dict[int, dict[str, Any]] | None = None) -> dict[int, dict[str, Any] | None]:
    """Two rounds: specific keywords, then broader 2-word queries for shots nothing fitted.
    `ai`: {shot index: AI picture candidate}, offered in the first round."""
    ai = ai or {}
    chosen: dict[int, dict[str, Any] | None] = {i: None for i in range(len(shots))}
    used: set[str] = set()
    for rnd in range(2):
        items = []
        for i, shot in enumerate(shots):
            if chosen[i]:
                continue
            kws = list(shot["keywords"])
            queries = kws[:2] if rnd == 0 else [" ".join(k.split()[-2:]) for k in kws if len(k.split()) > 2] + kws[2:]
            # The first second decides the swipe: the hook always gets moving video.
            pool = gather_pool(ctx, list(dict.fromkeys(q for q in queries if q)), used, shot["end"] - shot["start"],
                               photos=shot.get("slot") != "hook")
            if rnd == 0:
                pool = with_ai(pool, ai.get(i))
            if pool:
                items.append({"idx": i, "narration": shot_narration(shot, words) or shot["on_screen_text"],
                              "headline": shot["on_screen_text"], "cands": pool, "need": shot["end"] - shot["start"],
                              "opening": shot.get("slot") == "hook"})
        if not items:
            continue
        try:
            picks = vision_pick_batch(ctx, items, title)
        except LLMError as e:
            log.warning("footage: vision check unavailable (%s); using tag matching", e)
            # the AI picture was drawn for exactly this shot, so it beats a tag match
            picks = {it["idx"]: ai.get(it["idx"]) if rnd == 0 and ai.get(it["idx"]) else
                     choose([c for c in it["cands"] if c.get("kind") != "ai"] or it["cands"], it["cands"][0]["query"],
                            it["need"], used) for it in items}
        for idx, cand in picks.items():
            base = cand["id"].rsplit("_", 1)[0] if cand else None
            if cand and base not in used:
                chosen[idx] = cand
                used.add(base)
    return chosen


def run(ctx: StageContext) -> list[Path]:
    cfg = ctx.config
    script = read_json(ctx.path("script.json"))
    timing = read_json(ctx.path("timing.json"))
    clips_dir = ctx.path("clips")
    clips_dir.mkdir(exist_ok=True)
    cache = cfg.runs_dir / "_cache" / "footage"
    cache.mkdir(parents=True, exist_ok=True)
    font = font_path(cfg)
    fps = int(cfg.get("video.fps", 30))

    shots = build_shots(script, timing, graphics=bool(cfg.get("video.graphics", False)))
    # graphics are drawn, not searched: only the other shots go to the stock search
    stock = [n for n, s in enumerate(shots) if not s.get("graphic")]
    facts_path = ctx.path("facts.json")
    topic = read_json(facts_path).get("topic", "") if facts_path.exists() else ""
    title = f"{script['title']} (topic: {topic})" if topic else script["title"]
    ai = make_ai_candidates(ctx, [shots[n] for n in stock], timing.get("words", []), script["title"], topic,
                            clips_dir, font) if stock else {}
    found = select_footage(ctx, [shots[n] for n in stock], timing.get("words", []), title, ai) if stock else {}
    chosen = {n: found.get(k) for k, n in enumerate(stock)}
    # Stock and photos first, so graphics can be drawn over them and empty shots can reuse them.
    for n, shot in enumerate(shots):
        if not shot.get("graphic"):
            _fill_shot(n, shot, chosen.get(n), clips_dir, cache)
    for n, shot in enumerate(shots):
        if not shot.get("graphic"):
            continue
        need = shot["end"] - shot["start"]
        dest = clips_dir / f"{n:02d}_{shot['slot']}.mp4"
        try:
            backdrop = _still_of(shots, n, clips_dir)
            # a little longer than the shot, so compose never has to loop it
            graphics.render(shot["graphic"], dest, need + 0.5, fps, font, palette_idx=n,
                            start_at=shot.get("graphic_at", 0.3), backdrop=backdrop)
            shot.update(kind="graphic", file=dest.name, attribution=None)
            log.info("footage: %-7s %.1fs graphic: %s%s", shot["slot"], need, graphics.spec_text(shot["graphic"]),
                     " (on a photo of the subject)" if backdrop else "")
        except Exception as e:
            log.warning("footage: graphic for %s failed (%s)", shot["slot"], e)
            shot["kind"] = None
    for n, shot in enumerate(shots):
        if shot.get("kind") is None:
            if not reuse_visual(shots, n):
                dest = clips_dir / f"{n:02d}_{shot['slot']}.jpg"
                render_card(shot["on_screen_text"] or script["title"], dest, font, palette_idx=n)
                shot.update(kind="card", file=dest.name, attribution=None)
                log.info("footage: %-7s no visual at all -> text card", shot["slot"])

    out = ctx.path("footage.json")
    atomic_write_json(out, {"shots": shots})
    return [out, clips_dir]


def make_ai_candidates(ctx: StageContext, shots: list[dict[str, Any]], words: list[dict[str, Any]], title: str,
                       topic: str, clips_dir: Path, font: Path) -> dict[int, dict[str, Any]]:
    """{shot index: candidate} of AI pictures, or {} when they're off, not set up, or failing."""
    cfg = ctx.config
    name = imagegen.provider(cfg)
    if not name:
        if cfg.get("images.enabled", False):
            log.info("footage: AI pictures are on but no image provider is set up; skipping them")
        return {}
    if cfg.get("learning.test_ai_images", True) and experiment.choice(ctx, "ai_images", ["on", "off"]) == "off":
        log.info("footage: this video tests no AI pictures (ai_images=off)")
        return {}
    info = [{"idx": k, "narration": shot_narration(s, words) or s["on_screen_text"], "headline": s["on_screen_text"],
             "keywords": s.get("keywords")} for k, s in enumerate(shots)][: int(cfg.get("images.max_per_video", 8))]
    try:
        prompts = imagegen.write_prompts(ctx.llm, title, topic, info)
    except Exception as e:
        log.warning("footage: couldn't write AI picture prompts (%s)", e)
        return {}
    out_dir = ctx.path("ai_images")
    out_dir.mkdir(exist_ok=True)
    w, h = cfg.get("images.size", [768, 1344])
    made = imagegen.make_all(prompts, out_dir, name, (int(w), int(h)))
    ctx.state.add_quota(f"images.{name}", len(made))
    log.info("footage: %d/%d AI pictures made (%s)", len(made), len(prompts), name)
    label = None
    if made and cfg.get("images.label"):
        try:
            label = imagegen.label_png(str(cfg.get("images.label")), clips_dir / "ai_label.png", font).name
        except Exception as e:
            log.warning("footage: AI label failed (%s)", e)
    return {k: {"id": f"ai-{k}", "kind": "ai", "provider": "flux", "path": str(p), "thumb_path": str(p),
                "url": "", "width": int(w), "height": int(h), "duration": 0.0, "query": prompts[k][:80],
                "prompt": prompts[k], "relevance": 1.0, "label": label, "author": imagegen.CREDIT,
                "page_url": "", "licence": "AI-generated"} for k, p in made.items()}


def reuse_visual(shots: list[dict[str, Any]], n: int) -> bool:
    """A shot nothing fitted gets another shot's on-topic photo/clip instead of a plain text
    card; compose shows it with a different framing (variant), and the headline still shows.
    Prefers a donor used least and not right next to this shot."""
    donors = [k for k, s in enumerate(shots) if s.get("kind") in ("stock", "photo", "ai") and not s.get("reused_from")]
    if not donors:
        return False
    uses = {k: sum(1 for s in shots if s.get("reused_from") == shots[k]["slot"]) for k in donors}
    k = max(donors, key=lambda d: (-uses[d], min(abs(d - n), 4)))
    d = shots[k]
    shots[n].update({key: d.get(key) for key in ("kind", "file", "width", "height", "clip_duration", "query",
                                                  "attribution", "label")},
                    variant=1, reused_from=d["slot"])
    log.info("footage: %-7s no fitting visual -> reusing %s's %s, reframed", shots[n]["slot"], d["slot"], d["kind"])
    return True


def _still_of(shots: list[dict[str, Any]], n: int, clips_dir: Path) -> Path | None:
    """A still of the nearest photo/clip, for a graphic's backdrop."""
    donors = sorted((k for k, s in enumerate(shots) if s.get("kind") in ("stock", "photo", "ai")),
                    key=lambda k: abs(k - n))
    if not donors:
        return None
    d = shots[donors[0]]
    src = clips_dir / d["file"]
    if d["kind"] in ("photo", "ai"):
        return src
    still = clips_dir / f"{n:02d}_backdrop.jpg"
    try:
        run_ffmpeg(["-ss", "1", "-i", str(src), "-frames:v", "1", "-q:v", "3", str(still)], desc="backdrop still")
        return still
    except Exception:
        return None


def _fill_shot(n: int, shot: dict[str, Any], picked: dict[str, Any] | None, clips_dir: Path, cache: Path) -> None:
    """Download the picked photo/clip into the shot; leaves kind None if there's nothing usable."""
    need = shot["end"] - shot["start"]
    shot["kind"] = None
    if not picked:
        return
    if picked.get("kind") == "ai":
        dest = clips_dir / f"{n:02d}_{shot['slot']}.jpg"
        shutil.copyfile(picked["path"], dest)
        shot.update(kind="ai", file=dest.name, query=picked["query"], prompt=picked["prompt"], width=picked["width"],
                    height=picked["height"], clip_duration=0.0, vision=picked.get("vision"), label=picked.get("label"),
                    attribution={"provider": "flux", "author": imagegen.CREDIT, "page_url": "", "licence": "AI-generated"})
        log.info("footage: %-7s %.1fs AI picture: %s | %s", shot["slot"], need, picked["prompt"][:70],
                 (picked.get("vision") or {}).get("reason", ""))
        return
    try:
        photo = picked.get("kind") == "photo"
        ext = ".jpg" if photo else ".mp4"
        cached = download(picked["url"], cache / f"{picked['id']}{ext}")
        if photo:
            picked["width"], picked["height"] = check_photo(cached)
        # Specks on black, a starless night, a long fade-in: on a phone that reads as a dead
        # screen (and QA rejects the whole video for it), so another visual goes there instead.
        elif black_segments(cached, seconds=need + 1.0):
            raise ValueError("clip is mostly black where it would be shown")
        dest = clips_dir / f"{n:02d}_{shot['slot']}{ext}"
        shutil.copyfile(cached, dest)
        shot.update(kind="photo" if photo else "stock", file=dest.name, query=picked["query"],
                    width=picked["width"], height=picked["height"], clip_duration=picked["duration"],
                    vision=picked.get("vision"),
                    attribution={k: picked.get(k, "") for k in ("provider", "author", "page_url", "licence")})
        log.info("footage: %-7s %.1fs '%s' -> %s %sx%s %s", shot["slot"], need, picked["query"],
                 picked["provider"], picked["width"], picked["height"], (picked.get("vision") or {}).get("reason", ""))
    except Exception as e:
        log.warning("footage: can't use the clip for %s (%s)", shot["slot"], e)
