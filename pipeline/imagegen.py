"""AI pictures of exactly what the narrator says, offered next to the stock clips and photos.

Model: FLUX.2 [klein] 4B by Black Forest Labs (Apache-2.0, so its images can be used
commercially). Providers:
  cloudflare  Workers AI, free 10,000 neurons/day (an image of 768x1344 costs ~100-160), and
              production use is allowed. Needs CF_ACCOUNT_ID and CF_API_TOKEN.
  nvidia      build.nvidia.com. TESTING ONLY: NVIDIA's API Trial Terms allow "internal testing
              and evaluation purposes, not in production", so the daily uploads never use it.
              Pick it locally with IMAGEGEN_PROVIDER=nvidia.

One LLM call writes a picture prompt per shot; the pictures are made in parallel and the
vision model judges them alongside the stock candidates (pipeline/footage.py). Any failure
here just means no AI pictures for that video.
"""
from __future__ import annotations

import base64
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageStat

from pipeline import http
from pipeline.config import env

log = logging.getLogger(__name__)

CF_MODEL = "@cf/black-forest-labs/flux-2-klein-4b"
NV_MODEL = "black-forest-labs/flux.2-klein-4b"
PROVIDERS = ("cloudflare", "nvidia")
CREDIT = "AI-generated (FLUX.2 klein)"
# FLUX loves to print jersey names and crests ("Inndia"); say it on every request, not just in
# the prompt writer's rules, since garbled text and real logos are the giveaways of an AI picture.
STYLE_SUFFIX = " Plain unbranded clothing and objects, no text, letters, numbers or logos anywhere."


class ImageGenError(Exception):
    pass


def provider(config: Any) -> str | None:
    """The provider to use, or None when it isn't set up (then videos simply get no AI pictures)."""
    if not config.get("images.enabled", False):
        return None
    name = (os.environ.get("IMAGEGEN_PROVIDER") or config.get("images.provider", "cloudflare")).strip().lower()
    if name == "cloudflare" and env("CF_ACCOUNT_ID", required=False) and env("CF_API_TOKEN", required=False):
        return name
    if name == "nvidia" and env("NVIDIA_API_KEY", required=False):
        return name
    return None


def _cloudflare(prompt: str, width: int, height: int) -> bytes:
    url = (f"https://api.cloudflare.com/client/v4/accounts/{env('CF_ACCOUNT_ID')}/ai/run/{CF_MODEL}")
    fields = {"prompt": (None, prompt), "width": (None, str(width)), "height": (None, str(height))}
    r = http.session().post(url, files=fields, timeout=120,
                            headers={"Authorization": f"Bearer {env('CF_API_TOKEN')}"})
    try:
        data = r.json()
    except ValueError:
        data = {}
    if r.status_code >= 400 or not data.get("success", True):
        errs = data.get("errors") or [{}]
        raise ImageGenError(f"Cloudflare {r.status_code}: {errs[0].get('message') or r.text[:200]}")
    image = (data.get("result") or data).get("image")
    if not image:
        raise ImageGenError("Cloudflare returned no image")
    return base64.b64decode(image)


def _nvidia(prompt: str, width: int, height: int) -> bytes:
    r = http.session().post(f"https://ai.api.nvidia.com/v1/genai/{NV_MODEL}", timeout=120,
                            json={"prompt": prompt, "width": width, "height": height},
                            headers={"Authorization": f"Bearer {env('NVIDIA_API_KEY')}", "Accept": "application/json"})
    if r.status_code >= 400:
        raise ImageGenError(f"NVIDIA {r.status_code}: {r.text[:200]}")
    art = (r.json().get("artifacts") or [{}])[0]
    if art.get("finishReason") not in (None, "SUCCESS") or not art.get("base64"):
        raise ImageGenError(f"NVIDIA made no image ({art.get('finishReason')})")
    return base64.b64decode(art["base64"])


def generate(prompt: str, out: Path, provider_name: str, width: int = 768, height: int = 1344) -> Path:
    """One picture to `out` (JPEG). Raises ImageGenError."""
    make = {"cloudflare": _cloudflare, "nvidia": _nvidia}[provider_name]
    raw = make(prompt.rstrip() + STYLE_SUFFIX, width, height)
    tmp = out.with_suffix(".part")
    tmp.write_bytes(raw)
    try:
        with Image.open(tmp) as im:
            rgb = im.convert("RGB")
        # a filtered/failed generation comes back black
        if ImageStat.Stat(rgb.convert("L")).mean[0] < 20:
            raise ImageGenError("blank image")
        rgb.save(out, quality=92)
    except ImageGenError:
        raise
    except Exception as e:
        raise ImageGenError(f"not an image: {e}") from e
    finally:
        tmp.unlink(missing_ok=True)
    return out


PROMPT = """You write prompts for an AI image model (FLUX) that illustrates a vertical YouTube
Short titled "{title}" (topic: {topic}). The narration is in Hinglish; the audience is Indian.

For each shot, write ONE prompt for a picture that shows what the narrator says at that moment.

{shots}

Rules for every prompt:
- A real-looking photograph, vertical 9:16: "photo of ..." with the camera/lighting
  ("close-up", "wide shot", "golden hour", "dramatic light"). One clear subject filling the
  frame, the video's actual subject whenever possible. Vivid, eye-catching, sharp.
- Scientifically accurate: things look and behave the way they really do. Describe exactly
  how it really looks (e.g. the Moon's shadow on Earth is a dark oval blur, not a ring); if an
  effect can't be photographed (a force, a field, a ray), show the everyday scene instead.
- When people appear, they are ordinary Indian people in an Indian setting, unless the topic
  is somewhere else. Never a real, named or famous person, team, brand or logo.
- No text, letters, numbers, labels, diagrams or charts anywhere in the image.
- Don't fake a specific real event, historic photo or document; show the general scene instead.
- Nothing gory, scary or sexual. 25-60 words, in English.

Return JSON: {{"prompts": [{{"shot": <shot number>, "prompt": "<prompt>"}}]}}"""


def write_prompts(llm: Any, title: str, topic: str, shots: list[dict[str, Any]]) -> dict[int, str]:
    """shots: [{idx, narration, headline, keywords}] -> {idx: prompt}."""
    lines = "\n".join(f'Shot {s["idx"]}: narrator says "{s["narration"]}" (on screen: "{s["headline"]}"; '
                      f'stock search words: {", ".join(s.get("keywords") or [])})' for s in shots)
    res = llm.complete_json(PROMPT.format(title=title, topic=topic or title, shots=lines), temperature=0.6)
    out: dict[int, str] = {}
    for p in (res.get("prompts", []) if isinstance(res, dict) else []):
        try:
            idx, text = int(p.get("shot")), str(p.get("prompt") or "").strip()
        except (TypeError, ValueError, AttributeError):
            continue
        if text:
            out[idx] = text[:900]
    return out


def make_all(prompts: dict[int, str], out_dir: Path, provider_name: str, size: tuple[int, int],
             workers: int = 3) -> dict[int, Path]:
    """Generate every prompt in parallel; returns the ones that worked. A picture already on disk
    (a resumed run) is kept, so a retry doesn't spend the free daily allowance twice."""
    def one(item: tuple[int, str]) -> tuple[int, Path | None]:
        idx, prompt = item
        out = out_dir / f"ai_{idx:02d}.jpg"
        if out.exists() and out.stat().st_size > 0:
            return idx, out
        try:
            return idx, generate(prompt, out, provider_name, *size)
        except Exception as e:
            log.warning("imagegen: shot %d failed: %s", idx, e)
            return idx, None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        done = dict(pool.map(one, prompts.items()))
    return {k: v for k, v in done.items() if v}


def label_png(text: str, out: Path, font: Path) -> Path:
    """The small corner tag shown on AI pictures (YouTube is also told via containsSyntheticMedia)."""
    from PIL import ImageFont

    f = ImageFont.truetype(str(font), 30)
    w = int(ImageDraw.Draw(Image.new("RGBA", (1, 1))).textlength(text, font=f)) + 36
    img = Image.new("RGBA", (w, 50), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, w - 1, 49], radius=14, fill=(0, 0, 0, 120))
    d.text((w / 2, 25), text, font=f, fill=(255, 255, 255, 215), anchor="mm")
    img.save(out)
    return out
