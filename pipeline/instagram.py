"""Instagram Reels via the official Instagram API with Instagram Login (free).

Needs a Professional (Creator/Business) Instagram account and an Instagram User access
token with instagram_business_basic + instagram_business_content_publish (IG_ACCESS_TOKEN;
see README). The video is sent with a resumable upload straight from disk, so it never has to
be hosted at a public URL.

Flow: create a REELS container (upload_type=resumable) -> upload the bytes to the returned
rupload URI -> wait until the container's status_code is FINISHED -> media_publish.

Long-lived tokens last 60 days. Each run refreshes the token (allowed once it is a day old),
and `learn` warns on Telegram when it is close to expiring.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from pipeline import http
from pipeline.config import env

log = logging.getLogger(__name__)

GRAPH = "https://graph.instagram.com"


class InstagramError(Exception):
    pass


def _check(r: Any) -> dict[str, Any]:
    try:
        data = r.json()
    except ValueError:
        data = {}
    if r.status_code >= 400 or "error" in data:
        err = data.get("error") or {}
        # never echo the request URL: it can carry the token
        raise InstagramError(f"Instagram API {r.status_code}: {err.get('message') or r.text[:200]}")
    return data


def user_id(token: str) -> str:
    s = http.session()
    return str(_check(s.get(f"{GRAPH}/me", params={"fields": "user_id,username", "access_token": token},
                            timeout=30))["user_id"])


def publish_reel(video: Path, caption: str, token: str | None = None, ig_user: str | None = None,
                 ai_generated: bool = True, poll_s: float = 5.0, timeout_s: float = 600) -> dict[str, Any]:
    token = token or env("IG_ACCESS_TOKEN")
    ig_user = ig_user or env("IG_USER_ID", required=False) or user_id(token)
    s = http.session()
    created = _check(s.post(f"{GRAPH}/{ig_user}/media", timeout=60, data={
        "media_type": "REELS", "upload_type": "resumable", "caption": caption[:2200],
        "share_to_feed": "true", "is_ai_generated": "true" if ai_generated else "false",
        "access_token": token}))
    container, uri = created["id"], created.get("uri")
    if not uri:
        raise InstagramError("Instagram did not return an upload URI")
    data = video.read_bytes()
    _check(s.post(uri, data=data, timeout=300, headers={
        "Authorization": f"OAuth {token}", "offset": "0", "file_size": str(len(data))}))
    log.info("instagram: uploaded %.1f MB, waiting for processing", len(data) / 1e6)

    deadline = time.monotonic() + timeout_s
    while True:
        st = _check(s.get(f"{GRAPH}/{container}", timeout=30,
                          params={"fields": "status_code,status", "access_token": token}))
        code = st.get("status_code")
        if code == "FINISHED":
            break
        if code in ("ERROR", "EXPIRED"):
            raise InstagramError(f"Instagram could not process the video: {st.get('status')}")
        if time.monotonic() > deadline:
            raise InstagramError("Instagram processing timed out")
        time.sleep(poll_s)

    media_id = _check(s.post(f"{GRAPH}/{ig_user}/media_publish", timeout=60,
                             data={"creation_id": container, "access_token": token}))["id"]
    try:
        link = _check(s.get(f"{GRAPH}/{media_id}", timeout=30,
                            params={"fields": "permalink", "access_token": token})).get("permalink")
    except InstagramError:
        link = None
    return {"platform": "instagram", "id": media_id, "url": link or f"https://www.instagram.com/{ig_user}/"}


def refresh_token(token: str) -> dict[str, Any]:
    """New 60-day token (Instagram allows this once the token is at least 24 h old)."""
    return _check(http.session().get(f"{GRAPH}/refresh_access_token", timeout=30,
                                     params={"grant_type": "ig_refresh_token", "access_token": token}))


def caption_for(script: dict[str, Any], description: str) -> str:
    """Reels caption: title, the summary line, then hashtags (Instagram allows up to 30)."""
    tags = ["#" + t.replace(" ", "").lower() for t in script.get("tags", []) if t][:12]
    summary = description.strip().split("\n")[0]
    return f"{script['title']}\n\n{summary}\n\n{' '.join(dict.fromkeys(tags + ['#reels', '#science']))}"
