"""Instagram Reels publishing against a fake API (never reaches Instagram)."""
from datetime import date

import pytest

from pipeline import instagram, learn


class FakeResp:
    def __init__(self, data, status=200):
        self._d, self.status_code, self.text = data, status, str(data)

    def json(self):
        return self._d


class FakeSession:
    def __init__(self, statuses):
        self.calls, self.statuses = [], list(statuses)

    def post(self, url, data=None, headers=None, timeout=None):
        self.calls.append(("POST", url, headers))
        if url.endswith("/media"):
            return FakeResp({"id": "C1", "uri": "https://rupload.facebook.com/ig-api-upload/C1"})
        if "rupload" in url:
            assert headers["Authorization"].startswith("OAuth ") and headers["offset"] == "0"
            return FakeResp({"success": True})
        if url.endswith("/media_publish"):
            assert data["creation_id"] == "C1"
            return FakeResp({"id": "M9"})
        raise AssertionError(url)

    def get(self, url, params=None, timeout=None):
        self.calls.append(("GET", url, None))
        if url.endswith("/C1"):
            return FakeResp({"status_code": self.statuses.pop(0)})
        if url.endswith("/M9"):
            return FakeResp({"permalink": "https://www.instagram.com/reel/abc/"})
        raise AssertionError(url)


def test_reel_is_uploaded_processed_and_published(tmp_path, monkeypatch):
    video = tmp_path / "final.mp4"
    video.write_bytes(b"x" * 1000)
    s = FakeSession(["IN_PROGRESS", "FINISHED"])
    monkeypatch.setattr(instagram.http, "session", lambda: s)
    monkeypatch.setattr(instagram.time, "sleep", lambda _: None)
    res = instagram.publish_reel(video, "caption", token="T", ig_user="U1")
    assert res == {"platform": "instagram", "id": "M9", "url": "https://www.instagram.com/reel/abc/"}
    assert [c[0] for c in s.calls].count("POST") == 3


def test_processing_error_raises(tmp_path, monkeypatch):
    video = tmp_path / "final.mp4"
    video.write_bytes(b"x")
    monkeypatch.setattr(instagram.http, "session", lambda: FakeSession(["ERROR"]))
    with pytest.raises(instagram.InstagramError):
        instagram.publish_reel(video, "c", token="T", ig_user="U1")


def test_api_errors_never_echo_the_token():
    r = FakeResp({"error": {"message": "Invalid OAuth access token"}}, status=400)
    with pytest.raises(instagram.InstagramError) as e:
        instagram._check(r)
    assert "access_token=" not in str(e.value)


def test_caption_has_title_summary_and_hashtags():
    c = instagram.caption_for({"title": "Ball Kyun Mudti Hai?", "tags": ["physics", "football science"]},
                              "Magnus effect samjho.\n\nSources: ...")
    assert c.startswith("Ball Kyun Mudti Hai?\n\nMagnus effect samjho.")
    assert "#physics" in c and "#footballscience" in c and "Sources" not in c


def test_token_reminder_from_day_50(monkeypatch):
    monkeypatch.setenv("IG_ACCESS_TOKEN", "T")
    monkeypatch.setenv("IG_TOKEN_SET", "2026-12-01")
    assert learn.instagram_token_warning(date(2027, 1, 10)) is None          # day 40
    assert "51 days old" in learn.instagram_token_warning(date(2027, 1, 21))
