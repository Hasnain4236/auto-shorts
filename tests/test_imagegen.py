"""AI pictures: provider choice, API parsing, prompts, shortlist, shot filling, motion, cut sounds.
Never reaches a real image API (the HTTP session is faked)."""
import base64
import io
import subprocess

import pytest
from PIL import Image

from pipeline import compose, footage, imagegen
from pipeline.media import ffmpeg_bin, probe


class Cfg(dict):
    def get(self, key, default=None):
        return super().get(key, default)


def _jpeg(colour=(200, 120, 40)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 112), colour).save(buf, "JPEG")
    return buf.getvalue()


class _Resp:
    def __init__(self, status, data):
        self.status_code, self._data, self.text = status, data, str(data)

    def json(self):
        return self._data


class _Session:
    def __init__(self, resp):
        self.resp, self.calls = resp, []

    def post(self, url, **kw):
        self.calls.append((url, kw))
        return self.resp


@pytest.fixture
def no_env(monkeypatch):
    for k in ("CF_ACCOUNT_ID", "CF_API_TOKEN", "NVIDIA_API_KEY", "IMAGEGEN_PROVIDER"):
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


def test_provider_needs_credentials(no_env):
    on = Cfg({"images.enabled": True, "images.provider": "cloudflare"})
    assert imagegen.provider(Cfg({"images.enabled": False})) is None
    assert imagegen.provider(on) is None                      # no account yet -> just skipped
    no_env.setenv("CF_ACCOUNT_ID", "acc")
    no_env.setenv("CF_API_TOKEN", "tok")
    assert imagegen.provider(on) == "cloudflare"
    no_env.setenv("IMAGEGEN_PROVIDER", "nvidia")              # local testing override
    assert imagegen.provider(on) is None                      # ...but only with its key
    no_env.setenv("NVIDIA_API_KEY", "k")
    assert imagegen.provider(on) == "nvidia"


def test_cloudflare_request_and_parse(no_env, tmp_path):
    no_env.setenv("CF_ACCOUNT_ID", "acc")
    no_env.setenv("CF_API_TOKEN", "tok")
    s = _Session(_Resp(200, {"success": True, "result": {"image": base64.b64encode(_jpeg()).decode()}}))
    no_env.setattr(imagegen.http, "session", lambda: s)
    out = imagegen.generate("photo of a football", tmp_path / "a.jpg", "cloudflare", 768, 1344)
    assert Image.open(out).size == (64, 112)
    url, kw = s.calls[0]
    assert url.endswith("/accounts/acc/ai/run/@cf/black-forest-labs/flux-2-klein-4b")
    assert kw["files"]["prompt"][1].startswith("photo of a football") and "no text" in kw["files"]["prompt"][1] and kw["files"]["height"] == (None, "1344")


def test_api_error_and_blank_image_are_errors(no_env, tmp_path):
    no_env.setenv("CF_ACCOUNT_ID", "acc")
    no_env.setenv("CF_API_TOKEN", "tok")
    no_env.setattr(imagegen.http, "session",
                   lambda: _Session(_Resp(429, {"success": False, "errors": [{"message": "daily limit"}]})))
    with pytest.raises(imagegen.ImageGenError, match="daily limit"):
        imagegen.generate("x", tmp_path / "a.jpg", "cloudflare")
    black = base64.b64encode(_jpeg((0, 0, 0))).decode()
    no_env.setattr(imagegen.http, "session", lambda: _Session(_Resp(200, {"success": True, "result": {"image": black}})))
    with pytest.raises(imagegen.ImageGenError, match="blank"):
        imagegen.generate("x", tmp_path / "b.jpg", "cloudflare")
    assert not (tmp_path / "b.jpg").exists()


def test_make_all_keeps_successes_and_existing(tmp_path, monkeypatch):
    (tmp_path / "ai_02.jpg").write_bytes(_jpeg())   # from an earlier attempt of this run

    def fake(prompt, out, provider_name, w, h):
        if "bad" in prompt:
            raise imagegen.ImageGenError("nope")
        out.write_bytes(_jpeg())
        return out

    monkeypatch.setattr(imagegen, "generate", fake)
    made = imagegen.make_all({0: "good", 1: "bad", 2: "bad but cached"}, tmp_path, "cloudflare", (768, 1344))
    assert sorted(made) == [0, 2]


def test_write_prompts_parses_and_skips_junk():
    class LLM:
        def complete_json(self, prompt, **kw):
            assert "Shot 0" in prompt and "no text" in prompt.lower()
            return {"prompts": [{"shot": 0, "prompt": "Photo of a curving football"}, {"shot": "x"}, {"shot": 1}]}

    assert imagegen.write_prompts(LLM(), "T", "topic", [{"idx": 0, "narration": "n", "headline": "h"}]) == \
        {0: "Photo of a curving football"}


def test_ai_candidate_joins_the_shortlist():
    pool = [{"id": f"v{i}"} for i in range(6)]
    ai = {"id": "ai-0", "kind": "ai"}
    out = footage.with_ai(pool, ai)
    assert out[: footage.SHORTLIST][-1] is ai and len(out) == 7
    assert footage.with_ai([], ai) == [ai]
    assert footage.with_ai(pool, None) is pool


def test_fill_shot_with_ai_picture_and_reuse(tmp_path):
    pic = tmp_path / "ai_00.jpg"
    pic.write_bytes(_jpeg())
    clips = tmp_path / "clips"
    clips.mkdir()
    cand = {"id": "ai-0", "kind": "ai", "path": str(pic), "prompt": "Photo of an eclipse", "query": "Photo of",
            "width": 768, "height": 1344, "label": "ai_label.png", "vision": {"score": 9}}
    shots = [{"slot": "hook", "start": 0, "end": 3}, {"slot": "beat1", "start": 3, "end": 6}]
    footage._fill_shot(0, shots[0], cand, clips, tmp_path)
    assert shots[0]["kind"] == "ai" and (clips / shots[0]["file"]).exists()
    assert shots[0]["attribution"]["licence"] == "AI-generated"
    shots[1]["kind"] = None
    assert footage.reuse_visual(shots, 1)
    assert shots[1]["kind"] == "ai" and shots[1]["label"] == "ai_label.png" and shots[1]["variant"] == 1
    assert footage._still_of(shots, 1, clips) == clips / shots[0]["file"]


def test_ai_motion_filters_differ():
    a, b = compose.ai_filter(90, 30, push_in=True), compose.ai_filter(90, 30, push_in=False)
    assert "zoompan" in a and "d=90" in a and a != b


def test_ai_shot_renders_with_label(tmp_path):
    pic = tmp_path / "p.jpg"
    Image.new("RGB", (768, 1344), (90, 140, 200)).save(pic)
    imagegen.label_png("AI image", tmp_path / "ai_label.png", compose.Path("assets/fonts/Inter-Bold.ttf"))
    out = tmp_path / "s.mp4"
    compose.render_shot({"slot": "beat1", "kind": "ai", "label": "ai_label.png"}, pic, 15, 30, out)
    info = probe(out)
    assert (info.width, info.height) == (1080, 1920) and info.duration == pytest.approx(0.5, abs=0.05)


def test_cut_sounds_finish_and_last_the_video(tmp_path):
    out = compose.make_cut_sfx([1.0, 2.5, 9.9], 3.0, tmp_path / "sfx.wav")  # a cut past the end is ignored
    assert out and probe(out).duration == pytest.approx(3.0, abs=0.05)
    assert compose.make_cut_sfx([0.1], 3.0, tmp_path / "none.wav") is None
    subprocess.run([ffmpeg_bin(), "-version"], check=True, capture_output=True)


def test_tts_tries_the_other_voice_before_piper(monkeypatch, tmp_path):
    from pipeline import tts

    tried = []

    def fake(text, voice, rate, out, waits=()):
        tried.append(voice)
        if voice == "hi-IN-MadhurNeural":
            raise RuntimeError("service closed the connection")
        return [{"text": text}]

    monkeypatch.setattr(tts, "_edge_with_retry", fake)
    engine, voice, words = tts.synthesise([{"name": "hook", "text": "नमस्ते"}],
                                          ["hi-IN-MadhurNeural", "hi-IN-SwaraNeural"], 20, tmp_path)
    assert (engine, voice) == ("edge-tts", "hi-IN-SwaraNeural") and tried == ["hi-IN-MadhurNeural", "hi-IN-SwaraNeural"]
