"""Hinglish: Devanagari narration, Roman captions and on-screen text, alternating voices."""
import json

from pipeline import hinglish, script
from pipeline.config import load_config
from pipeline.llm import LLM, FakeProvider
from pipeline.tts import pick_voice


def test_rule_spelling_is_readable_hinglish():
    got = " ".join(hinglish.transliterate(w) for w in "दिमाग चक्कर धरती गिरता हर असल पानी".split())
    assert got == "dimag chakkar dharti girta har asal pani"


def test_word_count_keeps_hindi_words_whole():
    assert script.word_count("ये satellite हर दिन धरती के 14 चक्कर लगाता है।") == 10


def test_captions_use_llm_spelling_and_fall_back_to_rules():
    llm = LLM([(FakeProvider([json.dumps({"words": {"दिमाग": "dimaag", "है": "है"}})]), 0)], sleep=lambda s: None)
    words = [{"text": t, "start": 0, "end": 1} for t in ["आपका", "दिमाग", "phone", "है"]]
    mapping = hinglish.romanise_words(llm, [w["text"] for w in words])
    out = [w["text"] for w in hinglish.romanise_timing_words(words, mapping)]
    # "है" came back still in Devanagari, so the rules spell it; "आपका" was missed entirely
    assert out == ["aapka", "dimaag", "phone", "hai"]


def test_validation_wants_hindi_speech_and_roman_screen_text():
    cfg = load_config()
    cfg.raw["channel"]["script_language"] = "hinglish"
    good = {"hook": "आपका फोन झूठ बोलता है", "title": "Phone Jhooth Kyun Bolta Hai",
            "beats": [{"narration": "ये battery का खेल है", "on_screen_text": "Battery ka khel"}]}
    assert hinglish.is_hinglish(cfg) and script._hinglish_issues(good) == []
    english_speech = dict(good, hook="Your phone lies", beats=[{"narration": "It is the battery",
                                                                "on_screen_text": "Battery"}])
    assert "Devanagari" in script._hinglish_issues(english_speech)[0]
    devanagari_title = dict(good, title="फोन झूठ क्यों बोलता है")
    assert "title must be Roman" in script._hinglish_issues(devanagari_title)[0]


def test_voices_alternate_but_stay_fixed_per_run():
    voices = ["hi-IN-MadhurNeural", "hi-IN-SwaraNeural"]
    picked = {pick_voice(voices, f"2026-12-0{d}_topic") for d in range(1, 10)}
    assert picked == set(voices)
    assert pick_voice(voices, "run-x") == pick_voice(voices, "run-x")
    assert pick_voice("en-IN-NeerjaNeural", "run-x") == "en-IN-NeerjaNeural"
