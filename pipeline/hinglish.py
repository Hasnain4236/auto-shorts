"""Hinglish: Hindi narration for Indian viewers, shown in Roman letters.

The voice (a hi-IN neural voice) reads Devanagari Hindi with English words left in English,
which is how people actually talk ("ये satellite हर दिन धरती के 14 चक्कर लगाता है"). Viewers
read Roman Hinglish fastest, so the captions turn every Devanagari word into Roman letters
("ye satellite har din dharti ke 14 chakkar lagata hai"). Everything drawn on screen
(on_screen_text, graphics, title) is written in Roman Hinglish to begin with.

Romanising: one LLM call maps the video's Devanagari words to casual Roman spellings; any
word it misses gets a rule-based spelling, so captions never fail.
"""
from __future__ import annotations

import logging
import re
from typing import Any

log = logging.getLogger(__name__)

DEVANAGARI = re.compile(r"[ऀ-ॿ]")


def is_hinglish(config: Any) -> bool:
    return str(config.get("channel.script_language", "")).lower() == "hinglish"


def has_devanagari(text: str) -> bool:
    return bool(DEVANAGARI.search(text or ""))


SCRIPT_RULES = """
LANGUAGE: HINGLISH (very important). The audience is Indian and watches in Hindi.
- hook, every beat "narration" and cta: conversational spoken Hindi written in DEVANAGARI,
  the way a popular Indian science YouTuber talks to a friend. Keep common English words
  in English letters exactly as Indians say them: "satellite", "phone", "gravity", "battery",
  "speed", "AI". Example: "ये satellite हर दिन धरती के 14 चक्कर लगाता है।"
  Simple Hindi, not textbook/shuddh Hindi: "दिमाग" not "मस्तिष्क", "असल में" not "वास्तव में".
  Numbers in digits (14, 2.2, 70%).
- title, on_screen_text, graphic labels and units: ROMAN Hinglish only (English letters,
  NO Devanagari), e.g. title "Satellite Girta Kyun Nahi?", on_screen_text "14 chakkar roz".
- visual_keywords stay in plain ENGLISH (they are searched on English stock sites).
- description_summary and tags: Roman Hinglish/English; add the tags "hindi", "science in hindi".
- No "doston", "namaskar", "aaj hum", "is video mein", no greeting.
- Word limits count Hindi words the same way (each space-separated word counts).
"""


# ---------------------------------------------------------------------------
# Romanising caption words
# ---------------------------------------------------------------------------

ROMANISE_PROMPT = """Convert each Hindi (Devanagari) word below into casual Roman Hinglish, the
way Indians type Hindi on WhatsApp: "दिमाग" -> "dimaag", "क्यों" -> "kyun", "है" -> "hai",
"चक्कर" -> "chakkar", "धरती" -> "dharti", "सैटेलाइट" -> "satellite". English words written in
Devanagari go back to normal English spelling. Keep any punctuation attached to the word.

Words:
{words}

Return JSON: {{"words": {{"<devanagari word>": "<roman>", ...}}}}"""


DEVANAGARI_PROMPT = """These lines are Hindi narration for a voice-over, but some are written in
Roman letters. Rewrite every line in Devanagari script, word for word: the same words, meaning
and length. Hindi words go into Devanagari ("kyun" -> "क्यों", "dharti" -> "धरती"); English
technical words may stay in English letters ("satellite", "GPS"). Don't translate or add anything.

Lines:
{lines}

Return JSON: {{"lines": ["<line 1 in Devanagari>", ...]}} with exactly {n} lines, in order."""


def to_devanagari(llm: Any, lines: list[str]) -> list[str] | None:
    """Roman-Hindi lines -> Devanagari (same words), or None if the model didn't manage it."""
    numbered = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(lines))
    res = llm.complete_json(DEVANAGARI_PROMPT.format(lines=numbered, n=len(lines)), temperature=0.1)
    out = res.get("lines") if isinstance(res, dict) else res
    if not isinstance(out, list) or len(out) != len(lines):
        return None
    out = [re.sub(r"^\s*\d+[.)]\s*", "", str(t)).strip() for t in out]
    return out if all(t and has_devanagari(t) for t in out) else None


def romanise_words(llm: Any, words: list[str]) -> dict[str, str]:
    """Map each distinct Devanagari word to Roman Hinglish (LLM, then rules for any it missed)."""
    todo = sorted({w for w in words if has_devanagari(w)})
    if not todo:
        return {}
    mapping: dict[str, str] = {}
    try:
        res = llm.complete_json(ROMANISE_PROMPT.format(words="\n".join(todo)), temperature=0.1)
        got = (res or {}).get("words", {}) if isinstance(res, dict) else {}
        for k, v in got.items():
            if k in todo and isinstance(v, str) and v.strip() and not has_devanagari(v):
                mapping[k] = v.strip()
    except Exception as e:   # captions must not fail over this; the rules below cover every word
        log.warning("hinglish: romanising via LLM failed (%s); using rule-based spelling", e)
    missed = [w for w in todo if w not in mapping]
    if missed:
        log.info("hinglish: %d of %d words spelled by rules", len(missed), len(todo))
    for w in missed:
        mapping[w] = transliterate(w)
    return mapping


def romanise_timing_words(words: list[dict[str, Any]], mapping: dict[str, str]) -> list[dict[str, Any]]:
    out = []
    for w in words:
        text = w["text"]
        if has_devanagari(text):
            text = mapping.get(text) or transliterate(text)
        out.append({**w, "text": text})
    return out


# Rule-based fallback: readable, not perfect.
_VOWELS = {"अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo", "ऋ": "ri", "ए": "e", "ऐ": "ai",
           "ओ": "o", "औ": "au", "ऑ": "o"}
_SIGNS = {"ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "oo", "ृ": "ri", "े": "e", "ै": "ai", "ो": "o",
          "ौ": "au", "ॉ": "o"}
_CONS = {"क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n", "च": "ch", "छ": "chh", "ज": "j", "झ": "jh",
         "ञ": "n", "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n", "त": "t", "थ": "th", "द": "d",
         "ध": "dh", "न": "n", "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m", "य": "y", "र": "r",
         "ल": "l", "व": "v", "श": "sh", "ष": "sh", "स": "s", "ह": "h", "क़": "q", "ख़": "kh", "ग़": "gh",
         "ज़": "z", "ड़": "d", "ढ़": "dh", "फ़": "f", "य़": "y"}
_OTHER = {"ं": "n", "ँ": "n", "ः": "h", "।": ".", "॥": ".", "ॐ": "om"}
_DIGITS = {chr(0x0966 + i): str(i) for i in range(10)}
_VIRAMA, _NUKTA = "्", "़"


def transliterate(word: str) -> str:
    out: list[str] = []
    chars = list(word)
    i = 0
    while i < len(chars):
        c = chars[i]
        if i + 1 < len(chars) and chars[i + 1] == _NUKTA:
            c, i = c + _NUKTA, i + 1
        nxt = chars[i + 1] if i + 1 < len(chars) else ""
        if c in _CONS:
            out.append(_CONS[c])
            if nxt in _SIGNS:
                out.append(_SIGNS[nxt])
                i += 1
            elif nxt == _VIRAMA:
                i += 1
            elif nxt in ("ं", "ँ"):
                out.append("a")
            elif nxt in _CONS:
                # Schwa deletion, roughly: the inherent "a" stays in the first syllable and
                # before a final or bare consonant ("चक्कर" chakkar, "हर" har), and goes
                # before a consonant that carries its own vowel ("गिरता" girta, "धरती" dharti).
                after = chars[i + 2] if i + 2 < len(chars) else ""
                if not out[:-1] or after not in _SIGNS:
                    out.append("a")
            # a word-final consonant drops its "a": "दिमाग" -> "dimag"
        elif c in _VOWELS:
            out.append(_VOWELS[c])
        elif c in _OTHER:
            out.append(_OTHER[c])
        elif c in _DIGITS:
            out.append(_DIGITS[c])
        elif c in _SIGNS or c == _VIRAMA:
            out.append(_SIGNS.get(c, ""))
        else:
            out.append(c)
        i += 1
    return "".join(out)
