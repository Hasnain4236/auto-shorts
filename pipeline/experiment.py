"""Per-video experiments: the choices the learning loop tests to find what gets the most views.

Each video picks one option per dimension (stored in the run state, so a resumed run keeps
its choices, and in the ledger's features, so `learn` can compare them later):
  hook_type  counterintuitive | stakes | question             (script)
  voice      one of video.voice                                (tts)
  length     short (~30-40 s) | standard (video.duration_s)    (script word count, tts, qa)
  ai_images  on | off: AI pictures offered next to stock         (footage; only once a provider is set up)
  category   what the topic is about                            (trends: a ranking bonus,
                                                                 not a pick; trends must stay topical)
Choice = epsilon-greedy on each option's average view score (pipeline/learn.py choose_arm):
untried options first, then mostly the best one, sometimes a random one to keep learning.
"""
from __future__ import annotations

import os
from typing import Any

from pipeline.learn import arm_means, choose_arm
from pipeline.stages import StageContext

CATEGORIES = ["sports", "space", "human_body", "animals_nature", "vehicles_machines", "everyday_objects",
              "phones_gadgets", "ai_software", "games", "earth_weather", "food_chemistry", "history_inventions"]
LENGTHS = ["short", "standard"]
SHORT_S = (30, 40)


def forced_arms() -> dict[str, str]:
    """FORCE_ARMS="ai_images=on,voice=voxcpm:woman": fixed choices for a test (dry) run."""
    pairs = (kv.split("=", 1) for kv in os.environ.get("FORCE_ARMS", "").split(",") if "=" in kv)
    return {k.strip(): v.strip() for k, v in pairs}


def choice(ctx: StageContext, dimension: str, options: list[str]) -> str:
    exp = ctx.state.data.setdefault("experiment", {})
    if exp.get(dimension) not in options:
        forced = forced_arms().get(dimension)
        exp[dimension] = forced if forced in options else choose_arm(ctx.config, dimension, options)
        ctx.state.save()
    return exp[dimension]


def voice(ctx: StageContext) -> str:
    """This video's voice (one of video.voice). Chosen before the script, because a faster voice
    needs more words to fill the same time (video.voice_pace)."""
    voices = ctx.config.get("video.voice", "en-IN-NeerjaNeural")
    return choice(ctx, "voice", voices) if isinstance(voices, list) else voices


def length_settings(ctx: StageContext) -> dict[str, Any]:
    """Duration window and spoken-word range for this video's length arm and voice."""
    cfg = ctx.config
    min_s, max_s = cfg.get("video.duration_s", [45, 60])
    min_w, max_w = cfg.get("content.target_words", [130, 160])
    # words per second relative to the Edge voices the word targets were tuned on
    pace = float((cfg.get("video.voice_pace") or {}).get(voice(ctx), 1.0))
    if cfg.get("learning.test_length", True) and choice(ctx, "length", LENGTHS) == "short":
        k = sum(SHORT_S) / (min_s + max_s) * pace
        return {"duration_s": list(SHORT_S), "target_words": [round(min_w * k), round(max_w * k)],
                "beats": [4, 5]}
    return {"duration_s": [min_s, max_s], "target_words": [round(min_w * pace), round(max_w * pace)],
            "beats": cfg.get("content.beats", [5, 7])}


def category_bonus(config: Any, category: str) -> float:
    """Topic-ranking nudge from the views each category got: untried categories get a small
    exploration bonus; tried ones get +/- by how far their average is from the channel's."""
    arms = arm_means(config, "category")
    if not arms:
        return 0.0
    tried = [a for a in arms.values() if a["n"] >= 2]
    if category not in arms or arms[category]["n"] < 2:
        return 0.05
    overall = sum(a["mean"] * a["n"] for a in tried) / max(sum(a["n"] for a in tried), 1)
    return round(float(config.get("learning.category_weight", 0.4)) * (arms[category]["mean"] - overall), 4)
