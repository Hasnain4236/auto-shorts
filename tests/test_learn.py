import random

from pipeline import learn
from pipeline.config import load_config
from pipeline.state import atomic_write_json


def _cfg(tmp_path):
    cfg = load_config()
    cfg.ledger_path = tmp_path / "uploaded_ledger.json"
    return cfg


def test_choose_arm_explores_untried_then_exploits(tmp_path):
    cfg = _cfg(tmp_path)
    rng = random.Random(0)
    assert learn.choose_arm(cfg, "hook_type", learn.HOOK_TYPES, rng) in learn.HOOK_TYPES  # no data: explore
    atomic_write_json(tmp_path / "playbook.json", {"arms": {"hook_type": {
        "counterintuitive": {"n": 5, "mean": 0.8}, "stakes": {"n": 5, "mean": 0.3}, "question": {"n": 1, "mean": 0.9}}}})
    assert learn.choose_arm(cfg, "hook_type", learn.HOOK_TYPES, rng) == "question"  # under-sampled arm first
    pb = learn.load_playbook(cfg)
    pb["arms"]["hook_type"]["question"]["n"] = 5
    atomic_write_json(tmp_path / "playbook.json", pb)
    cfg.raw.setdefault("learning", {})["explore_rate"] = 0.0
    assert learn.choose_arm(cfg, "hook_type", learn.HOOK_TYPES, rng) == "question"  # best mean


def test_retention_summary_and_scoring():
    curve = [[i / 20, 1.0 - (0.4 if i >= 2 else 0) - i * 0.01] for i in range(21)]
    s = learn.summarise_retention(curve)
    assert s["biggest_drop_at"] == 0.1 and s["hook_hold"] > s["end_hold"]
    rows = [{"averageViewPercentage": 90, "views": 1000, "hook_hold": 0.8, "features": {"hook_type": "stakes"}},
            {"averageViewPercentage": 40, "views": 50, "hook_hold": 0.4, "features": {"hook_type": "question"}}]
    learn.score_videos(rows)
    assert rows[0]["score"] > rows[1]["score"]
    arms = learn.arm_stats(rows, "hook_type")
    assert arms["stakes"]["mean"] > arms["question"]["mean"]


def test_manual_reupload_is_linked_by_title():
    entries = [{"title": "Why the sky isn't violet", "youtube_id": "PRIV1"}]
    uploads = [{"id": "PUB9", "title": "Why the sky isn't violet #shorts", "published": "2026-11-01T00:00:00Z"}]
    learn.link_videos(entries, uploads, {"PRIV1": "private", "PUB9": "public"})
    assert entries[0]["live_id"] == "PUB9"


def test_playbook_prompt_empty_without_data(tmp_path):
    assert learn.playbook_prompt(_cfg(tmp_path), "script") == ""


def test_learn_runs_once_a_day(tmp_path, monkeypatch):
    from datetime import datetime, timedelta, timezone

    cfg = _cfg(tmp_path)
    now = datetime(2026, 11, 9, 12, 0, tzinfo=timezone.utc)
    assert learn.learned_recently(cfg, now) is None  # never pulled
    atomic_write_json(tmp_path / "performance.json", {"updated": (now - timedelta(hours=5)).isoformat()})
    assert learn.learned_recently(cfg, now)  # pulled 5 h ago: later runs today skip it
    assert learn.learned_recently(cfg, now + timedelta(hours=16)) is None  # next day's first run pulls again

    # a skipped pull never touches the YouTube APIs
    atomic_write_json(tmp_path / "performance.json",
                      {"updated": (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat(timespec="seconds")})
    monkeypatch.setattr("pipeline.youtube_api.data_api", lambda: (_ for _ in ()).throw(AssertionError("called")))
    assert learn.run_learning(cfg) == {}


def test_views_are_the_goal():
    # more early views beats better retention
    rows = [{"views_3d": 900, "views": 950, "averageViewPercentage": 20, "subscribersGained": 0},
            {"views_3d": 40, "views": 3000, "averageViewPercentage": 90, "subscribersGained": 1}]
    learn.score_videos(rows)
    assert rows[0]["score"] > rows[1]["score"]   # 3000 lifetime views of an old video don't count


def test_old_videos_get_language_and_length_from_features():
    old = {"features": {"voice": "en-IN-NeerjaNeural", "duration_s": 50}}
    new = {"features": {"voice": "hi-IN-SwaraNeural", "duration_s": 34}}
    assert learn.feature(old, "language") == "english" and learn.feature(new, "language") == "hinglish"
    assert learn.feature(old, "length") == "standard" and learn.feature(new, "length") == "short"


def test_category_bonus_follows_views(tmp_path):
    from pipeline import experiment

    cfg = _cfg(tmp_path)
    assert experiment.category_bonus(cfg, "sports") == 0.0          # no data yet
    atomic_write_json(tmp_path / "playbook.json", {"arms": {"category": {
        "sports": {"n": 4, "mean": 0.8}, "ai_software": {"n": 6, "mean": 0.2}, "space": {"n": 1, "mean": 0.9}}}})
    assert experiment.category_bonus(cfg, "sports") > 0 > experiment.category_bonus(cfg, "ai_software")
    assert experiment.category_bonus(cfg, "space") == 0.05          # barely tried: explore a bit
    assert experiment.category_bonus(cfg, "games") == 0.05          # never tried


def test_length_arm_sets_duration_and_words(tmp_path):
    from pipeline import experiment
    from pipeline.state import RunState
    from pipeline.stages import StageContext

    cfg = _cfg(tmp_path)
    state = RunState.create(tmp_path / "runs")
    ctx = StageContext(run_dir=state.run_dir, config=cfg, state=state)
    state.data["experiment"] = {"length": "short"}
    short = experiment.length_settings(ctx)
    assert short["duration_s"] == [30, 40] and short["target_words"][1] < cfg.get("content.target_words")[1]
    state.data["experiment"] = {"length": "standard"}
    assert experiment.length_settings(ctx)["duration_s"] == cfg.get("video.duration_s")


def test_report_names_best_and_worst():
    pb = {"arms": {"category": {"sports": {"n": 3, "mean": 0.9, "avg_views": 400},
                                "ai_software": {"n": 5, "mean": 0.1, "avg_views": 3}}},
          "guidance": {"summary": "Sports physics wins."}}
    text = learn.report(pb, [{"title": "Curving ball", "views_3d": 900, "age_days": 4}])
    assert "best sports" in text and "worst ai_software" in text and "Curving ball" in text


def test_new_option_gets_two_trials_not_every_video(tmp_path):
    from datetime import datetime, timezone

    cfg = _cfg(tmp_path)
    cfg.raw.setdefault("learning", {})["explore_rate"] = 0.0
    atomic_write_json(tmp_path / "playbook.json", {"arms": {"voice": {
        "hi-IN-SwaraNeural": {"n": 15, "mean": 0.7}, "hi-IN-MadhurNeural": {"n": 21, "mean": 0.6}}}})
    options = ["hi-IN-SwaraNeural", "hi-IN-MadhurNeural", "voxcpm:woman"]
    rng = random.Random(1)
    assert learn.choose_arm(cfg, "voice", options, rng) == "voxcpm:woman"        # brand new: try it
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    atomic_write_json(cfg.ledger_path, [{"ts": now, "features": {"voice": "voxcpm:woman"}},
                                        {"ts": "2026-01-01T00:00:00+00:00", "features": {"voice": "voxcpm:woman"}}])
    assert learn.choose_arm(cfg, "voice", options, rng) == "voxcpm:woman"        # 1 recent trial: one more
    entries = learn.Ledger(cfg.ledger_path).entries + [{"ts": now, "features": {"voice": "voxcpm:woman"}}]
    atomic_write_json(cfg.ledger_path, entries)
    assert learn.choose_arm(cfg, "voice", options, rng) == "hi-IN-SwaraNeural"   # 2 trials waiting: back to the best


def test_forced_arms_for_test_runs(monkeypatch):
    from pipeline import experiment

    monkeypatch.setenv("FORCE_ARMS", "ai_images=on, voice=voxcpm:woman,bad")
    assert experiment.forced_arms() == {"ai_images": "on", "voice": "voxcpm:woman"}
    monkeypatch.setenv("FORCE_ARMS", "")
    assert experiment.forced_arms() == {}


def test_faster_voice_gets_more_words(tmp_path, monkeypatch):
    from pipeline import experiment
    from pipeline.stages import StageContext
    from pipeline.state import RunState

    cfg = _cfg(tmp_path)
    cfg.raw["content"]["target_words"] = [140, 185]
    cfg.raw["video"]["duration_s"] = [45, 60]
    cfg.raw["video"]["voice_pace"] = {"voxcpm:man": 1.3}
    cfg.raw.setdefault("learning", {})["test_length"] = False
    ctx = StageContext(run_dir=tmp_path, config=cfg, state=RunState(tmp_path, {}))
    monkeypatch.setenv("FORCE_ARMS", "voice=voxcpm:man")
    cfg.raw["video"]["voice"] = ["hi-IN-SwaraNeural", "voxcpm:man"]
    assert experiment.length_settings(ctx)["target_words"] == [182, 240]
    ctx2 = StageContext(run_dir=tmp_path, config=cfg, state=RunState(tmp_path, {}))
    monkeypatch.setenv("FORCE_ARMS", "voice=hi-IN-SwaraNeural")
    assert experiment.length_settings(ctx2)["target_words"] == [140, 185]
