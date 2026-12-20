"""The phone reports' extras: the "needs attention" verdict and alert (attention.py), graphs sent
as ntfy attachments (notify.send_file), and the LLM judge that is written but not switched on
(judge.py)."""

import json
import os
import time

import pytest

from training.werewolf_rl import attention as at
from training.werewolf_rl import judge as jg
from training.werewolf_rl import notify as nt


@pytest.fixture(autouse=True)
def no_real_texts(monkeypatch, tmp_path):
    monkeypatch.setenv("NOTIFY_CONFIG", str(tmp_path / "no-notify.env"))


# ----------------------------------------------------------------------------
# stalled / crashing
# ----------------------------------------------------------------------------
def test_stalled_counts_from_the_last_step_with_a_startup_allowance():
    now = 100_000.0
    assert at.stalled(now, now - 20 * 60, job_start=now - 5 * 3600) is None             # stepped 20 min ago
    assert round(at.stalled(now, now - 31 * 60, job_start=now - 5 * 3600)) == 31
    # no step yet in this job (the last one is from the previous job): 30 min to load + 30 min
    assert at.stalled(now, now - 3 * 3600, job_start=now - 50 * 60) is None
    assert round(at.stalled(now, now - 3 * 3600, job_start=now - 61 * 60)) == 61
    assert at.stalled(now, None, job_start=now - 2 * 3600, reference_pending=True) is None  # SFT batch
    assert at.stalled(now, now - 5 * 3600, job_start=now - 6 * 3600, paused=True) is None
    # the SFT batch just finished: the clock starts there
    assert at.stalled(now, None, job_start=now - 4 * 3600, reference_done_t=now - 10 * 60) is None


def test_crash_restarts_in_an_hour_and_gave_up(tmp_path):
    run = str(tmp_path / "run")
    os.makedirs(os.path.join(run, "chain"))
    now = time.time()
    with open(os.path.join(run, "chain", "crashes.jsonl"), "w") as f:
        for dt, slot in ((3000, 0), (2000, 0), (100, 4)):
            f.write(json.dumps({"t": now - dt, "what": "train" if slot == 0 else "play", "slot": slot}) + "\n")
    with open(os.path.join(run, "chain", "notify.log"), "w") as f:
        f.write(json.dumps({"t": now - 60, "event": "gave_up", "message": "a play process crashed 3 times"}) + "\n")
    probs = at.check("hourly", run, now, [], None, None, now - 3600, paused=True)
    keys = {p["key"]: p["text"] for p in probs}
    assert keys["crashes"] == "crashing: 3 process crash-restarts in the last hour (train slot 0 x2, play slot 4)"
    assert keys["gave_up"].startswith("gave up 1x: a play process crashed 3 times")
    assert at.max_per_hour([0, 1000, 5000, 5100, 5200]) == 3


# ----------------------------------------------------------------------------
# games collapsed
# ----------------------------------------------------------------------------
def test_collapsed_games():
    ref = {"games": 64, "village_win_rate": 0.45, "by_role": {"Seer": {"s_vote": 0.3}}}   # Seer 65% right
    agg = {"games": 400, "village_win_rate": 0.10, "werewolf_win_rate": 0.90,
           "by_role": {"Seer": {"s_vote": -0.2}}}                                       # Seer 40% right
    reasons = at.collapsed(agg, ref)
    assert reasons[0] == "Werewolves won 90% of 400 games"
    assert "Village win rate 10% vs SFT 45%" in reasons
    assert any(r.startswith("Seer vote accuracy 40% vs SFT 65% (p=") for r in reasons)
    assert at.collapsed(dict(agg, games=20), ref) == []                                 # too few games
    ok = {"games": 400, "village_win_rate": 0.5, "werewolf_win_rate": 0.5, "by_role": {"Seer": {"s_vote": 0.25}}}
    assert at.collapsed(ok, ref) == []


# ----------------------------------------------------------------------------
# plateau
# ----------------------------------------------------------------------------
def _rows(now, hours=26, kl_slope=0.0):
    rows = []
    n = int(hours * 30)
    for i in range(n):
        wiggle = 0.01 if i % 2 else -0.01                      # same mean in every half: no change
        t = now - hours * 3600 + i * 120
        rows.append({"t": t, "games": 16, "village_win_rate": 0.5 + wiggle, "mean_round_reward_per_turn": 0.002,
                     "by_role": {r: {"r_round": 0.1 + wiggle, "s_vote": 0.2 + wiggle, "s_suspicion": 0.3 + wiggle}
                                 for r in ("Villager", "Seer", "Werewolf")},
                     "critic": {"loss": 0.04 + wiggle / 10},
                     "epochs": [{"ppo_loss": wiggle / 100, "conv_loss": 0.012 + wiggle / 100,
                                 "kl_text": 0.1 + kl_slope * i + wiggle / 100, "kl_speak": 0.02}]})
    return rows


def test_plateau_fires_only_when_every_line_is_flat():
    now = 1_000_000.0
    flat, checked = at.plateau(_rows(now), now)
    assert flat and checked == len(at.plateau_lines())
    assert at.plateau(_rows(now, kl_slope=0.0005), now)[0] is False      # KL still moving: learning goes on
    assert at.plateau(_rows(now, hours=20), now) == (False, 0)           # needs 24 h of training
    # a line that averages ~0 by design (PPO loss) has no level: only the significance test applies
    assert at.line_is_flat([0.001, -0.001] * 40, [-0.001, 0.001] * 40, has_level=False)
    assert not at.line_is_flat([1.0, 1.02] * 40, [1.2, 1.22] * 40)       # 20% higher: moved


# ----------------------------------------------------------------------------
# the separate alert: once when it appears, again only after it clears, at most once per 24 h
# ----------------------------------------------------------------------------
def test_attention_alert_once_then_again_only_after_clearing_and_24h(tmp_path):
    run = str(tmp_path / "run")
    sent = []
    send = lambda ev, msg, run_dir, force: sent.append((ev, msg, force)) or True  # noqa: E731
    p = [{"key": "plateau", "text": "plateau: flat"}]
    t = 1_000_000.0
    assert at.update(run, "hourly", t, p, "run6", send) == ["Werewolf RL run6 needs attention: plateau: flat"]
    assert at.update(run, "hourly", t + 3600, p, "run6", send) == []              # still active
    assert at.update(run, "hourly", t + 7200, [], "run6", send) == []             # cleared
    assert at.update(run, "hourly", t + 10800, p, "run6", send) == []             # back, but < 24 h
    at.update(run, "hourly", t + 14400, [], "run6", send)
    assert len(at.update(run, "hourly", t + 25 * 3600, p, "run6", send)) == 1     # back after 24 h
    assert [(e, f) for e, _, f in sent] == [("attention", True)] * 2
    # gave_up already sent its own alert: only the verdict shows it
    assert at.update(run, "hourly", t + 26 * 3600, [{"key": "gave_up", "text": "gave up"}], "run6", send) == []
    # the daily check doesn't clear what only the hourly check looks at
    at.update(run, "hourly", t + 27 * 3600, [{"key": "stalled", "text": "stalled"}], "run6", send)
    at.update(run, "daily", t + 27 * 3600 + 60, [], "run6", send)
    assert "stalled" in at.load_state(run)["active"]
    flagged = at.history(run, t - 1, t + 28 * 3600, "hourly")
    assert len(flagged["plateau"]) == 4 and flagged["stalled"] == [t + 27 * 3600]


def test_verdict_lines():
    assert at.verdict_lines([]) == ["OK"]
    lines = at.verdict_lines([{"key": "plateau", "text": "plateau: x"}], {"stalled": [0.0, 3600.0]})
    assert lines[0] == "NEEDS ATTENTION" and lines[1] == " ! plateau: x"
    assert lines[2].startswith(" ! flagged by the hourly checks: stalled 2x (")


# ----------------------------------------------------------------------------
# graphs as ntfy attachments
# ----------------------------------------------------------------------------
def test_send_file_puts_the_png_with_a_one_line_ascii_caption(tmp_path, monkeypatch):
    png = tmp_path / "g.png"
    png.write_bytes(b"\x89PNG" + b"0" * 1000)
    calls = []
    monkeypatch.setattr(nt, "_post", lambda url, fields, **kw: calls.append((url, kw)) or (200, "{}"))
    cfg = {"NOTIFY_PROVIDER": "ntfy", "NTFY_TOPIC": "topic-x"}
    ok, detail = nt.send_file(str(png), "run6 hourly\n12:00: rewards \u2713", cfg)
    assert ok and "file 1 KB" in detail
    url, kw = calls[0]
    assert url == "https://ntfy.sh/topic-x" and kw["method"] == "PUT" and kw["body"] == png.read_bytes()
    h = kw["headers"]
    assert h["Filename"] == "g.png" and h["Message"] == "run6 hourly 12:00: rewards ?" and h["Priority"] == "low"
    big = tmp_path / "big.png"
    big.write_bytes(b"0" * (nt.NTFY_MAX_FILE_BYTES + 1))
    assert nt.send_file(str(big), "x", cfg)[0] is False and len(calls) == 1      # over ntfy.sh's 2 MB: not sent
    assert nt.send_file(str(png), "x", {"NOTIFY_PROVIDER": "gateway", "NOTIFY_PHONE": "1"})[0] is False


def test_notify_file_logs_and_sends_nothing_without_a_config(tmp_path, monkeypatch):
    png = tmp_path / "g.png"
    png.write_bytes(b"x")
    assert nt.notify_file("graph", str(png), "c", str(tmp_path)) is False            # no notify.env: nothing
    monkeypatch.setattr(nt, "send_file", lambda *a, **k: (True, "ok"))
    run = tmp_path / "run"
    assert nt.notify_file("graph", str(png), "cap", str(run), cfg={"NOTIFY_PROVIDER": "ntfy", "NTFY_TOPIC": "t"})
    rec = json.loads((run / "chain" / "notify.log").read_text())
    assert rec["event"] == "graph" and rec["file"] == str(png) and rec["ok"]


# ----------------------------------------------------------------------------
# LLM judge (written, not switched on)
# ----------------------------------------------------------------------------
GAME = {"names": ["Ann", "Bo", "Cy"], "roles": ["Villager", "Werewolf", "Seer"], "winner": "Village",
        "phases": [{"phase": "night", "night": 1, "killed": "Ann"},
                   {"phase": "day", "day": 1, "discussion": [{"speaker": "Cy", "text": "Bo  is a\nwolf."},
                                                             {"speaker": "Bo", "text": ""}],
                    "votes": [{"voter": "Cy", "target": "Bo"}], "voted_out": "Bo", "voted_out_role": "Werewolf"}]}


def test_judge_renders_a_game_and_scores_by_group(tmp_path, monkeypatch):
    text = jg.render_game(GAME)
    assert "Ann (Villager), Bo (Werewolf), Cy (Seer)" in text and "Night 1: the Werewolves killed Ann." in text
    assert "  Cy: Bo is a wolf." in text and "  Bo:" not in text and "Voted out: Bo (Werewolf)." in text
    groups = jg.axes()
    assert len(groups["turn-taking"]) == 5 and "werewolf_deception" in groups["strategy"]
    assert "everyone_heard" in groups["fairness"] and "werewolf_deception" in jg.system_prompt()
    run = tmp_path / "run"
    (run / "samples").mkdir(parents=True)
    now = time.time()
    for i in range(6):
        p = run / "samples" / f"step_{i:06d}.json"
        p.write_text(json.dumps(GAME))
        os.utime(p, (now - 600 + i, now - 600 + i))
    picked = jg.period_games(str(run), now - 3600, now, k=3)
    assert [os.path.basename(p) for p in picked] == ["step_000000.json", "step_000002.json", "step_000005.json"] or \
        [os.path.basename(p) for p in picked] == ["step_000000.json", "step_000003.json", "step_000005.json"]
    score = {a: (2 if g == "turn-taking" else 1 if g == "strategy" else 3) for g, names in groups.items() for a in names}
    calls = []
    monkeypatch.setattr(jg, "judge_game", lambda client, model, game: calls.append(1) or dict(score, notes=""))
    sj = jg._search_judge()
    monkeypatch.setattr(sj, "make_client", lambda url: object())
    line = jg.report_line(str(run), now - 3600, now)
    assert line == "LLM judge (4 games, 0-3) [SFT]: turn-taking 2.0, strategy 1.0, fairness 3.0"
    jg.report_line(str(run), now - 3600, now)
    assert len(calls) == 4                                                  # cached: each game judged once
