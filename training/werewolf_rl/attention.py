"""Does the training need our attention? The verdict at the top of every phone report.

Three kinds of problem (limits chosen 2026-12-20):

* **Stalled / crashing**
  * no training step for ``STALL_MINUTES`` while the job runs. This isn't counted during the SFT
    reference batch, while paused or stopped, or in the job's first ``STARTUP_MINUTES`` (loading
    models);
  * ``CRASHES_PER_HOUR`` or more trainer/player crash-restarts within an hour
    (``RUN/chain/crashes.jsonl``, written by chain.sh);
  * a ``gave_up`` alert in the period (``RUN/chain/notify.log``).
* **Games collapsed** (needs ``COLLAPSE_MIN_GAMES`` games in the period)
  * one team wins ``ONE_TEAM_WINS`` or more of the games;
  * the Village win rate is ``VS_SFT_WIN_POINTS`` or more from the SFT reference;
  * a role's vote accuracy is ``VOTE_DROP_POINTS`` or more below SFT, and significantly so
    (p < ``VOTE_P``).
* **Plateau** (needs 2 x ``PLATEAU_HOURS`` of training)
  * the last 12 h are compared with the 12 h before, for every reward, win-rate/vote and loss
    line. A line counts as flat when it shows no significant change (p > ``PLATEAU_P``) *and*
    changed by less than ``PLATEAU_CHANGE`` of its level;
  * the PPO loss averages ~0 by design, so it has no level and only the significance test
    applies;
  * the alert fires only when **every** line is flat.

Each report shows the verdict (OK / NEEDS ATTENTION and the reasons). On top of that, a separate
high-priority ntfy alert goes out when a problem first appears. It goes out again only after the
problem has cleared and come back, and at most once per ``REALERT_HOURS`` per problem. A
``gave_up`` already sent its own alert, so it only shows in the verdict. The state is kept in
``reports/attention_state.json``; its history lets the daily report list what the hourly checks
flagged during the day.
"""

from __future__ import annotations

import json
import math
import os
import time

STALL_MINUTES = 30
STARTUP_MINUTES = 30
CRASHES_PER_HOUR = 3
COLLAPSE_MIN_GAMES = 32
ONE_TEAM_WINS = 0.85
VS_SFT_WIN_POINTS = 0.30
VOTE_DROP_POINTS = 0.15
VOTE_P = 0.05
PLATEAU_HOURS = 12
PLATEAU_P = 0.05
PLATEAU_CHANGE = 0.05
PLATEAU_MIN_STEPS = 30
REALERT_HOURS = 24
HISTORY_DAYS = 8
ROLES = ("Villager", "Seer", "Werewolf")


def _jsonl(path):
    out = []
    try:
        with open(path) as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    except OSError:
        pass
    return out


def _vote_acc(s_vote):
    return None if s_vote is None else (s_vote + 1) / 2


def _two_prop_p(p1, n1, p2, n2):
    if p1 is None or p2 is None or not n1 or not n2:
        return None
    p = (p1 * n1 + p2 * n2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0
    return math.erfc(abs(p1 - p2) / se / math.sqrt(2))


# ----------------------------------------------------------------------------
# Stalled / crashing
# ----------------------------------------------------------------------------
def crash_records(run_dir, t0, t1):
    return [r for r in _jsonl(os.path.join(run_dir, "chain", "crashes.jsonl")) if t0 < r.get("t", 0) <= t1]


def gave_up_records(run_dir, t0, t1):
    return [r for r in _jsonl(os.path.join(run_dir, "chain", "notify.log"))
            if r.get("event") == "gave_up" and t0 < r.get("t", 0) <= t1]


def max_per_hour(times):
    """The most events inside any 1-hour window."""
    times = sorted(times)
    best, j = 0, 0
    for i, t in enumerate(times):
        while times[j] < t - 3600:
            j += 1
        best = max(best, i - j + 1)
    return best


def stalled(now, last_step_t, job_start=None, reference_done_t=None, reference_pending=False, paused=False):
    """Minutes without a training step, if that counts as stalled (else ``None``)."""
    if paused or reference_pending:
        return None
    events = [t for t in (last_step_t, reference_done_t, job_start) if t is not None]
    if not events:
        return None
    latest = max(events)
    allowed = STALL_MINUTES * 60
    if job_start is not None and latest == job_start:   # no step yet in this job: it is loading models
        allowed += STARTUP_MINUTES * 60
    return (now - latest) / 60 if now - latest > allowed else None


def _crash_text(recs):
    by = {}
    for r in recs:
        key = f"{r.get('what', '?')} slot {r.get('slot', '?')}"
        by[key] = by.get(key, 0) + 1
    return ", ".join(f"{k} x{n}" if n > 1 else k for k, n in sorted(by.items(), key=lambda kv: -kv[1]))


# ----------------------------------------------------------------------------
# Games collapsed
# ----------------------------------------------------------------------------
def collapsed(agg, ref):
    """Reasons the games look collapsed in the period's aggregate (``run_report.aggregate``)."""
    if not agg or (agg.get("games") or 0) < COLLAPSE_MIN_GAMES:
        return []
    n = agg["games"]
    out = []
    village = agg.get("village_win_rate")
    wolves = agg.get("werewolf_win_rate")
    if wolves is None and village is not None:
        wolves = 1 - village
    for team, rate in (("Village", village), ("Werewolves", wolves)):
        if rate is not None and rate >= ONE_TEAM_WINS:
            out.append(f"{team} won {100 * rate:.0f}% of {n} games")
    if ref and village is not None and ref.get("village_win_rate") is not None:
        gap = village - ref["village_win_rate"]
        if abs(gap) >= VS_SFT_WIN_POINTS:
            out.append(f"Village win rate {100 * village:.0f}% vs SFT {100 * ref['village_win_rate']:.0f}%")
    rr = (ref or {}).get("by_role") or {}
    for role in ROLES:
        cur = _vote_acc(((agg.get("by_role") or {}).get(role) or {}).get("s_vote"))
        sft = _vote_acc((rr.get(role) or {}).get("s_vote"))
        if cur is None or sft is None or cur > sft - VOTE_DROP_POINTS:
            continue
        p = _two_prop_p(cur, n, sft, ref.get("games") or 0)
        if p is not None and p < VOTE_P:
            out.append(f"{role} vote accuracy {100 * cur:.0f}% vs SFT {100 * sft:.0f}% (p={p:.2g})")
    return out


# ----------------------------------------------------------------------------
# Plateau
# ----------------------------------------------------------------------------
def _ep(r, key):
    eps = r.get("epochs") or []
    return eps[-1].get(key) if eps and not r.get("critic_warmup") else None


def plateau_lines():
    """``(name, value_fn, has_level)`` for every line the plateau check watches."""
    lines = [("Village win rate", lambda r: r.get("village_win_rate"), True),
             ("round reward per turn", lambda r: r.get("mean_round_reward_per_turn"), True)]
    for role in ROLES:
        for key, label in (("r_round", "round reward"), ("s_vote", "vote accuracy"), ("s_suspicion", "suspicion")):
            lines.append((f"{role} {label}",
                          lambda r, ro=role, k=key: ((r.get("by_role") or {}).get(ro) or {}).get(k), True))
    lines += [("PPO loss", lambda r: _ep(r, "ppo_loss"), False),
              ("conversation loss", lambda r: _ep(r, "conv_loss"), True),
              ("critic loss", lambda r: (r.get("critic") or {}).get("loss"), True),
              ("KL to SFT (text)", lambda r: _ep(r, "kl_text"), True),
              ("KL to SFT (speak)", lambda r: _ep(r, "kl_speak"), True)]
    return lines


def _mean_var(xs):
    m = sum(xs) / len(xs)
    return m, (sum((x - m) ** 2 for x in xs) / (len(xs) - 1) if len(xs) > 1 else 0.0)


def line_is_flat(prev, recent, has_level=True):
    """No significant change (p > PLATEAU_P) and, for a line with a level, change < PLATEAU_CHANGE of it."""
    m1, v1 = _mean_var(prev)
    m2, v2 = _mean_var(recent)
    se = math.sqrt(v1 / len(prev) + v2 / len(recent))
    diff = m2 - m1
    p = 1.0 if se == 0 and diff == 0 else (0.0 if se == 0 else math.erfc(abs(diff) / se / math.sqrt(2)))
    if p <= PLATEAU_P:
        return False
    level = max(abs(m1), abs(m2))
    sd = math.sqrt((v1 + v2) / 2)
    if has_level and level > sd / 2:
        return abs(diff) < PLATEAU_CHANGE * level
    return True


def plateau(rows, now):
    """``(flat, checked)``: every watched line flat over the last 12 h vs the 12 h before."""
    span = PLATEAU_HOURS * 3600
    if not rows or rows[0]["t"] > now - 2 * span:
        return False, 0
    prev_rows = [r for r in rows if now - 2 * span < r["t"] <= now - span]
    recent_rows = [r for r in rows if now - span < r["t"] <= now]
    checked = 0
    for _, fn, has_level in plateau_lines():
        a = [v for v in map(fn, prev_rows) if v is not None]
        b = [v for v in map(fn, recent_rows) if v is not None]
        if len(a) < PLATEAU_MIN_STEPS or len(b) < PLATEAU_MIN_STEPS:
            continue
        checked += 1
        if not line_is_flat(a, b, has_level):
            return False, checked
    return checked >= 3, checked


# ----------------------------------------------------------------------------
# The verdict
# ----------------------------------------------------------------------------
def check(kind, run_dir, now, rows, agg, ref, t0, job_start=None, reference_pending=False,
          reference_done_t=None, paused=False):
    """Problems now: ``[{"key", "text"}]``. ``kind`` is ``hourly`` (in the job) or ``daily``."""
    out = []
    if kind == "hourly":
        mins = stalled(now, rows[-1]["t"] if rows else None, job_start, reference_done_t, reference_pending, paused)
        if mins is not None:
            out.append({"key": "stalled", "text": f"stalled: no training step for {mins:.0f} min"})
        recs = crash_records(run_dir, now - 3600, now)
        if len(recs) >= CRASHES_PER_HOUR:
            out.append({"key": "crashes",
                        "text": f"crashing: {len(recs)} process crash-restarts in the last hour ({_crash_text(recs)})"})
    else:
        recs = crash_records(run_dir, t0, now)
        worst = max_per_hour([r["t"] for r in recs])
        if worst >= CRASHES_PER_HOUR:
            out.append({"key": "crashes", "text": f"crashing: {len(recs)} process crash-restarts in the period, "
                                                  f"up to {worst} within an hour ({_crash_text(recs)})"})
    gave = gave_up_records(run_dir, t0, now)
    if gave:
        msg = " ".join(str(gave[-1].get("message", "")).split())
        out.append({"key": "gave_up", "text": f"gave up {len(gave)}x: {msg[:110]}"})
    reasons = collapsed(agg, ref)
    if reasons:
        out.append({"key": "collapsed", "text": "games collapsed: " + "; ".join(reasons)})
    flat, checked = plateau(rows, now)
    if flat:
        out.append({"key": "plateau", "text": f"plateau: none of the {checked} reward, win-rate/vote and loss "
                                              f"lines changed in the last {PLATEAU_HOURS} h vs the "
                                              f"{PLATEAU_HOURS} h before"})
    return out


CHECKED = {"hourly": ("stalled", "crashes", "gave_up", "collapsed", "plateau"),
           "daily": ("crashes", "gave_up", "collapsed", "plateau")}


def _state_path(run_dir):
    return os.path.join(run_dir, "reports", "attention_state.json")


def load_state(run_dir):
    try:
        with open(_state_path(run_dir)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def history(run_dir, t0, t1, kind="hourly"):
    """Problems the ``kind`` checks flagged in (t0, t1]: ``{key: [t, ...]}``."""
    out = {}
    for h in load_state(run_dir).get("history", []):
        if h.get("kind") == kind and t0 < h.get("t", 0) <= t1:
            out.setdefault(h["key"], []).append(h["t"])
    return out


def update(run_dir, kind, now, problems, run_name, send=None):
    """Record ``problems`` and send the separate alert for each one that just appeared.

    Returns the alert texts sent (or that would be sent, with ``send=None``)."""
    from . import continuous as cont

    state = load_state(run_dir)
    active = state.get("active", {})
    last = state.get("last_alert", {})
    hist = [h for h in state.get("history", []) if h.get("t", 0) > now - HISTORY_DAYS * 86400]
    keys = {p["key"] for p in problems}
    alerts = []
    for p in problems:
        hist.append({"t": now, "kind": kind, "key": p["key"], "text": p["text"]})
        if p["key"] in active:
            continue
        active[p["key"]] = now
        if p["key"] == "gave_up" or now - last.get(p["key"], -1e18) < REALERT_HOURS * 3600:
            continue
        text = f"Werewolf RL {run_name} needs attention: {p['text']}"
        ok = True
        if send is not None:
            ok = bool(send("attention", text, run_dir, force=True))
        if ok:
            last[p["key"]] = now
        alerts.append(text)
    for key in CHECKED.get(kind, ()):
        if key not in keys:
            active.pop(key, None)
    os.makedirs(os.path.dirname(_state_path(run_dir)), exist_ok=True)
    cont.atomic_write_json(_state_path(run_dir), {"active": active, "last_alert": last, "history": hist,
                                                  "t": now})
    return alerts


def verdict_lines(problems, flagged=None, now=None):
    """``["OK"]`` or ``["NEEDS ATTENTION", " ! reason", ...]`` (+ what the hourly checks flagged)."""
    lines = []
    for p in problems:
        lines.append(f" ! {p['text']}")
    for key, times in sorted((flagged or {}).items()):
        if any(p["key"] == key for p in problems):
            continue
        when = ", ".join(time.strftime("%m-%d %H:%M", time.localtime(t)) for t in times[:4])
        more = f" +{len(times) - 4}" if len(times) > 4 else ""
        lines.append(f" ! flagged by the hourly checks: {key} {len(times)}x ({when}{more})")
    return (["NEEDS ATTENTION"] + lines) if lines else ["OK"]
