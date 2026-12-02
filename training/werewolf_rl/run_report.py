"""Training reports for an always-on Werewolf RL run: the hourly detail block and the daily report.

    python -m training.werewolf_rl.report daily --run_dir RUN [--send] [--if_due] [--hours H]

Everything comes from what the run already writes:

* ``learner/metrics.jsonl``: one line per training step (games, per-role results, language and
  turn-taking metrics, losses, KL, critic fit); ``timing/learner_step.jsonl`` dates each step.
* ``reference/sft/*.pt``: the SFT reference batch (player.py ``--sft_reference_games``): games
  played by the untouched baseline before training, scored once with the same functions the
  trainer uses (``core.batch_language_summary`` / ``batch_role_summary``) and cached in
  ``reference/sft_summary.json``.
* ``samples/step_*.json``: decoded transcripts the leader keeps every 5 steps (most common
  utterances).
* Slurm accounting (``sacct``) and ``keeper/keeper.log`` for GPU use in the daily report.

The daily report is three ntfy messages (games vs SFT, conversation quality, training health),
also saved as ``reports/daily_<date>.md``. ``reports/daily_state.json`` remembers when the last
one went out; each report covers the time since then.
"""

from __future__ import annotations

import glob
import json
import math
import os
import re
import shlex
import subprocess
import time
from collections import Counter

from . import continuous as cont

LANG_KEYS = ("overlap_rate", "interruption_rate", "silence_fraction", "mean_utterance_words",
             "short_utterance_share", "filler_share", "distinct_2", "self_repetition", "speaking_gini",
             "name_mention_rate")
LANG_LABEL = {"overlap_rate": "overlap", "interruption_rate": "interrupt", "silence_fraction": "silence",
              "mean_utterance_words": "words/utt", "short_utterance_share": "short utts",
              "filler_share": "filler", "distinct_2": "distinct-2", "self_repetition": "self-rep",
              "speaking_gini": "talk gini", "name_mention_rate": "name mentions"}
EPOCH_KEYS = ("ppo_loss", "conv_loss", "kl_text", "kl_speak", "kl_ref", "approx_kl_old", "ppo_clip_frac",
              "grad_norm", "activity_grad_norm", "filler", "invalid_vocab", "self_rep", "echo", "floor_penalty")
ROLES = ("Villager", "Seer", "Werewolf")
MAX_CHARS = 3900  # ntfy turns longer messages into attachments


# ----------------------------------------------------------------------------
# Reading the run
# ----------------------------------------------------------------------------
def _jsonl(path):
    out = []
    try:
        with open(path) as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    except FileNotFoundError:
        pass
    return out


def dated_steps(run_dir):
    """metrics.jsonl rows with ``t`` (when the step finished) added from timing/learner_step.jsonl."""
    paths = cont.run_paths(run_dir)
    rows = _jsonl(os.path.join(paths["learner"], "metrics.jsonl"))
    t_of = {}
    for r in _jsonl(os.path.join(paths["timing"], "learner_step.jsonl")):
        if "step" in r:
            t_of[r["step"]] = r["t"]
    for r in rows:
        r["t"] = t_of.get(r.get("step"))
    return [r for r in rows if r["t"] is not None]


def _wmean(pairs):
    pairs = [(v, w) for v, w in pairs if v is not None and w]
    tot = sum(w for _, w in pairs)
    return sum(v * w for v, w in pairs) / tot if tot else None


def aggregate(rows):
    """Game-weighted means over training steps: results, per-role, language, losses."""
    if not rows:
        return None
    policy = [r for r in rows if not r.get("critic_warmup")]
    g = lambda r: r.get("games", 1)  # noqa: E731
    out = {"steps": len(rows), "warmup_steps": len(rows) - len(policy), "games": sum(g(r) for r in rows),
           "first_step": rows[0]["step"], "last_step": rows[-1]["step"],
           "v_from": rows[0].get("policy_version"), "v_to": rows[-1].get("policy_version"),
           "t_from": rows[0]["t"], "t_to": rows[-1]["t"],
           "village_win_rate": _wmean((r.get("village_win_rate"), g(r)) for r in rows),
           "mean_days": _wmean((r.get("mean_days"), g(r)) for r in rows),
           "speak_rate": _wmean((r.get("mean_speak_rate"), g(r)) for r in rows),
           "step_minutes": _wmean((r.get("step_seconds", 0) / 60, 1) for r in rows),
           "logp_mismatch_max": max((r.get("logp_mismatch_max") or 0) for r in rows),
           "reassigned_tasks": sum(r.get("reassigned_tasks", 0) for r in rows)}
    out["by_role"] = {}
    for role in ROLES:
        cells = [(r.get("by_role") or {}).get(role) or {} for r in rows]
        if not any(cells):
            continue
        out["by_role"][role] = {k: _wmean((c.get(k), g(r)) for c, r in zip(cells, rows))
                                for k in ("win_rate", "s_vote", "s_suspicion", "s_win", "ev_round", "ev_game")}
    out["language"] = {k: _wmean(((r.get("language") or {}).get(k), g(r)) for r in rows) for k in LANG_KEYS}
    last = [(r.get("epochs") or [{}])[-1] for r in policy]
    out["epoch"] = {k: _wmean((e.get(k), 1) for e in last) for k in EPOCH_KEYS}
    bands = {}
    for e in last:
        for k, v in (e.get("bands") or {}).items():
            bands.setdefault(k, []).append(v)
    out["bands"] = {k: sum(v) / len(v) for k, v in bands.items()}
    out["critic_loss"] = _wmean(((r.get("critic") or {}).get("loss"), 1) for r in rows)
    return out


def window(run_dir, t0, t1, rows=None):
    rows = dated_steps(run_dir) if rows is None else rows
    return [r for r in rows if t0 < r["t"] <= t1]


# ----------------------------------------------------------------------------
# The SFT reference batch
# ----------------------------------------------------------------------------
def _launch_env(run_dir):
    env = {}
    try:
        with open(os.path.join(run_dir, "launch.env")) as f:
            for line in f:
                m = re.match(r"export (\w+)=(.*)$", line.strip())
                if m:
                    v = shlex.split(m.group(2))
                    env[m.group(1)] = v[0] if v else ""
    except FileNotFoundError:
        pass
    return env


def reference_target(run_dir):
    m = re.search(r"--sft_reference_games[ =](\d+)", _launch_env(run_dir).get("PLAYER_ARGS", ""))
    return int(m.group(1)) if m else 0


def _reward_cfg(run_dir):
    import argparse

    from .core import add_rl_args
    from .rewards import RewardConfig

    p = argparse.ArgumentParser(add_help=False)
    add_rl_args(p)
    args, _ = p.parse_known_args(shlex.split(_launch_env(run_dir).get("TRAINER_ARGS", "")))
    return RewardConfig(**{k: getattr(args, k) for k in vars(RewardConfig()) if hasattr(args, k)})


def reference_summary(run_dir, refresh=True):
    """Scores of the SFT reference batch (cached; recomputed when more reference games exist)."""
    path = os.path.join(run_dir, "reference", "sft_summary.json")
    files = cont.reference_games(run_dir)
    try:
        with open(path) as f:
            cached = json.load(f)
    except (FileNotFoundError, ValueError):
        cached = None
    if not files or (cached and cached.get("count") == len(files)) or not refresh:
        return cached
    import torch

    from .core import batch_language_summary, batch_role_summary

    results = []
    for p in files:
        try:
            results.append(cont.nfs_retry(torch.load, p, map_location="cpu", weights_only=False))
        except Exception:  # noqa: BLE001 - a half-written file: skip it this time
            pass
    if not results:
        return cached
    tok = None
    env = _launch_env(run_dir)
    model = env.get("MODEL_PATH")
    if model:
        try:
            from transformers import AutoTokenizer

            try:
                with open(os.path.join(run_dir, "launch.json")) as f:
                    repo = json.load(f).get("repo") or "."
            except (FileNotFoundError, ValueError):
                repo = "."
            tok = AutoTokenizer.from_pretrained(model if os.path.isabs(model) else os.path.join(repo, model))
        except Exception:  # noqa: BLE001 - without a tokenizer the word-level metrics are skipped
            tok = None
    lang = batch_language_summary(results, tok)
    roles = batch_role_summary(results, _reward_cfg(run_dir))
    n = len(results)
    summary = {"count": len(files), "games": n, "t": time.time(),
               "village_win_rate": sum(r.get("winner") == "Village" for r in results) / n,
               "mean_days": sum(r.get("days_played", 0) for r in results) / n,
               "language": {k: lang.get(k) for k in LANG_KEYS}, "by_role": roles}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cont.atomic_write_json(path, summary)
    return summary


# ----------------------------------------------------------------------------
# Formatting helpers
# ----------------------------------------------------------------------------
def human_bands():
    from .core import HUMAN_K2_BANDS

    return HUMAN_K2_BANDS


def band_text(key):
    lo, hi = human_bands().get(key, (None, None))
    if lo is not None and hi is not None:
        return f"{lo:g}-{hi:g}"
    if hi is not None:
        return f"<={hi:g}"
    if lo is not None:
        return f">={lo:g}"
    return ""


def out_of_band(key, v):
    lo, hi = human_bands().get(key, (None, None))
    return v is not None and ((lo is not None and v < lo) or (hi is not None and v > hi))


def num(v, nd=2):
    if v is None:
        return "-"
    if isinstance(v, float) and abs(v) >= 100:
        return f"{v:.0f}"
    return f"{v:.{nd}f}"


def pct(v):
    return "-" if v is None else f"{100 * v:.0f}%"


def vote_acc(s_vote):
    """Share of ballots on the other team, from the mean S_vote (+1 right team, -1 own team)."""
    return None if s_vote is None else (s_vote + 1) / 2


def two_prop_p(p1, n1, p2, n2):
    if p1 is None or p2 is None or not n1 or not n2:
        return None
    p = (p1 * n1 + p2 * n2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0
    z = abs(p1 - p2) / se
    return math.erfc(z / math.sqrt(2))


def _trend(a, b, nd=2, as_pct=False):
    f = pct if as_pct else (lambda v: num(v, nd))
    if a is None or b is None:
        return f(b if b is not None else a)
    return f"{f(a)}->{f(b)}"


# ----------------------------------------------------------------------------
# Hourly detail block (appended to the hourly ntfy report)
# ----------------------------------------------------------------------------
def hourly_block(run_dir, now, rows=None):
    rows = dated_steps(run_dir) if rows is None else rows
    cur = aggregate(window(run_dir, now - 3600, now, rows))
    prev = aggregate(window(run_dir, now - 7200, now - 3600, rows))
    ref = reference_summary(run_dir)
    target = reference_target(run_dir)
    out = []
    if target:
        have = len(cont.reference_games(run_dir))
        if have < target:
            out.append(f"SFT reference batch: {have}/{target} games played (training starts after it)")
    if not cur:
        out.append("Training: no step in the last hour")
        return out
    e, pe = cur["epoch"], (prev or {}).get("epoch", {})
    vers = f" v{cur['v_from']}->v{cur['v_to']}" if cur["v_from"] is not None and cur["v_to"] is not None else ""
    line = (f"Training (last h): {cur['steps']} step{'' if cur['steps'] == 1 else 's'}{vers}, "
            f"{num(cur['step_minutes'], 1)} min/step")
    if cur["warmup_steps"]:
        line += f" ({cur['warmup_steps']} critic warm-up)"
    out.append(line)
    out.append(f" KL text {_trend(pe.get('kl_text'), e.get('kl_text'), 3)} speak {num(e.get('kl_speak'), 3)}; "
               f"PPO {num(e.get('ppo_loss'), 3)} conv {num(e.get('conv_loss'), 3)}; clip {pct(e.get('ppo_clip_frac'))}; "
               f"grad {num(e.get('grad_norm'))}; critic {num(cur.get('critic_loss'), 3)}")
    ev = " ".join(f"{r[0]} {num(v.get('ev_round'))}/{num(v.get('ev_game'))}"
                  for r, v in cur["by_role"].items() if v.get("ev_round") is not None)
    if ev:
        out.append(f" critic EV round/game: {ev}")
    br = cur["by_role"]
    rr = (ref or {}).get("by_role", {})
    line = f"Games (last h): {cur['games']} trained on; Village win {_trend((prev or {}).get('village_win_rate'), cur['village_win_rate'], as_pct=True)}"
    if ref:
        line += f" [SFT {pct(ref['village_win_rate'])}]"
    line += f"; {num(cur['mean_days'], 1)} days"
    out.append(line)
    bits = []
    for role, lbl in (("Villager", "Vill->wolf"), ("Seer", "Seer->wolf"), ("Werewolf", "Wolf->not partner")):
        if role in br:
            b = f"{lbl} {pct(vote_acc(br[role].get('s_vote')))}"
            if role in rr:
                b += f" [SFT {pct(vote_acc(rr[role].get('s_vote')))}]"
            bits.append(b)
    if bits:
        out.append(" votes: " + "; ".join(bits))
    lang, rl = cur["language"], (ref or {}).get("language", {})
    bits, oob = [], []
    for k in LANG_KEYS:
        v = lang.get(k)
        if v is None:
            continue
        b = f"{LANG_LABEL[k]} {num(v, 1 if k == 'mean_utterance_words' else 2)}"
        extra = [x for x in ((f"SFT {num(rl.get(k), 1 if k == 'mean_utterance_words' else 2)}" if rl.get(k) is not None else ""),
                             (f"h {band_text(k)}" if band_text(k) else "")) if x]
        if extra:
            b += f" [{' | '.join(extra)}]"
        bits.append(b)
        if out_of_band(k, v):
            oob.append(LANG_LABEL[k])
    if bits:
        out.append("Talk (last h) [SFT | human]: " + "; ".join(bits))
    if oob:
        out.append(" outside the human band: " + ", ".join(oob))
    return out


# ----------------------------------------------------------------------------
# Daily report
# ----------------------------------------------------------------------------
def _state_path(run_dir):
    return os.path.join(run_dir, "reports", "daily_state.json")


def load_state(run_dir):
    try:
        with open(_state_path(run_dir)) as f:
            return json.load(f)
    except (FileNotFoundError, ValueError):
        return {}


def due(run_dir, now, rows=None, hours=25.0):
    """A daily report is overdue: more than ``hours`` since the last one (or since training began)."""
    rows = dated_steps(run_dir) if rows is None else rows
    if not rows:
        return False
    since = load_state(run_dir).get("last_t") or rows[0]["t"]
    return now - since >= hours * 3600


def _halves(run_dir, t0, t1, rows):
    mid = (t0 + t1) / 2
    return aggregate(window(run_dir, t0, mid, rows)), aggregate(window(run_dir, mid, t1, rows))


def _gpu_use(run_name, t0, t1):
    """GPU-hours of the run's jobs inside [t0, t1] per partition and job kind (sacct)."""
    start = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t0 - 86400))
    try:
        out = subprocess.run(["sacct", "-X", "-n", "-P", "-S", start, "-o",
                              "JobID,JobName,Partition,AllocTRES,State,Start,End"],
                             capture_output=True, text=True, timeout=60, check=False).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    use, states = {}, Counter()
    for line in out.splitlines():
        parts = line.split("|")
        if len(parts) != 7 or not parts[1].startswith(f"wwc-{run_name}-"):
            continue
        _, name, part, tres, state, s, e = parts
        m = re.search(r"gres/gpu(?::[\w-]+)?=(\d+)", tres)
        if not m or s in ("None", "Unknown"):
            continue
        st = time.mktime(time.strptime(s, "%Y-%m-%dT%H:%M:%S"))
        en = t1 if e in ("None", "Unknown") else time.mktime(time.strptime(e, "%Y-%m-%dT%H:%M:%S"))
        hours = max(0.0, min(en, t1) - max(st, t0)) / 3600
        if hours <= 0:
            continue
        role = name[len(f"wwc-{run_name}-"):]
        key = f"{'spare' if role.startswith('gap') else role} {part}"
        use[key] = use.get(key, 0.0) + int(m.group(1)) * hours
        states[state.split()[0]] += 1
    return {"gpu_hours": use, "states": dict(states)}


def _top_utterances(run_dir, t0, t1, k=5):
    texts, total = Counter(), 0
    for p in glob.glob(os.path.join(run_dir, "samples", "step_*.json")):
        try:
            if not (t0 < os.path.getmtime(p) <= t1):
                continue
            with open(p) as f:
                g = json.load(f)
        except (OSError, ValueError):
            continue
        for ph in g.get("phases", []):
            for d in ph.get("discussion", []) if ph.get("phase") == "day" else []:
                t = " ".join(d.get("text", "").lower().split())
                if t:
                    texts[t] += 1
                    total += 1
    return [(t, c / total) for t, c in texts.most_common(k)] if total else []


def daily_messages(run_dir, now=None, hours=None):
    """The three daily messages (title, body) for the time since the last daily report."""
    now = time.time() if now is None else now
    rows = dated_steps(run_dir)
    state = load_state(run_dir)
    t0 = now - hours * 3600 if hours else (state.get("last_t") or (rows[0]["t"] - 1 if rows else now - 86400))
    cur = aggregate(window(run_dir, t0, now, rows))
    a, b = _halves(run_dir, t0, now, rows)
    ref = reference_summary(run_dir)
    run = os.path.basename(os.path.normpath(run_dir))
    span = f"{time.strftime('%m-%d %H:%M', time.localtime(t0))} to {time.strftime('%m-%d %H:%M', time.localtime(now))}"
    if not cur:
        return [(f"Werewolf RL {run} daily report", f"{span}: no training step in this period.")]
    rr = (ref or {}).get("by_role", {})
    a, b = a or {}, b or {}
    # 1. games vs SFT
    g = [f"{span} ({(now - t0) / 3600:.1f} h): {cur['steps']} steps (v{cur['v_from']}->v{cur['v_to']}), "
         f"{cur['games']} games trained on. First half -> second half of the period; [SFT reference]."]
    if ref:
        g.append(f"SFT reference: {ref['games']} games by the untouched baseline before training.")
    else:
        g.append("SFT reference: not available yet.")
    vw = cur["village_win_rate"]
    line = f"Village win: {pct(vw)} ({_trend(a.get('village_win_rate'), b.get('village_win_rate'), as_pct=True)})"
    if ref:
        p = two_prop_p(vw, cur["games"], ref["village_win_rate"], ref["games"])
        line += f" [SFT {pct(ref['village_win_rate'])}{'' if p is None else f', p={p:.2g}'}]"
    g.append(line)
    g.append(f"Days per game: {num(cur['mean_days'], 2)} ({_trend(a.get('mean_days'), b.get('mean_days'))})"
             + (f" [SFT {num(ref['mean_days'], 2)}]" if ref else ""))
    for role in ROLES:
        x = cur["by_role"].get(role)
        if not x:
            continue
        xa, xb = (a.get("by_role") or {}).get(role, {}), (b.get("by_role") or {}).get(role, {})
        what = "votes on the other team" if role != "Werewolf" else "votes not on a partner"
        line = (f"{role}: win {pct(x.get('win_rate'))}; {what} {pct(vote_acc(x.get('s_vote')))} "
                f"({_trend(vote_acc(xa.get('s_vote')), vote_acc(xb.get('s_vote')), as_pct=True)}); "
                f"suspicion score {num(x.get('s_suspicion'))} ({_trend(xa.get('s_suspicion'), xb.get('s_suspicion'))})")
        if role in rr:
            line += (f" [SFT win {pct(rr[role].get('win_rate'))}, votes {pct(vote_acc(rr[role].get('s_vote')))}, "
                     f"susp {num(rr[role].get('s_suspicion'))}]")
        g.append(line)
    g.append("Chance for a Villager ballot on a Werewolf: 2 of the 6 others on day 1 (33%).")
    # 2. conversation quality
    c = ["Each line: this period (first half -> second half) [SFT | human band]. ! = outside the human band."]
    rl = (ref or {}).get("language", {})
    for k in LANG_KEYS:
        v = cur["language"].get(k)
        if v is None:
            continue
        nd = 1 if k == "mean_utterance_words" else 3
        extra = [x for x in ((f"SFT {num(rl.get(k), nd)}" if rl.get(k) is not None else ""),
                             band_text(k)) if x]
        c.append(f"{'!' if out_of_band(k, v) else ' '} {LANG_LABEL[k]}: {num(v, nd)} "
                 f"({_trend((a.get('language') or {}).get(k), (b.get('language') or {}).get(k), nd)})"
                 + (f" [{' | '.join(extra)}]" if extra else ""))
    c.append(f"  speak rate: {num(cur['speak_rate'], 3)} ({_trend(a.get('speak_rate'), b.get('speak_rate'), 3)})")
    top = _top_utterances(run_dir, t0, now)
    if top:
        c.append("Most common utterances (decoded samples): " +
                 "; ".join(f"\"{t[:40]}\" {100 * s:.1f}%" for t, s in top))
    # 3. training health
    e, ea, eb = cur["epoch"], a.get("epoch") or {}, b.get("epoch") or {}
    h = [f"Steps: {cur['steps']} in {(cur['t_to'] - cur['t_from']) / 3600:.1f} h "
         f"({cur['steps'] / max((now - t0) / 3600, 1e-6):.1f}/h), {num(cur['step_minutes'], 1)} min each"
         + (f", {cur['warmup_steps']} critic warm-up" if cur["warmup_steps"] else "")]
    for k, lbl, nd in (("kl_text", "KL to SFT, text", 4), ("kl_speak", "KL to SFT, speak", 4),
                       ("ppo_loss", "PPO loss", 4), ("conv_loss", "conversation loss", 4),
                       ("ppo_clip_frac", "clip fraction", 4), ("approx_kl_old", "approx KL vs old", 5),
                       ("grad_norm", "grad norm", 3), ("activity_grad_norm", "activity grad norm", 3),
                       ("filler", "filler term", 4), ("invalid_vocab", "invalid-vocab term", 4),
                       ("self_rep", "self-repetition term", 4), ("echo", "echo term", 4)):
        if e.get(k) is not None:
            h.append(f"{lbl}: {num(e[k], nd)} ({_trend(ea.get(k), eb.get(k), nd)})")
    h.append(f"critic loss: {num(cur.get('critic_loss'), 4)} ({_trend(a.get('critic_loss'), b.get('critic_loss'), 4)})")
    ev = "; ".join(f"{r} {num(v.get('ev_round'))}/{num(v.get('ev_game'))}" for r, v in cur["by_role"].items()
                   if v.get("ev_round") is not None or v.get("ev_game") is not None)
    if ev:
        h.append(f"critic explained variance, round/game: {ev}")
    if cur["bands"]:
        top = sorted(cur["bands"].items(), key=lambda kv: -abs(kv[1]))[:4]
        h.append("largest speaking-band terms: " + ", ".join(f"{k} {num(v, 3)}" for k, v in top))
    h.append(f"logp mismatch max: {num(cur['logp_mismatch_max'], 2)}; tasks reassigned: {cur['reassigned_tasks']}")
    use = _gpu_use(run, t0, now)
    if use and use["gpu_hours"]:
        h.append("GPU-hours: " + ", ".join(f"{k} {v:.0f}" for k, v in sorted(use["gpu_hours"].items()))
                 + "; job ends: " + ", ".join(f"{k} {v}" for k, v in sorted(use["states"].items())))
    try:
        gave = sum(1 for line in open(os.path.join(run_dir, "keeper", "keeper.log"))
                   if "giving back extra GPUs" in line and _log_time(line, t0, now))
        h.append(f"spare GPUs given back to other users: {gave} time(s)")
    except OSError:
        pass
    return [(f"Werewolf RL {run} daily 1/3: games vs SFT", "\n".join(g)[:MAX_CHARS]),
            (f"Werewolf RL {run} daily 2/3: conversation", "\n".join(c)[:MAX_CHARS]),
            (f"Werewolf RL {run} daily 3/3: training health", "\n".join(h)[:MAX_CHARS])]


def _log_time(line, t0, t1):
    m = re.match(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\]", line)
    if not m:
        return False
    t = time.mktime(time.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"))
    return t0 < t <= t1


def send_daily(run_dir, now=None, hours=None, send=None, save=True):
    """Build, save (reports/daily_<date>.md) and send the daily report; returns the messages."""
    now = time.time() if now is None else now
    msgs = daily_messages(run_dir, now, hours)
    if save:
        folder = os.path.join(run_dir, "reports")
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, time.strftime("daily_%Y%m%d_%H%M.md", time.localtime(now))), "w") as f:
            f.write("\n\n".join(f"## {t}\n\n{b}" for t, b in msgs) + "\n")
    if send is not None:
        ok = [bool(send("report", f"{t}\n{b}", run_dir, force=True)) for t, b in msgs]
        if hours is None:
            cont.atomic_write_json(_state_path(run_dir), {"last_t": now, "sent_ok": all(ok)})
    return msgs
