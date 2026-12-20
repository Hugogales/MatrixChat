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
             "name_mention_rate", "utterances_per_day", "interruptions_per_day")
LANG_LABEL = {"overlap_rate": "overlap", "interruption_rate": "interrupt", "silence_fraction": "silence",
              "mean_utterance_words": "words/utt", "short_utterance_share": "short utts",
              "filler_share": "filler", "distinct_2": "distinct-2", "self_repetition": "self-rep",
              "speaking_gini": "talk gini", "name_mention_rate": "name mentions",
              "utterances_per_day": "utterances/day", "interruptions_per_day": "interruptions/day"}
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
           "werewolf_win_rate": _wmean((r.get("werewolf_win_rate", None if r.get("village_win_rate") is None
                                              else 1 - r["village_win_rate"]), g(r)) for r in rows),
           "round_reward_per_turn": _wmean((r.get("mean_round_reward_per_turn"), g(r)) for r in rows),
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
                                for k in ("win_rate", "s_vote", "s_suspicion", "r_round", "s_win", "ev_round",
                                          "ev_game")}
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
               "werewolf_win_rate": sum(r.get("winner") == "Werewolves" for r in results) / n,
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


def pct1(v):
    return "-" if v is None else f"{100 * v:.1f}%"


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
# The phone report (hourly and daily share one format; agreed 2026-12-20)
# ----------------------------------------------------------------------------
#   <title>: OK | NEEDS ATTENTION (+ one "!" line per problem, attention.py)
#   Job line (hourly: the running job; daily: GPU-hours of the period's jobs)
#   Step at / Games total / Win rate / Rewards / Losses / LLM judge / Conversation
# plus two graphs sent as ntfy attachments (report_graphs.py): rewards and losses.
HOURLY_GRAPH_HOURS = 24     # hourly graphs: the last 24 h, the last hour shaded
KEEP_HOURLY_GRAPHS_H = 48   # older hourly graph files are deleted (daily ones are kept)


def _job_info(run_name):
    """The run's live Slurm job: ``{"id", "state", "partition", "nodes", "end", "start", "reason"}`` or None."""
    from .next_job import run_jobs

    jobs = run_jobs(run_name)
    return jobs[0] if jobs else None


def _job_gpus(jid):
    """GPUs a running job holds: SLURM_GPUS inside the job, else the per-node GRES from scontrol."""
    if os.environ.get("SLURM_JOB_ID") == str(jid) and os.environ.get("SLURM_GPUS", "").isdigit():
        return int(os.environ["SLURM_GPUS"])
    out = cont._run(["scontrol", "show", "job", "-d", str(jid)])
    per_node = [int(m.group(1)) for m in re.finditer(r"\bGRES=gpu(?::[\w-]+)?:(\d+)", out)]
    if per_node:
        return sum(per_node)
    m = re.search(r"gres/gpu=(\d+)", out)
    return int(m.group(1)) if m else None


def _workers(run_dir, jid):
    """(training, playing) processes of job ``jid`` with a live heartbeat."""
    from .distributed import alive_heartbeats
    from .report import HEARTBEAT_DEAD

    t = sum(str(h.get("job")) == str(jid) for h in alive_heartbeats(run_dir, "trainer_", HEARTBEAT_DEAD))
    p = sum(str(h.get("job")) == str(jid) for h in alive_heartbeats(run_dir, "player_", HEARTBEAT_DEAD))
    return t, p


def job_line(run_dir, run, now, job):
    from .report import dur, kind_of

    if not job:
        return "Job: none running or queued (the Windows runner submits the next one)"
    if job["state"] not in ("RUNNING", "CONFIGURING", "COMPLETING"):
        start = (f", Slurm's estimated start {time.strftime('%m-%d %H:%M', time.localtime(job['start']))}"
                 if job.get("start") else "")
        return f"Job {job['id']}: queued on {job['partition']} ({job.get('reason') or '-'}){start}"
    gpus = _job_gpus(job["id"])
    t, p = _workers(run_dir, job["id"])
    kind = kind_of(job["partition"])
    line = f"Job {job['id']}: {gpus if gpus else '?'}x{kind} on {job.get('nodes') or '-'}, {t} training + {p} playing"
    if gpus and t + p < gpus:
        line += f" ({gpus - t - p} not working)"
    if job.get("end"):
        line += f", {dur(job['end'] - now)} left"
    return line


def _period_jobs_line(run, t0, t1):
    use = _gpu_use(run, t0, t1)
    if not use or not use["gpu_hours"]:
        return "Jobs: no Slurm accounting for this period"
    return ("Jobs: " + ", ".join(f"{v:.0f} GPU-hours ({k})" for k, v in sorted(use["gpu_hours"].items()))
            + "; ended: " + (", ".join(f"{k} {v}" for k, v in sorted(use["states"].items())) or "-"))


def _sft(v, fmt):
    return f" [SFT {fmt(v)}]" if v is not None else ""


def _role_line(label, cur, ref, key, fmt):
    bits = []
    for role in ROLES:
        v = (cur.get(role) or {}).get(key)
        if v is None:
            continue
        bits.append(f"{role} {fmt(v)}" + _sft((ref.get(role) or {}).get(key), fmt))
    return f" {label}: " + ", ".join(bits) if bits else None


def _conversation(cur, ref):
    lang, rl = cur["language"], (ref or {}).get("language", {})
    mark = lambda k: "!" if out_of_band(k, lang.get(k)) else " "  # noqa: E731
    out = []
    ipd, ir = lang.get("interruptions_per_day"), lang.get("interruption_rate")
    if ipd is not None or ir is not None:
        sft = [x for x in (num(rl.get("interruptions_per_day"), 1) if rl.get("interruptions_per_day") is not None else "",
                           pct1(rl.get("interruption_rate")) if rl.get("interruption_rate") is not None else "") if x]
        out.append(f"{mark('interruption_rate')}interruptions: {num(ipd, 1)} per day, {pct1(ir)} of utterances "
                   f"[{('SFT ' + ', '.join(sft) + ' | ') if sft else ''}human <={100 * human_bands()['interruption_rate'][1]:.1f}%]")
    upd, w, days = lang.get("utterances_per_day"), lang.get("mean_utterance_words"), cur.get("mean_days")
    sft = [num(rl.get("utterances_per_day"), 1) if rl.get("utterances_per_day") is not None else "-",
           num(rl.get("mean_utterance_words"), 1) if rl.get("mean_utterance_words") is not None else "-",
           num((ref or {}).get("mean_days"), 2) if (ref or {}).get("mean_days") is not None else "-"]
    out.append(f"{mark('mean_utterance_words')}length: {num(upd, 1)} utterances per day, {num(w, 1)} words each, "
               f"{num(days, 2)} days per game [{('SFT ' + ', '.join(sft) + ' | ') if ref else ''}"
               f"human {band_text('mean_utterance_words')} words]")
    gini = lang.get("speaking_gini")
    line = (f"{mark('speaking_gini')}fairness: talk Gini {num(gini, 2)} (0 = all talk equally) "
            f"[{('SFT ' + num(rl.get('speaking_gini'), 2) + ' | ') if rl.get('speaking_gini') is not None else ''}"
            f"human {band_text('speaking_gini')}]")
    vw = cur.get("village_win_rate")
    if ref and vw is not None and ref.get("village_win_rate") is not None:
        p = two_prop_p(vw, cur["games"], ref["village_win_rate"], ref["games"])
        line += (f"; game balance: Village wins {pct(vw)} vs SFT {pct(ref['village_win_rate'])}"
                 + (f" (p={p:.2g})" if p is not None else ""))
    elif vw is not None:
        line += f"; game balance: Village wins {pct(vw)} (no SFT reference yet)"
    out.append(line)
    return out


def _period_t0(kind, run_dir, now, rows, hours=None):
    if hours:
        return now - hours * 3600
    if kind == "hourly":
        return now - 3600
    last = load_state(run_dir).get("last_t")
    return last or (rows[0]["t"] - 1 if rows else now - 86400)


def build(kind, run_dir, now=None, hours=None, rows=None, job="lookup", graphs=True):
    """The phone report for the last hour (``hourly``) or since the last daily report (``daily``).

    Returns ``{"kind", "title", "text", "graphs": [(path, caption)], "problems", "t0", "now"}``.
    ``job``: the run's Slurm job (default: looked up with squeue; ``None`` = no job).
    """
    from . import attention

    now = time.time() if now is None else now
    rows = dated_steps(run_dir) if rows is None else rows
    run = os.path.basename(os.path.normpath(run_dir))
    t0 = _period_t0(kind, run_dir, now, rows, hours)
    period = "last hour" if kind == "hourly" else "this period"
    in_period = "in the last hour" if kind == "hourly" else "in this period"
    cur_rows = window(run_dir, t0, now, rows)
    cur = aggregate(cur_rows)
    ref = reference_summary(run_dir)
    if job == "lookup":
        job = _job_info(run) if kind == "hourly" else None
    running = bool(job and job["state"] in ("RUNNING", "CONFIGURING", "COMPLETING"))

    target = reference_target(run_dir)
    ref_files = cont.reference_games(run_dir)
    ref_pending = bool(target) and len(ref_files) < target
    ref_done_t = None
    if target and not ref_pending and ref_files:
        try:
            ref_done_t = max(os.path.getmtime(p) for p in ref_files)
        except OSError:
            ref_done_t = None
    paused = cont.pause_requested(run_dir) or cont.stop_requested(run_dir)
    problems = attention.check(kind, run_dir, now, rows, cur, ref, t0,
                               job_start=job.get("start") if running else None,
                               reference_pending=ref_pending, reference_done_t=ref_done_t,
                               paused=paused or (kind == "hourly" and not running))
    flagged = attention.history(run_dir, t0, now, "hourly") if kind == "daily" else None
    verdict = attention.verdict_lines(problems, flagged)

    if kind == "hourly":
        title = f"Werewolf RL {run} hourly {time.strftime('%H:%M', time.localtime(now))}"
    else:
        span = (f"{time.strftime('%m-%d %H:%M', time.localtime(t0))} to "
                f"{time.strftime('%m-%d %H:%M', time.localtime(now))}, {(now - t0) / 3600:.1f} h")
        title = f"Werewolf RL {run} daily report ({span})"
    flags = (" STOPPED" if cont.stop_requested(run_dir) else "") + (" PAUSED" if cont.pause_requested(run_dir) else "")
    out = [f"{title}{flags}: {verdict[0]}"] + verdict[1:]
    out.append(job_line(run_dir, run, now, job) if kind == "hourly" else _period_jobs_line(run, t0, now))

    # Step at / games total
    if rows:
        last = rows[-1]
        line = f"Step at: {last['step']} (policy v{last.get('policy_version')})"
        line += (f"; +{cur['steps']} step{'' if cur['steps'] == 1 else 's'} {in_period}, "
                 f"{num(cur['step_minutes'], 1)} min/step" if cur else f"; no step {in_period}")
        if cur and cur["warmup_steps"]:
            line += f" ({cur['warmup_steps']} critic warm-up)"
        out.append(line)
    else:
        out.append("Step at: 0 (training hasn't made a step yet)")
    total = sum(r.get("games", 1) for r in rows)
    line = f"Games total: {total:,} played and trained on (+{(cur or {}).get('games', 0):,} {in_period})"
    if target:
        line += f"; SFT reference {len(ref_files)}/{target}"
        if ref_pending:
            line += " (training starts after it)"
    out.append(line)

    if cur:
        rr = (ref or {}).get("by_role", {})
        wolf_ref = (ref or {}).get("werewolf_win_rate")
        if wolf_ref is None and (ref or {}).get("village_win_rate") is not None:
            wolf_ref = 1 - ref["village_win_rate"]
        out.append(f"Win rate ({period}): Village {pct(cur['village_win_rate'])}"
                   f"{_sft((ref or {}).get('village_win_rate'), pct)} (Villager, Seer), "
                   f"Werewolves {pct(cur['werewolf_win_rate'])}{_sft(wolf_ref, pct)} (Werewolf)")
        out.append(f"Rewards ({period}; graph below):")
        br = cur["by_role"]
        for line in (_role_line("round reward per ballot", br, rr, "r_round", lambda v: f"{v:+.2f}"),
                     _role_line("vote accuracy", {k: {"v": vote_acc(v.get("s_vote"))} for k, v in br.items()},
                                {k: {"v": vote_acc(v.get("s_vote"))} for k, v in rr.items()}, "v", pct),
                     _role_line("suspicion", br, rr, "s_suspicion", lambda v: f"{v:+.2f}"),
                     _role_line("game reward S_win", br, rr, "s_win", lambda v: f"{v:+.2f}")):
            if line:
                out.append(line)
        if cur.get("round_reward_per_turn") is not None:
            out.append(f" round reward per turn: {cur['round_reward_per_turn']:+.4f}")
        e = cur["epoch"]
        bits = [f"PPO {num(e.get('ppo_loss'), 4)}", f"conversation {num(e.get('conv_loss'), 4)}",
                f"critic {num(cur.get('critic_loss'), 4)}",
                f"KL to SFT text {num(e.get('kl_text'), 3)} speak {num(e.get('kl_speak'), 3)}",
                f"grad norm {num(e.get('grad_norm'), 3)}", f"clip {pct(e.get('ppo_clip_frac'))}"]
        out.append(f"Losses ({period}; graph below): " + ", ".join(bits))
    else:
        out.append(f"Win rate / rewards / losses: no training step {in_period}")

    # LLM judge: written but NOT switched on yet (training/werewolf_rl/judge.py says how).
    # from . import judge
    # out.append(judge.report_line(run_dir, t0, now))
    out.append("LLM judge: not set up yet")

    if cur:
        out.append(f"Conversation ({period}):")
        out += [" " + x for x in _conversation(cur, ref)]
    text = "\n".join(out)[:MAX_CHARS]

    pics = []
    if graphs and rows:
        folder = os.path.join(run_dir, "reports", "graphs")
        stem = f"{kind}_{time.strftime('%Y%m%d_%H%M', time.localtime(now))}"
        when = time.strftime("%m-%d %H:%M", time.localtime(now))
        try:
            from .report_graphs import make_graphs

            if kind == "hourly":
                drawn = make_graphs(rows, folder, stem, f"{run} hourly {when} (last {HOURLY_GRAPH_HOURS} h)",
                                    t_from=now - HOURLY_GRAPH_HOURS * 3600, shade=(t0, now), ref=ref)
                span_txt = f"last {HOURLY_GRAPH_HOURS} h, last hour shaded"
            else:
                drawn = make_graphs(rows, folder, stem, f"{run} daily {when} (whole run)", shade=(t0, now), ref=ref)
                span_txt = "whole run, this period shaded"
            pics = [(path, f"Werewolf RL {run} {kind} {when}: {what} graph ({span_txt})") for path, what in drawn]
        except Exception as exc:  # noqa: BLE001 - the text report still goes out
            text = (text + f"\n(graphs unavailable: {exc})")[:MAX_CHARS]
        _prune_graphs(folder, now)
    return {"kind": kind, "title": title, "text": text, "graphs": pics, "problems": problems, "t0": t0, "now": now}


def _prune_graphs(folder, now):
    for p in glob.glob(os.path.join(folder, "hourly_*.png")):
        try:
            if os.path.getmtime(p) < now - KEEP_HOURLY_GRAPHS_H * 3600:
                os.remove(p)
        except OSError:
            pass


def deliver(rep, run_dir, send=None, send_file=None):
    """Send a built report: the text, then each graph, then any new "needs attention" alert.

    ``send(event, message, run_dir, force)`` / ``send_file(event, path, caption, run_dir)`` default
    to notify.notify / notify.notify_file. Given only ``send`` (tests), no file is sent.
    Returns whether the text went out.
    """
    from . import attention

    if send is None:
        from .notify import notify as send
        from .notify import notify_file as default_file

        send_file = send_file or default_file
    ok = bool(send("report", rep["text"], run_dir, force=True))
    if send_file is not None:
        for path, caption in rep["graphs"]:
            send_file("graph", path, caption, run_dir)
    run = os.path.basename(os.path.normpath(run_dir))
    attention.update(run_dir, rep["kind"], rep["now"], rep["problems"], run, send=send)
    return ok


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
        key = f"{role} {part}"
        use[key] = use.get(key, 0.0) + int(m.group(1)) * hours
        states[state.split()[0]] += 1
    return {"gpu_hours": use, "states": dict(states)}


def send_daily(run_dir, now=None, hours=None, send=None, save=True, send_file=None):
    """Build, save (``reports/daily_<date>.md`` + graphs) and, with ``send``, send the daily report.

    next_job.py calls this before it submits the next job. Returns ``[(title, text)]``.
    """
    now = time.time() if now is None else now
    rep = build("daily", run_dir, now, hours)
    if save:
        folder = os.path.join(run_dir, "reports")
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, time.strftime("daily_%Y%m%d_%H%M.md", time.localtime(now))), "w") as f:
            f.write(f"## {rep['title']}\n\n{rep['text']}\n")
            for path, caption in rep["graphs"]:
                f.write(f"\n![{caption}](graphs/{os.path.basename(path)})\n")
    if send is not None:
        ok = deliver(rep, run_dir, send, send_file)
        if hours is None:
            cont.atomic_write_json(_state_path(run_dir), {"last_t": now, "sent_ok": ok})
    return [(rep["title"], rep["text"])]
