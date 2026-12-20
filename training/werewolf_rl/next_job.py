"""Submit the next 24 h job of an always-on Werewolf RL run -- the ONLY thing that submits jobs.

    python -m training.werewolf_rl.next_job status --run_dir RUN
    python -m training.werewolf_rl.next_job submit --run_dir RUN [--dry_run]

Rosie QOS ``chain`` allows one job at a time (running or waiting), at most 24 h. So a job never
queues its successor: when the run has no job left, ``submit``

1. sends the daily ntfy report (run_report) for the time since the last one;
2. scans the free GPUs and picks ONE partition (a job can't mix them: a heterogeneous job is
   refused as two jobs):
   * every free H100 if at least ``min_h100`` (3) are usable: 2 of them train, the rest play;
   * else every free V100 if at least ``min_v100`` (5) are usable: 4 train, the rest play;
   * else it queues the minimum H100 job (3 GPUs: 2 train, 1 play) and says, in an ntfy alert,
     when Slurm expects it to start;
3. submits it (``--gpus`` total over the nodes that have free GPUs, so nodes may hold different
   counts) and sends an ntfy alert.

Both commands print ``KEY=VALUE`` lines (STATE, JOB, PARTITION, GPUS, END_EPOCH, START_EPOCH ...)
for the Windows runner. STATE is NONE / RUNNING / PENDING / SUBMITTED / QUEUED / STOPPED.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time

from . import continuous as cont

PARTITIONS = {"h100": "dgxh100", "v100": "dgx"}
DEFAULTS = {"min_h100": 3, "min_v100": 5, "h100_trainers": 2, "v100_trainers": 4, "queue_gpus": 3,
            "cpus_per_gpu": 4, "mem_per_gpu_gb": 48, "time": "1-00:00:00"}


def usable(free, cfg):
    """GPUs a node can give one job: free GPUs, limited by free CPUs and memory per GPU."""
    return max(0, min(free["gpus"], free["cpus"] // cfg["cpus_per_gpu"],
                      free["mem_mb"] // (cfg["mem_per_gpu_gb"] * 1024)))


def plan(h100_nodes, v100_nodes, cfg=None):
    """What to submit, from ``{node: {"gpus", "cpus", "mem_mb"}}`` per partition (no I/O)."""
    cfg = dict(DEFAULTS, **(cfg or {}))
    for kind, nodes, minimum, trainers in (("h100", h100_nodes, cfg["min_h100"], cfg["h100_trainers"]),
                                           ("v100", v100_nodes, cfg["min_v100"], cfg["v100_trainers"])):
        per = {n: usable(f, cfg) for n, f in sorted(nodes.items())}
        per = {n: g for n, g in per.items() if g > 0}
        total = sum(per.values())
        if total >= minimum:
            return {"mode": "now", "kind": kind, "partition": PARTITIONS[kind], "nodes": per, "gpus": total,
                    "trainers": min(trainers, total - 1)}
    return {"mode": "queue", "kind": "h100", "partition": PARTITIONS["h100"], "nodes": {},
            "gpus": cfg["queue_gpus"], "trainers": cfg["h100_trainers"]}


def sbatch_argv(p, run_name, sbatch_script, cfg=None):
    cfg = dict(DEFAULTS, **(cfg or {}))
    argv = [f"--partition={p['partition']}", "--ntasks-per-node=1", f"--gpus={p['gpus']}",
            f"--cpus-per-gpu={cfg['cpus_per_gpu']}", f"--mem-per-gpu={cfg['mem_per_gpu_gb']}G",
            f"--time={cfg['time']}", f"--job-name=wwc-{run_name}-main"]
    if p["nodes"]:
        argv += [f"--nodes={len(p['nodes'])}", f"--nodelist={','.join(p['nodes'])}"]
    else:  # queued minimum job: whatever nodes Slurm finds
        argv += ["--nodes=1-2"]
    return argv + [sbatch_script]


# ----------------------------------------------------------------------------
# Slurm
# ----------------------------------------------------------------------------
def _epoch(text):
    try:
        return int(time.mktime(time.strptime(text.strip(), "%Y-%m-%dT%H:%M:%S")))
    except ValueError:
        return None


def run_jobs(run_name):
    """The run's live jobs: ``[{"id", "state", "partition", "nodes", "end", "start"}]``."""
    out = cont._run(["squeue", "-h", "-u", cont.me(), "-o", "%i|%j|%T|%P|%N|%e|%S|%r"])
    jobs = []
    for line in out.splitlines():
        parts = line.split("|")
        if len(parts) != 8 or not parts[1].startswith(f"wwc-{run_name}-"):
            continue
        jid, _, state, part, nodes, end, start, reason = parts
        jobs.append({"id": jid, "state": state, "partition": part, "nodes": nodes, "end": _epoch(end),
                     "start": _epoch(start), "reason": reason})
    return jobs


def describe(jobs):
    if not jobs:
        return {"STATE": "NONE"}
    j = jobs[0]
    out = {"STATE": "RUNNING" if j["state"] in ("RUNNING", "CONFIGURING", "COMPLETING") else "PENDING",
           "JOB": j["id"], "PARTITION": j["partition"], "NODES": j["nodes"] or "-"}
    if out["STATE"] == "RUNNING" and j["end"]:
        out["END_EPOCH"] = j["end"]
    if out["STATE"] == "PENDING":
        out["REASON"] = j["reason"]
        if j["start"]:
            out["START_EPOCH"] = j["start"]
    return out


def _log(run_dir, msg):
    os.makedirs(os.path.join(run_dir, "chain"), exist_ok=True)
    with open(os.path.join(run_dir, "chain", "next_job.log"), "a") as f:
        f.write(f"[{time.strftime('%F %T')}] {msg}\n")


def _notify(run_dir, msg, event="status"):
    try:
        from .notify import notify

        notify(event, msg, run_dir, force=True)
    except Exception as exc:  # noqa: BLE001 - an alert must never block a submission
        _log(run_dir, f"ntfy failed: {exc}")


def _env(run_dir, spec, p):
    env = dict(os.environ)
    env.update({str(k): str(v) for k, v in spec.get("env", {}).items()})
    env.update({"REPO": spec["repo"], "RUN_DIR": run_dir, "RUN_NAME": spec["run_name"], "CHAIN_ROLE": "main",
                "JOB_TRAIN_TOTAL": str(p["trainers"]), "HOLD_ON_FAILURE": env.get("HOLD_ON_FAILURE", "0")})
    bindir = spec.get("python_bin")
    if bindir and bindir not in env.get("PATH", "").split(":"):
        env["PATH"] = f"{bindir}:{env.get('PATH', '/usr/bin:/bin')}"
    for k in [k for k in env if k.startswith("SLURM_")] + ["PREV_JOB", "CUDA_VISIBLE_DEVICES"]:
        env.pop(k, None)
    return env


def submit(run_dir, dry_run=False, send_daily=True):
    from .keeper import read_launch

    spec = read_launch(run_dir)
    run = spec["run_name"]
    jobs = run_jobs(run)
    if jobs:
        return dict(describe(jobs), NOTE="the run already has a job; nothing submitted")
    if cont.stop_requested(run_dir):
        return {"STATE": "STOPPED", "NOTE": f"{run_dir}/STOP exists; start.sh removes it"}
    if send_daily and not dry_run:
        try:
            from . import run_report
            from .notify import notify, notify_file

            if run_report.dated_steps(run_dir):
                run_report.send_daily(run_dir, send=notify, send_file=notify_file)
        except Exception as exc:  # noqa: BLE001 - never block the next job on the report
            _log(run_dir, f"daily report failed: {exc}")
    cfg = dict(DEFAULTS, cpus_per_gpu=spec.get("cpus_per_gpu", 4), mem_per_gpu_gb=spec.get("mem_per_gpu_gb", 48))
    p = plan(cont.node_resources(PARTITIONS["h100"]), cont.node_resources(PARTITIONS["v100"]), cfg)
    argv = sbatch_argv(p, run, spec["sbatch"], cfg)
    what = (f"{p['gpus']}x{p['kind'].upper()} on {', '.join(f'{n} ({g})' for n, g in p['nodes'].items()) or 'any nodes'}"
            f": {p['trainers']} train, {p['gpus'] - p['trainers']} play")
    if dry_run:
        return {"STATE": "DRY_RUN", "PLAN": json.dumps(p), "SBATCH": " ".join(argv)}
    r = subprocess.run(["sbatch", *argv], capture_output=True, text=True, env=_env(run_dir, spec, p),
                       cwd=spec["repo"], timeout=120, check=False)
    m = re.search(r"Submitted batch job (\d+)", r.stdout)
    if not m:
        msg = r.stderr.strip() or r.stdout.strip()
        _log(run_dir, f"sbatch failed: {msg} ({' '.join(argv)})")
        _notify(run_dir, f"Werewolf RL {run}: could not submit the next job ({what}): {msg}", "gave_up")
        return {"STATE": "ERROR", "NOTE": msg}
    jid = m.group(1)
    _log(run_dir, f"submitted job {jid}: {what} ({' '.join(argv)})")
    time.sleep(5)
    state = describe(run_jobs(run))
    extra = {k: v for k, v in state.items() if k in ("END_EPOCH", "START_EPOCH", "NODES", "REASON")}
    if p["mode"] == "now":
        _notify(run_dir, f"Werewolf RL {run}: submitted job {jid}, {what}, for 24 h.", "status")
        return dict(extra, STATE="SUBMITTED", JOB_STATE=state["STATE"], JOB=jid, PARTITION=p["partition"],
                    GPUS=p["gpus"])
    start = state.get("START_EPOCH")
    when = time.strftime("%a %H:%M", time.localtime(start)) if start else "unknown (Slurm gives no estimate yet)"
    _notify(run_dir, f"Werewolf RL {run}: no usable GPUs free (need >=3 H100 or >=5 V100); queued job {jid} for "
                     f"{what}. Slurm's estimated start: {when}.", "status")
    return dict(extra, STATE="QUEUED", JOB_STATE=state["STATE"], JOB=jid, PARTITION=p["partition"],
                GPUS=p["gpus"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["status", "submit"])
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--no_daily", action="store_true", help="Don't send the daily report before submitting.")
    a = ap.parse_args(argv)
    run_dir = os.path.abspath(a.run_dir)
    if a.cmd == "status":
        from .keeper import read_launch

        out = describe(run_jobs(read_launch(run_dir)["run_name"]))
        if cont.stop_requested(run_dir) and out["STATE"] == "NONE":
            out["STATE"] = "STOPPED"
    else:
        out = submit(run_dir, dry_run=a.dry_run, send_daily=not a.no_daily)
    out["NOW_EPOCH"] = int(time.time())
    for k, v in out.items():
        print(f"{k}={v}")


if __name__ == "__main__":
    main()
