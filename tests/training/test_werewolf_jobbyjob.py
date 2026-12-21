"""Job-by-job mode (Rosie QOS "chain": one job at a time): jobs never submit or queue jobs,
next_job.py is the only submitter (one partition, every usable free GPU), multi-node jobs launch
one step per node with that node's GPUs, a broken job ends, the SFT reference batch, and the
hourly / daily ntfy reports."""

import json
import os
import subprocess
import time

import pytest

from training.werewolf_rl import continuous as cont
from training.werewolf_rl import keeper as kp
from training.werewolf_rl import next_job as nj
from training.werewolf_rl import run_report as rr

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CHAIN_SH = os.path.join(REPO, "scripts", "training", "werewolf_continuous", "chain.sh")


@pytest.fixture(autouse=True)
def no_real_texts(monkeypatch, tmp_path):
    monkeypatch.setenv("NOTIFY_CONFIG", str(tmp_path / "no-notify.env"))


def run6_spec(tmp_path, **over):
    run = str(tmp_path / "run6")
    os.makedirs(run, exist_ok=True)
    spec = {"run_name": "run6", "run_dir": run, "repo": REPO, "sbatch": "/x/main.sbatch", "python_bin": "/venv/bin",
            "chains": kp.parse_chains("trainers:dgxh100:2 players:dgx:8x2"), "depth": 0, "job_cap": 4,
            "gap_slots": 1, "time_min": "", "env": {"TRAIN_GPUS_players": "0"}}
    spec.update(over)
    return kp.write_launch(run, spec)


def job(jid, role, state="RUNNING", part="dgx", gpus=16, nodes=2, node="dh-dgx1-[1-2]", reason="None"):
    return {"id": str(jid), "name": f"wwc-run6-{role}", "state": state, "partition": part, "gpus": gpus,
            "nodes": nodes, "node": node, "reason": reason, "dependency": "", "time_left": 80000}


def free(gpus, cpus=80, mem_gb=480):
    return {"gpus": gpus, "cpus": cpus, "mem_mb": mem_gb * 1024}


class FakeSlurm:
    def __init__(self, jobs, nodes, waiting=()):
        self.queue, self._nodes, self.submitted, self.cancelled, self.next = list(jobs), nodes, [], [], 1000
        self.waiting = list(waiting)

    def jobs(self, prefix):
        return [dict(j) for j in self.queue if j["name"].startswith(prefix)]

    def nodes(self, partitions):
        return {p: {n: dict(r) for n, r in self._nodes.get(p, {}).items()} for p in partitions}

    def waiting_requests(self, partition):
        return [r for r in self.waiting if partition in r["partitions"]]

    def submit(self, argv, env):
        self.next += 1
        self.submitted.append((argv, env))
        return str(self.next)

    def cancel_name(self, name):
        self.cancelled.append(name)
        self.queue = [j for j in self.queue if j["name"] != name]

    def cancel_ids(self, ids):
        self.cancelled += list(ids)


# ----------------------------------------------------------------------------
# keeper
# ----------------------------------------------------------------------------
def test_multi_node_chain_sizes_and_launch_env(tmp_path):
    chains = kp.parse_chains("trainers:dgxh100:2 players:dgx:8x2")
    assert chains[1] == {"role": "players", "partition": "dgx", "gpus": 16, "nodes": 2}
    with pytest.raises(ValueError):
        kp.parse_chains("players:dgx:8x0")
    spec = run6_spec(tmp_path)
    opts = kp.sbatch_opts(spec, "dgx", 16, 2)
    assert opts[:6] == ["--partition=dgx", "--nodes=2", "--ntasks-per-node=1", "--gres=gpu:8",
                        "--cpus-per-task=32", "--mem=384G"]
    assert not any(o.startswith("--time-min") for o in opts)              # full 24 h jobs only
    env = open(os.path.join(spec["run_dir"], "launch.env")).read()
    assert "export CHAIN_OPTS_players='--partition=dgx --nodes=2 --ntasks-per-node=1 --gres=gpu:8" in env
    assert "export CHAIN_DEPTH=0" in env and "export TRAIN_GPUS_players=0" in env
    assert kp.gap_roles(spec) == ["gap1"]


def test_squeue_counts_gpus_on_every_node(monkeypatch):
    out = ("901|wwc-run6-players|RUNNING|dgx|gres/gpu:8|dh-dgx1-[1-2]|None|(null)|1:00:00|23:00:00|2\n"
           "902|wwc-run6-trainers|RUNNING|dgxh100|gres/gpu:h100:2|dh-dgxh100-1|None|(null)|1:00:00|23:00:00|1\n")
    monkeypatch.setattr(kp.cont, "_run", lambda argv, **kw: out)
    jobs = {j["id"]: j for j in kp.Slurm(user="me").jobs("wwc-run6-")}
    assert jobs["901"]["gpus"] == 16 and jobs["901"]["nodes"] == 2 and jobs["902"]["gpus"] == 2


def _cluster(tmp_path, player, nodes=None):
    """Fake Slurm commands and python for chain.sh. ``player`` is the bash body of every
    trainer/player run (``$n`` = runs so far). ``nodes`` = [(host, gpus)] for a multi-node job:
    scontrol reports them and srun runs each step with that many GPUs."""
    import sys

    nodes = nodes or [("dh-node", 1)]
    bin_dir, calls = tmp_path / "bin", tmp_path / "calls"
    bin_dir.mkdir()
    (bin_dir / "squeue").write_text('#!/bin/bash\ncase "$*" in *"-o %e"*) echo 2026-12-18T16:00:00 ;; esac\n')
    for cmd in ("sbatch", "scancel"):
        (bin_dir / cmd).write_text(f'#!/bin/bash\necho "{cmd} $*" >> {calls}\necho "Submitted batch job 999"\n')
    (bin_dir / "nvidia-smi").write_text("#!/bin/bash\necho 'NVIDIA H100 80GB HBM3, 81559 MiB'\n")
    detail = "".join(f"   Nodes={h} CPU_IDs=0-7 Mem=1000 GRES=gpu:h100:{g}(IDX:0-{g - 1})\\n" for h, g in nodes)
    (bin_dir / "scontrol").write_text(
        "#!/bin/bash\n"
        f'case "$*" in "show job -d"*) printf "JobId=500\\n{detail}" ;; "show hostnames"*) echo "$3" ;; esac\n')
    # srun: one step on --nodelist with --gres=gpu:N GPUs (CUDA_VISIBLE_DEVICES 0..N-1), like Slurm
    (bin_dir / "srun").write_text(
        "#!/bin/bash\n"
        f'echo "srun $*" >> {calls}\n'
        'host=""; g=1; while [ "${1#-}" != "$1" ]; do case "$1" in --nodelist=*) host="${1#*=}";; '
        '--gres=gpu:*) g="${1##*:}";; esac; shift; done\n'
        'devs=$(seq -s, 0 $((g - 1))); SLURM_STEP_HOST="$host" CUDA_VISIBLE_DEVICES="$devs" "$@"\n')
    (bin_dir / "python").write_text(
        "#!/bin/bash\n"
        f'[ "$1" = -m ] && exec {sys.executable} "$@"\n'
        'if [ "$1" = -c ]; then case "$2" in *__version__*) echo fake;; esac; exit 0; fi\n'
        f"n=$(( $(cat {tmp_path}/runs 2>/dev/null || echo 0) + 1 )); echo $n > {tmp_path}/runs\n"
        f'echo "slot=$CHAIN_SLOT host=${{SLURM_STEP_HOST:-batch}} script=$(basename $1)" >> {tmp_path}/slots\n'
        f"{player}\n")
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    run = tmp_path / "run"
    (run / "chain").mkdir(parents=True)
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", REPO=REPO, RUN_DIR=str(run), RUN_NAME="t",
               SLURM_JOB_ID="500", SLURM_JOB_PARTITION="dgxh100", SLURM_JOB_NAME="wwc-t-main",
               CUDA_VISIBLE_DEVICES="0", CHAIN_POLL="0.2", CHAIN_RESTART_DELAY="0", REPORT_POLL="1000",
               CHECKPOINT_DIR="c", HYPERPARAMETERS="h", MODEL_PATH="m", JOB_TRAIN_TOTAL="2")
    for k in ("HOLD_ON_FAILURE", "TRAIN_GPUS", "CHAIN_SLOT_BASE", "SLURM_JOB_NUM_NODES"):
        env.pop(k, None)
    return run, calls, env


def _job(env, timeout=60):
    script = f"export CHAIN_ROLE=main\nsource {CHAIN_SH}\nchain_start\necho RETURNED\n"
    return subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, timeout=timeout)


def test_a_job_never_submits_and_a_crash_loop_ends_it(tmp_path):
    run, calls, env = _cluster(tmp_path, "exit 2")                       # every run crashes at once
    out = _job(env)
    assert out.returncode != 0 and "RETURNED" not in out.stdout
    log = calls.read_text()
    assert "sbatch" not in log                                           # never submits a job
    assert "scancel 500" in log and "crashed 3 times in a row" in out.stdout
    assert "The job ends and frees its GPUs" in out.stdout and "idle, GPUs kept" not in out.stdout
    assert (tmp_path / "runs").read_text().strip() == "3"
    crashes = [json.loads(x) for x in (run / "chain" / "crashes.jsonl").read_text().splitlines()]
    assert len(crashes) == 3 and crashes[0]["job"] == "500" and crashes[0]["rc"] == 2     # for attention.py


def test_a_healthy_job_runs_until_stop_without_any_slurm_submission(tmp_path):
    run, calls, env = _cluster(tmp_path, '/bin/sleep 0.5; touch "$RUN_DIR/STOP"; exit 0')
    out = _job(env)
    assert out.returncode == 0, out.stdout + out.stderr
    assert not calls.exists() or "sbatch" not in calls.read_text()
    assert "job 500 started with 1x NVIDIA H100 80GB HBM3 81559 MiB" in out.stdout


def test_multi_node_job_runs_one_step_per_node_with_its_own_gpus(tmp_path):
    nodes = [("dh-dgxh100-1", 2), ("dh-dgxh100-2", 1)]
    run, calls, env = _cluster(tmp_path, f'[ "$(wc -l < {tmp_path}/slots)" -ge 3 ] && touch "$RUN_DIR/STOP"; '
                                         '/bin/sleep 0.5; exit 0', nodes=nodes)
    env.update(SLURM_JOB_NUM_NODES="2", SLURM_JOB_NODELIST="dh-dgxh100-[1-2]", SLURM_GPUS="3",
               CUDA_VISIBLE_DEVICES="0,1")
    out = _job(env)
    assert out.returncode == 0, out.stdout + out.stderr
    slots = sorted(set((tmp_path / "slots").read_text().split("\n")) - {""})
    assert slots == ["slot=0 host=dh-dgxh100-1 script=trainer.py", "slot=1 host=dh-dgxh100-1 script=trainer.py",
                     "slot=2 host=dh-dgxh100-2 script=player.py"]
    log = calls.read_text()
    assert "--nodelist=dh-dgxh100-1 --gres=gpu:2 --cpus-per-task=8 --mem=96G --overlap" in log
    assert "--nodelist=dh-dgxh100-2 --gres=gpu:1 --cpus-per-task=4 --mem=48G --overlap" in log and "sbatch" not in log
    assert sorted(n for n in os.listdir(run / "logs") if n.startswith("main_")) == [
        "main_500_play2.log", "main_500_train0.log", "main_500_train1.log"]


# ----------------------------------------------------------------------------
# next_job.py: the only submitter
# ----------------------------------------------------------------------------
def test_plan_takes_every_free_gpu_of_one_partition():
    h = {"h1": free(8, 224, 1900), "h2": free(4, 192, 1900)}
    p = nj.plan(h, {"d1": free(8)})
    assert p["mode"] == "now" and p["partition"] == "dgxh100" and p["gpus"] == 12 and p["trainers"] == 2
    assert p["nodes"] == {"h1": 8, "h2": 4}
    p = nj.plan({"h1": free(2, 224, 1900)}, {"d1": free(8), "d2": free(3), "d3": free(0)})
    assert p["partition"] == "dgx" and p["gpus"] == 11 and p["trainers"] == 4 and p["nodes"] == {"d1": 8, "d2": 3}
    p = nj.plan({"h1": free(8, 8, 1900)}, {"d1": free(8, 80, 100)})       # CPUs / memory limit GPUs
    assert p["mode"] == "queue" and p["gpus"] == 3 and p["trainers"] == 2 and p["partition"] == "dgxh100"
    assert nj.plan({"h1": free(3, 224, 1900)}, {})["trainers"] == 2         # 2 train + 1 play
    argv = nj.sbatch_argv(nj.plan(h, {}), "run6", "/x/main.sbatch")
    assert argv[:7] == ["--partition=dgxh100", "--ntasks-per-node=1", "--gpus=12", "--cpus-per-gpu=4",
                        "--mem-per-gpu=48G", "--time=1-00:00:00", "--job-name=wwc-run6-main"]
    assert "--nodes=2" in argv and "--nodelist=h1,h2" in argv and not any("dependency" in a for a in argv)
    assert "--nodes=1-2" in nj.sbatch_argv(nj.plan({}, {}), "run6", "/x/main.sbatch")


def _submit_env(tmp_path, monkeypatch, jobs, h100, v100):
    spec = run6_spec(tmp_path)
    run = spec["run_dir"]
    sent, sbatch = [], []
    monkeypatch.setattr(nj, "run_jobs", lambda run_name: list(jobs))
    monkeypatch.setattr(nj.cont, "node_resources", lambda part: h100 if part == "dgxh100" else v100)
    monkeypatch.setattr(nj.time, "sleep", lambda s: None)
    monkeypatch.setattr("training.werewolf_rl.notify.notify",
                        lambda ev, msg, run_dir=None, force=False, **kw: sent.append((ev, msg)) or True)

    class R:
        stdout, stderr = "Submitted batch job 777\n", ""

    def fake_run(argv, **kw):
        sbatch.append((argv, kw["env"]))
        jobs.append({"id": "777", "state": "PENDING" if not h100 else "RUNNING", "partition": "dgxh100",
                     "nodes": "", "end": 1_900_000_000, "start": 1_800_000_000, "reason": "Resources"})
        return R()

    monkeypatch.setattr(nj.subprocess, "run", fake_run)
    return run, sent, sbatch


def test_submit_only_when_the_run_has_no_job(tmp_path, monkeypatch):
    busy = [{"id": "5", "state": "RUNNING", "partition": "dgxh100", "nodes": "h1", "end": 123, "start": None,
             "reason": "None"}]
    run, sent, sbatch = _submit_env(tmp_path, monkeypatch, busy, {"h1": free(8, 224, 1900)}, {})
    out = nj.submit(run, send_daily=False)
    assert out["STATE"] == "RUNNING" and out["JOB"] == "5" and out["END_EPOCH"] == 123 and sbatch == []
    run, sent, sbatch = _submit_env(tmp_path / "b", monkeypatch, [], {"h1": free(8, 224, 1900)}, {})
    open(os.path.join(run, "STOP"), "w").close()
    assert nj.submit(run, send_daily=False)["STATE"] == "STOPPED" and sbatch == []


def test_submit_takes_the_free_h100s_and_says_so(tmp_path, monkeypatch):
    run, sent, sbatch = _submit_env(tmp_path, monkeypatch, [], {"h1": free(8, 224, 1900), "h2": free(4, 192, 1900)},
                                    {"d1": free(8)})
    out = nj.submit(run, send_daily=False)
    assert out["STATE"] == "SUBMITTED" and out["JOB"] == "777" and out["GPUS"] == 12
    argv, env = sbatch[0]
    assert argv[0] == "sbatch" and "--gpus=12" in argv and "--nodelist=h1,h2" in argv
    assert env["JOB_TRAIN_TOTAL"] == "2" and env["CHAIN_ROLE"] == "main" and env["HOLD_ON_FAILURE"] == "0"
    assert sent and "submitted job 777, 12xH100 on h1 (8), h2 (4): 2 train, 10 play, for 24 h" in sent[-1][1]
    assert "submitted job 777" in open(os.path.join(run, "chain", "next_job.log")).read()


def test_submit_queues_three_h100s_when_nothing_is_free(tmp_path, monkeypatch):
    run, sent, sbatch = _submit_env(tmp_path, monkeypatch, [], {}, {})
    out = nj.submit(run, send_daily=False)
    assert out["STATE"] == "QUEUED" and out["START_EPOCH"] == 1_800_000_000
    assert "--gpus=3" in sbatch[0][0] and "--nodes=1-2" in sbatch[0][0]
    assert "queued job 777" in sent[-1][1] and "estimated start" in sent[-1][1]


# ----------------------------------------------------------------------------
# SFT reference batch
# ----------------------------------------------------------------------------
def test_reference_tickets_hand_out_exactly_n(tmp_path):
    run = str(tmp_path / "run")
    cont.ensure_run_dir(run)
    got = [cont.claim_reference_ticket(run, 3) for _ in range(5)]
    assert got == [0, 1, 2, None, None] and cont.claim_reference_ticket(run, 0) is None
    import torch  # noqa: F401  (write_reference_game uses torch.save)

    path = cont.write_reference_game(run, {"winner": "Village"}, 0, "v100j1s0", 7, 12.0)
    assert path.startswith(cont.reference_dir(run)) and cont.reference_games(run) == [path]
    assert cont.pool_games(run) == []                               # never in the training pool


# ----------------------------------------------------------------------------
# reports
# ----------------------------------------------------------------------------
def _metrics_run(tmp_path, now, steps=30, ref=True):
    run = str(tmp_path / "rep")
    cont.ensure_run_dir(run)
    with open(os.path.join(run, "launch.env"), "w") as f:
        f.write("export PLAYER_ARGS='--sft_reference_games 2'\nexport TRAINER_ARGS='--games_per_step 16'\n")
    rows, times = [], []
    for i in range(steps):
        t = now - 7200 + i * (7200 / steps)
        late = t > now - 3600
        rows.append({"step": i + 1, "policy_version": i, "games": 16, "village_win_rate": 0.6 if late else 0.5,
                     "werewolf_win_rate": 0.4 if late else 0.5, "mean_round_reward_per_turn": 0.002,
                     "mean_days": 2.4, "mean_speak_rate": 0.4, "step_seconds": 240, "logp_mismatch_max": 0.3,
                     "critic": {"loss": 0.2},
                     "by_role": {"Villager": {"win_rate": 0.6, "s_vote": -0.2, "s_suspicion": 0.4, "r_round": 0.1,
                                              "s_win": 0.2, "ev_round": 0.3, "ev_game": 0.1},
                                 "Werewolf": {"win_rate": 0.4, "s_vote": 0.7, "s_suspicion": 0.1, "r_round": -0.05}},
                     "language": {"overlap_rate": 0.25 if late else 0.3, "mean_utterance_words": 6.0,
                                  "interruption_rate": 0.031, "interruptions_per_day": 0.9,
                                  "utterances_per_day": 14.0, "speaking_gini": 0.45,
                                  "filler_share": 0.05, "distinct_2": 0.8},
                     "epochs": [{"kl_text": 0.05 if late else 0.04, "ppo_loss": -0.01, "conv_loss": 0.2,
                                 "ppo_clip_frac": 0.004, "grad_norm": 0.3, "bands": {"band_overlap": 0.1}}]})
        times.append({"t": t, "seconds": 240, "step": i + 1})
    with open(os.path.join(run, "learner", "metrics.jsonl"), "w") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))
    with open(os.path.join(cont.run_paths(run)["timing"], "learner_step.jsonl"), "w") as f:
        f.write("".join(json.dumps(r) + "\n" for r in times))
    if ref:
        os.makedirs(cont.reference_dir(run), exist_ok=True)
        for i in range(2):
            path = os.path.join(cont.reference_dir(run), f"v000000_h_g_{i}.pt")
            open(path, "w").close()
            os.utime(path, (now - 7300, now - 7300))                 # played before training began
        cont.atomic_write_json(os.path.join(run, "reference", "sft_summary.json"), {
            "count": 2, "games": 2, "village_win_rate": 0.5, "werewolf_win_rate": 0.5, "mean_days": 2.5,
            "language": {"overlap_rate": 0.45, "mean_utterance_words": 12.1, "interruptions_per_day": 0.5,
                         "interruption_rate": 0.02, "utterances_per_day": 11.0, "speaking_gini": 0.3},
            "by_role": {"Villager": {"win_rate": 0.5, "s_vote": -0.33, "s_suspicion": 0.3, "r_round": 0.05}}})
    return run


def test_hourly_report_has_every_agreed_section_and_two_small_graphs(tmp_path, monkeypatch):
    now = time.time()
    run = _metrics_run(tmp_path, now)
    monkeypatch.setattr(rr, "_job_gpus", lambda jid: 12)
    monkeypatch.setattr(rr, "_workers", lambda run_dir, jid: (2, 9))
    job = {"id": "4567", "state": "RUNNING", "partition": "dgxh100", "nodes": "dh-dgxh100-[1-2]",
           "end": now + 3600 * 17 + 30, "start": now - 7 * 3600, "reason": "None"}
    rep = rr.build("hourly", run, now, job=job)
    text = rep["text"]
    assert text.splitlines()[0].startswith("Werewolf RL rep hourly ") and text.splitlines()[0].endswith(": OK")
    assert "Job 4567: 12xH100 on dh-dgxh100-[1-2], 2 training + 9 playing (1 not working), 17h00m left" in text
    assert "Step at: 30 (policy v29); +15 steps in the last hour" in text or \
        "Step at: 30 (policy v29); +14 steps in the last hour" in text
    assert "Games total: 480 played and trained on (+" in text and "SFT reference 2/2" in text
    assert "Win rate (last hour): Village 60% [SFT 50%] (Villager, Seer), Werewolves 40% [SFT 50%] (Werewolf)" in text
    assert "Rewards (last hour; graph below):" in text
    assert " round reward per ballot: Villager +0.10 [SFT +0.05], Werewolf -0.05" in text
    assert " vote accuracy: Villager 40% [SFT 34%], Werewolf 85%" in text
    assert "Losses (last hour; graph below): PPO -0.0100, conversation 0.2000, critic 0.2000" in text
    assert "LLM judge: not set up yet" in text                       # written, but switched off
    assert "  interruptions: 0.9 per day, 3.1% of utterances [SFT 0.5, 2.0% | human <=6.8%]" in text
    assert "length: 14.0 utterances per day, 6.0 words each, 2.40 days per game [SFT 11.0, 12.1, 2.50" in text
    assert " !fairness: talk Gini 0.45" in text and "game balance: Village wins 60% vs SFT 50%" in text
    assert len(text) < rr.MAX_CHARS
    assert [w for _, w in rep["graphs"]] and all("graph (last 24 h, last hour shaded)" in c for _, c in rep["graphs"])
    sizes = [os.path.getsize(p) for p, _ in rep["graphs"]]
    assert len(sizes) == 2 and all(5_000 < n < 200_000 for n in sizes)  # small palette PNGs (ntfy.sh: 2 MB max)


def test_hourly_report_flags_a_stalled_job_and_alerts_once(tmp_path, monkeypatch):
    now = time.time()
    run = _metrics_run(tmp_path, now - 3 * 3600)                     # last step ~3 h ago
    monkeypatch.setattr(rr, "_job_gpus", lambda jid: 3)
    monkeypatch.setattr(rr, "_workers", lambda run_dir, jid: (2, 1))
    job = {"id": "9", "state": "RUNNING", "partition": "dgxh100", "nodes": "n", "end": now + 3600,
           "start": now - 23 * 3600, "reason": "None"}
    sent = []
    send = lambda ev, msg, run_dir, force: sent.append((ev, msg)) or True  # noqa: E731
    for t in (now, now + 3600):
        rep = rr.build("hourly", run, t, job=job, graphs=False)
        assert "NEEDS ATTENTION" in rep["text"].splitlines()[0]
        assert rep["text"].splitlines()[1].startswith(" ! stalled: no training step for ")
        rr.deliver(rep, run, send)
    assert [e for e, _ in sent] == ["report", "attention", "report"]  # the separate alert only once
    assert "Werewolf RL rep needs attention: stalled" in sent[1][1]


def test_daily_report_one_message_two_graphs_saved_and_state(tmp_path):
    now = time.time()
    run = _metrics_run(tmp_path, now)
    assert rr.due(run, now + 26 * 3600) and not rr.due(run, now)
    sent, files = [], []
    msgs = rr.send_daily(run, now, send=lambda ev, msg, run_dir, force: sent.append((ev, msg, force)) or True,
                         send_file=lambda ev, path, caption, run_dir: files.append((ev, path, caption)) or True)
    assert len(msgs) == 1 and msgs[0][0].startswith("Werewolf RL rep daily report (")
    text = msgs[0][1]
    assert "Step at: 30 (policy v29); +30 steps in this period" in text and "+480 in this period" in text
    assert "Win rate (this period): Village 55% [SFT 50%]" in text and "LLM judge: not set up yet" in text
    assert [e for e, *_ in sent] == ["report"] and sent[0][2] is True
    assert [e for e, *_ in files] == ["graph", "graph"] and "whole run, this period shaded" in files[0][2]
    assert json.load(open(os.path.join(run, "reports", "daily_state.json")))["last_t"] == now
    md = [n for n in os.listdir(os.path.join(run, "reports")) if n.startswith("daily_") and n.endswith(".md")]
    assert md and "graphs/daily_" in open(os.path.join(run, "reports", md[0])).read()
    assert not rr.due(run, now + 3600)                               # covered until the next day


# ----------------------------------------------------------------------------
# the H100 nodes run python 3.10, the login node (and these tests) 3.12
# ----------------------------------------------------------------------------
def _py312_only_fstrings(source):
    """Lines whose f-string reuses its own quotes or has a backslash inside {...} (3.12+ syntax)."""
    import io
    import tokenize

    bad, stack = set(), []
    for t in tokenize.generate_tokens(io.StringIO(source).readline):
        kind = tokenize.tok_name[t.type]
        if kind in ("STRING", "FSTRING_START") and stack:
            body = t.string.lstrip("rRbBuUfF")
            quote = body[:3] if body[:3] in ('"""', "'''") else body[:1]
            if quote in stack or "\\" in t.string:
                bad.add(t.start[0])
        if kind == "FSTRING_START":
            stack.append(t.string.lstrip("rRbBuUfF"))
        elif kind == "FSTRING_END":
            stack.pop()
    return sorted(bad)


def test_job_code_parses_on_the_nodes_python_310():
    import glob
    import sys

    if sys.version_info < (3, 12):
        pytest.skip("older pythons reject this syntax by themselves")
    assert _py312_only_fstrings("""x = f'{c['a']}'\n""") == [1] and _py312_only_fstrings("""x = f'{c["a"]}'\n""") == []
    files = glob.glob(os.path.join(REPO, "training", "werewolf_rl", "*.py")) + \
        glob.glob(os.path.join(REPO, "scripts", "training", "werewolf_continuous", "*.py"))
    assert len(files) > 10
    assert {f: b for f in files if (b := _py312_only_fstrings(open(f).read()))} == {}
