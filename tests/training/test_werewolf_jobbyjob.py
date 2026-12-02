"""Job-by-job mode (run6): multi-node player job, no queued follow-ups (each job submits its own
successor near its end), a spare job that trains or plays by the bottleneck, the SFT reference
batch, and the hourly / daily ntfy reports."""

import json
import os
import subprocess
import time

import pytest

from training.werewolf_rl import continuous as cont
from training.werewolf_rl import keeper as kp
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


def test_no_queue_mode_submits_into_holes_or_on_an_explicit_start(tmp_path):
    spec = run6_spec(tmp_path)
    roles = kp.by_role(spec, [job(1, "trainers", part="dgxh100", gpus=2, nodes=1, node="h1")])
    one_node = {"dgx": {"d1": free(8), "d2": free(3)}, "dgxh100": {}}
    queue, _, _ = kp.plan(spec, roles, one_node, {}, 0.0)
    assert queue == []                                             # players need 2 nodes with 8 free
    queue, _, _ = kp.plan(spec, roles, one_node, {}, 0.0, start=True)
    assert queue == [("players", None, 1)]                         # start.sh: wait in line for them
    two_nodes = {"dgx": {"d1": free(8), "d2": free(8)}, "dgxh100": {}}
    queue, _, _ = kp.plan(spec, roles, two_nodes, {}, 0.0)
    assert queue == [("players", None, 1)]
    # a chain that has its job (running or waiting) never gets a second one
    roles = kp.by_role(spec, [job(1, "trainers", part="dgxh100", gpus=2, nodes=1, node="h1"),
                              job(2, "players", state="PENDING", reason="Resources", node="")])
    assert kp.plan(spec, roles, two_nodes, {}, 0.0, start=True)[0] == []


def _pool(run, n, version=0):
    cont.ensure_run_dir(run)
    for i in range(n):
        open(os.path.join(cont.run_paths(run)["incoming"], f"v{version:06d}_h_g_{i}.pt"), "w").close()


def test_spare_job_trains_when_games_pile_up_else_plays(tmp_path):
    spec = run6_spec(tmp_path)
    run = spec["run_dir"]
    _pool(run, 5)
    assert kp.spare_role(run, spec) == "play"
    _pool(run, 40)
    assert kp.spare_role(run, spec) == "train"
    jobs = [job(1, "trainers", part="dgxh100", gpus=2, nodes=1, node="h1"), job(2, "players")]
    fake = FakeSlurm(jobs, {"dgxh100": {"h1": free(0), "h2": free(4, 200, 1900)}, "dgx": {"d3": free(0)}})
    summary = kp.tick(run, slurm=fake, now=1000.0, wait=False)
    argv, env = fake.submitted[-1]
    assert "--job-name=wwc-run6-gap1" in argv and "--gres=gpu:4" in argv and env["JOB_TRAIN_GPUS"] == "4"
    assert any("spare trains: fresh games are piling up" in a for a in summary["actions"]), summary["actions"]
    state = json.load(open(os.path.join(run, "keeper", "state.json")))
    assert state["gap_spare"] == {"gap1": "train"}
    # the running spare trainer is not ended as an unneeded stand-in while the chains hold their target
    gap = job(1001, "gap1", part="dgxh100", gpus=4, nodes=1, node="h2")
    taken = {"dgxh100": {"h1": free(0), "h2": free(0, 184, 1708)}, "dgx": {"d3": free(0)}}   # h2's 4 now ours
    _, cancel, _ = kp.plan(spec, kp.by_role(spec, jobs + [gap]), taken, state, 1100.0)
    assert cancel == []


# ----------------------------------------------------------------------------
# chain.sh: successor near the end, daily report, multi-node launch
# ----------------------------------------------------------------------------
def _cluster(tmp_path, player, left="4:00", nodes=1):
    """Fake Slurm commands and python for chain.sh. ``player`` is the bash body of every
    trainer/player run (``$n`` = runs so far); ``left`` is what squeue reports as time left."""
    import sys

    bin_dir, calls = tmp_path / "bin", tmp_path / "calls"
    bin_dir.mkdir()
    (bin_dir / "squeue").write_text(
        "#!/bin/bash\n"
        f'case "$*" in *"%L"*) echo {left} ;; *"-o %e"*) echo 2026-12-03T13:00:00 ;; *"-t PD"*) ;; '
        '*"-t R"*) echo "wwc-t-x gres/gpu:8" ;; esac\n')
    (bin_dir / "sbatch").write_text(f"#!/bin/bash\necho \"sbatch $*\" >> {calls}\necho 'Submitted batch job 900'\n")
    (bin_dir / "scancel").write_text(f"#!/bin/bash\necho \"scancel $*\" >> {calls}\n")
    (bin_dir / "sacct").write_text("#!/bin/bash\necho ''\n")
    (bin_dir / "nvidia-smi").write_text("#!/bin/bash\necho 'Tesla V100-SXM2-32GB, 32768 MiB'\n")
    # srun: run the task once per node, all at once, with the env Slurm sets for each task
    (bin_dir / "srun").write_text(
        "#!/bin/bash\n"
        f'echo "srun $*" >> {calls}\n'
        'while [ "${1#-}" != "$1" ]; do shift; done\n'
        f'for i in $(seq 0 $(( {nodes} - 1 ))); do SLURM_NODEID=$i CUDA_VISIBLE_DEVICES=0,1 "$@" & done; wait\n')
    (bin_dir / "python").write_text(
        "#!/bin/bash\n"
        f'if [ "$1" = -m ] && [ "$2" = training.werewolf_rl.report ]; then echo "report $*" >> {calls}; exit 0; fi\n'
        f'[ "$1" = -m ] && exec {sys.executable} "$@"\n'
        'if [ "$1" = -c ]; then case "$2" in *__version__*) echo fake;; esac; exit 0; fi\n'
        f"n=$(( $(cat {tmp_path}/runs 2>/dev/null || echo 0) + 1 )); echo $n > {tmp_path}/runs\n"
        f'echo "slot=$CHAIN_SLOT node=${{SLURM_NODEID:-0}} script=$1" >> {tmp_path}/slots\n'
        f"{player}\n")
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    run = tmp_path / "run"
    (run / "chain").mkdir(parents=True)
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", REPO=REPO, RUN_DIR=str(run), RUN_NAME="t",
               CHAIN_SCRIPT="/x/main.sbatch", CHAIN_DEPTH="0", SLURM_JOB_ID="500", SLURM_JOB_PARTITION="dgx",
               CUDA_VISIBLE_DEVICES="0", CHAIN_POLL="0.2", CHAIN_RESTART_DELAY="0", SUCCESSOR_POLL="0.2",
               GROW_POLL="1000", CHECKPOINT_DIR="c", HYPERPARAMETERS="h", MODEL_PATH="m")
    return run, calls, env


def _job(env, role, timeout=60):
    script = (f"export CHAIN_ROLE={role} SLURM_JOB_NAME=wwc-t-{role}\n"
              f"source {CHAIN_SH}\nchain_start\necho RETURNED\n")
    return subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, timeout=timeout)


def test_job_submits_its_successor_near_the_end_and_sends_the_daily_report(tmp_path):
    run, calls, env = _cluster(
        tmp_path, f'while ! grep -q PREV_JOB {tmp_path}/calls 2>/dev/null; do /bin/sleep 0.2; done; '
                  'touch "$RUN_DIR/STOP"; exit 0', left="4:00")
    env["DAILY_REPORT_ROLE"] = "trainers"
    out = _job(env, "trainers")
    assert out.returncode == 0, out.stdout + out.stderr
    log = calls.read_text()
    sb = [line for line in log.splitlines() if line.startswith("sbatch")]
    assert len(sb) == 1 and "--export=ALL,PREV_JOB=500" in sb[0] and "--dependency" not in sb[0]
    assert "--job-name=wwc-t-trainers" in sb[0] and "submitted its successor" in out.stdout
    assert "report -m training.werewolf_rl.report daily" in log and "--if_due" in log    # catch-up at start
    assert sum("daily --run_dir" in line and "--if_due" not in line for line in log.splitlines()) == 1


def test_no_successor_while_plenty_of_time_is_left(tmp_path):
    run, calls, env = _cluster(tmp_path, '/bin/sleep 1.5; touch "$RUN_DIR/STOP"; exit 0', left="20:00:00")
    out = _job(env, "players")
    assert out.returncode == 0, out.stdout + out.stderr
    assert not calls.exists() or "sbatch" not in calls.read_text()


def test_multi_node_job_runs_every_node_with_unique_slots(tmp_path):
    run, calls, env = _cluster(
        tmp_path, f'[ "$(wc -l < {tmp_path}/slots)" -ge 4 ] && touch "$RUN_DIR/STOP"; /bin/sleep 0.3; exit 0',
        left="20:00:00", nodes=2)
    env.update(SLURM_JOB_NUM_NODES="2", SLURM_GPUS_ON_NODE="2", SLURM_JOB_NODELIST="dh-dgx1-[1-2]",
               SLURM_CPUS_PER_TASK="8", TRAIN_GPUS_players="0", CUDA_VISIBLE_DEVICES="0,1")
    out = _job(env, "players")
    assert out.returncode == 0, out.stdout + out.stderr
    slots = sorted(set((tmp_path / "slots").read_text().split("\n")) - {""})
    assert slots == [f"slot={s} node={s // 2} script=scripts/training/werewolf_continuous/player.py" for s in range(4)]
    assert "srun --nodes=2 --ntasks=2 --ntasks-per-node=1 --cpus-per-task=8 --gres=gpu:2 --overlap" in calls.read_text()
    logs = sorted(os.listdir(run / "logs"))
    assert logs == [f"players_500_play{s}.log" for s in range(4)]
    assert "got 4x Tesla V100-SXM2-32GB 32768 MiB on 2 nodes dh-dgx1-[1-2]" in out.stdout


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
                     "mean_days": 2.4, "mean_speak_rate": 0.4, "step_seconds": 240, "logp_mismatch_max": 0.3,
                     "critic": {"loss": 0.2},
                     "by_role": {"Villager": {"win_rate": 0.6, "s_vote": -0.2, "s_suspicion": 0.4,
                                              "ev_round": 0.3, "ev_game": 0.1},
                                 "Werewolf": {"win_rate": 0.4, "s_vote": 0.7, "s_suspicion": 0.1}},
                     "language": {"overlap_rate": 0.25 if late else 0.3, "mean_utterance_words": 6.0,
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
            open(os.path.join(cont.reference_dir(run), f"v000000_h_g_{i}.pt"), "w").close()
        cont.atomic_write_json(os.path.join(run, "reference", "sft_summary.json"), {
            "count": 2, "games": 2, "village_win_rate": 0.5, "mean_days": 2.5,
            "language": {"overlap_rate": 0.45, "mean_utterance_words": 12.1},
            "by_role": {"Villager": {"win_rate": 0.5, "s_vote": -0.33, "s_suspicion": 0.3}}})
    return run


def test_hourly_block_has_training_games_and_talk_with_sft_and_human_bands(tmp_path):
    now = time.time()
    run = _metrics_run(tmp_path, now)
    lines = rr.hourly_block(run, now)
    text = "\n".join(lines)
    assert "Training (last h): 14 steps v16->v29" in text or "Training (last h): 15 steps v15->v29" in text
    assert "KL text 0.040->0.050" in text and "PPO -0.010 conv 0.200" in text
    assert "Village win 50%->60% [SFT 50%]" in text or "Village win 51%->60% [SFT 50%]" in text
    assert "Vill->wolf 40% [SFT 34%]" in text and "Wolf->not partner 85%" in text
    assert "overlap 0.25 [SFT 0.45 | h <=0.185]" in text and "outside the human band: overlap" in text
    assert len(text) < 2500


def test_daily_report_three_messages_saved_and_state(tmp_path):
    now = time.time()
    run = _metrics_run(tmp_path, now)
    assert rr.due(run, now + 26 * 3600) and not rr.due(run, now)
    sent = []
    msgs = rr.send_daily(run, now, send=lambda ev, msg, run_dir, force: sent.append((ev, msg, force)) or True)
    assert [t for t, _ in msgs] == ["Werewolf RL rep daily 1/3: games vs SFT", "Werewolf RL rep daily 2/3: conversation",
                                    "Werewolf RL rep daily 3/3: training health"]
    games, talk, health = (b for _, b in msgs)
    assert "30 steps (v0->v29), 480 games trained on" in games and "Village win: 55% (50%->" in games
    assert "[SFT 50%, p=" in games and "Villager: win 60%; votes on the other team 40%" in games
    assert "[SFT win 50%, votes 34%, susp 0.30]" in games
    assert "! overlap: 0.27" in talk and "[SFT 0.450 | <=0.185]" in talk and "  words/utt: 6.0" in talk
    assert "KL to SFT, text: 0.04" in health and "band_overlap 0.100" in health
    assert "critic explained variance, round/game: Villager 0.30/0.10" in health
    assert all(len(b) <= rr.MAX_CHARS for _, b in msgs) and len(sent) == 3 and all(f for *_, f in sent)
    assert json.load(open(os.path.join(run, "reports", "daily_state.json")))["last_t"] == now
    assert any(n.startswith("daily_") and n.endswith(".md") for n in os.listdir(os.path.join(run, "reports")))
    assert not rr.due(run, now + 3600)                               # covered until the next day
