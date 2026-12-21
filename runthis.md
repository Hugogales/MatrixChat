# Run this: Werewolf RL, one job at a time

How to run the always-on Werewolf RL training on Rosie under the admins' rules. One 24 h job runs
at a time, and nothing queues or restarts jobs on its own. A script on your Windows PC submits
each next job after the previous one has ended. **Tell the Rosie admins it is automated** (agreed when
this was built).

* **Rosie side** (`scripts/training/werewolf_continuous/`):
  * `start.sh` writes the run's settings once and submits the first job.
  * `next_job.sh` is the only thing that ever submits a job.
* **Windows side** (`scripts/windows/werewolf_runner/`): `WerewolfRunner.ps1`:
  * keeps the MSOE VPN connected;
  * watches Rosie over SSH;
  * runs `next_job.sh` within 5 minutes after each job ends.

---

## 1. What happens every day

1. **A job runs for 24 h.** It's one Slurm job on **one partition**. A job can't mix H100s and V100s:
   Rosie's QOS `chain` counts a mixed job as two jobs and refuses it.
   * Each GPU either trains (`trainer.py`) or plays games (`player.py`).
   * Every day's job resumes training from the run's last checkpoint.
2. **When it ends, the Windows runner notices within 5 minutes and runs `next_job.sh run6`.** That
   script:
   1. sends the **daily ntfy report**: one message plus a rewards graph and a losses graph,
      covering the whole job (section 1a). The same text and graphs are saved in
      `checkpoints/werewolf_rl/continuous/run6/reports/`;
   2. looks at what is free and submits the next job:

      | Free right now (usable: GPUs + 4 CPUs + 48 GB each) | The job takes | Train / play |
      |---|---|---|
      | 3 or more H100 | every free H100 (both H100 nodes if both have free GPUs) | 2 train, the rest play |
      | otherwise 5 or more V100 | every free V100 | 4 train, the rest play |
      | otherwise | queues a 3-H100 job and waits in line | 2 train, 1 play |

   3. sends an ntfy message:
      * "submitted job N, 12xH100 on …: 2 train, 10 play, for 24 h", or, when nothing is free,
      * "queued job N … Slurm's estimated start: …".
3. **During a job:**
   * an **hourly ntfy report** in the same format as the daily one, covering the last hour
     (section 1a);
   * a separate **"needs attention"** alert when a problem first appears (section 1a);
   * a **"job started"** alert.
4. **The first job** plays **64 SFT reference games** with the untouched baseline before any
   training (a few games per player GPU, so well under an hour). All reports compare against these games.

### 1a. What the reports show

The hourly and daily reports have the same parts. Numbers are for the last hour (hourly) or since
the last daily report (daily); `[SFT x]` is the same number for the 64 SFT reference games.

| Part | What it says |
|---|---|
| Title line | `OK` or `NEEDS ATTENTION`. When it needs attention, each reason follows on a line starting with `!` |
| Job | hourly: the running job's GPUs, how many train and play, time left. Daily: GPU-hours of the day's jobs |
| Step at | the current training step and policy version, steps in the period, minutes per step |
| Games total | games played and trained on since the run started (+ in the period); SFT reference progress |
| Win rate | Village vs Werewolves. A role wins exactly when its team wins, so Villager and Seer share the Village rate |
| Rewards | per role: round reward per ballot, vote accuracy, suspicion score, game reward (S_win); round reward per turn |
| Losses | PPO, conversation, critic, KL to SFT (text, speak), gradient norm, clip fraction |
| LLM judge | "not set up yet" (see below) |
| Conversation | **interruptions** (per day and % of utterances), **length** (utterances per day, words each, days per game), **fairness** (talk Gini, and game balance vs SFT). Human ranges in brackets, `!` = outside them |

**Graphs.** Two pictures follow each report as ntfy attachments, each with 6 panels:
* rewards: win rate, round reward, vote accuracy, suspicion, S_win, round reward per turn;
* losses: PPO, conversation, critic, KL to SFT, gradient norm, clip fraction/approx KL.

What they cover:
* **hourly** graphs show the last 24 h, with the last hour shaded;
* **daily** graphs show the whole run, with the day shaded;
* dashed lines are SFT.

Each picture is a compressed PNG of about 50–150 KB. Anonymous ntfy.sh (no token) allows 2 MB
per file and 20 MB stored, and deletes attachments after 3 h. The pictures stay in
`run6/reports/graphs/`: hourly ones for 48 h, daily ones for good.

**"Needs attention"** (limits agreed on 12-20, in `training/werewolf_rl/attention.py`):
* **Stalled / crashing:**
  * no training step for 30 min while the job runs. This doesn't count during the SFT batch,
    while paused, or in the job's first 30 min;
  * 3 or more process crash-restarts within an hour;
  * a `gave_up`.
* **Games collapsed** (32+ games in the period):
  * one team wins 85% or more;
  * the Village win rate is 30+ points from SFT;
  * a role's vote accuracy is 15+ points below SFT (p < 0.05).
* **Plateau:** every reward, win-rate/vote and loss line is flat over the last 12 h vs the 12 h
  before. Flat means no significant change (p > 0.05) and under 5% change. It needs 24 h of
  training first.

The report's title line always shows the verdict. A separate high-priority alert goes out the
first time a problem appears, and again only after it clears and comes back (at most once a day
per problem). The daily report also lists what the hourly checks flagged during the day.

**LLM judge** (written, switched off): `training/werewolf_rl/judge.py` scores a few decoded games
per report, 0–3, on three groups of axes, with the repo's existing judge (Llama-4-Scout,
`scripts/search/judge.py`):
* turn-taking (the 5 existing axes);
* Werewolf strategy;
* fairness of talk.

To switch it on:
1. Check the judge server with
   `python -m training.werewolf_rl.judge --run_dir checkpoints/werewolf_rl/continuous/run6`.
2. Uncomment the two `judge` lines in `run_report.build`.

**If something breaks** (a process crashes 3 times in a row soon after starting, or a node has no
working Python), **the job ends at once and frees its GPUs**, with a `gave_up` alert. The Windows
runner then submits the next job as usual. It always resubmits, so a broken setup will show up as
repeated `gave_up` alerts. Fix it (section 5), or stop the run.

---

## 2. One-time setup on Rosie

Log in to Rosie, then:

```bash
cd ~/MatrixChat
source .venv/bin/activate
scripts/training/werewolf_continuous/start.sh run6
```

`start.sh run6` reads `scripts/training/werewolf_continuous/runs/run6.env`:
* the baseline: `checkpoints/adaptcleanv3_cand_00003/best_probe`;
* run5's exact game and trainer flags;
* 64 SFT reference games;
* failures end the job.

It writes the run folder `checkpoints/werewolf_rl/continuous/run6/` and **submits the first job**
through `next_job.sh`. Running it again is safe: while the run has a job it submits nothing.

Phone alerts use `~/.config/werewolf_rl/notify.env` (ntfy), the same as before.

---

## 3. One-time setup on the Windows PC

The PC must **stay logged in and unlocked**, because the runner clicks GlobalProtect and the
sign-in window. Once a minute the runner moves the mouse one pixel and back, so the screen doesn't
turn off.

1. **Copy the folder** `scripts/windows/werewolf_runner/` from the repo to the PC, for example to
   `C:\werewolf_runner\`. Use `git clone`/`git pull` of the repo, or copy the `.ps1` files and `.env.example`.
2. **Create `.env`.** Copy `.env.example` to `.env` in the same folder and fill in:
   * `ROSIE_PASSWORD`: your Rosie password;
   * `VPN_PIN`: the PIN the Microsoft sign-in asks for.

   Check the rest:
   * `ROSIE_USER=doleckis@ad.msoe.edu`, `ROSIE_HOST=dh-mgmt4.hpc.msoe.edu`;
   * `GP_SHORTCUT` (the default GlobalProtect shortcut path);
   * `RUN_NAME=run6`.

   `.env` is plain text. Keep it on your PC only; git ignores it.
3. **Try it by hand first** (PowerShell, in that folder):
   ```powershell
   Install-Module Posh-SSH -Scope CurrentUser        # once
   powershell -ExecutionPolicy Bypass -File .\WerewolfRunner.ps1
   ```
   * **Watch it connect the VPN:**
     1. it starts GlobalProtect (bottom-right, above the tray) and clicks **Connect**;
     2. in the Microsoft sign-in window (middle of the screen) it clicks the e-mail field, then the
        autofill suggestion below it;
     3. it types the PIN and presses Enter;
     4. it waits until Rosie answers.
   * **Then it should log:**
     * `SSH: connecting to doleckis@ad.msoe.edu@dh-mgmt4.hpc.msoe.edu`;
     * `Rosie: job N running until HH:MM; next check HH:MM` (or it submits, if the run has no job).

   Stop it with Ctrl+C.
4. **Install it to start at every logon:**
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\Install-WerewolfRunner.ps1
   ```
   This registers the Scheduled Task **WerewolfRunner** (at logon, hidden, restarted if it stops)
   and starts it. It also registers **WerewolfRunnerStopGP**, which the runner uses to stop
   GlobalProtect's service. That needs administrator rights, so accept the one UAC prompt.
   * Remove both from an administrator PowerShell:
     `Unregister-ScheduledTask -TaskName WerewolfRunner, WerewolfRunnerStopGP -Confirm:$false`.
   * See whether it's running with `Get-ScheduledTask WerewolfRunner`.

**After updating `WerewolfRunner.ps1`,** restart it: Ctrl+C and run it again, or, if it's installed,
run `Install-WerewolfRunner.ps1` again. The job on Rosie isn't affected.

**What the runner does, in a loop:**
* **Screen:** move the mouse one pixel and back once a minute, also while waiting to retry the VPN.
* **VPN:**
  * if Rosie isn't reachable for 30 s, shut GlobalProtect down completely (the app `PanGPA.exe` and
    the service `PanGPS.exe`), start it again and connect as above;
  * do the same **23 h 20 min after each connect**, before GlobalProtect's "will deactivate in 30 min" popup.
* **SSH:** keep one Posh-SSH session (reconnect if it drops). Run
  `next_job.sh run6 --status` every 5–15 minutes (random within that range, never less than 5),
  and right after the running job's end time.
* **Submitting:** when the run has no job, run `next_job.sh run6`. If the run has a `STOP` file it
  doesn't submit.

**Logs:** `logs\runner_YYYYMMDD.log` next to the script. When a sign-in step can't find what it
needs, the runner also saves a full-screen screenshot (`logs\*_gp_connect.png`,
`*_signin_window.png`, `*_pin_window.png`, `*_after_pin.png`, `*_vpn_error.png`); for the Connect step it also writes
`logs\*_gp_tree.txt`, every element Windows sees in GlobalProtect's windows. Check them if the VPN
step fails. `Inspect-GlobalProtect.ps1` (same folder) shows the same on demand without clicking
anything.

---

## 4. Everyday commands (on Rosie, in `~/MatrixChat`)

| To… | Run |
|---|---|
| see the run (GPUs, training, games) | `scripts/training/werewolf_continuous/status.sh run6` |
| print the hourly / daily report now (not sent) | `python -m training.werewolf_rl.report hourly --run_dir checkpoints/werewolf_rl/continuous/run6` (or `daily`; add `--send` to send it) |
| see the run's job / what would be submitted | `scripts/training/werewolf_continuous/next_job.sh run6 --status` / `--dry_run` |
| submit the next job by hand (only if none is running) | `scripts/training/werewolf_continuous/next_job.sh run6` |
| pause for a code update (the job keeps its GPUs) | `scripts/training/werewolf_continuous/stop.sh run6 --pause`, change the code, then `start.sh run6` |
| stop for good | `scripts/training/werewolf_continuous/stop.sh run6 --now` |
| resume after a stop | `scripts/training/werewolf_continuous/start.sh run6` (removes `STOP`, submits a job if there's none) |
| analyze the games | `python scripts/eval/analyze_werewolf_games.py --run run6` |

* **The STOP file:** `stop.sh` writes `run6/STOP`, and the Windows runner then stops submitting
  (`Rosie: the run is stopped`). `start.sh` removes it.
* **What `--now` does:** it also cancels the running job. Without `--now`, the running job keeps
  going until its 24 h end.

---

## 5. When something goes wrong

| Symptom | What to do |
|---|---|
| `gave_up` alert: a process crashed 3 times, the job ended | Read the log named in the alert (`run6/logs/main_<job>_<train/play><slot>.log`). Fix it; the runner submits the next job anyway. To pause the loop meanwhile: `stop.sh run6`. |
| "no working python on dh-dgx1-…" | V100 nodes need the torch-cu126 overlay (see `scripts/training/werewolf_continuous/README.md`, "Python on the GPU nodes"). |
| Windows log: `VPN: no Connect control in N GlobalProtect window(s)` | The runner saved `logs\<time>_gp_connect.png` (screenshot) and `logs\<time>_gp_tree.txt` (what Windows sees inside GlobalProtect). Also check `GP_SHORTCUT` in `.env`. To look yourself: open the GlobalProtect panel (not connected), then run `powershell -ExecutionPolicy Bypass -File .\Inspect-GlobalProtect.ps1` (writes `logs\<time>_gp_inspect.txt` + `.png`), and `... -File .\Inspect-GlobalProtect.ps1 -Hover` while holding the mouse over Connect (writes `logs\<time>_gp_hover.txt`). Send those files and I'll adjust the matching. |
| `VPN: no sign-in window` / `no PIN window` | The sign-in window's title or layout differs from what the runner expects (any window titled "Sign in", "Login", "Microsoft" or "MSOE"). Send the screenshot; I'll adjust the matching. |
| `VPN: ended the app only, not the PanGPS service` | The WerewolfRunnerStopGP task is missing. Run `Install-WerewolfRunner.ps1` again and accept the administrator prompt. |
| Windows log: `SSH: ... error` | Wrong `ROSIE_PASSWORD`, or the VPN dropped (the runner reconnects on its own). |
| `queued job …` alert and it waits long | Every H100/V100 is busy. The queued 3-H100 job starts when 3 free up; nothing else to do. |
| You want the old behaviour (hold GPUs idle on failure) | `HOLD_ON_FAILURE=1` in `runs/run6.env`, then `start.sh run6`. |

---

## 6. What changed (and what was removed)

* **Removed: everything that queued or re-submitted jobs on its own.**
  * the 14-deep follow-up chains;
  * the job that submitted its own successor;
  * the keeper's cron job and its "gap"/"spare" jobs that grabbed and gave back extra GPUs.

  `python -m training.werewolf_rl.keeper tick` and `install-cron` now refuse to run.
* **New:**
  * `next_job.sh` / `training/werewolf_rl/next_job.py`: one job, every usable free GPU of one
    partition, submitted only when the run has no job.
  * Multi-node jobs start one step per node with exactly that node's GPUs. This was tested on Rosie
    with a 3-GPU, 2-node probe.
* **Kept:**
  * restarting a crashed trainer or player inside the running job (no new job);
  * pause/resume;
  * the hourly and daily ntfy reports (new format and graphs since 12-20, section 1a);
  * the SFT reference batch.
* **Changed: failure behaviour.** A broken job now ends and frees its GPUs, instead of holding them
  idle.

**Not tested yet:**
* the Windows runner, which can only run on your PC (section 3, step 3);
* a full real run6 job: nothing has been submitted for run6 yet. `start.sh run6` submits the first one.
