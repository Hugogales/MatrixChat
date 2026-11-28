# Werewolf RL: Combined Changes Report (Beginning → `run2_pilot`)

This report combines the full `werewolf_env` arc from the very beginning (SFT-only MatrixChat at `debbbcc`) through run1 and every change made for **run2 / `run2_pilot`** (`d32b32e` through `HEAD`).

---

## 0. How Big the Change Is Since the Very Beginning

| Milestone | Commits | Files changed | Lines added / removed | What existed at that point |
|---|---|---|---|---|
| **Start of branch (`debbbcc`)** | baseline | — | — | SFT MatrixChat (Qwen3-4B + LoRA + GRU dynamic state) with no Werewolf game loop, no RL, and no continuous cluster fleet. |
| **Phase 1: Game engine & RL v1 (`d3f9e81` → `ae96009`)** | 5 commits | ~50 files | ~12,700 `+` / ~1,300 `-` | Built the full multi-day Werewolf simulator (`training/werewolf_rl/game.py`), 3-pillar reward/PPO trainer (`rewards.py`, `critic.py`, `ppo.py`, `core.py`), file-coordinated distributed trainer/player fleet (`distributed.py`, `continuous.py`, `keeper.py`, `report.py`, `notify.py`), analysis tools (`analyze_werewolf_games.py`), and `run1` (816 steps). |
| **Phase 2: GPU sharing & yielding (`e42701d` → `dc7450a`)** | 2 commits | 8 files | 520 `+` / 56 `-` | Added automatic GPU give-back on all partitions when another user is waiting on `Resources`/`Priority`, plus `docs/WEREWOLF_CONTINUOUS_TRAINING.md`. |
| **Phase 3: Run2 redesign — Part 1 (`d32b32e`)** | 1 commit | 40 files | 5,253 `+` (1,615 code + 3,638 bands JSON) / 53 `-` | 7-player 2W+1S parity rules, zero-sum win split & lot expectation, `--beta_kl 0` + periodic KL logging, critic role one-hot & 30-step warmup, 133-game human speaking bands (`conv_metrics.py`, `diagnostics/human_bands/`). |
| **Phase 4: Run2 redesign — Part 2 (`a070280` → `HEAD`)** | 4 commits | 17 files | 820 `+` / 93 `-` | Default 2-H100 trainer + yielding player gap fleet, H100/V100 profiling report (`diagnostics/run2_profile/REPORT.md`), **Option A** EAGLE-3/Medusa critic (2.94M params), **human-band direct speaking loss (`L_conv`) + filler unlikelihood**, exact \(O(A \cdot S)\) fast new-column mask, per-role & human-band logging + periodic decoded transcript samples, and `run2_pilot` launch. |
| **Total since `debbbcc`** | **12 commits** | **77 files** | **~17,800 `+` / ~33 `-`** (net) | From zero RL code to a complete, self-yielding, profiled, human-band-constrained distributed multi-agent RL system with **100 passing tests**. |
| **Total run2 overhaul (`dc7450a` → `HEAD`)** | **5 commits** | **48 files** | **6,066 `+` (2,428 code) / 139 `-`** | Replaced run1's failing fleet footprint, reward structure, floor penalty, critic architecture, attention mask path, and observability end-to-end. |

---

## 1. Why Run2 Replaced Almost Every Piece of Run1

Run1 (816 steps) did not beat SFT:
1. **Language collapse:** Speech collapsed into 1–3-token bursts and `"point"` filler spam; agents gamed the old floor penalty.
2. **Flat strategy signal:** 1 Werewolf left the Werewolf vote reward permanently zero, coin-flip lot wins injected pure luck into win rewards, and the un-warmed critic did not know its own role.
3. **Cluster footprint:** Run1 held too many non-yielding GPUs and was cancelled by cluster admins.
4. **Slow & opaque steps:** Steps took ~149 s with an unused KL reference pass, \(O(S^2)\) per-token mask materialization during rollout generation, and no per-role or human-band telemetry.

---

## 2. Cluster Footprint & Self-Yielding Fleet (`dc7450a`, `a070280`)

Files: `training/werewolf_rl/keeper.py`, `scripts/training/werewolf_continuous/{chain.sh,start.sh,README.md}`, `tests/training/test_werewolf_keeper.py`.

- **Default footprint shrunk to 2 H100s:** `CHAINS="h100:dgxh100:2"` (2 H100 trainers always kept; `TRAIN_GPUS=all`).
- **All extra GPUs are player-only gap jobs that self-yield:** Up to 3 gap slots on `dgxh100` and `dgx` borrow idle H100s/V100s exclusively as **players** (`0 train, N play`), check Slurm every 30 s for any other user pending on `Resources`/`Priority`, and immediately give back the GPUs (and cancel any queued gap follow-ups) the moment someone else needs them.
- **Node Python launcher fixed:** Installed missing `numpy`/`tqdm`/`pyyaml`/`psutil` into `~/.local/lib/python3.12/site-packages` and created `~/.local/share/werewolf_rl/venv-nodes/bin/python` so both H100 (`/usr/bin/python3`) and V100 (`/usr/local/miniforge/miniforge3/bin/python`) nodes run `torch 2.6.0+cu124` cleanly.

---

## 3. Game Rules & Strategy Rewards (`d32b32e`, `f0a54ec`)

Files: `training/werewolf_rl/rewards.py`, `training/werewolf_rl/game.py`.

| Change | Flag | What it does |
|---|---|---|
| 7-player 2W + Seer table | `--num_players 7 --num_werewolves 2 --seer` | 2 Werewolves (who see each other's cards & private night talk, and both cast night-kill ballots), 1 Seer (private night look + dedicated `ROLE_IDS["Seer"]=1` slot), 4 Villagers. Verified end-to-end in decoded games and unit tests. |
| Parity win condition | `--werewolves_win parity` | Werewolves win as soon as living Werewolves ≥ living Village. |
| Shorter discussion cap | `--max_discussion_columns 400` | Down from 600 (~1/3 shorter days, reducing quadratic attention cost and rollout latency). |
| Active Werewolf vote reward | built-in | +1 for voting Village/Seer, −1 for voting the partner Werewolf (was always 0 in run1's 1-wolf game; now live). |
| Zero-sum win split | `--win_split 1` | Each team splits ±1 (Werewolves ±0.5 each, Village ±0.2 each); table sums to 0. |
| Lot-draw expectation | `--win_lot_expected 1` | Games decided by a tie-break lot score the expected outcome across tied draws (50/50 flip → 0) instead of rewarding coin-flip luck. |

---

## 4. Critic Upgrade: Option A (EAGLE-3 Concat + Medusa Residual Trunk) (`d32b32e`, `f0a54ec`)

Files: `training/werewolf_rl/critic.py`, `training/werewolf_rl/core.py`, `training/werewolf_rl/distributed.py`.

- **Role awareness:** Added the player's own role one-hot (Villager / Seer / Werewolf) to the critic's game-state features (`14 → 17` inputs).
- **Critic warm-up (`--critic_warmup_steps 30`):** First 30 steps train only the critic while the policy stays frozen and players keep sampling from SFT, preventing noisy early value estimates from corrupting the policy.
- **KL-off with drift monitoring (`--beta_kl 0 --kl_log_every 10`):** Skips the SFT reference forward pass on 9 of 10 steps (saving ~20 s/step) while still computing and logging fp32 KL (`ref_lp.float() - cur_lp.float()`) every 10th step as a drift monitor.
- **Architecture upgrade (`2.44M → 2.94M` params, still 100% detached from policy):**
  - Replaced the single shared LayerNorm + scalar softmax-weighted average of layers `[9, 18, 27, 36]` with **per-layer `RMSNorm(2560)` → per-layer `Linear(2560 → 192, bias=False)` → concatenate `[U, 768]`** (EAGLE-3 style, keeping early syntax/speaker features distinct from deep intent/suspicion features).
  - Encoded 17 game features via 2-layer `SiLU` MLP → `[U, 64]`, concatenated to `[U, 832]`, fused via `Linear(832 → 512) + SiLU`.
  - Replaced the shallow 1-layer trunk with **2 × zero-initialized pre-norm Medusa-style residual blocks** (`x + Dropout(0.1)(SiLU(Linear(RMSNorm(x))))`, starting as exact identity with nonzero step-1 gradient via `SiLU'(0) = 0.5`), followed by `RMSNorm(512)` and two heads (`V_round`, `V_game`).
- **Kept:** Per-role advantage normalization (`RoleConditionedEMA`) with separate slots for Villager, Seer, and Werewolf.

---

## 5. Human Speaking Reference & Direct Human-Band Speaking Loss (`d32b32e`, `f0a54ec`)

Files: `training/werewolf_rl/conv_metrics.py`, `scripts/analysis/werewolf_human_bands.py`, `diagnostics/human_bands/`, `training/werewolf_rl/rewards.py`, `training/werewolf_rl/ppo.py`.

- **Human reference bands (133 games of Werewolf-Among-Us):** Measured utterance length (median 5–6 words), short-utterance share (~20% ≤ 2 words), overlap (~5%), interruptions, speaking share/Gini, silence, distinct-2, filler share, naming rate, and self-repetition (`diagnostics/human_bands/human_bands.json` + `overview.png`). Also uncovered (not yet fixed in SFT data) a timestamp-reset bug in `data/adapters/werewolf.py` affecting 38/40 Ego4D games; human bands use the corrected timeline.
- **Replaced run1's gameable floor penalty with `band_speaking_loss` (`--conv_loss_mode bands`, default):**
  - Differentiable in the speak head's \(q = P(\text{speak})\) with a smooth **dead-zone hinge** (`0.0` inside human k=2 band, quadratic up to 3 SD outside, linear past 3 SD so gradients stay bounded).
  - Covers 7 speaking axes with detached denominators (anti-gaming):
    1. `overlap_rate` (≤ 0.185 per player-day)
    2. `interruption_rate` (≤ 0.068 **day-level**, matching human sample size so an occasional `"I agree"` backchannel costs `0.0`)
    3. `mean_utterance_tokens` (`[4.5, 22.0]` — catches both 1–3-token burst collapse and monologues while keeping SFT's 10–20-token turns free)
    4. `short_utterance_share` (≤ 0.45 for ≤ 3 tokens)
    5. `relative_share` (`[0.10, 1.90]`, player-count normalized)
    6. `max_utt_tokens` (tail guard > 35 tokens)
    7. `silence_fraction` (≤ 0.202 per day)
  - **Filler unlikelihood (`filler_penalty_targets`):** Zero penalty when an agent's top non-exempt token share is ≤ 18% (human k=2 `15.8%` + headroom); applies vocab unlikelihood targeted at the spammed token when exceeded.

---

## 6. Profiling & Fast New-Column Attention Mask (`71665fc`, `f0a54ec`)

Files: `diagnostics/run2_profile/REPORT.md`, `model/masks.py`, `tests/model/test_masks.py`.

- **Full H100 + V100 profiling completed (`REPORT.md`):**
  - Confirmed `sdpa` is already default and 4–10× faster/leaner than `eager`.
  - Measured player rollout speed (~1.9–3.0 min/game on H100, ~14.7 min/game on V100) and PPO step breakdown (~149 s on 1 H100 SDPA vs ~57 s with padded active-first FlexAttention — deferred until after the pilot).
  - Identified that `build_matrix_causal_mask_new_column_queries` was materializing the entire \(O(S^2)\) attention mask on every generated column just to slice the last `A` rows.
- **Implemented exact fast new-column mask (`model/masks.py`):** Builds `[B, 1, A, S]` directly in \(O(A \cdot S)\), verified bit-for-bit identical to the full mask across fp32/bf16/fp16 and visibility rules (**15–22% late-game player speedup** on both H100 and V100).

---

## 7. Observability, Logging & Tests (`d32b32e`, `f0a54ec`, `c8a8142`)

Files: `training/werewolf_rl/core.py`, `training/werewolf_rl/distributed.py`, `scripts/training/train_werewolf_rl.py`, `TRAINING_RUN_LOG.md`, `tests/`.

- **Structured per-step metrics (`learner/metrics.jsonl`):**
  - `language`: batch averages of all human-band metrics plus an explicit `out_of_band` alert list.
  - `by_role`: per-role breakdown (`Villager`, `Seer`, `Werewolf`) of `win_rate`, `s_vote`, `s_suspicion`, `s_win`, `ev_round`, `ev_game`.
  - Loss & reward decomposition: `ppo_loss`, `conv_loss`, `filler`, all 7 `band_*` hinges, `critic.loss`, `critic.ev_round`, `critic.ev_game`, and fp32 KL (every 10 steps).
- **Periodic decoded transcript snapshots:** Automatically saves lightweight decoded game transcripts (without rollout tensors) to `RUN_DIR/samples/step_NNNNNN.json` at step 1 and every 5 steps for qualitative inspection.
- **Test suite expanded to 100 passing tests:** Covers mask exactness, Option A critic architecture/detachment, anti-gaming band speaking loss, filler unlikelihood, 2W+Seer end-to-end flow, zero-sum/lot rewards, critic warmup, KL-off schedule, human metrics, and GPU yielding.

---

## 8. Live `run2_pilot` Launch Configuration & Deferred Items

Launched at `checkpoints/werewolf_rl/continuous/run2_pilot` from `checkpoints/adaptcleanv3_cand_00003/best_probe` on 2 H100 trainers (`h100`) + 18 self-yielding player GPUs (`gap1` 6×H100, `gap2` 4×H100, `gap3` 8×V100):

```bash
GAME_ARGS="--num_players 7 --num_werewolves 2 --seer --werewolves_win parity --max_discussion_columns 400"
TRAINER_ARGS="--games_per_step 16 --save_every 1 --keep_last 3 --beta_kl 0 --kl_log_every 10 --critic_warmup_steps 30 --win_split 1 --win_lot_expected 1 --conv_loss_mode bands"
```

**Still deferred for after the pilot (based on pilot evidence):**
1. **Active-first padded FlexAttention on H100 trainers** (~2.5× PPO step speedup from `REPORT.md`).
2. **Local LLM judge** for qualitative logging/alerts (design to be discussed next).
3. **Critic Option B (cross-turn attention)** — only if warmup `ev_round`/`ev_game` shows Option A is capacity-limited.
4. **SFT Ego4D clip-reset fix** in `data/adapters/werewolf.py` (for any future SFT refresh).
