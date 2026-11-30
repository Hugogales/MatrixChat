# Werewolf RL: Run2–Run4 Changes

## Scope of Change

- **Since the start of `werewolf_env` (from SFT-only MatrixChat):** **79 files, ~19,300 lines added** across 18 commits — adding the complete multi-day Werewolf game simulator, PPO/critic RL trainer, distributed multi-node trainer/player fleet, human speaking reference bands, paired cross-play evaluator & strategy probes, profiling, and unit tests.
- **Run1 → Run4 overhaul:** Replaced run1's cluster footprint, game setup, prompt/cast rules, win/vote rewards, speaking loss, KL/optimizer scoping, critic architecture, attention mask path, evaluation harness, and step logging.

---

## 1. Cluster Footprint & Self-Yielding Fleet

Files: `training/werewolf_rl/keeper.py`, `scripts/training/werewolf_continuous/{chain.sh,start.sh,README.md}`.

- **Reserved minimum:** **2 H100 trainers** (`CHAINS="h100:dgxh100:2"`, `TRAIN_GPUS=all`).
- **Borrowing extra GPUs:** Any extra GPUs beyond the 2-H100 minimum run as **player-only** gap jobs (`0 train, N play`) across `dgxh100` and `dgx`.
- **Automatic give-back:** Every gap job checks Slurm every 30 s and immediately releases its GPUs (and cancels its queued follow-ups) if another user is waiting on `Resources` or `Priority`.

---

## 2. Game Rules & Strategy Rewards

Files: `training/werewolf_rl/game.py`, `training/werewolf_rl/rewards.py`.

| Change | Flag | Effect |
|---|---|---|
| 7-player 2W + Seer table | `--num_players 7 --num_werewolves 2 --seer` | 2 Werewolves (shared role visibility + private night talk + both cast night-kill ballots), 1 Seer (private night look + dedicated `ROLE_IDS["Seer"]=1` slot), 4 Villagers. |
| Parity win condition | `--werewolves_win parity` | Werewolves win as soon as living Werewolves ≥ living Village. |
| Shorter discussion cap | `--max_discussion_columns 400` | Down from 600 (~1/3 shorter capped days). |
| Active Werewolf vote reward | built-in | +1 for voting Village/Seer, −1 for voting the partner Werewolf (previously always 0 with 1 Werewolf). |
| Zero-sum win split | `--win_split 1` | Each team splits ±1 (Werewolves ±0.5 each, Village ±0.2 each); table sums to 0. |
| Lot-draw expectation | `--win_lot_expected 1` | Tie-break lot finishes score the expected outcome across tied draws (50/50 flip → 0) instead of rewarding luck. |
| System-fact XML tags | `--system_tag system` (default) | Wraps all ground-truth game-system facts & phase prompts (role cards, night death announcements, vote prompts/results, Seer prompt/result, Werewolf night prompt) in space-padded `<system> ... </system>` tags so Qwen3-4B-Instruct separates verified game facts from player speech without triggering `<\|im_end\|>` EOS or newline yield tokens (`""` disables). |
| Fixed cast (shuffled per game) | `--fixed_names Alice,Brian,Clara,David,Emily,Frank,Hannah` | Validates single-token names via `resolve_fixed_names()` and shuffles seats/roles every game so players learn consistent cast grounding without seat bias. |
| Table rules & alive roster | `--table_rules_prompt` | Injects explicit player roster and exact role counts (`2 Werewolves, 1 Seer, 4 Villagers. No other roles exist.`) after intros, and appends `Alive: ...` to Day 2+ death announcements. |
| Name-first Day ballots | `--ballot_order name_first` | Formats Day votes as `I think the Werewolf is <target> because ...` so the target token is cleanly localized at the start of the vote. |
| Name-only Night kills | `--kill_order name_only` | Emits `Tonight I want to kill <target>.` with no noisy night-kill chatter. |
| Sentence-boundary turn ending | `--turn_end sentence --free_turn_tokens 25` | Prevents the speak head from cutting off speakers mid-sentence; allows finishing a sentence cleanly up to a 25-token cap. |

---

## 3. Critic Architecture & Training Schedule

Files: `training/werewolf_rl/critic.py`, `training/werewolf_rl/core.py`, `training/werewolf_rl/ppo.py`, `training/werewolf_rl/distributed.py`.

- **Role-aware input:** Added the player's own role one-hot (Villager / Seer / Werewolf) to the critic's game-state features (`14 → 17` inputs).
- **Critic warm-up (`--critic_warmup_steps 30`):** First 30 steps train only the critic while the policy stays frozen on SFT and no new weights are published.
- **Split text-vs-speak KL (`--beta_kl 0.02 --kl_speak 0 --kl_log_every 10`):** Applies SFT KL regularization only to text/vote tokens (`kl_speak=0`) so the speak head can move freely from SFT's ~96% overlap into human speaking bands while text stays coherent. Tuned from `0.2` (which over-clamped LoRA at `kl_text=0.0048` in `run3`) to `0.02` in `run4` (allowing LoRA updates with `kl_text≈0.02–0.03`). When `--beta_kl 0`, skips the SFT reference pass on 9 of 10 steps and still logs fp32 KL every `--kl_log_every` steps.
- **Activity-only speaking-loss scope (`--conv_grad_scope activity_only --activity_lr 5e-5`):** Detaches human-band speaking gradients from LoRA so `conv_loss` trains the activity/speak head on its own grad clip and LR without drowning out PPO gradients on LoRA.
- **Architecture (`2.44M → 2.94M` params, 100% detached from policy):**
  - Replaced single LayerNorm + scalar softmax-averaged taps with **per-layer `RMSNorm(2560)` → per-layer `Linear(2560 → 192, bias=False)`** across Qwen3-4B layers `[9, 18, 27, 36]`, **concatenated** to `[U, 768]`.
  - Encoded 17 game features via `17 → 64 → 64` `SiLU` MLP, concatenated to `[U, 832]`, fused via `Linear(832 → 512) + SiLU`.
  - Replaced the 1-layer trunk with **2 × zero-initialized pre-norm residual blocks** (`x + Dropout(0.1)(SiLU(Linear(RMSNorm(x))))`), followed by `RMSNorm(512)` and two value heads (`V_round`, `V_game`).
- **Per-role advantage normalization:** Kept `RoleConditionedEMA` with independent slots for Villager, Seer, and Werewolf.

---

## 4. Human Speaking Bands & Direct Speaking Loss

Files: `training/werewolf_rl/conv_metrics.py`, `scripts/analysis/werewolf_human_bands.py`, `diagnostics/human_bands/`, `training/werewolf_rl/rewards.py`, `training/werewolf_rl/ppo.py`.

- **Human reference bands:** Computed mean and ±1/±2 SD bands from 133 human Werewolf-Among-Us training games across utterance length, short-utterance share, overlap, interruptions, silence, speaking share/Gini, distinct-2, filler share, naming rate, and self-repetition (`diagnostics/human_bands/human_bands.json`, `overview.png`).
- **Human-band direct speaking loss (`--conv_loss_mode bands`, replacing run1's floor penalty):**
  - Differentiable in the speak head's \(q = P(\text{speak})\) with a dead-zone hinge (`0.0` inside human k=2 band, quadratic to 3 SD outside, linear beyond) and detached denominators to prevent rate-gaming:
    - `overlap_rate` ≤ `0.185` (per player-day)
    - `interruption_rate` ≤ `0.068` (day-level, allowing occasional `"I agree"` backchannels at `0.0` penalty)
    - `mean_utterance_tokens` ∈ `[4.5, 22.0]` (catches 1–3-token burst collapse and monologues)
    - `short_utterance_share` ≤ `0.45` (utterances ≤ 3 tokens)
    - `relative_share` ∈ `[0.10, 1.90]` (player-count normalized, with symmetric log penalty `--band_rel_share_mode log`)
    - `max_utt_tokens` tail guard past `35` tokens
    - `silence_fraction` ≤ `0.202` (per day)
- **Filler unlikelihood (`filler_penalty_targets`):** Zero when an agent's top non-exempt token share is ≤ `18%`; applies targeted vocab unlikelihood when exceeded.
- **Invalid-vocabulary unlikelihood (`--lambda_invalid_vocab 0.3`):** Token-level unlikelihood loss on unambiguous off-table names from `RANDOM_NAME_POOL` (excluding English-word names and active table names) and One Night Ultimate Werewolf non-existent roles (`Tanner`, `Robber`, `Troublemaker`, `Insomniac`, `Drunk`, `Hunter`, `Minion`, `Mason`, `Doppelganger`, `Bodyguard`, `Witch`, `Cupid`, covering both single-token and multi-token prefix continuations). Flows into LoRA even under `conv_grad_scope=activity_only` and is logged as `invalid_vocab`. In `run4`, cut off-table name hallucinations from `~24%` (`run3`) / `6.8%` (`v0`) to `0.6%` and ONUW role mentions from `~4%` to `0.49%` within 20 RL steps.

---

## 5. Rollout Performance

Files: `model/masks.py`, `diagnostics/run2_profile/REPORT.md`.

- **Fast new-column attention mask:** Rewrote `build_matrix_causal_mask_new_column_queries` to construct `[B, 1, A, S]` directly in \(O(A \cdot S)\) instead of building the full \(O(S^2)\) mask and slicing the last `A` rows (**15–22% late-game player speedup** on H100 and V100, bit-for-bit identical).
- **Profiling baseline recorded (`diagnostics/run2_profile/REPORT.md`):** Verified SDPA default on H100/V100 and measured end-to-end game and PPO-step timings.

---

## 6. Evaluation, Logging & Tests

Files: `training/werewolf_rl/core.py`, `training/werewolf_rl/distributed.py`, `training/werewolf_rl/game.py`, `scripts/eval/werewolf_crossplay.py`, `scripts/training/train_werewolf_rl.py`, `tests/`.

- **Paired cross-play & strategy probes (`scripts/eval/werewolf_crossplay.py`, `DualTable` in `game.py`):**
  - Plays two distinct checkpoints against each other in the same shared game (one model controls Village + Seer, the other controls Werewolves) over identical seeded deals (`rl_village` vs `rl_wolves`), reporting paired win-rate deltas, both-sides wins, and McNemar's test.
  - Extracts zero-sum-invariant strategy probes: `p_vote_wolf` vs chance, `Seer P(wolf)` / `Seer P(vill)` after inspecting a target, `Wolf P(partner)` (friendly-fire rate), and `Wolves agree` (unanimous night kills).
- **Per-step telemetry (`learner/metrics.jsonl`):**
  - `language`: batch averages for all human-band metrics plus an `out_of_band` list.
  - `by_role`: `Villager`, `Seer`, and `Werewolf` breakdown of `win_rate`, `s_vote`, `s_suspicion`, `s_win`, `ev_round`, and `ev_game`.
  - Loss components: `ppo_loss`, `conv_loss`, `filler`, `invalid_vocab`, all 7 `band_*` hinges, `critic.loss`, `critic.ev_round`, `critic.ev_game`, `grad_norm`, `activity_grad_norm`, and fp32 KL (`kl_text` / `kl_speak`).
- **Decoded transcript snapshots:** Saves lightweight decoded game transcripts (no rollout tensors) to `RUN_DIR/samples/step_NNNNNN.json` at step 1 and every 5 steps.
- **Test coverage:** Expanded unit tests across masks, Option A critic, human-band speaking loss, filler & invalid-vocab unlikelihood, fixed cast / table rules / `name_only` kills, 2W+Seer end-to-end, `DualTable` cross-play, rewards, warm-up, split KL, human metrics, and GPU yielding.

---

## Run4 Launch Flags

```bash
GAME_ARGS="--num_players 7 --num_werewolves 2 --seer --werewolves_win parity --max_discussion_columns 400 --turn_end sentence --free_turn_tokens 25 --system_tag system --fixed_names Alice,Brian,Clara,David,Emily,Frank,Hannah --table_rules_prompt --ballot_order name_first --kill_order name_only"
TRAINER_ARGS="--games_per_step 16 --save_every 1 --keep_last 3 --beta_kl 0.02 --kl_speak 0 --kl_log_every 10 --critic_warmup_steps 30 --win_split 1 --win_lot_expected 1 --conv_loss_mode bands --conv_grad_scope activity_only --activity_lr 5e-5 --band_rel_share_mode log --lambda_invalid_vocab 0.3"
```
