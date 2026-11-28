# Werewolf RL: changes for run2

Run1 (816 steps) was no better than SFT. Its speech collapsed into 1-3-token bursts and "point" filler, the floor penalty was gamed, and the strategy signal stayed flat. The admins also cancelled it for holding too many GPUs. This note lists what has changed since, what it should buy, and what is still open. The full plan is in the Cursor plan "Werewolf RL run2 redesign".

## 1. Cluster footprint: give back every GPU beyond the minimum

Files: `training/werewolf_rl/keeper.py`, `scripts/training/werewolf_continuous/chain.sh`.

- The chains still hold their configured GPUs. Any job that puts a partition above the chains' combined GPU target is now a "gap" job, on every partition (before, only jobs on the extra partitions were):
  - it checks every 30 s whether anyone is waiting, and gives its GPUs back if so;
  - its queued follow-up jobs are cancelled, so it doesn't renew itself.
- New placement is blocked on partitions where we already hold the target.

## 2. Game and rewards

Files: `training/werewolf_rl/rewards.py`, `training/werewolf_rl/game.py`.

| Change | Flag | What it does |
|---|---|---|
| Table | `--num_players 7 --num_werewolves 2 --seer` | 2 Werewolves, 1 Seer, 4 Villagers |
| Early end | `--werewolves_win parity` | Werewolves win as soon as they are at least as many as everyone else |
| Shorter days | `--max_discussion_columns 400` | was 600 |
| Werewolf vote reward | none (already in the code) | +1 for voting a Villager or the Seer, -1 for voting the partner. Run1 had 1 Werewolf, so this signal was always zero; with 2 it is live. |
| Zero-sum win | `--win_split 1` | each team splits its ±1 (Werewolves ±0.5 each, Village ±0.2 each); the table sums to 0 |
| No reward for luck | `--win_lot_expected 1` | a game settled by lot at its last vote scores the expected outcome over the possible draws (a 50/50 flip scores 0), when every draw would have ended the game |

Each day's record now also lists the tied candidates, and the game record includes the win rule.

## 3. Loss and critic

Files: `training/werewolf_rl/core.py`, `critic.py`, `ppo.py`, `distributed.py`, `scripts/training/train_werewolf_rl.py`.

| Change | Flag | What it does |
|---|---|---|
| KL removed | `--beta_kl 0` | no KL term in the loss, and the SFT-reference forward pass is skipped |
| KL still watched | `--kl_log_every 10` | every 10th step the reference pass still runs, so KL is logged as a drift warning only |
| Critic knows the role | always on | the player's own role (one-hot) is added to the critic's game features (14 to 17 inputs). Run1 critic checkpoints no longer load; run2 starts fresh. |
| Critic warm-up | `--critic_warmup_steps 30` | the first steps train only the critic. The policy stays frozen and no new weights are published, so players keep using SFT. |
| Critic logging | always on | each step's metrics include `critic.loss` and the explained variance of the round and win heads, overall and per role |

**Critic size:** about 2.44M parameters, against roughly 4B in the policy. Detached hidden states from layers 9, 18, 27 and 36 of Qwen3-4B (width 2560) are each normalized and projected to 224 dimensions, then combined with learned weights. The game features (17) pass through a small 2-layer network to 32. Together they go through a 2-layer 256-wide trunk into two value heads (round reward and win reward). Nothing flows back into the policy.

**Kept as is:** per-role advantage normalization (`RoleConditionedEMA`), which already follows SPIRAL: a running mean and variance per role.

**Decided against for now:**
- a centralized critic that sees hidden information (risk of bias under partial information);
- a third critic head for conversation (conversation becomes a direct loss instead, section 5).

## 4. Human speaking reference

New files: `training/werewolf_rl/conv_metrics.py`, `scripts/analysis/werewolf_human_bands.py`, `diagnostics/human_bands/`.

- Metric functions that work on both human games and RL game recordings:
  - utterance length;
  - short-utterance share;
  - overlap and interruption rates, overlap length;
  - silence gaps and each player's own gap between turns;
  - speaking share and its Gini;
  - distinct-2, filler share;
  - naming rate;
  - self-repetition;
  - day length.
- Bands come from the 133 training games of Werewolf-Among-Us: the mean and ±1/±2 standard deviations (log scale for skewed metrics), with a suggested band and side for each metric. The overview figure is `diagnostics/human_bands/overview.png`.
- Typical human values:
  - median utterance 5-6 words;
  - about 20% of utterances are 2 words or fewer ("I agree" is normal);
  - overlap on about 5% of a player's speaking time.
- **Data caveats:**
  - human days are one One Night Werewolf day of about 1,400 columns, so day length is monitored only;
  - timestamps are whole seconds, so overlap and interruption are used as upper limits only;
  - silence is capped at 8 columns by the converter, so its band uses k=1.
- **Bug found, not yet fixed:** `data/adapters/werewolf.py` doesn't notice that 38 of the 40 Ego4D games restart their timestamps halfway through, so their two clips overlap in the SFT training data. The bands use the corrected timeline.

## 5. Performance

Nothing has been measured yet; the profiling job is running (`diagnostics/run2_profile/`). Estimates from run1's timing, where a step was 149 s: two gradient passes of about 46 s each, plus about 44 s of prep (the old-policy and reference passes).

| Change | Expected effect |
|---|---|
| Skip the reference pass (`--beta_kl 0`) | removes roughly half of prep, about 20 s per step (~13%); it still runs on 1 step in 10 for KL logging |
| Critic warm-up | warm-up steps skip both gradient passes, about 55 s instead of 149 s, for the first 30 steps only |
| 600 to 400 columns per day | about a third fewer discussion columns on days that hit the cap (all of run1's SFT first days did). Players and every forward pass get shorter, and eager attention's memory grows with the square of the length. |
| SDPA attention (planned) | exact, not an approximation. Uses the memory-efficient kernel, because our custom mask and the V100s rule out FlashAttention-2. The speed-up is pending the profile; players and trainers must switch together. |

## 6. Tests

New tests cover:
- the role features;
- training without KL;
- the reference-pass and warm-up schedule;
- explained variance;
- a full warm-up step on two CPU trainers (policy unchanged, no new weights published);
- the Werewolf partner vote;
- the zero-sum win split;
- lot-decided outcomes;
- the human metrics (10 tests);
- the GPU give-back (3 tests).

All 76 tests in the Werewolf test files pass.

## 7. Still open before run2

1. The banded speaking loss, built directly into the conversation term (proposed design):
   - speaking metrics come from the speak head's probabilities on the states the game visited;
   - text metrics use the existing unlikelihood terms;
   - the human bands set the dead zone, with no penalty inside the band.
2. The LLM judge (a large local model, used for logging and alerts only) and the four-level logging layout: judge, then language metrics against the bands, then loss and reward terms, then a per-role table.
3. Check 2 Werewolves + Seer from end to end in a few real games.
4. Speed-ups the profile justifies, then a 100-200 step pilot, reading the decoded transcripts.

## Run2 launch flags so far

```bash
--num_players 7 --num_werewolves 2 --seer --werewolves_win parity --max_discussion_columns 400 \
--beta_kl 0 --kl_log_every 10 --critic_warmup_steps 30 --win_split 1 --win_lot_expected 1
```
