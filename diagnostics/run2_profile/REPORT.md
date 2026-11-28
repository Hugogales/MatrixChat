# Run2 profiling report

The profiling agent stopped before writing this report, so it was written afterwards from its saved measurements (`logs/*.json`, `logs/*.out`, `traces/`).

- **Data:** 6 fresh 7-player SFT games (2 Werewolves, Seer, parity, 600-column cap) played on an H100, plus 2 on a V100.
- **Jobs:** 304911, 304915, 304918, 304930-304932 and 304937, one GPU at a time (see `TRAINING_RUN_LOG.md`).
- **Code:** a frozen snapshot in `src/`.

**The RL code already uses SDPA** (`attn_implementation="sdpa"` in `training/werewolf_rl/game.py`), which runs PyTorch's memory-efficient kernel. Eager attention runs out of memory on an 80 GB H100 at these lengths (it tries to allocate 48 GB), so "switch to SDPA" is not a speed-up still available. The baseline below is SDPA.

## Games

| | H100 (bf16) | V100 (fp16) |
|---|---|---|
| Columns per game | 2,074-3,096 (2-3 days) | 2,877-2,985 |
| Flattened length (columns x 7) | 14.5k-21.7k positions | about 20k |
| Seconds per game | 114-236 (mean 175) | 386-402 |
| ms per column | 62-89 | 146 |
| Share of time in the model's forward pass | about 97% | about 97% |
| Winners | 4 Werewolves, 2 Village | 1 / 1 |

Python-side sampling is about 2% of play time, so players are limited entirely by the GPU forward pass.
- **Early and mid-game:** limited by kernel-launch overhead, about 45 ms per column on the H100.
- **Late game** (21k positions): limited by attention. Attention takes about 33 of the 86 ms per column; most of the rest is `repeat_kv` copies and KV-cache concatenation.

## One training step (6 games, 2 PPO epochs, 1 GPU)

| Phase | H100, SDPA (s) | H100, FlexAttention active-first (s) |
|---|---|---|
| Old-policy pass (prep) | 14.1 | 5.3 |
| Reference pass (prep) | 14.1 | 5.3 |
| PPO forward (2 epochs) | 28.3 | 10.8 |
| PPO backward (2 epochs) | 92.7 | 35.5 |
| File I/O, optimizer, checkpoint | 4.5 | 4.6 |
| **Total** | **153.7** | **61.5** |
| Peak memory, prep / PPO | 19.5 / 23.7 GB | 14.9 / 22.8 GB |

- **Where the time goes:** backward is about 60% of the step (gradient checkpointing recomputes the forward), and the forward passes take most of the rest. Critic, advantages and the optimizer are under 0.1 s.
- **Without the reference pass** (`--beta_kl 0`, now in the code): SDPA 139.6 s (-9%), FlexAttention 56.2 s.
- **V100, SDPA:** the same 6-game step took about 12.3 minutes (737 s), about 4.8x slower than the H100. Its checkpoint save then failed because Jinja2 isn't installed in the Python the profiler used on that node (PEFT writes a model card). Check the run's actual Python before using V100 trainers.

## Attention options (accuracy compared with SDPA)

| Option | H100 speed | Exact? | Notes |
|---|---|---|---|
| SDPA, memory-efficient (current) | baseline | yes | the only fast option on V100 |
| SDPA via cuDNN | about 1.5x faster training | yes, but log-probs differ up to 0.25 at 21k positions | H100 only |
| FlexAttention, active players first | **2.6x faster training**, faster prep | mathematically yes; log-prob difference vs SDPA is mean 0.009, max 0.14 (bf16 rounding noise; SDPA vs eager is mean 0.010) | needs padding to a multiple of 128 (otherwise an illegal memory access in backward) and length buckets (30-60 s compile per new length). **Can't run on the V100 nodes:** the Triton compiler needs glibc 2.34, which their Ubuntu 20.04 lacks. |
| Eager | slower, out of memory at full length in training | yes | |

**Rounding noise already exists:** players' recorded log-probs differ from the trainer's recomputation by mean 0.011 (6% of actions differ by more than 0.05; max 0.23) in bf16 on the H100. So FlexAttention adds no more noise than the system already has.

## Player-side options (late game, about 21k positions)

| Option | H100 ms/col | V100 ms/col | Exact? |
|---|---|---|---|
| SDPA (current) | 92 | 202 | yes |
| SDPA + faster mask building | 78 | 157 | yes (masks identical) |
| Eager + faster mask building | 72 | 151 | yes |
| KV compaction (drop keys no player can see) | 45 | 143 | **no**: next-token log-probs differ up to 0.17 (H100) |

## Recommendations

1. **Keep:** the reference pass dropped with `--beta_kl 0` (9% of a step), and the 400-column day cap. Games become about 2/3 as long, which shortens play and every training pass; the gain is somewhat more than proportional, because late-game attention grows faster than linearly.
2. **Use FlexAttention (active-first, padded, length-bucketed) for H100 trainers:** a 2.6x training speed-up, the biggest win measured. It only works on the H100s, so either train on H100s only, or keep the V100 trainers on SDPA and accept bf16-level ratio noise between kernels. Risk: the profiler hit several torch 2.6 compiler bugs on the way, so this needs a careful implementation and tests in `model/matrix_qwen.py`.
3. **Use V100s mainly as players, not trainers.** They are about 2.2x slower than an H100 at playing, but about 4.8x slower at training.
4. **Add the faster mask building to players:** exact, and 15-22% faster in the late game on both GPU types.
5. **Don't:**
   - reuse the players' recorded log-probs in place of the old-policy pass: the mismatch above would add ratio noise, and that pass also produces the critic's hidden states;
   - use KV compaction, which isn't exact.
6. **Not measured** (the agent stopped first): two player processes sharing one GPU, which might help the launch-limited early game; and a decode-attention variant that avoids the `repeat_kv` copies.
