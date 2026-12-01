#!/bin/bash
#SBATCH --job-name=ww-crossplay
#SBATCH --partition=dgx
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=03:00:00
#SBATCH --exclude=dh-dgx1-1
#SBATCH --output=logs/slurm/ww_crossplay_%j.out
#SBATCH --error=logs/slurm/ww_crossplay_%j.err

# Paired RL-vs-SFT (or RL-vs-RL) Werewolf cross-play benchmark.
# Splits allocated GPUs into 2-GPU pairs (1 GPU for RL, 1 GPU for opponent)
# by default on 32GB V100s (GPUS_PER_SHARD=2) for zero OOM risk, or 1 GPU
# per shard on 80GB H100s (GPUS_PER_SHARD=1).
set -euo pipefail

REPO="${REPO:-$PWD}"
cd "$REPO"

RUN_DIR="${RUN_DIR:-checkpoints/werewolf_rl/continuous/run3}"
RL_WEIGHTS="${RL_WEIGHTS:?Set RL_WEIGHTS to policy_v*.pt}"
OPP_WEIGHTS="${OPP_WEIGHTS:-}"
OUT_DIR="${OUT_DIR:?Set OUT_DIR for cross-play output}"
NUM_SEEDS="${NUM_SEEDS:-48}"
SEED_START="${SEED_START:-100000}"
MODES="${MODES:-rl_village,rl_wolves}"
GPUS_PER_SHARD="${GPUS_PER_SHARD:-2}"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

VENV="${JOB_VENV:-$HOME/.local/share/werewolf_rl/venv-nodes}"
OVERLAY="${JOB_TORCH_OVERLAY:-$HOME/.local/share/werewolf_rl/torch-cu126}"
CHECK='import torch, numpy, transformers
x = torch.randn(64, 64, device="cuda", dtype=torch.float16)
torch.nn.functional.scaled_dot_product_attention(x[None, None], x[None, None], x[None, None]).sum().item()'

if [ -x "$VENV/bin/python" ] && timeout 180 "$VENV/bin/python" -c "$CHECK" >/dev/null 2>&1; then
  export PATH="$VENV/bin:$PATH" VIRTUAL_ENV="$VENV"
elif [ -x "$VENV/bin/python" ] && [ -d "$OVERLAY" ] && PYTHONPATH="$OVERLAY${PYTHONPATH:+:$PYTHONPATH}" \
    timeout 180 "$VENV/bin/python" -c "$CHECK" >/dev/null 2>&1; then
  export PATH="$VENV/bin:$PATH" VIRTUAL_ENV="$VENV" PYTHONPATH="$OVERLAY${PYTHONPATH:+:$PYTHONPATH}"
else
  echo "ERROR: No working CUDA python found on $(hostname -s)" >&2
  exit 1
fi

echo "[crossplay] host=$(hostname -s) python=$(command -v python) PYTHONPATH=${PYTHONPATH:-}"
echo "[crossplay] RUN_DIR=$RUN_DIR RL_WEIGHTS=$RL_WEIGHTS OUT_DIR=$OUT_DIR NUM_SEEDS=$NUM_SEEDS MODES=$MODES"

mkdir -p "$OUT_DIR/logs"

IFS=',' read -ra GPU_LIST <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
NGPUS="${#GPU_LIST[@]}"
NUM_SHARDS=$(( NGPUS / GPUS_PER_SHARD ))
if [ "$NUM_SHARDS" -lt 1 ]; then
  echo "ERROR: NGPUS=$NGPUS < GPUS_PER_SHARD=$GPUS_PER_SHARD" >&2
  exit 1
fi

echo "[crossplay] allocated $NGPUS GPUs (${GPU_LIST[*]}) -> $NUM_SHARDS shard(s) x $GPUS_PER_SHARD GPU(s)"

PIDS=()
for ((s=0; s<NUM_SHARDS; s++)); do
  if [ "$GPUS_PER_SHARD" -eq 2 ]; then
    G0="${GPU_LIST[$((2*s))]}"
    G1="${GPU_LIST[$((2*s+1))]}"
    DEV_ENV="$G0,$G1"
    DEV_ARGS=(--device cuda:0 --opp_device cuda:1)
  else
    G0="${GPU_LIST[$s]}"
    DEV_ENV="$G0"
    DEV_ARGS=(--device cuda:0)
  fi
  OPP_ARGS=()
  [ -n "$OPP_WEIGHTS" ] && OPP_ARGS=(--opp_weights "$OPP_WEIGHTS")
  CUDA_VISIBLE_DEVICES="$DEV_ENV" python scripts/eval/werewolf_crossplay.py \
    --run_dir "$RUN_DIR" \
    --rl_weights "$RL_WEIGHTS" \
    "${OPP_ARGS[@]}" \
    --out_dir "$OUT_DIR" \
    --num_seeds "$NUM_SEEDS" \
    --seed_start "$SEED_START" \
    --modes "$MODES" \
    --shard_id "$s" \
    --num_shards "$NUM_SHARDS" \
    "${DEV_ARGS[@]}" \
    > "$OUT_DIR/logs/shard_${s}.log" 2>&1 &
  PIDS+=($!)
done

FAIL=0
for pid in "${PIDS[@]}"; do
  if ! wait "$pid"; then
    FAIL=1
  fi
done

python scripts/eval/werewolf_crossplay.py --out_dir "$OUT_DIR" --summarize_only
exit "$FAIL"
