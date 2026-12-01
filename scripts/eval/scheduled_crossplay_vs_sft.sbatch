#!/bin/bash
#SBATCH --job-name=ww-xplay-run5-sft
#SBATCH --partition=dgx
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=03:00:00
#SBATCH --exclude=dh-dgx1-1
#SBATCH --output=logs/slurm/ww_sched_xplay_%j.out
#SBATCH --error=logs/slurm/ww_sched_xplay_%j.err

# Scheduled paired RL-vs-SFT Werewolf cross-play comparison.
# Submit with e.g.:
#   sbatch --begin=now+9hours --export=ALL,RUN_NAME=run5 scripts/eval/scheduled_crossplay_vs_sft.sbatch
#
# At runtime, snapshots the latest policy_v*.pt from RUN_DIR/weights/ into
# RUN_DIR/milestones/ so keep_last rotation cannot remove it mid-eval, runs
# 48 paired deals x 2 modes (96 games) against SFT v0 using RUN_DIR's exact
# game_config.json, writes summary.json + REPORT.txt (including a Day-1
# side-channel check), and sends an optional ntfy alert.
set -euo pipefail

REPO="${REPO:-$PWD}"
cd "$REPO"

RUN_NAME="${RUN_NAME:-run5}"
RUN_DIR="${RUN_DIR:-checkpoints/werewolf_rl/continuous/$RUN_NAME}"
NUM_SEEDS="${NUM_SEEDS:-48}"
SEED_START="${SEED_START:-100000}"
MODES="${MODES:-rl_village,rl_wolves}"
GPUS_PER_SHARD="${GPUS_PER_SHARD:-1}"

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

# Snapshot the newest live policy checkpoint into RUN_DIR/milestones/
LATEST_WEIGHTS="$(ls -1 "$RUN_DIR"/weights/policy_v*.pt 2>/dev/null | sort | tail -n 1 || true)"
if [ -z "$LATEST_WEIGHTS" ]; then
  echo "ERROR: No policy_v*.pt found in $RUN_DIR/weights/" >&2
  exit 1
fi
BASE_NAME="$(basename "$LATEST_WEIGHTS")"
VER_TAG="${BASE_NAME#policy_}"
VER_TAG="${VER_TAG%.pt}"
mkdir -p "$RUN_DIR/milestones"
RL_WEIGHTS="$RUN_DIR/milestones/$BASE_NAME"
cp -f "$LATEST_WEIGHTS" "$RL_WEIGHTS"

OUT_DIR="diagnostics/werewolf_crossplay/${RUN_NAME}_${VER_TAG}_vs_sft"
mkdir -p "$OUT_DIR/logs"
ln -sfn "${RUN_NAME}_${VER_TAG}_vs_sft" "diagnostics/werewolf_crossplay/${RUN_NAME}_latest_vs_sft"

echo "[sched-xplay] $(date '+%F %T') host=$(hostname -s) job=$SLURM_JOB_ID"
echo "[sched-xplay] RUN_DIR=$RUN_DIR RL_WEIGHTS=$RL_WEIGHTS OUT_DIR=$OUT_DIR"
echo "[sched-xplay] NUM_SEEDS=$NUM_SEEDS MODES=$MODES GPUS_PER_SHARD=$GPUS_PER_SHARD"

IFS=',' read -ra GPU_LIST <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
NGPUS="${#GPU_LIST[@]}"
NUM_SHARDS=$(( NGPUS / GPUS_PER_SHARD ))
if [ "$NUM_SHARDS" -lt 1 ]; then
  echo "ERROR: NGPUS=$NGPUS < GPUS_PER_SHARD=$GPUS_PER_SHARD" >&2
  exit 1
fi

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
  CUDA_VISIBLE_DEVICES="$DEV_ENV" python scripts/eval/werewolf_crossplay.py \
    --run_dir "$RUN_DIR" \
    --rl_weights "$RL_WEIGHTS" \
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

python scripts/eval/werewolf_crossplay.py --out_dir "$OUT_DIR" --summarize_only | tee "$OUT_DIR/REPORT.txt"

# Append Day-1 vs Day-2+ side-channel & strategic vote verification to REPORT.txt
python - "$OUT_DIR" "$RL_WEIGHTS" <<'PY' | tee -a "$OUT_DIR/REPORT.txt"
import glob, json, os, sys

out_dir, rl_weights = sys.argv[1], sys.argv[2]
print("\n=== Day-1 vs Day-2+ Side-Channel & Strategy Audit ===")
print(f"Checkpoint: {rl_weights}")
for mode in ("rl_village", "rl_wolves"):
    fps = sorted(glob.glob(os.path.join(out_dir, mode, "*.json")))
    if not fps:
        continue
    d1_vw = d1_vt = d2_vw = d2_vt = d1_wp = d1_wt = w_ag = w_tot = 0
    for fp in fps:
        g = json.load(open(fp))
        rmap = dict(zip(g["names"], g["roles"]))
        wolves = {n for n, r in rmap.items() if r == "Werewolf"}
        for ph in g.get("phases", []):
            if ph.get("phase") == "day":
                day = ph["day"]
                for v in ph.get("votes", []):
                    vr, tr = rmap.get(v["voter"]), rmap.get(v["target"])
                    if vr in ("Villager", "Seer"):
                        if day == 1:
                            d1_vt += 1; d1_vw += int(tr == "Werewolf")
                        else:
                            d2_vt += 1; d2_vw += int(tr == "Werewolf")
                    elif vr == "Werewolf" and day == 1:
                        d1_wt += 1; d1_wp += int(v["target"] in wolves and v["target"] != v["voter"])
            elif ph.get("phase") == "night":
                kvs = ph.get("kill_votes", [])
                if len(kvs) == 2:
                    w_tot += 1; w_ag += int(kvs[0].get("target") == kvs[1].get("target"))
    print(f"  {mode:11s} (n={len(fps):2d}): D1 Vill->W={100*d1_vw/max(d1_vt,1):4.1f}% (ch 33.3%) | "
          f"D2+ Vill->W={100*d2_vw/max(d2_vt,1):4.1f}% | D1 Wolf->P={100*d1_wp/max(d1_wt,1):4.1f}% (ch 16.7%) | "
          f"W_kill_agree={100*w_ag/max(w_tot,1):4.1f}% ({w_ag}/{w_tot})")
PY

# Optional ntfy summary notification (no-op if notify.env is not configured)
SUMMARY_LINE="$(python - "$OUT_DIR/summary.json" "$RUN_NAME" "$VER_TAG" <<'PY' 2>/dev/null || true
import json, sys
s = json.load(open(sys.argv[1]))
rv = s["modes"].get("rl_village", {})
rw = s["modes"].get("rl_wolves", {})
p = s.get("paired", {}).get("rl_village_vs_rl_wolves", {})
print(f"Cross-play {sys.argv[2]} {sys.argv[3]} vs SFT: rl_village={100*rv.get('village_win_rate',0):.1f}% vs rl_wolves={100*rw.get('village_win_rate',0):.1f}% (delta={p.get('village_delta_pp',0):+.1f}pp, {p.get('rl_won_both_sides',0)}-{p.get('sft_won_both_sides',0)}, p={p.get('mcnemar_p_two_sided',1):.3f})")
PY
)"
if [ -n "$SUMMARY_LINE" ]; then
  python -m training.werewolf_rl.notify send --event status --run_dir "$RUN_DIR" --force "$SUMMARY_LINE" || true
fi

exit "$FAIL"
