# Sourced by main.sbatch: one job of an always-on Werewolf RL run.
#
# Job by job (Rosie QOS "chain": one job at a time, at most 24 h). Nothing in here ever submits
# or queues a job: scripts/training/werewolf_continuous/next_job.sh submits every job, after the
# previous one has ended (run by hand, or by the Windows runner -- see runthis.md).
#
# Slurm copies a batch script when it is submitted; this file is read when each job starts, so
# fixes and the run's settings (RUN/launch.env, written by start.sh) reach it too.
#
# chain_start: the whole job; it never returns. It reads RUN/launch.env, runs the guard (STOP
#   file), sends the "got GPUs" alert, starts the hourly-report watcher, then runs the GPUs:
#   * one node: chain_run_node directly (this batch step holds every GPU of the node);
#   * several nodes: one `srun` step per node, each with exactly that node's GPUs (the job asks
#     for a total --gpus, so nodes can hold different counts), running chain_node_start.
# chain_run_node: trainer.py on the job's first JOB_TRAIN_TOTAL GPU slots (numbered across nodes),
#   player.py on the rest. A crashed process is restarted inside the job, up to 3 times in a row
#   (one that ran CHAIN_HEALTHY_RUN (1800) s or more before failing starts the count again).
#
# When something breaks for good (a process crashed 3 times in a row, a node where no python
# runs torch on the GPU, every process stopped), the job ENDS and frees its GPUs (HOLD_ON_FAILURE
# defaults to 0): the next job comes from next_job.sh. HOLD_ON_FAILURE=1 keeps the old
# hold-the-GPUs-idle behaviour.
#
# Pausing: while RUN/PAUSE exists (stop.sh --pause) no trainer or player runs, but the job keeps
# its GPUs; when start.sh removes PAUSE every GPU starts again with the code then on disk.
#
# Needs (exported by next_job.sh): REPO RUN_DIR RUN_NAME CHAIN_ROLE; JOB_TRAIN_TOTAL.

chain_start() {
  local hold="" g
  cd "$REPO" || exit 1
  export USER="${USER:-$(id -un)}"
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  if [ -f "$RUN_DIR/launch.env" ]; then
    # shellcheck disable=SC1091
    source "$RUN_DIR/launch.env"
  fi
  echo "[chain:$CHAIN_ROLE] $(date '+%F %T') job $SLURM_JOB_ID on ${SLURM_JOB_NODELIST:-$(hostname)} (${SLURM_JOB_NUM_NODES:-1} node(s)), ${JOB_TRAIN_TOTAL:-?} trainer GPU(s)"
  mkdir -p "$RUN_DIR/chain/holding"
  rm -f "$RUN_DIR/chain/holding/${CHAIN_ROLE}_"*  # idle marks left by earlier jobs
  _chain_env
  "$CHAIN_PY3" -m training.werewolf_rl.continuous guard --run_dir "$RUN_DIR" --role "$CHAIN_ROLE" --prev_job ""
  g=$?
  if [ "$g" -ne 0 ]; then
    echo "[chain:$CHAIN_ROLE] not running (guard exit $g; STOP file?)"
    exit 0
  fi
  if [ -n "${CHAIN_ENV_ERROR:-}" ] && [ "${SLURM_JOB_NUM_NODES:-1}" -le 1 ]; then
    echo "[chain] $CHAIN_ENV_ERROR"
    if ! _chain_holds; then
      chain_notify gave_up "Werewolf RL ${RUN_NAME:-?}: job $SLURM_JOB_ID on $(hostname -s): $CHAIN_ENV_ERROR The job ends and frees its GPUs. See README 'Python on the GPU nodes'."
      exit 1
    fi
    hold="$CHAIN_ENV_ERROR"
  fi
  _chain_gpu_alert "$hold"
  _chain_report_watch </dev/null >> "$RUN_DIR/logs/hourly_report.log" 2>&1 &
  # shellcheck disable=SC2064  # expand the pid now
  trap "kill $! 2>/dev/null || true" EXIT
  if [ "${SLURM_JOB_NUM_NODES:-1}" -gt 1 ]; then
    _chain_launch_nodes "$hold"
  else
    _chain_main "$hold"
  fi
  exit $?
}

# HOLD_ON_FAILURE=1 keeps a broken job's GPUs idle until its time limit; the default (0) ends it.
_chain_holds() {
  [ "${HOLD_ON_FAILURE:-0}" = 1 ]
}

# _chain_end_job WHY: end this whole job now (every node), freeing its GPUs.
_chain_end_job() {
  echo "[chain:$CHAIN_ROLE] $(date '+%F %T') ending job $SLURM_JOB_ID: $1"
  scancel "$SLURM_JOB_ID" 2>/dev/null || true
}

# The GPU indices Slurm gave this job on each node: "node count" lines from `scontrol show job -d`
# (GRES=gpu:2(IDX:0-1) or gpu:h100:2(IDX:...)).
_chain_node_gpus() {
  scontrol show job -d "$SLURM_JOB_ID" 2>/dev/null | awk '
    /^ *Nodes=/ {
      node = ""; n = 0
      for (i = 1; i <= NF; i++) {
        if ($i ~ /^Nodes=/) node = substr($i, 7)
        if ($i ~ /^GRES=/ && match($i, /gpu(:[A-Za-z0-9_-]+)?:[0-9]+/)) {
          s = substr($i, RSTART, RLENGTH); sub(/.*:/, "", s); n = s
        }
      }
      if (node != "") print node, n
    }'
}

# _chain_launch_nodes [HOLD]: one srun step per node, each holding that node's GPUs, numbered
# so the job's trainer slots come first. Returns when every node's step has ended.
# (CHAIN_NODE_ENTRY replaces chain_node_start in each step: used by the launch probe.)
_chain_launch_nodes() {
  local hold="${1:-}" node n base=0 idx=0 pids=() rc=0 names
  names="$(scontrol show hostnames "$SLURM_JOB_NODELIST" 2>/dev/null)"
  while read -r node n; do
    [ -z "$node" ] && continue
    for host in $(scontrol show hostnames "$node" 2>/dev/null || echo "$node"); do
      [ "${n:-0}" -gt 0 ] || continue
      echo "[chain:$CHAIN_ROLE] $(date '+%F %T') node $host: $n GPU(s), slots $base-$((base + n - 1))"
      # The job's own --gpus / --cpus-per-gpu / --mem-per-gpu settings (inherited as SLURM_* variables)
      # make a step pinned to a non-first node wait forever (probe 2026-12-17): drop them and ask for
      # exactly this node's GPUs, CPUs and memory.
      CHAIN_HOLD_REASON="$hold" CHAIN_SLOT_BASE="$base" CHAIN_NODE_TAG="n$idx" \
        env -u SLURM_GPUS -u SLURM_CPUS_PER_GPU -u SLURM_MEM_PER_GPU -u SLURM_GPUS_PER_NODE \
        srun --nodes=1 --ntasks=1 --nodelist="$host" --gres="gpu:$n" --cpus-per-task="$(( n * ${CPUS_PER_GPU:-4} ))" \
        --mem="$(( n * ${MEM_PER_GPU_GB:-48} ))G" --overlap --kill-on-bad-exit=0 --export=ALL \
        bash -c 'source "$REPO/scripts/training/werewolf_continuous/chain.sh" && eval "${CHAIN_NODE_ENTRY:-chain_node_start}"' &
      pids+=($!)
      base=$((base + n))
      idx=$((idx + 1))
    done
  done < <(_chain_node_gpus)
  if [ "${#pids[@]}" -eq 0 ]; then
    echo "[chain:$CHAIN_ROLE] could not read the job's per-node GPUs (scontrol show job -d); nodes: ${names:-?}"
    return 1
  fi
  for pid in "${pids[@]}"; do
    wait "$pid" || rc=1
  done
  return "$rc"
}

# One node of a multi-node job (an srun step): its own python check, then its GPU slots.
chain_node_start() {
  cd "$REPO" || exit 1
  if [ -f "$RUN_DIR/launch.env" ]; then
    # shellcheck disable=SC1091
    source "$RUN_DIR/launch.env"
  fi
  local hold="${CHAIN_HOLD_REASON:-}"
  echo "[chain:$CHAIN_ROLE] $(date '+%F %T') $(hostname -s): GPUs ${CUDA_VISIBLE_DEVICES:-?}, first slot ${CHAIN_SLOT_BASE:-0}"
  _chain_env
  if [ -n "${CHAIN_ENV_ERROR:-}" ]; then
    echo "[chain] $CHAIN_ENV_ERROR"
    if ! _chain_holds; then
      chain_notify gave_up "Werewolf RL ${RUN_NAME:-?}: job $SLURM_JOB_ID on $(hostname -s): $CHAIN_ENV_ERROR The job ends and frees its GPUs."
      _chain_end_job "no working python on $(hostname -s)"
      exit 1
    fi
    hold="${hold:-$CHAIN_ENV_ERROR}"
  fi
  _chain_main "$hold"
}

# _chain_main [HOLD_REASON]: run this node's GPUs. When every process has stopped early the job
# ends (default) -- or, with HOLD_ON_FAILURE=1, holds its GPUs idle until STOP or a retry.
_chain_main() {
  local reason="${1:-}" rc=0
  while :; do
    if [ -z "$reason" ]; then
      chain_run_node
      rc=$?
      [ -f "$RUN_DIR/STOP" ] && return 0
      if ! _chain_holds; then
        [ "$rc" -ne 0 ] && _chain_end_job "every GPU process on $(hostname -s) stopped (last status $rc)"
        return "$rc"
      fi
      reason="every GPU process of this job stopped before the time limit (last status $rc)"
      chain_notify gave_up "Werewolf RL $RUN_NAME: $CHAIN_ROLE job $SLURM_JOB_ID on $(hostname -s): $reason. It keeps its GPUs, idle, until its time limit; run start.sh $RUN_NAME to retry at once."
    fi
    _chain_wait_retry "job${CHAIN_NODE_TAG:-}" "$reason" || return 0
    reason=""
    _chain_env  # a fix may change which python works
    [ -n "${CHAIN_ENV_ERROR:-}" ] && reason="$CHAIN_ENV_ERROR"
    [ -z "$reason" ] && chain_notify gpu "Werewolf RL $RUN_NAME: $CHAIN_ROLE job $SLURM_JOB_ID on $(hostname -s) is working again: its $(chain_gpus) idle GPUs restart now (${CHAIN_PY_INFO:-python ok})." --force
  done
}

# _chain_wait_retry WHAT REASON (HOLD_ON_FAILURE=1 only): keep the GPU(s) idle but held. Returns 1
# at STOP, 0 when start.sh asks for a retry (RUN/chain/retry newer than this hold).
_chain_wait_retry() {
  local mark="$RUN_DIR/chain/holding/${CHAIN_ROLE}_${SLURM_JOB_ID}_$1"
  mkdir -p "$RUN_DIR/chain/holding"
  echo "$(date '+%F %T') job $SLURM_JOB_ID on $(hostname -s), $1: $2" > "$mark"
  echo "[chain:$CHAIN_ROLE] $(date '+%F %T') $1 idle, GPUs kept: $2 (until STOP, start.sh ${RUN_NAME:-}, or the time limit)"
  while :; do
    if [ -f "$RUN_DIR/STOP" ]; then
      rm -f "$mark"
      return 1
    fi
    if [ "$RUN_DIR/chain/retry" -nt "$mark" ]; then
      rm -f "$mark"
      echo "[chain:$CHAIN_ROLE] $(date '+%F %T') retry requested: restarting $1"
      return 0
    fi
    sleep "${CHAIN_POLL:-60}"
  done
}

chain_gpus() {
  if [ -n "${SLURM_GPUS_ON_NODE:-}" ]; then
    echo "$SLURM_GPUS_ON_NODE"
  else
    IFS=, read -ra _devs <<< "${CUDA_VISIBLE_DEVICES:-0}"
    echo "${#_devs[@]}"
  fi
}

# How many of this node's N GPUs train (its first ones; the rest play). JOB_TRAIN_TOTAL (set by
# next_job.sh) counts across the whole job: slots CHAIN_SLOT_BASE.. on this node take what is left
# of it. Without it: TRAIN_GPUS_<role>, else TRAIN_GPUS (default all); "all" = N.
chain_train_gpus() {  # N
  local n=$1 var="TRAIN_GPUS_${CHAIN_ROLE}" k
  if [ -n "${JOB_TRAIN_TOTAL:-}" ]; then
    k=$(( JOB_TRAIN_TOTAL - ${CHAIN_SLOT_BASE:-0} ))
    [ "$k" -lt 0 ] && k=0
  elif [ -n "${!var:-}" ]; then
    k="${!var}"
  else
    k="${TRAIN_GPUS:-all}"
  fi
  [ "$k" = all ] && k=$n
  [[ "$k" =~ ^[0-9]+$ ]] || k=0
  [ "$k" -gt "$n" ] && k=$n
  echo "$k"
}

chain_run_node() {
  local devs ntrain i pids=() pid status=0
  IFS=, read -ra devs <<< "${CUDA_VISIBLE_DEVICES:-0}"
  ntrain="$(chain_train_gpus "${#devs[@]}")"
  echo "[main] GPUs ${devs[*]}: first $ntrain train, the rest play"
  local base="${CHAIN_SLOT_BASE:-0}"
  for i in "${!devs[@]}"; do
    if [ "$i" -lt "$ntrain" ]; then _chain_slot train "$((base + i))" "${devs[$i]}" &
    else _chain_slot play "$((base + i))" "${devs[$i]}" & fi
    pids+=($!)
  done
  for pid in "${pids[@]}"; do
    wait "$pid" || status=1
  done
  return "$status"
}

_chain_slot() {  # what slot dev
  local what=$1 slot=$2 dev=$3 restarts=0 rc log started
  log="$RUN_DIR/logs/${CHAIN_ROLE}_${SLURM_JOB_ID}_${what}${slot}.log"
  mkdir -p "$RUN_DIR/logs"
  while [ ! -f "$RUN_DIR/STOP" ]; do
    if [ -f "$RUN_DIR/PAUSE" ]; then
      _chain_wait_resume "$what$slot" || return 0
    fi
    started=$(date +%s)
    if [ "$what" = train ]; then
      # shellcheck disable=SC2086  # TRAINER_ARGS is a list of extra flags
      CHAIN_SLOT="$slot" CUDA_VISIBLE_DEVICES="$dev" python scripts/training/werewolf_continuous/trainer.py \
        --run_dir "$RUN_DIR" --role main --chain_names "${CHAIN_NAMES:-}" \
        --checkpoint_dir "$CHECKPOINT_DIR" --hyperparameters "$HYPERPARAMETERS" --model_path "$MODEL_PATH" \
        ${TRAINER_ARGS:-} >> "$log" 2>&1
    else
      # shellcheck disable=SC2086  # PLAYER_ARGS is a list of extra flags
      CHAIN_SLOT="$slot" CUDA_VISIBLE_DEVICES="$dev" python scripts/training/werewolf_continuous/player.py \
        --run_dir "$RUN_DIR" --slot "$slot" --role main --chain_names "${CHAIN_NAMES:-}" \
        --checkpoint_dir "$CHECKPOINT_DIR" --hyperparameters "$HYPERPARAMETERS" --model_path "$MODEL_PATH" \
        ${PLAYER_ARGS:-} >> "$log" 2>&1
    fi
    rc=$?
    [ -f "$RUN_DIR/STOP" ] && return 0
    if [ -f "$RUN_DIR/PAUSE" ]; then  # paused for an update: wait at the top, then run the new code
      restarts=0
      continue
    fi
    if [ "$rc" -eq 0 ]; then
      _chain_holds || return 0
      _chain_wait_retry "$what$slot" "$what.py exited before the time limit (status 0); log $log" || return 0
      restarts=0
      continue
    fi
    # Only a crash loop counts: a process that ran a while before failing (a rare error hours
    # later) starts the count again.
    if [ $(( $(date +%s) - started )) -ge "${CHAIN_HEALTHY_RUN:-1800}" ]; then
      restarts=0
    fi
    restarts=$((restarts + 1))
    echo "[main] $(date '+%F %T') $what slot $slot exited with $rc after $(( $(date +%s) - started )) s (restart $restarts/3)"
    # One line per crash-restart for the reports' "needs attention" check (attention.py).
    mkdir -p "$RUN_DIR/chain"
    printf '{"t": %s, "job": "%s", "node": "%s", "what": "%s", "slot": %s, "rc": %s, "ran_s": %s}\n' \
      "$(date +%s)" "${SLURM_JOB_ID:-}" "$(hostname -s)" "$what" "$slot" "$rc" "$(( $(date +%s) - started ))" \
      >> "$RUN_DIR/chain/crashes.jsonl" 2>/dev/null || true
    if [ "$restarts" -ge 3 ]; then
      if ! _chain_holds; then
        chain_notify gave_up "Werewolf RL $RUN_NAME: a $what process on $(hostname -s) (job $SLURM_JOB_ID, GPU slot $slot) crashed 3 times in a row, each soon after starting (exit $rc). The job ends and frees its GPUs. Log: $log"
        _chain_end_job "$what slot $slot crashed 3 times in a row"
        return "$rc"
      fi
      chain_notify gave_up "Werewolf RL $RUN_NAME: a $what process on $(hostname -s) (job $SLURM_JOB_ID, GPU slot $slot) crashed 3 times in a row, each soon after starting (exit $rc). The job keeps that GPU, idle, until its time limit; fix it and run start.sh $RUN_NAME to restart it at once. Log: $log"
      _chain_wait_retry "$what$slot" "$what.py crashed 3 times in a row (exit $rc); log $log" || return 0
      restarts=0
      continue
    fi
    sleep "${CHAIN_RESTART_DELAY:-30}"
  done
}

# _chain_wait_resume WHAT: keep the GPU held (nothing runs on it) while RUN/PAUSE exists.
# Returns 0 when start.sh removes PAUSE, 1 at STOP.
_chain_wait_resume() {
  local mark="$RUN_DIR/chain/holding/${CHAIN_ROLE}_${SLURM_JOB_ID}_$1"
  mkdir -p "$RUN_DIR/chain/holding"
  echo "$(date '+%F %T') job $SLURM_JOB_ID on $(hostname -s), $1: paused (stop.sh --pause); start.sh resumes it" > "$mark"
  echo "[chain:$CHAIN_ROLE] $(date '+%F %T') $1 paused, GPU kept (until start.sh ${RUN_NAME:-} or STOP)"
  while [ -f "$RUN_DIR/PAUSE" ]; do
    if [ -f "$RUN_DIR/STOP" ]; then
      rm -f "$mark"
      return 1
    fi
    sleep "${CHAIN_POLL:-60}"
  done
  rm -f "$mark"
  [ -f "$RUN_DIR/STOP" ] && return 1
  echo "[chain:$CHAIN_ROLE] $(date '+%F %T') resumed: starting $1"
  return 0
}

# Every REPORT_POLL (300) s: send the hourly ntfy report if this clock hour's hasn't gone out yet.
# (Reports only -- it never submits or cancels anything.)
_chain_report_watch() {
  while sleep "${REPORT_POLL:-300}"; do
    [ -f "$RUN_DIR/STOP" ] && return 0
    "${CHAIN_PY3:-python}" -m training.werewolf_rl.report hourly --run_dir "$RUN_DIR" --send --if_due || true
  done
}

# chain_notify EVENT MESSAGE: send an alert (no-op without ~/.config/werewolf_rl/notify.env).
chain_notify() {  # EVENT MESSAGE [--force]
  echo "[alert] $1: $2"
  "${CHAIN_PY3:-python}" -m training.werewolf_rl.notify send --event "$1" --run_dir "$RUN_DIR" ${3:-} "$2" || true
}

# _chain_gpu_alert HOLD: the "got GPUs" alert every job sends when it starts -- GPU model, count,
# partition, nodes, time limit, trainers, python.
_chain_gpu_alert() {
  local hold="${1:-}" n model end status where
  n="${SLURM_GPUS:-$(chain_gpus)}"
  where="${SLURM_JOB_NODELIST:-$(hostname -s)}"
  model="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -n 1 | sed 's/, / /')"
  end="$(squeue -h -j "$SLURM_JOB_ID" -o '%e' 2>/dev/null | head -n 1)"
  end="$(date -d "$end" '+%a %H:%M' 2>/dev/null || echo '?')"
  status="working (${CHAIN_PY_INFO:-python ok})"
  [ -n "$hold" ] && status="IDLE, GPUs kept: $hold"
  chain_notify gpu "Werewolf RL ${RUN_NAME:-?}: job $SLURM_JOB_ID started with ${n}x ${model:-GPU} on $where (partition ${SLURM_JOB_PARTITION:-?}): ${JOB_TRAIN_TOTAL:-?} train, the rest play; runs until $end. $status." --force
}

_chain_env() {
  if [ "${SLURM_JOB_PARTITION:-}" = "teaching" ]; then
    export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"  # PCIe T4 nodes: NCCL P2P hangs
  fi
  _chain_python
}

# Pick a python that runs CUDA on this node's GPUs (see README, "Python on the GPU nodes"):
#   1. the python on PATH (the repo's .venv: torch cu130; login/teaching/dgxh100 nodes);
#   2. JOB_VENV: a venv on /home with the same Python build and .venv's packages --
#      .venv/bin/python links to /usr/local/miniforge3, which the dgx/dgxh100 nodes lack;
#   3. JOB_VENV with JOB_TORCH_OVERLAY first on PYTHONPATH: torch cu126 for the V100
#      nodes, whose drivers (525 / 535) can't run cu130 builds (which also lack sm_70).
#      On drivers older than 535 the overlay's sitecustomize.py loads NVIDIA's CUDA
#      forward-compatibility driver (cuda-compat-12-2) first; see README 2.8.
_chain_python() {
  local venv="${JOB_VENV:-$HOME/.local/share/werewolf_rl/venv-nodes}"
  local overlay="${JOB_TORCH_OVERLAY:-$HOME/.local/share/werewolf_rl/torch-cu126}"
  local check='import torch, numpy, transformers
x = torch.randn(64, 64, device="cuda", dtype=torch.float16)
torch.nn.functional.scaled_dot_product_attention(x[None, None], x[None, None], x[None, None]).sum().item()'
  local info='import os, torch; c = os.environ.get("WEREWOLF_CUDA_COMPAT_LOADED")
print(f"torch {torch.__version__}" + (f", NVIDIA CUDA compat {os.path.basename(c.split()[0])} on driver {c.split()[-1][:-1]}" if c else ""))'
  CHAIN_PY3=python CHAIN_ENV_ERROR="" CHAIN_PY_INFO=""
  if timeout 300 python -c "$check" >/dev/null 2>&1; then
    CHAIN_PY_INFO="$(timeout 120 python -c "$info" 2>/dev/null)"
    echo "[chain] $(hostname -s): python $(command -v python) ($CHAIN_PY_INFO)"
    return 0
  fi
  if [ -x "$venv/bin/python" ] && timeout 300 "$venv/bin/python" -c "$check" >/dev/null 2>&1; then
    export PATH="$venv/bin:$PATH" VIRTUAL_ENV="$venv"
  elif [ -x "$venv/bin/python" ] && [ -d "$overlay" ] && PYTHONPATH="$overlay${PYTHONPATH:+:$PYTHONPATH}" \
      timeout 300 "$venv/bin/python" -c "$check" >/dev/null 2>&1; then
    export PATH="$venv/bin:$PATH" VIRTUAL_ENV="$venv" PYTHONPATH="$overlay${PYTHONPATH:+:$PYTHONPATH}"
  else
    CHAIN_ENV_ERROR="no python here runs torch on the GPU (PATH python $(command -v python), JOB_VENV $venv)."
    for CHAIN_PY3 in "$venv/bin/python" python3 /usr/bin/python3; do
      "$CHAIN_PY3" -c 'import sys; sys.exit(sys.version_info < (3, 8))' >/dev/null 2>&1 && return 0
    done
    return 0
  fi
  CHAIN_PY_INFO="$(timeout 120 python -c "$info" 2>/dev/null)"
  echo "[chain] $(hostname -s): python $(command -v python) ($CHAIN_PY_INFO)${PYTHONPATH:+, PYTHONPATH=$PYTHONPATH}"
}
