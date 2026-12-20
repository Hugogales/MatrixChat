#!/bin/bash
# Submit the next 24 h job of a run if it has none -- the only script that submits jobs.
#
#   scripts/training/werewolf_continuous/next_job.sh [RUN_NAME]            # submit if the run has no job
#   scripts/training/werewolf_continuous/next_job.sh [RUN_NAME] --status   # what the run's job is doing
#   scripts/training/werewolf_continuous/next_job.sh [RUN_NAME] --dry_run  # show what it would submit
#
# Rosie QOS "chain": one job at a time, at most 24 h. Run this after the previous job has ended
# (the Windows runner does, within 5 minutes; see runthis.md). It sends the daily ntfy report,
# takes every usable free H100 (>= 3: 2 train, rest play) or else every usable free V100 (>= 5:
# 4 train, rest play), or else queues 3 H100s and says when Slurm expects them. Prints KEY=VALUE
# lines (STATE=NONE|RUNNING|PENDING|SUBMITTED|QUEUED|STOPPED|ERROR, JOB, END_EPOCH, ...).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO"
RUN_NAME="run6"
MODE=submit
for arg in "$@"; do
  case "$arg" in
    --status) MODE=status ;;
    --dry_run|--dry-run) MODE=dry_run ;;
    *) RUN_NAME="$arg" ;;
  esac
done
RUN_DIR="${RUN_DIR:-$REPO/checkpoints/werewolf_rl/continuous/$RUN_NAME}"
if [ ! -f "$RUN_DIR/launch.json" ]; then
  echo "STATE=ERROR"
  echo "NOTE=$RUN_DIR has no launch.json: run scripts/training/werewolf_continuous/start.sh $RUN_NAME once"
  exit 1
fi
PY="$REPO/.venv/bin/python"
[ -x "$PY" ] || PY="$(command -v python3)"
mkdir -p logs/slurm
case "$MODE" in
  status) exec "$PY" -m training.werewolf_rl.next_job status --run_dir "$RUN_DIR" ;;
  dry_run) exec "$PY" -m training.werewolf_rl.next_job submit --run_dir "$RUN_DIR" --dry_run ;;
  *) exec "$PY" -m training.werewolf_rl.next_job submit --run_dir "$RUN_DIR" ;;
esac
