#!/bin/bash
# Always-on Werewolf RL: one 24 h job of a run. Submitted only by next_job.sh (by hand or by the
# Windows runner), after the run's previous job has ended -- nothing queues jobs ahead. Resources
# (partition, nodes, total --gpus) come from next_job.sh; everything else lives in chain.sh,
# which is read when the job starts.
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=1-00:00:00
#SBATCH --no-requeue
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.err

set -uo pipefail
CHAIN_SH="$REPO/scripts/training/werewolf_continuous/chain.sh"
# chain_start runs the whole job and never returns. If chain.sh cannot be read (or is broken
# mid-edit), the job ends at once and frees its GPUs.
if bash -n "$CHAIN_SH" 2>/dev/null && source "$CHAIN_SH"; then
  chain_start
fi
echo "[main] $(date '+%F %T') could not run $CHAIN_SH; ending the job"
exit 1
