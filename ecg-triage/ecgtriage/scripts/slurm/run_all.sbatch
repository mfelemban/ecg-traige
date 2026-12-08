#!/bin/bash
# SLURM job for the whole study. Adjust partition/account/time to your cluster.
#   sbatch scripts/slurm/run_all.sbatch                 (all stages)
#   STAGES="train infer" sbatch scripts/slurm/run_all.sbatch
#SBATCH --job-name=ecgtriage
#SBATCH --partition=gpu
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=72:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
mkdir -p logs
source ~/.bashrc
conda activate ecgtriage
export ECGTRIAGE_ROOT=${ECGTRIAGE_ROOT:-/scratch/$USER/ecgtriage}
export NGPU=${SLURM_GPUS_ON_NODE:-4}
export WORKERS=${SLURM_CPUS_PER_TASK:-32}
cd "$SLURM_SUBMIT_DIR"
bash scripts/run_all.sh ${STAGES:-}
