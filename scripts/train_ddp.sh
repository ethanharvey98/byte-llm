#!/bin/bash
#SBATCH --constraint="a100-40G"
#SBATCH --cpus-per-task=16
#SBATCH --error=/cluster/tufts/hugheslab/eharve06/slurmlog/err/log_%j.err
#SBATCH --gres=gpu:a100:4
#SBATCH --job-name=train_ddp
#SBATCH --mem=64G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/cluster/tufts/hugheslab/eharve06/slurmlog/out/log_%j.out
#SBATCH --partition=gpu
#SBATCH --time=48:00:00

set -euo pipefail

REPO_DIR="/cluster/tufts/hugheslab/eharve06/byte-llm"
VENV_BIN="${REPO_DIR}/.venv/bin"

cd "${REPO_DIR}"
mkdir -p /cluster/tufts/hugheslab/eharve06/slurmlog/out /cluster/tufts/hugheslab/eharve06/slurmlog/err

"${VENV_BIN}/torchrun" --standalone --nproc_per_node=4 -m workflows.train \
  --steps 1000000 \
  --eval-every 100000