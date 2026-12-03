#!/bin/sh
#BSUB -q gpuv100
#BSUB -J classifier_guided_train
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 3:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -o hpc/logs/classifier-guided-train.out
#BSUB -e hpc/logs/classifier-guided-train.err

# Submit your training run to a GPU queue:   bsub < hpc/train.sh
#
# Uncomment the #BSUB -u/-B/-N lines to be emailed when the job starts and ends.
#BSUB -u s253065@dtu.dk
#BSUB -B
#BSUB -N

#set -eu
#cd "$(dirname "$0")/.."
set -e
source hpc/env.sh   # uv on the PATH, caches off the home quota

# Your training command, e.g.:
# uv run python train.py

generator=gru_h200_l2_r001_e200_b32_d0.0001_Dr0.3

mkdir -p results
: > results/classifier_guided_models-trained.txt

while read -r epochs batch_size learning_rate dropout; do
    uv run python -m protgen.training.classifier_train \
        --generator "$generator" \
        --epochs "$epochs" --batch-size "$batch_size" \
        --learning-rate "$learning_rate" --dropout "$dropout"

    rate_label="${learning_rate#0.}"
    echo "lstm_classifier_${generator%%_*}_r${rate_label}_e${epochs}_Dr${dropout}_b${batch_size}" >> results/classifier_guided_models-trained.txt
done <<'SETTINGS'
200 32 0.001 0.3
200 32 0.0005 0.2
200 32 0.001 0.2
SETTINGS
