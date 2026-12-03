#!/bin/sh
#BSUB -q gpuv100
#BSUB -J classifier_free_train
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 3:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -o hpc/logs/classifier-free-train.out
#BSUB -e hpc/logs/classifier-free-train.err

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

mkdir -p results
: > results/classifier_free_models-trained.txt

while read -r size layers rate epochs batch decay label_dropout dropout; do
    uv run python -m protgen.training.conditioned_gru_train \
        --epochs "$epochs" --num-gru-layers "$layers" --gru-size "$size" \
        --learning-rate "$rate" --batch-size "$batch" --weight-decay "$decay" --label-dropout "$label_dropout" --gru-dropout "$dropout"

    rate_label="${rate#0.}"
    echo "conditioned_gru_h${size}_l${layers}_r${rate_label}_e${epochs}_b${batch}_d${decay}_ld${label_dropout}_fe8_Dr${dropout}" >> results/classifier_free_models-trained.txt
done <<'SETTINGS'
100 2 0.001 200 32 0.0001 0.2 0.3 
100 2 0.0005 200 32 0.0001 0.2 0.2 
200 2 0.001 200 32 0.0001 0.2 0.2
200 2 0.001 200 32 0.0001 0.2 0.3
200 2 0.0005 200 32 0.0001 0.2 0.2 
300 2 0.0005 200 32 0.0001 0.2 0.3
SETTINGS
