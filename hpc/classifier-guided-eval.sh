#!/bin/sh
#BSUB -q gpuv100
#BSUB -J classifier_guided_eval
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 3:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -o hpc/logs/classifier-guided-eval.out
#BSUB -e hpc/logs/classifier-guided-eval.err

# Score sample sets on a GPU, structures included:   bsub < hpc/eval.sh
#
# Run `bash hpc/setup_env.sh` once before this, to install the environment and download the
# ESMFold weights. Add your own sample CSVs to the list below; a name with no CSV is skipped with
# a message rather than failing the job, so this can be submitted before every model has been
# sampled. Each set lands in results/eval/<name>/.
#
# Uncomment the #BSUB -u/-B/-N lines to be emailed when the job starts and ends.
# BSUB -u s253065@dtu.dk
# BSUB -B
# BSUB -N

set -e
source hpc/env.sh

family=AcyP
guidance_strengths=(0 0.5 2)

while read -r classifier; do
    model="${classifier##*/}"
    model="${model%.pt}"
    for guidance_strength in "${guidance_strengths[@]}"; do
        lambda_label=$(printf '%g' "$guidance_strength")

        uv run python -m protgen.generation.classifier_guided_generate \
            --classifier "$classifier" \
            --target-family "$family" --guidance-strength "$guidance_strength"
        uv run --group eval python eval/eval.py \
            --samples "results/sequences/guided_classifier/${model}_${family}_lambda${lambda_label}.csv" --fold
    done
done < results/classifier_guided_models-trained.txt
exit 0

# uv run --group eval python eval/eval.py --samples results/sequences/mock_data.csv --fold   
