#!/bin/bash
# Camera pose on TUM-Dynamic / ScanNet.
# Usage: bash scripts/eval_pose.sh [dataset ...]   (default: tum_1000 scannet_s3_1000)
set -e
datasets=("${@:-tum_1000 scannet_s3_1000}")
for data in ${datasets[@]}; do
    output_dir="eval_results/pose_evaluation/${data}"
    accelerate launch --num_processes 1 src/eval/pose_evaluation/launch.py \
        --weights ckpt/checkpoints.pth \
        --output_dir "$output_dir" \
        --eval_dataset "$data"
    echo "Results: $output_dir/_error_log.txt"
done
