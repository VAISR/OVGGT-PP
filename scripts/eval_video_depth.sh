#!/bin/bash
# Video depth on Bonn / KITTI.
# Usage: bash scripts/eval_video_depth.sh [dataset ...]   (default: bonn_500 kitti_s1_500)
set -e
datasets=("${@:-bonn_500 kitti_s1_500}")
for data in ${datasets[@]}; do
    output_dir="eval_results/video_depth/${data}"
    accelerate launch --num_processes 1 src/eval/video_depth/launch.py \
        --weights ckpt/checkpoints.pth \
        --output_dir "$output_dir" \
        --eval_dataset "$data"
    python src/eval/video_depth/eval_depth.py \
        --output_dir "$output_dir" \
        --eval_dataset "$data" \
        --align scale
done
