#!/bin/bash
# Multi-view reconstruction on 7-Scenes / NRGBD / ETH3D.
# Usage: bash scripts/eval_mv_recon.sh <7scenes|NRGBD|eth3d> [max_frames] [kf_every] [extra args...]
set -e
dataset=${1:-7scenes}
max_frames=${2:-500}
kf_every=${3:-2}
shift $(( $# < 3 ? $# : 3 ))
output_dir="eval_results/mv_recon/${dataset}_${max_frames}_s${kf_every}"
accelerate launch --num_processes 1 src/eval/mv_recon/launch.py \
    --weights ckpt/checkpoints.pth \
    --output_dir "$output_dir" \
    --dataset "$dataset" \
    --max_frames "$max_frames" \
    --kf_every "$kf_every" "$@"
echo "Results: $output_dir/$dataset/logs_all.txt"
