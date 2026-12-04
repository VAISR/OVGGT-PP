#!/bin/bash
# Long-horizon backend on KITTI Odometry, followed by trajectory evaluation.
# Usage: bash scripts/run_lhob_kitti.sh [seq ...]   (default: 00 ... 10)
set -e
kitti_root=${KITTI_ROOT:-data/kitti_odometry}
seqs=("${@:-00 01 02 03 04 05 06 07 08 09 10}")
for seq in ${seqs[@]}; do
    out="eval_results/lhob_kitti/${seq}"
    python src/lhob/run.py \
        --image_dir "${kitti_root}/sequences/${seq}/image_2" \
        --config configs/lhob_kitti.yaml \
        --output_dir "$out"
    python src/lhob/eval_traj.py \
        --pred "$out/camera_poses.txt" \
        --gt "${kitti_root}/poses/${seq}.txt" \
        --out eval_results/lhob_kitti \
        --seq "$seq"
done
echo "Summary: eval_results/lhob_kitti/summary.csv"
