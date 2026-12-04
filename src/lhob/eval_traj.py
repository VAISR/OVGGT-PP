"""Evaluate a predicted trajectory against KITTI odometry ground truth.

ATE and RPE are computed with evo after Sim(3) alignment with scale correction.
Both files may contain 12 (3x4) or 16 (4x4) camera-to-world values per line.

Usage:
  python src/lhob/eval_traj.py --pred <out>/camera_poses.txt \
      --gt data/kitti_odometry/poses/00.txt --out <out>/eval --seq 00
"""

import argparse
import os
import sys

import numpy as np

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_SRC, "eval", "pose_evaluation"))
from evo_utils import eval_metrics, load_replica_traj, plot_trajectory  # noqa: E402


def _match_lengths(pred, gt, stride):
    ptraj, _ = pred
    gtraj, _ = gt
    if stride > 1:
        gtraj = gtraj[::stride]
    m = min(len(ptraj), len(gtraj))
    if len(ptraj) != len(gtraj):
        print(f"[warn] length mismatch pred={len(ptraj)} gt={len(gtraj)}; using the first {m} frames")
    ts = np.arange(m, dtype=float)
    return [ptraj[:m], ts.copy()], [gtraj[:m], ts.copy()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="predicted camera_poses.txt")
    ap.add_argument("--gt", required=True, help="KITTI ground-truth poses/NN.txt")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--seq", default="", help="sequence name")
    ap.add_argument("--stride", type=int, default=1, help="frame stride used for the prediction")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    pred = list(load_replica_traj(args.pred))
    gt = list(load_replica_traj(args.gt))
    pred, gt = _match_lengths(pred, gt, args.stride)

    ate, rpe_t, rpe_r = eval_metrics(pred, gt, seq=args.seq,
                                     filename=os.path.join(args.out, f"metrics_{args.seq}.txt"))
    plot_trajectory(pred, gt, title=f"seq {args.seq}",
                    filename=os.path.join(args.out, f"traj_{args.seq}.png"))

    print(f"seq {args.seq}: ATE {ate:.4f} m | RPE-t {rpe_t:.4f} | RPE-r {rpe_r:.4f} deg")
    with open(os.path.join(args.out, "summary.csv"), "a") as f:
        f.write(f"{args.seq},{ate:.6f},{rpe_t:.6f},{rpe_r:.6f}\n")


if __name__ == "__main__":
    main()
