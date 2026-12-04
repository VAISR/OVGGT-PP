"""Long-Horizon Optimization Backend (LHOB).

The sequence is split into overlapping chunks. Each chunk is reconstructed by
one OVGGT++ pass with a fresh cache. Consecutive chunks are aligned with a
confidence-weighted robust similarity fit on the dense point maps of the
overlap frames, the relative transforms are refined by loop closure (SALAD
retrieval + Sim(3) pose graph), and the stitched trajectory is smoothed with a
decoupled Gaussian filter.

Outputs (in --output_dir):
    camera_poses.txt     one 4x4 camera-to-world matrix per line (16 floats)
    intrinsic.txt        fx fy cx cy per frame
    camera_poses.ply     camera centers
    pcd/combined_pcd.ply fused point cloud
"""

import argparse
import gc
import glob
import os
import shutil
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from loop_utils.alignment_torch import apply_sim3_direct_torch  # noqa: E402
from loop_utils.config_utils import load_config  # noqa: E402
from loop_utils.sim3utils import (  # noqa: E402
    accumulate_sim3_transforms,
    merge_ply_files,
    save_confident_pointcloud_batch,
    warmup_numba,
    weighted_align_point_maps,
)

from backbone import ChunkPrediction, OVGGTppBackbone  # noqa: E402


class LongHorizonBackend:
    def __init__(self, image_dir, save_dir, config):
        self.config = config
        m = config["Model"]

        self.chunk_size = m["chunk_size"]
        self.overlap = m["overlap"]
        self.overlap_s = 0
        self.overlap_e = self.overlap - self.overlap_s

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.img_dir = image_dir
        self.img_list = None
        self.output_dir = save_dir

        self.result_unaligned_dir = os.path.join(save_dir, "_tmp_results_unaligned")
        self.pcd_dir = os.path.join(save_dir, "pcd")
        os.makedirs(self.result_unaligned_dir, exist_ok=True)
        os.makedirs(self.pcd_dir, exist_ok=True)

        self.all_camera_poses = []       # [(chunk_range, extrinsics [N,3,4] w2c), ...]
        self.all_camera_intrinsics = []  # [(chunk_range, intrinsics [N,3,3]), ...]

        self.delete_temp_files = m["delete_temp_files"]

        self.backbone = OVGGTppBackbone(
            ckpt_path=config["Weights"]["OVGGTPP_CKPT"],
            model_kwargs=m.get("frontend", {}),
            device=self.device,
            preprocess_mode=m.get("preprocess_mode", "crop"),
        )

        self.chunk_indices = None
        self.sim3_list = []  # relative transforms chunk k+1 -> chunk k, accumulated later

        self.loop_enable = m.get("loop_enable", False)
        if self.loop_enable:
            from loop_utils.loop_detector import LoopDetector
            from loop_utils.sim3loop import Sim3LoopOptimizer

            self.loop_optimizer = Sim3LoopOptimizer(self.config)
            self.loop_detector = LoopDetector(
                image_dir=image_dir,
                output=os.path.join(save_dir, "loop_closures.txt"),
                config=self.config,
            )
            self.loop_detector.load_model()

    # ------------------------------------------------------------------ chunks
    def get_chunk_indices(self):
        n = len(self.img_list)
        if n <= self.chunk_size:
            return [(0, n)], 1
        step = self.chunk_size - self.overlap
        num_chunks = (n - self.overlap + step - 1) // step
        chunk_indices = []
        for i in range(num_chunks):
            start_idx = i * step
            end_idx = min(start_idx + self.chunk_size, n)
            chunk_indices.append((start_idx, end_idx))
        return chunk_indices, num_chunks

    def process_single_chunk(self, chunk_range, chunk_idx):
        start_idx, end_idx = chunk_range
        chunk_image_paths = self.img_list[start_idx:end_idx]
        print(f"[chunk {chunk_idx}] frames [{start_idx}, {end_idx})")

        pred: ChunkPrediction = self.backbone.inference(chunk_image_paths)

        self.all_camera_poses.append((self.chunk_indices[chunk_idx], pred.extrinsics))
        self.all_camera_intrinsics.append((self.chunk_indices[chunk_idx], pred.intrinsics))

        np.save(
            os.path.join(self.result_unaligned_dir, f"chunk_{chunk_idx}.npy"),
            {
                "world_points": pred.world_points,
                "conf": pred.world_points_conf,
                "images": pred.processed_images,
            },
        )
        return pred

    # ----------------------------------------------------------------- align
    def align_2pcds(self, point_map1, conf1, point_map2, conf2):
        """Estimate the similarity transform that maps point_map2 onto point_map1."""
        conf_threshold = min(np.median(conf1), np.median(conf2)) * 0.1
        s, R, t = weighted_align_point_maps(
            point_map1, conf1, point_map2, conf2,
            conf_threshold=conf_threshold, config=self.config,
        )
        print(f"[align] s={s}, |t|={np.linalg.norm(t):.4f}")
        return s, R, t

    # -------------------------------------------------------------- main loop
    def process_long_sequence(self):
        if self.overlap >= self.chunk_size:
            raise ValueError(f"overlap ({self.overlap}) must be smaller than chunk_size ({self.chunk_size})")

        self.chunk_indices, num_chunks = self.get_chunk_indices()
        print(f"Processing {len(self.img_list)} images in {num_chunks} chunks "
              f"(size={self.chunk_size}, overlap={self.overlap})")

        pre_pred = None
        for chunk_idx in range(len(self.chunk_indices)):
            cur_pred = self.process_single_chunk(self.chunk_indices[chunk_idx], chunk_idx)

            if chunk_idx > 0:
                pm1 = pre_pred.world_points[-self.overlap:]
                pm2 = cur_pred.world_points[: self.overlap]
                c1 = pre_pred.world_points_conf[-self.overlap:]
                c2 = cur_pred.world_points_conf[: self.overlap]
                self.sim3_list.append(self.align_2pcds(pm1, c1, pm2, c2))

            pre_pred = cur_pred
            if self.device == "cuda":
                torch.cuda.empty_cache()

        if self.loop_enable and len(self.chunk_indices) > 1:
            from loop_closure import run_loop_closure
            run_loop_closure(self)

        if len(self.sim3_list) > 0:
            self.sim3_list = accumulate_sim3_transforms(self.sim3_list)

        self._save_pointclouds()
        mode = self.config["Model"].get("seam_smoothing_mode", "gaussian")
        if mode == "gaussian":
            self.save_camera_poses_gaussian()
        elif mode == "off":
            self.save_camera_poses()
        else:
            raise ValueError(f"unknown seam_smoothing_mode: {mode!r} (expected 'gaussian' or 'off')")
        print("Done.")

    def _save_pointclouds(self):
        coef = self.config["Model"]["Pointcloud_Save"]["conf_threshold_coef"]
        ratio = self.config["Model"]["Pointcloud_Save"]["sample_ratio"]

        def dump(points, colors, confs, path):
            points = points.reshape(-1, 3)
            colors = colors.reshape(-1, 3).astype(np.uint8)
            confs = confs.reshape(-1)
            save_confident_pointcloud_batch(
                points=points, colors=colors, confs=confs, output_path=path,
                conf_threshold=float(np.mean(confs)) * coef, sample_ratio=ratio,
            )

        c0 = np.load(os.path.join(self.result_unaligned_dir, "chunk_0.npy"), allow_pickle=True).item()
        dump(c0["world_points"], c0["images"], c0["conf"], os.path.join(self.pcd_dir, "0_pcd.ply"))

        for k in range(len(self.chunk_indices) - 1):
            s, R, t = self.sim3_list[k]
            ck = np.load(os.path.join(self.result_unaligned_dir, f"chunk_{k + 1}.npy"),
                         allow_pickle=True).item()
            wp = apply_sim3_direct_torch(ck["world_points"], s, R, t)
            dump(wp, ck["images"], ck["conf"], os.path.join(self.pcd_dir, f"{k + 1}_pcd.ply"))

    # -------------------------------------------------------------- outputs
    def _build_hard_poses(self):
        """Global per-frame camera-to-world poses and intrinsics.

        Each frame is taken from exactly one chunk; overlap frames belong to the
        later chunk.
        """
        n = len(self.img_list)
        num_chunks = len(self.all_camera_poses)
        all_poses = [None] * n
        all_intrinsics = [None] * n

        for k in range(num_chunks):
            (cs, ce), extr = self.all_camera_poses[k]
            _, intr = self.all_camera_intrinsics[k]
            if k == 0:
                s = 1.0
                S = np.eye(4)
            else:
                s, R, t = self.sim3_list[k - 1]
                S = np.eye(4)
                S[:3, :3] = s * R
                S[:3, 3] = t

            own_start = cs + (self.overlap_s if k > 0 else 0)
            own_end = ce - (self.overlap_e if k < num_chunks - 1 else 0)
            for g in range(own_start, own_end):
                li = g - cs
                w2c = np.eye(4)
                w2c[:3, :] = extr[li]
                c2w = np.linalg.inv(w2c)
                if k > 0:
                    c2w = S @ c2w
                    c2w[:3, :3] /= s
                all_poses[g] = c2w
                all_intrinsics[g] = intr[li]
        return all_poses, all_intrinsics

    def _write_pose_outputs(self, all_poses, all_intrinsics):
        poses_path = os.path.join(self.output_dir, "camera_poses.txt")
        with open(poses_path, "w") as f:
            for pose in all_poses:
                f.write(" ".join(str(x) for x in pose.flatten()) + "\n")

        with open(os.path.join(self.output_dir, "intrinsic.txt"), "w") as f:
            for K in all_intrinsics:
                f.write(f"{K[0, 0]} {K[1, 1]} {K[0, 2]} {K[1, 2]}\n")

        with open(os.path.join(self.output_dir, "camera_poses.ply"), "w") as f:
            f.write("ply\nformat ascii 1.0\n")
            f.write(f"element vertex {len(all_poses)}\n")
            f.write("property float x\nproperty float y\nproperty float z\n")
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
            f.write("end_header\n")
            for pose in all_poses:
                p = pose[:3, 3]
                f.write(f"{p[0]} {p[1]} {p[2]} 255 0 0\n")
        print(f"Camera poses -> {poses_path}")

    def save_camera_poses(self):
        all_poses, all_intrinsics = self._build_hard_poses()
        self._write_pose_outputs(all_poses, all_intrinsics)

    def save_camera_poses_gaussian(self):
        """Export the trajectory after decoupled Gaussian seam smoothing."""
        all_poses, all_intrinsics = self._build_hard_poses()
        if len(self.all_camera_poses) > 1:
            from seam_smoothing import gaussian_smooth_trajectory
            st = self.config["Model"].get("gaussian_sigma_t", 10.0)
            sr = self.config["Model"].get("gaussian_sigma_r", 4.0)
            all_poses = gaussian_smooth_trajectory(all_poses, st, sr)
        self._write_pose_outputs(all_poses, all_intrinsics)

    # ---------------------------------------------------------------- run
    def run(self, max_frames=None, stride=1):
        img_list = sorted(
            glob.glob(os.path.join(self.img_dir, "*.jpg"))
            + glob.glob(os.path.join(self.img_dir, "*.png"))
        )
        if len(img_list) == 0:
            raise ValueError(f"No images found in {self.img_dir}")
        if stride > 1:
            img_list = img_list[::stride]
        if max_frames is not None:
            img_list = img_list[:max_frames]
        self.img_list = img_list
        self.process_long_sequence()

    def close(self):
        if not self.delete_temp_files:
            return
        for fn in os.listdir(self.result_unaligned_dir):
            fp = os.path.join(self.result_unaligned_dir, fn)
            if os.path.isfile(fp):
                os.remove(fp)


def main():
    parser = argparse.ArgumentParser(description="OVGGT++ long-horizon backend")
    parser.add_argument("--image_dir", type=str, required=True)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--max_frames", type=int, default=None)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()

    config = load_config(args.config)
    os.makedirs(args.output_dir, exist_ok=True)
    shutil.copy2(args.config, os.path.join(args.output_dir, os.path.basename(args.config)))

    if config["Model"]["align_lib"] == "numba":
        warmup_numba()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    app = LongHorizonBackend(args.image_dir, args.output_dir, config)
    app.run(max_frames=args.max_frames, stride=args.stride)
    app.close()
    if torch.cuda.is_available():
        print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 1024 ** 3:.2f} GB")

    del app
    torch.cuda.empty_cache()
    gc.collect()

    merge_ply_files(os.path.join(args.output_dir, "pcd"),
                    os.path.join(args.output_dir, "pcd", "combined_pcd.ply"))


if __name__ == "__main__":
    main()
