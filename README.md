# OVGGT++: Stable KV-Cache Retention for Constant-Cost Streaming Visual Geometry

**Si-Yu Lu, Po-Ting Chen, Hui-Che Hsu, Sin-Ye Jhong, Shang-Lin Li, Wen-Huang Cheng, Yung-Yao Chen**

Paper (coming soon) | Project Page (coming soon) | [BLS-20K Dataset](https://huggingface.co/datasets/VAISR/BLS-20K)

OVGGT++ is a training-free streaming 3D reconstruction framework that runs on arbitrarily long videos with constant memory and compute. It combines two cache retention mechanisms:

- **Self-Selective Token Caching (SSTC)** scores tokens by their FFN-residual magnitude and stays compatible with FlashAttention.
- **Frame-Coherent Retention Anchor (FCRA)** keeps a small set of complete anchor frames.

For street-level sequences, the **Long-Horizon Optimization Backend (LHOB)** stitches constant-cost chunks using robust similarity alignment, loop closure and seam smoothing.

## Installation

```bash
git clone https://github.com/VAISR/OVGGT-PP.git
cd OVGGT-PP
conda create -n ovggtpp python=3.11
conda activate ovggtpp
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Download the StreamVGGT checkpoint and the SALAD checkpoint, which is used for loop closure in LHOB, into `ckpt/`:

```bash
bash scripts/download_weights.sh
```

## Usage

```python
import sys
sys.path.insert(0, "src")
import torch
from ovggtpp.models.ovggtpp import OVGGTpp
from ovggtpp.utils.load_fn import load_and_preprocess_images

model = OVGGTpp()  # unified configuration of the paper
model.load_state_dict(torch.load("ckpt/checkpoints.pth", map_location="cpu"))
model = model.cuda().eval()

images = load_and_preprocess_images(image_paths).cuda()  # image_paths: list of frame paths
frames = [{"img": img[None]} for img in images]
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    output = model.inference(frames)
# output.ress[i]: "pts3d_in_other_view", "conf", "depth", "depth_conf", "camera_pose"
```

## Evaluation

Prepare the datasets under `data/` following [CUT3R](https://github.com/CUT3R/CUT3R/blob/main/docs/eval.md), [TTT3R](https://github.com/Inception3D/TTT3R) and [InfiniteVGGT](https://github.com/AutoLab-SAI-SJTU/InfiniteVGGT). Run all commands from the repository root.

```bash
# 3D reconstruction (7-Scenes / NRGBD / ETH3D)
bash scripts/eval_mv_recon.sh 7scenes 500 2
bash scripts/eval_mv_recon.sh NRGBD 300 2

# Video depth (Bonn / KITTI)
bash scripts/eval_video_depth.sh bonn_500 kitti_s1_500

# Camera pose (TUM-Dynamic / ScanNet)
bash scripts/eval_pose.sh tum_1000 scannet_s3_1000

# Street-level trajectories with LHOB (KITTI Odometry in data/kitti_odometry)
bash scripts/run_lhob_kitti.sh 00 05 07
```

Options for the cache configuration, such as budgets, anchor policy and ablation switches, are listed in `python src/eval/mv_recon/launch.py --help`. The LHOB settings are in `configs/lhob_kitti.yaml`.

## Acknowledgements

This code builds on [OVGGT](https://github.com/VAISR/OVGGT), [StreamVGGT](https://github.com/wzzheng/StreamVGGT), [VGGT](https://github.com/facebookresearch/vggt), [DUSt3R](https://github.com/naver/dust3r), [CUT3R](https://github.com/CUT3R/CUT3R), [TTT3R](https://github.com/Inception3D/TTT3R), [InfiniteVGGT](https://github.com/AutoLab-SAI-SJTU/InfiniteVGGT), [VGGT-Long](https://github.com/DengKaiCQ/VGGT-Long), [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), [SALAD](https://github.com/serizba/salad) and [DINOv2](https://github.com/facebookresearch/dinov2). We thank the authors for releasing their code.

## License

This project is released under the CC BY-NC-SA 4.0 license (see `LICENSE.txt`), inherited from StreamVGGT and OVGGT. The code in `src/lhob/loop_utils` and `src/lhob/fastloop` comes from Depth Anything 3 and is under the Apache 2.0 license (see `src/lhob/loop_utils/LICENSE`).
