"""OVGGT++ front-end wrapper used by the long-horizon backend.

Each chunk is processed by one streaming pass with a fresh cache. The returned
`ChunkPrediction` holds world points and confidences for the overlap alignment,
camera parameters from the pose encoding, and depth.
"""

import os
import sys
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from ovggtpp.models.ovggtpp import OVGGTpp  # noqa: E402
from ovggtpp.utils.load_fn import load_and_preprocess_images  # noqa: E402
from ovggtpp.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402


@dataclass
class ChunkPrediction:
    """Reconstruction of one chunk in the frame of its first view.

    Shapes (N = number of frames in the chunk):
        world_points       [N, H, W, 3]
        world_points_conf  [N, H, W]
        depth              [N, H, W]
        depth_conf         [N, H, W]
        extrinsics         [N, 3, 4]  world-to-camera (OpenCV)
        intrinsics         [N, 3, 3]
        processed_images   [N, H, W, 3]  uint8
    """

    world_points: np.ndarray
    world_points_conf: np.ndarray
    depth: np.ndarray
    depth_conf: np.ndarray
    extrinsics: np.ndarray
    intrinsics: np.ndarray
    processed_images: np.ndarray


class OVGGTppBackbone:
    """Loads OVGGT++ once and runs it on one chunk at a time."""

    def __init__(self, ckpt_path: str, model_kwargs: Optional[dict] = None,
                 device: str = "cuda", preprocess_mode: str = "crop"):
        self.device = device if torch.cuda.is_available() else "cpu"
        self.preprocess_mode = preprocess_mode
        self.dtype = (
            torch.bfloat16
            if self.device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
            else torch.float16
        )
        model_kwargs = dict(model_kwargs or {})
        print(f"[backbone] loading OVGGT++ {model_kwargs} from {ckpt_path}")
        self.model = OVGGTpp(**model_kwargs)
        ckpt = torch.load(ckpt_path, map_location="cpu")
        self.model.load_state_dict(ckpt, strict=True)
        self.model.eval().to(self.device)
        self.history_anchor_strategy = "none" if self.model.fcra_enable else "coverage"

    def reset_streaming_state(self):
        for m in self.model.modules():
            if hasattr(m, "_reset_cache_state"):
                m._reset_cache_state()
        agg = self.model.aggregator
        agg.last_scores = torch.zeros_like(agg.last_scores)
        cam = self.model.camera_head
        cam.last_scores = torch.zeros_like(cam.last_scores)

    @torch.no_grad()
    def inference(self, image_paths: List[str]) -> ChunkPrediction:
        images = load_and_preprocess_images(image_paths, mode=self.preprocess_mode).to(self.device)
        H, W = images.shape[-2], images.shape[-1]
        frames = [{"img": images[i].unsqueeze(0)} for i in range(images.shape[0])]

        with torch.amp.autocast("cuda", dtype=self.dtype):
            self.reset_streaming_state()
            out = self.model.inference(frames, history_anchor_strategy=self.history_anchor_strategy)

        ress = out.ress

        def stack(key, post=lambda x: x):
            return torch.stack([post(r[key].squeeze(0)).detach().cpu() for r in ress], dim=0)

        world_points = stack("pts3d_in_other_view").float().numpy()
        world_points_conf = stack("conf").float().numpy()
        depth = stack("depth", post=lambda x: x.squeeze(-1)).float().numpy()
        depth_conf = stack("depth_conf").float().numpy()
        pose_enc = stack("camera_pose").float()

        extr, intr = pose_encoding_to_extri_intri(pose_enc.unsqueeze(0), (H, W))
        extrinsics = extr.squeeze(0).float().numpy()
        intrinsics = intr.squeeze(0).float().numpy()

        images_u8 = (images.permute(0, 2, 3, 1).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)

        del out, ress, images
        if self.device == "cuda":
            torch.cuda.empty_cache()

        return ChunkPrediction(
            world_points=world_points,
            world_points_conf=world_points_conf,
            depth=depth,
            depth_conf=depth_conf,
            extrinsics=extrinsics,
            intrinsics=intrinsics,
            processed_images=images_u8,
        )
