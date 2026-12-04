import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import PyTorchModelHubMixin  # used for model hub

from ovggtpp.models.aggregator import Aggregator
from ovggtpp.heads.camera_head import CameraHead
from ovggtpp.heads.dpt_head import DPTHead
from ovggtpp.heads.track_head import TrackHead
from ovggtpp.utils.history_anchor import HistoryAnchorConfig, HistoryAnchorManager
from transformers.file_utils import ModelOutput
from typing import Optional, Tuple, List, Any, Callable
from dataclasses import dataclass

@dataclass
class OVGGTppOutput(ModelOutput):
    ress: Optional[List[dict]] = None
    views: Optional[torch.Tensor] = None

class OVGGTpp(nn.Module, PyTorchModelHubMixin):
    """OVGGT++ streaming model.

    The defaults are the unified configuration used in the paper: SSTC with
    FFN-residual scoring (alpha = beta = 0.3) and FCRA with a 450K anchor-zone
    budget, a 150K SSTC budget, dynamic coverage anchors with the temporal
    anchor pin K = max(1, A - 4), displaced-anchor drop and recent-anchor
    deferral. With fcra_enable=False the model falls back to SSTC alone with
    a single total budget.

    All options are training-free and do not change the parameters, so the
    StreamVGGT checkpoint loads with strict=True.
    """

    def __init__(
        self,
        img_size=518,
        patch_size=14,
        embed_dim=1024,
        total_budget=200000,
        camera_budget=384,
        eviction_strategy='repr_shift_spatial',
        intra_frame_keep_ratio=1.0,
        spatial_alpha=0.3,
        importance_weight: float = 0.3,
        fcra_enable: bool = True,
        fcra_budget: int = 450000,
        ssc_budget: int = 150000,
        fcra_anchor_policy: str = 'cov',
        fcra_temporal_pin: Optional[int] = None,
        fcra_displaced: str = 'drop',
        fcra_recent_full: bool = True,
        fcra_mode: str = 'cov',
        fcra_random_seed: int = 0,
    ):
        """
        Args:
            total_budget: total KV-cache budget (tokens, all layers) used when
                fcra_enable=False.
            spatial_alpha: SSTC spatial smoothing coefficient (alpha).
            importance_weight: SSTC balance between current-frame activation
                and historical diversity (beta).
            fcra_enable: enable the frame-level anchor zone (FCRA).
            fcra_budget: anchor-zone budget (tokens, all layers).
            ssc_budget: SSTC candidate-zone budget (tokens, all layers).
            fcra_anchor_policy: 'cov' re-selects anchors by coverage as the
                stream evolves; 'static' only swaps on a strict dispersion gain.
            fcra_temporal_pin: number of earliest anchors that are never
                displaced (None: max(1, A - 4)).
            fcra_displaced: 'drop' discards displaced anchors; 'demote' moves
                them to the SSTC candidate zone.
            fcra_recent_full: keep the newest frame complete and defer its
                eviction by one frame.
            fcra_mode: 'cov' (coverage selection) or 'random' (ablation).
        """
        super().__init__()

        self.intra_frame_keep_ratio = intra_frame_keep_ratio
        self.spatial_alpha = spatial_alpha
        self.aggregator = Aggregator(
            img_size=img_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
            eviction_strategy=eviction_strategy,
            intra_frame_keep_ratio=intra_frame_keep_ratio,
            spatial_alpha=spatial_alpha,
        )
        self.camera_head = CameraHead(dim_in=2 * embed_dim, total_budget=camera_budget)
        self.point_head = DPTHead(dim_in=2 * embed_dim, output_dim=4, activation="inv_log", conf_activation="expp1")
        self.depth_head = DPTHead(dim_in=2 * embed_dim, output_dim=2, activation="exp", conf_activation="expp1")
        self.track_head = TrackHead(dim_in=2 * embed_dim, patch_size=patch_size)
        self.total_budget = total_budget
        self.eviction_strategy = eviction_strategy
        self.importance_weight = importance_weight

        if fcra_enable and intra_frame_keep_ratio < 1.0:
            raise ValueError("FCRA requires intra_frame_keep_ratio=1.0")
        if fcra_mode not in ('cov', 'random'):
            raise ValueError(f"fcra_mode must be 'cov' or 'random', got {fcra_mode!r}")
        if fcra_displaced not in ('drop', 'demote'):
            raise ValueError(f"fcra_displaced must be 'drop' or 'demote', got {fcra_displaced!r}")
        if fcra_anchor_policy not in ('cov', 'static'):
            raise ValueError(f"fcra_anchor_policy must be 'cov' or 'static', got {fcra_anchor_policy!r}")
        self.fcra_enable = fcra_enable
        self.fcra_budget = fcra_budget
        self.ssc_budget = ssc_budget
        self.aggregator.fcra_enable = fcra_enable
        self.aggregator.fcra_budget = fcra_budget
        self.aggregator.ssc_budget = ssc_budget
        for blk in self.aggregator.global_blocks:
            attn = blk.attn
            attn.fcra_enable = fcra_enable
            attn.fcra_anchor_budget_tokens = fcra_budget // self.aggregator.depth
            attn.fcra_anchor_policy = fcra_anchor_policy
            attn.fcra_temporal_pin = fcra_temporal_pin
            attn.fcra_displaced = fcra_displaced
            attn.fcra_recent_full = fcra_recent_full
            attn.fcra_mode = fcra_mode
            attn.fcra_random_seed = fcra_random_seed

    def forward(
        self,
        views,
        query_points: torch.Tensor = None,
        history_info: Optional[dict] = None,
        past_key_values=None,
        use_cache=False,
        past_frame_idx=0
    ):
        images = torch.stack(
            [view["img"] for view in views], dim=0
        ).permute(1, 0, 2, 3, 4)    # B S C H W

        # If without batch dimension, add it
        if len(images.shape) == 4:
            images = images.unsqueeze(0)
        if query_points is not None and len(query_points.shape) == 2:
            query_points = query_points.unsqueeze(0)

        if history_info is None:
            history_info = {"token": None}

        aggregated_tokens_list, patch_start_idx = self.aggregator(images)
        predictions = {}

        with torch.cuda.amp.autocast(enabled=False):
            if self.camera_head is not None:
                pose_enc_list = self.camera_head(aggregated_tokens_list)
                predictions["pose_enc"] = pose_enc_list[-1]  # pose encoding of the last iteration

            if self.depth_head is not None:
                depth, depth_conf = self.depth_head(
                    aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx
                )
                predictions["depth"] = depth
                predictions["depth_conf"] = depth_conf

            if self.point_head is not None:
                pts3d, pts3d_conf = self.point_head(
                    aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx
                )
                predictions["world_points"] = pts3d
                predictions["world_points_conf"] = pts3d_conf

            if self.track_head is not None and query_points is not None:
                track_list, vis, conf = self.track_head(
                    aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx, query_points=query_points
                )
                predictions["track"] = track_list[-1]  # track of the last iteration
                predictions["vis"] = vis
                predictions["conf"] = conf
            predictions["images"] = images

            B, S = images.shape[:2]
            ress = []
            for s in range(S):
                res = {
                    'pts3d_in_other_view': predictions['world_points'][:, s],  # [B, H, W, 3]
                    'conf': predictions['world_points_conf'][:, s],  # [B, H, W]

                    'depth': predictions['depth'][:, s],  # [B, H, W, 1]
                    'depth_conf': predictions['depth_conf'][:, s],  # [B, H, W]
                    'camera_pose': predictions['pose_enc'][:, s, :],  # [B, 9]

                    **({'valid_mask': views[s]["valid_mask"]}
                    if 'valid_mask' in views[s] else {}),  # [B, H, W]

                    **({'track': predictions['track'][:, s],  # [B, N, 2]
                        'vis': predictions['vis'][:, s],  # [B, N]
                        'track_conf': predictions['conf'][:, s]}
                    if 'track' in predictions else {})
                }
                ress.append(res)
            return OVGGTppOutput(ress=ress, views=views)  # [S] [B, C, H, W]
    
    def inference(
        self,
        frames,
        query_points: torch.Tensor = None,
        past_key_values=None,
        frame_writer: Optional[Callable[[int, dict, dict], None]] = None,
        cache_results: bool = True,
        history_anchor_strategy: Optional[str] = None,
        anchor_interval: int = 250,
        min_anchor_interval: Optional[int] = 100,
        window_protect_frames: int = 0,
        max_anchors: int = 3,
        coverage_threshold: float = 0.2,
        anchor_keep_ratio: float = 0.05,
    ):
        # Reset the per-sequence cache state so that consecutive sequences
        # are independent.
        for m in self.modules():
            if hasattr(m, '_reset_cache_state'):
                m._reset_cache_state()
        if hasattr(self.aggregator, 'last_scores'):
            self.aggregator.last_scores = torch.zeros_like(self.aggregator.last_scores)
        if hasattr(self.camera_head, 'last_scores'):
            self.camera_head.last_scores = torch.zeros_like(self.camera_head.last_scores)

        if history_anchor_strategy is None:
            history_anchor_strategy = 'none' if self.fcra_enable else 'coverage'
        if self.fcra_enable:
            if history_anchor_strategy != 'none':
                raise ValueError("FCRA requires history_anchor_strategy='none'")
            if window_protect_frames:
                raise ValueError("FCRA is incompatible with window_protect_frames > 0")

        past_key_values = [None] * self.aggregator.depth
        past_key_values_camera = [None] * self.camera_head.trunk_depth
        total_budget = self.total_budget
        importance_weight = self.importance_weight

        # Calculate tokens per frame: camera(1) + register(4) + patches
        # For 518x392 with patch_size=14: 1 + 4 + (37 * 28) = 1041
        img_h, img_w = 392, 518  # Default from resolution
        if len(frames) > 0 and 'img' in frames[0]:
            sample_img = frames[0]['img']
            if sample_img.dim() == 3:  # [C, H, W]
                img_h, img_w = sample_img.shape[1], sample_img.shape[2]
            elif sample_img.dim() == 4:  # [B, C, H, W]
                img_h, img_w = sample_img.shape[2], sample_img.shape[3]
        patch_size = self.aggregator.patch_size
        num_patches = (img_h // patch_size) * (img_w // patch_size)
        tokens_per_frame = 1 + 4 + num_patches  # camera + register + patches
        window_token_count = max(int(window_protect_frames), 0) * tokens_per_frame

        # Initialize History Anchor Manager (count-based with FIFO)
        anchor_config = HistoryAnchorConfig(
            strategy=history_anchor_strategy,
            interval=anchor_interval,
            min_anchor_interval=min_anchor_interval,
            max_anchors=max_anchors,
            coverage_threshold=coverage_threshold,
            anchor_keep_ratio=anchor_keep_ratio,
        )
        anchor_manager = HistoryAnchorManager(anchor_config, tokens_per_frame)
        anchor_manager.image_size_hw = (img_h, img_w)

        all_ress = []
        processed_frames = []

        def _select_anchor_token_indices(conf_map: torch.Tensor) -> Optional[torch.Tensor]:
            if conf_map is None:
                return None

            special_count = self.aggregator.patch_start_idx
            anchor_chunk = max(int(tokens_per_frame * anchor_keep_ratio), 1)
            if anchor_chunk <= special_count:
                return torch.arange(anchor_chunk, device=conf_map.device).unsqueeze(0).expand(conf_map.shape[0], -1)

            keep_patches = anchor_chunk - special_count
            patch_h = img_h // patch_size
            patch_w = img_w // patch_size

            if conf_map.dim() == 4:
                conf_map = conf_map.squeeze(1)
            if conf_map.dim() != 3:
                return None

            pooled = F.adaptive_avg_pool2d(conf_map.unsqueeze(1), (patch_h, patch_w)).squeeze(1)
            flat = pooled.reshape(conf_map.shape[0], -1)
            keep_patches = min(keep_patches, flat.shape[1])
            if keep_patches <= 0:
                return torch.arange(anchor_chunk, device=conf_map.device).unsqueeze(0).expand(conf_map.shape[0], -1)

            topk = torch.topk(flat, k=keep_patches, dim=1).indices
            special_indices = torch.arange(special_count, device=conf_map.device).unsqueeze(0).expand(conf_map.shape[0], -1)
            return torch.cat([special_indices, topk + special_count], dim=1)

        for i, frame in enumerate(frames):
            # For fixed_interval: decision happens BEFORE inference
            fixed_interval_registered = False
            fixed_interval_is_fifo = False
            if history_anchor_strategy == 'fixed_interval':
                should_register, is_fifo, reason = anchor_manager.should_become_anchor(frame_idx=i)
                if should_register:
                    anchor_manager.register_anchor(i)
                    fixed_interval_registered = True
                    fixed_interval_is_fifo = is_fifo
                    fifo_msg = " (FIFO: oldest demoted)" if is_fifo else ""
                    print(f"[History Anchor] Frame {i} registered{fifo_msg}: {reason}")

            # Under FCRA each layer manages its own anchor zone (None).
            anchor_token_count = None if self.fcra_enable else anchor_manager.get_protected_token_count()

            images = frame["img"].unsqueeze(0)


            aggregator_output = self.aggregator(
                images,
                past_key_values=past_key_values,
                use_cache=True,
                past_frame_idx=i,
                total_budget=total_budget,  
                anchor_token_count=anchor_token_count,
                importance_weight=importance_weight,
                window_token_count=window_token_count,
            )


            if isinstance(aggregator_output, tuple) and len(aggregator_output) == 3:
                aggregated_tokens, patch_start_idx, past_key_values = aggregator_output
            else:
                aggregated_tokens, patch_start_idx = aggregator_output

            with torch.cuda.amp.autocast(enabled=False):
                if self.camera_head is not None:
                    num_cam_iters = 4  # camera head refinement iterations per frame
                    total_anchors = anchor_manager.get_num_anchors()  # 1 (global) + history
                    camera_anchor_token_count = total_anchors * num_cam_iters

                    pose_enc, past_key_values_camera = self.camera_head(
                        aggregated_tokens,
                        past_key_values_camera=past_key_values_camera,
                        use_cache=True,
                        anchor_token_count=camera_anchor_token_count,
                    )
                    pose_enc = pose_enc[-1]
                    camera_pose = pose_enc[:, 0, :]

                    # For fixed_interval: sync camera KV cache AFTER processing
                    if fixed_interval_registered:
                        past_key_values_camera = self.camera_head.sync_anchor_change(
                            past_key_values_camera,
                            anchor_token_count=camera_anchor_token_count,
                            num_cam_iters=4,
                            is_fifo=fixed_interval_is_fifo,
                        )

                if self.depth_head is not None:
                    depth, depth_conf = self.depth_head(
                        aggregated_tokens, images=images, patch_start_idx=patch_start_idx
                    )
                    depth = depth[:, 0]
                    depth_conf = depth_conf[:, 0]

                if self.point_head is not None:
                    pts3d, pts3d_conf = self.point_head(
                        aggregated_tokens, images=images, patch_start_idx=patch_start_idx
                    )
                    pts3d = pts3d[:, 0]
                    pts3d_conf = pts3d_conf[:, 0]

                if self.track_head is not None and query_points is not None:
                    track_list, vis, conf = self.track_head(
                        aggregated_tokens, images=images, patch_start_idx=patch_start_idx, query_points=query_points
                    )
                    track = track_list[-1][:, 0]
                    query_points = track
                    vis = vis[:, 0]
                    track_conf = conf[:, 0]

            if fixed_interval_registered:
                anchor_token_indices = _select_anchor_token_indices(pts3d_conf if self.point_head is not None else None)
                past_key_values = self.aggregator.sync_anchor_change(
                    past_key_values,
                    anchor_token_count=anchor_token_count,
                    tokens_per_frame=tokens_per_frame,
                    anchor_keep_ratio=anchor_keep_ratio,
                    anchor_token_indices=anchor_token_indices,
                    is_fifo=fixed_interval_is_fifo,
                )

            # For coverage strategy: decision happens AFTER depth/pose are available
            if history_anchor_strategy == 'coverage':
                should_register, is_fifo, reason, coverage = anchor_manager.should_become_anchor_coverage(
                    frame_idx=i,
                    current_depth=depth[0],  
                    current_pose=camera_pose[0],  
                )
                if should_register:
                    anchor_manager.register_anchor_coverage(i, depth[0], camera_pose[0])
                    fifo_msg = " (FIFO: oldest demoted)" if is_fifo else ""
                    print(f"[History Anchor] Frame {i} registered{fifo_msg}: {reason}")

                    anchor_token_count_post = anchor_manager.get_protected_token_count()
                    anchor_token_indices = _select_anchor_token_indices(pts3d_conf if self.point_head is not None else None)
                    past_key_values = self.aggregator.sync_anchor_change(
                        past_key_values,
                        anchor_token_count=anchor_token_count_post,
                        tokens_per_frame=tokens_per_frame,
                        anchor_keep_ratio=anchor_keep_ratio,
                        anchor_token_indices=anchor_token_indices,
                        is_fifo=is_fifo,
                    )

                    # Sync camera KV cache anchor zone with Aggregator's FIFO/promotion.
                    cam_anchor_count_post = anchor_manager.get_num_anchors() * 4
                    past_key_values_camera = self.camera_head.sync_anchor_change(
                        past_key_values_camera,
                        anchor_token_count=cam_anchor_count_post,
                        num_cam_iters=4,
                        is_fifo=is_fifo,
                    )

            res_gpu = {
                "pts3d_in_other_view": pts3d,
                "conf": pts3d_conf,
                "depth": depth,
                "depth_conf": depth_conf,
                "camera_pose": camera_pose,
                **({"valid_mask": frame["valid_mask"]} if "valid_mask" in frame else {}),
                **(
                    {"track": track, "vis": vis, "track_conf": track_conf}
                    if query_points is not None
                    else {}
                ),
            }
            res_cpu = {
                k: v.detach().cpu() if isinstance(v, torch.Tensor) else v
                for k, v in res_gpu.items()
            }
            if frame_writer is not None:
                frame_writer(i, frame, res_cpu)

            if cache_results:
                all_ress.append(res_cpu)
                processed_frames.append(
                    {nk: nv.detach().cpu() if isinstance(nv, torch.Tensor) else nv for nk, nv in frame.items()}
                )

            del res_gpu
            torch.cuda.empty_cache()

        return OVGGTppOutput(
            ress=all_ress if cache_results else None,
            views=processed_frames if cache_results else None,
        )