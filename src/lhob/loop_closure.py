"""Loop closure for the long-horizon backend.

Runs after the chunk-wise pass and before the relative chunk transforms are
accumulated, and refines `app.sim3_list` in place:

  1. SALAD retrieval over the frame list gives loop pairs (idx_a, idx_b).
  2. Each pair is mapped to its two home chunks and local windows.
  3. The two windows are reconstructed together in one OVGGT++ pass.
  4. The window slices are aligned to their home chunks (S_a, S_b), giving the
     loop measurement S_ab = S_b o S_a^-1.
  5. The sequential edges and loop constraints are optimized as a Sim(3) pose
     graph.

Adapted from VGGT-Long and DA3-Streaming.
"""

import os
from pathlib import Path

import numpy as np
import torch

from loop_utils.sim3utils import compute_sim3_ab, process_loop_list


def remove_duplicates(loop_results):
    """Drop same-chunk pairs and de-duplicate by (chunk_a, chunk_b).

    ``loop_results`` items are ``(chunk_a, range_a, chunk_b, range_b)``.
    """
    seen = set()
    result = []
    for item in loop_results:
        if item[0] == item[2]:          # both windows fall in the same chunk
            continue
        key = (item[0], item[2])
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result


def detect_loop_pairs(app):
    """Run SALAD loop detection over ``app.img_list`` (not a fresh dir glob).

    Returns a list of ``(idx_a, idx_b)`` frame-index pairs in ``app.img_list``
    index space so they align with ``app.chunk_indices``.
    """
    det = app.loop_detector
    # Use the exact (possibly strided or truncated) frame list of the pipeline
    # so that loop indices share the chunk index space.
    det.image_paths = [Path(p) for p in app.img_list]
    det.extract_descriptors()   # uses the already-loaded model + injected paths
    det.find_loop_closures()
    det.save_results()
    return det.get_loop_list()


def get_loop_sim3_from_loop_predict(app, loop_predict_list):
    """Turn per-loop mini-chunk predictions into loop Sim3 constraints.

    ``loop_predict_list`` items are ``(loop_item, loop_pred)`` where
    ``loop_item = (chunk_a, range_a, chunk_b, range_b)`` and ``loop_pred`` is a
    ``ChunkPrediction`` over ``window_a ++ window_b`` (a single OVGGT++ pass).

    Returns ``[(chunk_a, chunk_b, (s_ab, R_ab, t_ab)), ...]`` for the optimizer.
    """
    loop_sim3_list = []
    for loop_item, loop_pred in loop_predict_list:
        chunk_idx_a, chunk_a_range, chunk_idx_b, chunk_b_range = loop_item

        # The model predicts world points directly -> no depth reconstruction needed.
        wp_loop = loop_pred.world_points            # [len_a + len_b, H, W, 3]
        conf_loop = loop_pred.world_points_conf     # [len_a + len_b, H, W]

        len_a = chunk_a_range[1] - chunk_a_range[0]
        len_b = chunk_b_range[1] - chunk_b_range[0]

        # window a = first len_a frames; window b = last len_b frames.
        wp_loop_a, conf_loop_a = wp_loop[:len_a], conf_loop[:len_a]
        wp_loop_b, conf_loop_b = wp_loop[-len_b:], conf_loop[-len_b:]

        # ---- home chunk a (stored, unaligned, in chunk a's own local frame) ----
        chunk_a = np.load(
            os.path.join(app.result_unaligned_dir, f"chunk_{chunk_idx_a}.npy"),
            allow_pickle=True,
        ).item()
        rela_begin_a = chunk_a_range[0] - app.chunk_indices[chunk_idx_a][0]
        rela_end_a = rela_begin_a + len_a
        wp_a = chunk_a["world_points"][rela_begin_a:rela_end_a]
        conf_a = chunk_a["conf"][rela_begin_a:rela_end_a]

        # align_2pcds(target=home, source=loop) -> Sim3 mapping loop -> chunk_a
        print(f"[loop] chunk_a align (chunk {chunk_idx_a}, frames {chunk_a_range})")
        s_a, R_a, t_a = app.align_2pcds(wp_a, conf_a, wp_loop_a, conf_loop_a)

        # ---- home chunk b ----
        chunk_b = np.load(
            os.path.join(app.result_unaligned_dir, f"chunk_{chunk_idx_b}.npy"),
            allow_pickle=True,
        ).item()
        rela_begin_b = chunk_b_range[0] - app.chunk_indices[chunk_idx_b][0]
        rela_end_b = rela_begin_b + len_b
        wp_b = chunk_b["world_points"][rela_begin_b:rela_end_b]
        conf_b = chunk_b["conf"][rela_begin_b:rela_end_b]

        print(f"[loop] chunk_b align (chunk {chunk_idx_b}, frames {chunk_b_range})")
        s_b, R_b, t_b = app.align_2pcds(wp_b, conf_b, wp_loop_b, conf_loop_b)

        # a -> b Sim3 = S_b o S_a^{-1} (chunk_a-frame -> chunk_b-frame)
        s_ab, R_ab, t_ab = compute_sim3_ab((s_a, R_a, t_a), (s_b, R_b, t_b))
        print(f"[loop] a->b Sim3: s={s_ab}, |t|={np.linalg.norm(t_ab):.4f}")

        loop_sim3_list.append((chunk_idx_a, chunk_idx_b, (s_ab, R_ab, t_ab)))

    return loop_sim3_list


def run_loop_closure(app):
    """Full loop-closure pass over a ``LongHorizonBackend`` instance.

    Edits ``app.sim3_list`` (relative chunk Sim3 edges, BEFORE accumulation) in
    place. No-op (leaves ``app.sim3_list`` unchanged) when no usable loop is
    found. Must be called before ``accumulate_sim3_transforms``.
    """
    if len(app.sim3_list) == 0:
        print("[loop] single chunk / no sequential edges -> nothing to close.")
        return

    # ---- 1. SALAD loop detection ----
    print("[loop] running SALAD loop detection ...")
    loop_list = detect_loop_pairs(app)
    print(f"[loop] {len(loop_list)} raw loop pairs")

    # free the detector (SALAD + DINOv2) before the loop mini-chunk inferences
    app.loop_detector = None
    if app.device == "cuda":
        torch.cuda.empty_cache()

    # ---- 2. map pairs to (chunk_a, range_a, chunk_b, range_b) ----
    half_window = int(app.config["Model"]["loop_chunk_size"] / 2)
    loop_results = process_loop_list(app.chunk_indices, loop_list, half_window=half_window)
    loop_results = remove_duplicates(loop_results)
    print(f"[loop] {len(loop_results)} cross-chunk loop candidates after dedup")

    if len(loop_results) == 0:
        print("[loop] no cross-chunk loops -> loop closure is a no-op.")
        return

    # ---- 3. per-loop mini-chunk inference (window_a ++ window_b) ----
    loop_predict_list = []
    for item in loop_results:
        chunk_idx_a, range_a, chunk_idx_b, range_b = item
        paths = app.img_list[range_a[0]:range_a[1]] + app.img_list[range_b[0]:range_b[1]]
        print(f"[loop] mini-chunk inference: chunks ({chunk_idx_a},{chunk_idx_b}), "
              f"{len(paths)} frames")
        loop_pred = app.backbone.inference(paths)
        loop_predict_list.append((item, loop_pred))
        if app.device == "cuda":
            torch.cuda.empty_cache()

    # ---- 4. loop Sim3 constraints ----
    loop_sim3_list = get_loop_sim3_from_loop_predict(app, loop_predict_list)

    if len(loop_sim3_list) == 0:
        print("[loop] no valid loop Sim3 constraints -> no-op.")
        return

    # ---- 5. Sim3 pose-graph optimization (in-place on relative edges) ----
    print(f"[loop] optimizing pose graph with {len(loop_sim3_list)} loop constraints ...")
    app.sim3_list = app.loop_optimizer.optimize(app.sim3_list, loop_sim3_list)
    print("[loop] loop closure done; sim3_list updated (still relative, pre-accumulate).")
