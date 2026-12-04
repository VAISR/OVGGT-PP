import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import argparse
import gc
import os.path as osp
import re
import time
from collections import defaultdict

import numpy as np
import open3d as o3d
import torch
from accelerate import Accelerator
from torch.utils.data._utils.collate import default_collate
from tqdm import tqdm


def get_args_parser():
    parser = argparse.ArgumentParser("OVGGT++ multi-view reconstruction evaluation", add_help=True)
    parser.add_argument("--weights", type=str, required=True, help="path to the checkpoint")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="7scenes", choices=["7scenes", "NRGBD", "eth3d"])
    parser.add_argument("--root_7scenes", type=str, default="data/7scenes")
    parser.add_argument("--root_nrgbd", type=str, default="data/neural_rgbd_data")
    parser.add_argument("--root_eth3d", type=str, default="data/eth3d")
    parser.add_argument("--scene", type=str, default=None, help="evaluate a single scene (default: all)")
    parser.add_argument("--seq_id", type=str, default=None, help="evaluate a single 7-Scenes sequence, e.g. seq-01")
    parser.add_argument("--size", type=int, default=518)
    parser.add_argument("--kf_every", type=int, default=2, help="frame stride")
    parser.add_argument("--max_frames", type=int, default=None, help="maximum number of frames per sequence")
    parser.add_argument("--voxel_size", type=float, default=0.0,
                        help="if > 0, voxel-downsample the fused clouds before ICP (saves RAM on long sequences)")
    parser.add_argument("--save_artifacts", action="store_true", help="save per-sequence point clouds")

    # Cache configuration (defaults: unified configuration of the paper).
    parser.add_argument("--fcra", type=str, default="on", choices=["on", "off"],
                        help="frame-coherent retention anchor; 'off' runs SSTC alone with --max_token_budget")
    parser.add_argument("--fcra_budget", type=int, default=450000, help="anchor-zone budget (tokens, all layers)")
    parser.add_argument("--ssc_budget", type=int, default=150000, help="SSTC candidate-zone budget (tokens, all layers)")
    parser.add_argument("--max_token_budget", type=int, default=600000,
                        help="total cache budget used when --fcra off")
    parser.add_argument("--camera_budget", type=int, default=384, help="camera-head cache budget")
    parser.add_argument("--anchor_policy", type=str, default="cov", choices=["cov", "static"],
                        help="'cov': dynamic coverage anchors; 'static': swap only on strict dispersion gain")
    parser.add_argument("--temporal_pin", type=int, default=None,
                        help="number of pinned earliest anchors (default: max(1, A - 4))")
    parser.add_argument("--fcra_displaced", type=str, default="drop", choices=["drop", "demote"])
    parser.add_argument("--recent_full", type=str, default="on", choices=["on", "off"],
                        help="recent-anchor deferral")
    parser.add_argument("--fcra_mode", type=str, default="cov", choices=["cov", "random"],
                        help="'random' selects anchors at random (ablation)")
    parser.add_argument("--fcra_seed", type=int, default=0)
    parser.add_argument("--spatial_alpha", type=float, default=0.3, help="SSTC smoothing coefficient (alpha)")
    parser.add_argument("--importance_weight", type=float, default=0.3, help="SSTC balance coefficient (beta)")
    parser.add_argument("--dap", type=str, default="off", choices=["on", "off"],
                        help="dynamic anchor protection (DAP); only valid with --fcra off")
    return parser


def build_model_kwargs(args):
    return {
        "total_budget": args.max_token_budget,
        "camera_budget": args.camera_budget,
        "spatial_alpha": args.spatial_alpha,
        "importance_weight": args.importance_weight,
        "fcra_enable": args.fcra == "on",
        "fcra_budget": args.fcra_budget,
        "ssc_budget": args.ssc_budget,
        "fcra_anchor_policy": args.anchor_policy,
        "fcra_temporal_pin": args.temporal_pin,
        "fcra_displaced": args.fcra_displaced,
        "fcra_recent_full": args.recent_full == "on",
        "fcra_mode": args.fcra_mode,
        "fcra_random_seed": args.fcra_seed,
    }


def build_dataset(args, resolution):
    from eval.mv_recon.data import ETH3D, NRGBD, SevenScenes

    if args.dataset == "7scenes":
        return SevenScenes(
            split="test",
            ROOT=args.root_7scenes,
            resolution=resolution,
            num_seq=1,
            full_video=True,
            kf_every=args.kf_every,
            test_id=args.scene,
            seq_id=args.seq_id,
            max_frames=args.max_frames,
        )
    if args.dataset == "NRGBD":
        return NRGBD(
            split="test",
            ROOT=args.root_nrgbd,
            resolution=resolution,
            num_seq=1,
            full_video=True,
            kf_every=args.kf_every,
            test_id=args.scene,
            seq_id=args.seq_id,
            max_frames=args.max_frames,
        )
    dataset = ETH3D(
        ROOT=args.root_eth3d,
        resolution=resolution,
        num_seq=1,
        full_video=True,
        kf_every=args.kf_every,
    )
    if args.scene:
        dataset.scene_list = [s for s in dataset.scene_list if s == args.scene]
        dataset.scenes = dataset.scene_list
        assert len(dataset.scene_list) == 1, f"scene {args.scene} not found in ETH3D"
    return dataset


def main(args):
    from eval.mv_recon.criterion import L21, Regr3D_t_ScaleShiftInv
    from eval.mv_recon.utils import accuracy, completion
    from ovggtpp.models.ovggtpp import OVGGTpp

    if args.fcra == "on" and args.dap == "on":
        raise SystemExit("--fcra on requires --dap off")

    if args.size == 512:
        resolution = (512, 384)
    elif args.size == 224:
        resolution = 224
    elif args.size == 518:
        resolution = (518, 392)
    else:
        raise NotImplementedError
    datasets_all = {args.dataset: build_dataset(args, resolution)}

    accelerator = Accelerator()
    device = accelerator.device

    model_kwargs = build_model_kwargs(args)
    print(f"OVGGT++ config: {model_kwargs}", flush=True)
    model = OVGGTpp(**model_kwargs)
    ckpt = torch.load(args.weights, map_location=device, weights_only=False)
    model.load_state_dict(ckpt, strict=True)
    model.eval()
    model = model.to("cuda")
    del ckpt
    os.makedirs(args.output_dir, exist_ok=True)

    history_anchor_strategy = "coverage" if args.dap == "on" else "none"
    criterion = Regr3D_t_ScaleShiftInv(L21, norm_mode=False, gt_scale=True)

    with torch.no_grad():
        for name_data, dataset in datasets_all.items():
            save_path = osp.join(args.output_dir, name_data)
            os.makedirs(save_path, exist_ok=True)
            log_file = osp.join(save_path, f"logs_{accelerator.process_index}.txt")

            with accelerator.split_between_processes(list(range(len(dataset)))) as idxs:
                for data_idx in tqdm(idxs):
                    batch = default_collate([dataset[data_idx]])
                    ignore_keys = {"depthmap", "dataset", "label", "instance", "idx", "true_shape", "rng"}
                    for view in batch:
                        for name in view.keys():
                            if name in ignore_keys:
                                continue
                            if isinstance(view[name], (tuple, list)):
                                view[name] = [x.to(device, non_blocking=True) for x in view[name]]
                            else:
                                view[name] = view[name].to(device, non_blocking=True)

                    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
                    with torch.cuda.amp.autocast(dtype=dtype):
                        for view in batch:
                            view["img"] = (view["img"] + 1.0) / 2.0

                    with torch.cuda.amp.autocast(dtype=dtype):
                        n_frames = len(batch)
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        results = model.inference(batch, history_anchor_strategy=history_anchor_strategy)
                        torch.cuda.synchronize()
                        dt = time.perf_counter() - t0
                        fps = (n_frames / dt) if dt > 0 else 0.0
                        preds, batch = results.ress, results.views

                    print(f"Evaluation for {name_data} {data_idx + 1}/{len(dataset)}")
                    gt_pts, pred_pts, gt_factor, pr_factor, masks, monitoring = criterion.get_all_pts3d_t(batch, preds)

                    pts_all, pts_gt_all, images_all, masks_all = [], [], [], []
                    for j, view in enumerate(batch):
                        image = view["img"].permute(0, 2, 3, 1).cpu().numpy()[0]
                        mask = view["valid_mask"].cpu().numpy()[0]
                        pts = pred_pts[j].cpu().numpy()[0]
                        pts_gt = gt_pts[j].detach().cpu().numpy()[0]

                        H, W = image.shape[:2]
                        cx, cy = W // 2, H // 2
                        l, t = cx - 112, cy - 112
                        r, b = cx + 112, cy + 112
                        images_all.append(image[t:b, l:r][None, ...])
                        pts_all.append(pts[t:b, l:r][None, ...])
                        pts_gt_all.append(pts_gt[t:b, l:r][None, ...])
                        masks_all.append(mask[t:b, l:r][None, ...])

                    images_all = np.concatenate(images_all, axis=0)
                    pts_all = np.concatenate(pts_all, axis=0)
                    pts_gt_all = np.concatenate(pts_gt_all, axis=0)
                    masks_all = np.concatenate(masks_all, axis=0)

                    scene_id = view["label"][0].rsplit("/", 1)[0]
                    scene_tag = scene_id.replace("/", "_")

                    if args.save_artifacts:
                        np.save(
                            os.path.join(save_path, f"{scene_tag}.npy"),
                            {
                                "images_all": images_all,
                                "pts_all": pts_all,
                                "pts_gt_all": pts_gt_all,
                                "masks_all": masks_all,
                            },
                        )

                    threshold = 100 if "DTU" in name_data else 0.1

                    pts_all_masked = pts_all[masks_all > 0]
                    pts_gt_all_masked = pts_gt_all[masks_all > 0]
                    images_all_masked = images_all[masks_all > 0]

                    finite = np.isfinite(pts_all_masked)
                    pts_all_masked = pts_all_masked[finite]
                    pts_gt_all_masked = pts_gt_all_masked[finite]

                    pcd = o3d.geometry.PointCloud()
                    pcd.points = o3d.utility.Vector3dVector(pts_all_masked.reshape(-1, 3))
                    pcd.colors = o3d.utility.Vector3dVector(images_all_masked.reshape(-1, 3))
                    if args.save_artifacts:
                        o3d.io.write_point_cloud(os.path.join(save_path, f"{scene_tag}-mask.ply"), pcd)

                    pcd_gt = o3d.geometry.PointCloud()
                    pcd_gt.points = o3d.utility.Vector3dVector(pts_gt_all_masked.reshape(-1, 3))
                    pcd_gt.colors = o3d.utility.Vector3dVector(images_all_masked.reshape(-1, 3))
                    if args.save_artifacts:
                        o3d.io.write_point_cloud(os.path.join(save_path, f"{scene_tag}-gt.ply"), pcd_gt)

                    if args.voxel_size > 0:
                        pcd = pcd.voxel_down_sample(args.voxel_size)
                        pcd_gt = pcd_gt.voxel_down_sample(args.voxel_size)

                    reg_p2p = o3d.pipelines.registration.registration_icp(
                        pcd,
                        pcd_gt,
                        threshold,
                        np.eye(4),
                        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                    )
                    pcd = pcd.transform(reg_p2p.transformation)
                    if args.save_artifacts:
                        o3d.io.write_point_cloud(os.path.join(save_path, f"{scene_tag}-mask_align.ply"), pcd)

                    pcd.estimate_normals()
                    pcd_gt.estimate_normals()
                    gt_normal = np.asarray(pcd_gt.normals)
                    pred_normal = np.asarray(pcd.normals)

                    acc, acc_med, nc1, nc1_med = accuracy(pcd_gt.points, pcd.points, gt_normal, pred_normal)
                    comp, comp_med, nc2, nc2_med = completion(pcd_gt.points, pcd.points, gt_normal, pred_normal)
                    line = (
                        f"Idx: {scene_id}, Acc: {acc}, Comp: {comp}, NC1: {nc1}, NC2: {nc2} - "
                        f"Acc_med: {acc_med}, Compc_med: {comp_med}, NC1c_med: {nc1_med}, NC2c_med: {nc2_med}"
                        f", Time: {dt:.3f}, FPS: {fps:.3f}"
                    )
                    print(line)
                    with open(log_file, "a") as f:
                        f.write(line + "\n")

                    del pcd, pcd_gt, gt_normal, pred_normal, reg_p2p
                    del pts_all, pts_gt_all, images_all, masks_all
                    del pts_all_masked, pts_gt_all_masked, images_all_masked
                    del preds, results
                    torch.cuda.empty_cache()
                    gc.collect()

            accelerator.wait_for_everyone()
            if accelerator.is_main_process:
                to_write = ""
                for i in range(8):
                    sub_log = osp.join(save_path, f"logs_{i}.txt")
                    if not os.path.exists(sub_log):
                        break
                    with open(sub_log, "r") as f_sub:
                        to_write += f_sub.read()

                metrics = defaultdict(list)
                for line in to_write.strip().split("\n"):
                    match = regex.match(line)
                    if match:
                        data = match.groupdict()
                        for key, value in data.items():
                            if key != "scene_id" and value is not None:
                                metrics[key].append(float(value))
                        metrics["nc"].append((float(data["nc1"]) + float(data["nc2"])) / 2)
                        metrics["nc_med"].append((float(data["nc1_med"]) + float(data["nc2_med"])) / 2)
                mean_metrics = {m: sum(v) / len(v) for m, v in metrics.items()}

                print_str = f"{'mean'.ljust(20)}: "
                for m_name, value in mean_metrics.items():
                    print_str += f"{m_name}: {value:.3f} | "
                peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                print_str += f"peak_mem_gb: {peak_gb:.3f} | \n"
                with open(osp.join(save_path, "logs_all.txt"), "w") as f:
                    f.write(to_write + print_str)
                print(print_str, flush=True)


pattern = r"""
    Idx:\s*(?P<scene_id>[^,]+),\s*
    Acc:\s*(?P<acc>[^,]+),\s*
    Comp:\s*(?P<comp>[^,]+),\s*
    NC1:\s*(?P<nc1>[^,]+),\s*
    NC2:\s*(?P<nc2>[^,]+)\s*-\s*
    Acc_med:\s*(?P<acc_med>[^,]+),\s*
    Compc_med:\s*(?P<comp_med>[^,]+),\s*
    NC1c_med:\s*(?P<nc1_med>[^,]+),\s*
    NC2c_med:\s*(?P<nc2_med>[^,]+?)
    (?:\s*,\s*Time:\s*(?P<time>[^,]+),\s*FPS:\s*(?P<fps>[^,\s]+))?
    \s*$
"""
regex = re.compile(pattern, re.VERBOSE)


if __name__ == "__main__":
    main(get_args_parser().parse_args())
