"""Round-2 VGGT diagnostic, clean re-export, fast-TTO MCMC run, and preview builder.

Fixes the three root causes identified in Round-1 `exp_b_vggt_hybrid_2k` (PSNR 15.33,
LPIPS 0.767, step-499 PSNR 7.05):
    1. Unpadded square-image masking + voxel downsampling (prevents padding-border
       outliers and dense 3-NN Gaussian scale collapse).
    2. Shared calibrated camera intrinsics K (with focal-ratio depth adjustment so
       multi-view parallax stays consistent with VGGT extrinsics and GT K).
    3. Better Fast-TTO MCMC schedule (5k steps, earlier refine start, larger init scale)
       and applying learned `pose_adjust` residuals when rendering lateral shifts.

Pure-Python geometry/downsampling helpers live at module top level without importing
torch/gsplat, so they remain unit-testable on CPU.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from colmap_io import (
    Camera,
    ImagePose,
    read_cameras_binary,
    read_images_binary,
    read_points3D_binary,
    rotmat2qvec,
    write_cameras_binary,
    write_images_binary,
    write_points3D_from_arrays,
)
from eval_pose_and_lateral_shift import compute_pose_metrics


# ---------------------------------------------------------------------------
# Pure-Python CPU-testable helpers
# ---------------------------------------------------------------------------


def compute_unpadded_mask_and_scaled_K(
    orig_coords_row: Sequence[float],
    img_load_res: int,
    vggt_res: int,
    gt_K: np.ndarray,
    margin: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute valid unpadded pixel mask and calibrated K inside VGGT square frame.

    Args:
        orig_coords_row: [x1, y1, x2, y2, orig_w, orig_h] from VGGT's
            `load_and_preprocess_images_square`.
        img_load_res: Square load resolution used by VGGT (e.g. 1024).
        vggt_res: VGGT network input/output square resolution (e.g. 518).
        gt_K: Original calibrated 3x3 pinhole intrinsic matrix.
        margin: Extra inset margin in pixels (at `vggt_res`) to exclude pad seams.

    Returns:
        valid_mask: Boolean array of shape (vggt_res, vggt_res).
        K_vggt: float64 3x3 intrinsic matrix matching `gt_K` in the padded
            `vggt_res x vggt_res` frame.
    """
    row = np.asarray(orig_coords_row, dtype=np.float64).reshape(-1)
    if row.size < 6:
        raise ValueError(f"Expected orig_coords_row with 6 elements, got {row.size}")
    x1, y1, x2, y2, orig_w, orig_h = [float(v) for v in row[:6]]

    K = np.asarray(gt_K, dtype=np.float64).reshape(3, 3)
    scale_to_vggt = float(vggt_res) / float(img_load_res)
    u1 = x1 * scale_to_vggt
    v1 = y1 * scale_to_vggt
    u2 = x2 * scale_to_vggt
    v2 = y2 * scale_to_vggt

    xs = np.arange(vggt_res, dtype=np.float64)
    ys = np.arange(vggt_res, dtype=np.float64)
    x_ok = (xs >= max(u1 + float(margin), 0.0)) & (xs < min(u2 - float(margin), float(vggt_res)))
    y_ok = (ys >= max(v1 + float(margin), 0.0)) & (ys < min(v2 - float(margin), float(vggt_res)))
    valid_mask = y_ok[:, None] & x_ok[None, :]

    resize_ratio = max(orig_w, orig_h) / float(vggt_res)
    if resize_ratio <= 0.0:
        raise ValueError(f"Invalid original image dimensions: ({orig_w}, {orig_h})")

    K_vggt = np.array(
        [
            [K[0, 0] / resize_ratio, 0.0, u1 + K[0, 2] / resize_ratio],
            [0.0, K[1, 1] / resize_ratio, v1 + K[1, 2] / resize_ratio],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return valid_mask, K_vggt


def voxel_downsample_points(
    xyz: np.ndarray,
    rgb: np.ndarray,
    target_max_points: int = 80000,
    grid_div: int = 220,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Filter non-finite points, keep 1 point per voxel, and cap point count.

    Shuffles before unique voxel selection so points are drawn evenly across frames
    rather than biasing toward frame 0.
    """
    pts = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    cols = np.asarray(rgb, dtype=np.uint8).reshape(-1, 3)
    if pts.shape[0] != cols.shape[0]:
        raise ValueError(f"xyz/rgb length mismatch: {pts.shape[0]} vs {cols.shape[0]}")

    finite = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite]
    cols = cols[finite]
    if pts.shape[0] == 0:
        return pts, cols, 0.0

    p5 = np.percentile(pts, 5, axis=0)
    p95 = np.percentile(pts, 95, axis=0)
    extent = float(np.linalg.norm(p95 - p5))
    if extent < 1e-6:
        extent = float(np.linalg.norm(np.ptp(pts, axis=0)))
    voxel_size = max(extent / float(max(grid_div, 1)), 1e-4)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(pts.shape[0])
    pts_perm = pts[perm]
    cols_perm = cols[perm]

    coords = np.floor(pts_perm / voxel_size).astype(np.int64)
    _, keep_idx = np.unique(coords, axis=0, return_index=True)
    pts_ds = pts_perm[keep_idx]
    cols_ds = cols_perm[keep_idx]

    if target_max_points > 0 and pts_ds.shape[0] > target_max_points:
        sub_idx = rng.choice(pts_ds.shape[0], size=target_max_points, replace=False)
        pts_ds = pts_ds[sub_idx]
        cols_ds = cols_ds[sub_idx]

    return pts_ds, cols_ds, float(voxel_size)


def median_3nn_distance(
    xyz: np.ndarray,
    sample_size: int = 4096,
    seed: int = 42,
) -> float:
    """Estimate median distance to the 3rd nearest neighbor."""
    pts = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    finite = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite]
    n = pts.shape[0]
    if n < 4:
        return 0.0

    rng = np.random.default_rng(seed)
    q_idx = rng.choice(n, size=min(n, sample_size), replace=False)
    queries = pts[q_idx]

    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(pts)
        dists, _ = tree.query(queries, k=4)
        return float(np.median(dists[:, 3]))
    except ImportError:
        ref = pts if n <= 20000 else pts[rng.choice(n, size=20000, replace=False)]
        third_dists = np.empty((queries.shape[0],), dtype=np.float64)
        chunk = 256
        for start in range(0, queries.shape[0], chunk):
            q_chunk = queries[start : start + chunk]
            diff = q_chunk[:, None, :] - ref[None, :, :]
            sq_d = np.sum(diff * diff, axis=-1)
            part = np.partition(sq_d, 3, axis=1)[:, 3]
            third_dists[start : start + chunk] = np.sqrt(np.maximum(part, 0.0))
        return float(np.median(third_dists))


def _camera_to_K(cam: Camera) -> np.ndarray:
    if cam.model == "PINHOLE":
        fx, fy, cx, cy = [float(x) for x in cam.params[:4]]
    elif cam.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
        f, cx, cy = [float(x) for x in cam.params[:3]]
        fx = fy = f
    else:
        fx, fy, cx, cy = [float(x) for x in cam.params[:4]]
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def _trajectory_radius(images_bin: Dict[int, ImagePose]) -> float:
    if not images_bin:
        return 1.0
    centers = np.stack([im.camera_center() for im in images_bin.values()], axis=0)
    mu = centers.mean(axis=0)
    rad = float(np.max(np.linalg.norm(centers - mu, axis=1)))
    return max(rad, 1e-6)


def _ckpt_step(path: Path) -> int:
    m = re.search(r"ckpt_(\d+)", path.stem)
    return int(m.group(1)) if m else -1


def _sorted_ckpts(ckpt_dir: Path) -> List[Path]:
    if not ckpt_dir.is_dir():
        return []
    return sorted(ckpt_dir.glob("ckpt_*.pt"), key=_ckpt_step)


def _match_flag(help_text: str, candidates: Sequence[str]) -> Optional[str]:
    for flag in candidates:
        # Match whole option token (followed by whitespace, '=', '[', or end)
        if re.search(re.escape(flag) + r"(?=$|[\s=\[,])", help_text):
            return flag
    return None


def _run_cmd(
    cmd: Sequence[str],
    cwd: Optional[Path] = None,
    env: Optional[Dict[str, str]] = None,
    check: bool = True,
) -> Tuple[float, int]:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    t0 = time.time()
    proc = subprocess.run(
        list(cmd),
        cwd=str(cwd) if cwd else None,
        env=env,
        check=check,
    )
    dt = time.time() - t0
    print(f"<<< done in {dt:.1f}s (exit={proc.returncode})", flush=True)
    return dt, proc.returncode


def _sync_dir(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst)


def _ensure_downscaled_images(data_dir: Path, factor: int = 2) -> Path:
    src_dir = data_dir / "images"
    dst_dir = data_dir / f"images_{factor}"
    if factor <= 1:
        return src_dir
    src_files = sorted(p for p in src_dir.iterdir() if p.is_file())
    if dst_dir.is_dir() and len(list(dst_dir.glob("*"))) == len(src_files):
        return dst_dir
    from PIL import Image

    dst_dir.mkdir(parents=True, exist_ok=True)
    for p in src_files:
        with Image.open(p) as im:
            w, h = im.size
            resized = im.resize(
                (max(w // factor, 1), max(h // factor, 1)), Image.Resampling.LANCZOS
            )
            resized.save(dst_dir / p.name, quality=95)
    print(f"[IMAGES] Created {dst_dir} ({len(src_files)} images, factor={factor}).", flush=True)
    return dst_dir


def _flush_and_disconnect(log_dir: Path, drive_exp: Path, reason: str) -> None:
    print(f"\n[AUTO-DISCONNECT] reason={reason}", flush=True)
    try:
        if Path("/content/drive/MyDrive").is_dir():
            dbg = drive_exp / "debug_logs"
            dbg.mkdir(parents=True, exist_ok=True)
            if log_dir.is_dir():
                for p in log_dir.glob("*"):
                    if p.is_file():
                        shutil.copy2(p, dbg / p.name)
            os.sync()
    except Exception as exc:
        print(f"[WARN] Could not copy debug logs: {exc}", flush=True)
    try:
        from google.colab import drive

        drive.flush_and_unmount()
    except Exception as exc:
        print(f"[WARN] flush_and_unmount note: {exc}", flush=True)
    time.sleep(3)
    try:
        from google.colab import runtime

        runtime.unassign()
    except Exception as exc:
        print(f"[WARN] runtime.unassign note: {exc}", flush=True)


# ---------------------------------------------------------------------------
# Stage 0: Stage & Round-1 Diagnostics
# ---------------------------------------------------------------------------


def _stage_and_diagnose(
    scene_name: str,
    drive_lab: Path,
    work_root: Path,
) -> Tuple[Path, Path, Path, Path, Dict[str, Any]]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is NOT available.")
    props = torch.cuda.get_device_properties(0)
    print(
        f"[GPU] {props.name} | VRAM={props.total_memory / 1e9:.2f} GB | "
        f"torch={torch.__version__} | cuda={torch.version.cuda}",
        flush=True,
    )

    if not Path("/content/drive/MyDrive").is_dir():
        from google.colab import drive

        drive.mount("/content/drive")

    drive_prep = drive_lab / "prepared" / scene_name
    drive_exp = drive_lab / "experiments" / scene_name
    work_prep = work_root / "prepared" / scene_name
    work_exp = work_root / "experiments" / scene_name
    work_prep.mkdir(parents=True, exist_ok=True)
    work_exp.mkdir(parents=True, exist_ok=True)

    for sub in ("gt_colmap", "vggt_colmap"):
        src = drive_prep / sub
        dst = work_prep / sub
        if not (dst / "sparse" / "0" / "cameras.bin").is_file():
            if not (src / "sparse" / "0" / "cameras.bin").is_file():
                raise FileNotFoundError(f"Missing required directory on Drive: {src}")
            print(f"[STAGE] Copying {src} -> {dst}", flush=True)
            _sync_dir(src, dst)

    for sub in ("vggt_pose_eval", "exp_a_gt_15k", "exp_b_vggt_hybrid_2k"):
        src = drive_exp / sub
        dst = work_exp / sub
        if src.is_dir() and not dst.is_dir():
            print(f"[STAGE] Copying {src} -> {dst}", flush=True)
            _sync_dir(src, dst)

    gt_cams = read_cameras_binary(work_prep / "gt_colmap" / "sparse" / "0" / "cameras.bin")
    gt_imgs = read_images_binary(work_prep / "gt_colmap" / "sparse" / "0" / "images.bin")
    gt_pts = read_points3D_binary(work_prep / "gt_colmap" / "sparse" / "0" / "points3D.bin")
    gt_cam = next(iter(gt_cams.values()))
    gt_K = _camera_to_K(gt_cam)
    gt_xyz = np.stack([p.xyz for p in gt_pts.values()], axis=0)
    gt_rad = _trajectory_radius(gt_imgs)
    gt_3nn = median_3nn_distance(gt_xyz)

    v1_cams = read_cameras_binary(work_prep / "vggt_colmap" / "sparse" / "0" / "cameras.bin")
    v1_imgs = read_images_binary(work_prep / "vggt_colmap" / "sparse" / "0" / "images.bin")
    v1_pts = read_points3D_binary(work_prep / "vggt_colmap" / "sparse" / "0" / "points3D.bin")
    v1_fxs = np.array([float(c.params[0]) for c in v1_cams.values()], dtype=np.float64)
    v1_fys = np.array([float(c.params[1]) for c in v1_cams.values()], dtype=np.float64)
    v1_xyz = np.stack([p.xyz for p in v1_pts.values()], axis=0)
    v1_rad = _trajectory_radius(v1_imgs)
    v1_3nn = median_3nn_distance(v1_xyz)

    exp_a_ckpts = [p.name for p in _sorted_ckpts(work_exp / "exp_a_gt_15k" / "ckpts")]
    diag = {
        "gt_camera": {
            "num_cameras": len(gt_cams),
            "model": gt_cam.model,
            "width": gt_cam.width,
            "height": gt_cam.height,
            "fx": round(float(gt_K[0, 0]), 2),
            "fy": round(float(gt_K[1, 1]), 2),
            "cx": round(float(gt_K[0, 2]), 2),
            "cy": round(float(gt_K[1, 2]), 2),
        },
        "vggt_v1_intrinsics": {
            "num_cameras": len(v1_cams),
            "fx_min": round(float(v1_fxs.min()), 2),
            "fx_median": round(float(np.median(v1_fxs)), 2),
            "fx_max": round(float(v1_fxs.max()), 2),
            "fy_min": round(float(v1_fys.min()), 2),
            "fy_median": round(float(np.median(v1_fys)), 2),
            "fy_max": round(float(v1_fys.max()), 2),
            "fx_median_err_pct": round(
                100.0 * (float(np.median(v1_fxs)) - float(gt_K[0, 0])) / float(gt_K[0, 0]), 2
            ),
            "fy_median_err_pct": round(
                100.0 * (float(np.median(v1_fys)) - float(gt_K[1, 1])) / float(gt_K[1, 1]), 2
            ),
        },
        "point_cloud_spacing": {
            "gt_num_pts": int(gt_xyz.shape[0]),
            "gt_traj_radius": round(gt_rad, 4),
            "gt_median_3nn": round(gt_3nn, 6),
            "gt_3nn_over_radius": round(gt_3nn / gt_rad, 6),
            "vggt_v1_num_pts": int(v1_xyz.shape[0]),
            "vggt_v1_traj_radius": round(v1_rad, 4),
            "vggt_v1_median_3nn": round(v1_3nn, 6),
            "vggt_v1_3nn_over_radius": round(v1_3nn / v1_rad, 6),
        },
        "exp_a_ckpts": exp_a_ckpts,
    }

    print("\n=== Round-1 Diagnostics ===", flush=True)
    print(json.dumps(diag, indent=2), flush=True)
    return drive_prep, drive_exp, work_prep, work_exp, diag


# ---------------------------------------------------------------------------
# Stage 1: Clean VGGT Re-Export (vggt_colmap_v2)
# ---------------------------------------------------------------------------


def _export_vggt_v2(
    repos_root: Path,
    drive_prep: Path,
    work_prep: Path,
    work_exp: Path,
    drive_exp: Path,
    force: bool = False,
) -> Dict[str, Any]:
    v2_dir = work_prep / "vggt_colmap_v2"
    drive_v2_dir = drive_prep / "vggt_colmap_v2"
    pose_eval_dir = work_exp / "vggt_v2_pose_eval"
    drive_pose_eval_dir = drive_exp / "vggt_v2_pose_eval"

    if (
        not force
        and (drive_v2_dir / "sparse" / "0" / "cameras.bin").is_file()
        and (drive_v2_dir / "vggt_timing.json").is_file()
        and (drive_pose_eval_dir / "pose_metrics.json").is_file()
    ):
        print("\n[SKIP] vggt_colmap_v2 already on Drive; staging locally.", flush=True)
        _sync_dir(drive_v2_dir, v2_dir)
        _sync_dir(drive_pose_eval_dir, pose_eval_dir)
        _ensure_downscaled_images(v2_dir, factor=2)
        return json.loads((v2_dir / "vggt_timing.json").read_text(encoding="utf-8"))

    import torch
    import torch.nn.functional as F

    vggt_repo = repos_root / "vggt"
    repos_root.mkdir(parents=True, exist_ok=True)
    if not vggt_repo.is_dir():
        _run_cmd(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/facebookresearch/vggt.git",
                str(vggt_repo),
            ]
        )
    if str(vggt_repo) not in sys.path:
        sys.path.insert(0, str(vggt_repo))

    from vggt.models.vggt import VGGT
    from vggt.utils.geometry import unproject_depth_map_to_point_map
    from vggt.utils.load_fn import load_and_preprocess_images_square
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    np.random.seed(42)
    torch.manual_seed(42)
    random.seed(42)

    gt_dir = work_prep / "gt_colmap"
    gt_cams = read_cameras_binary(gt_dir / "sparse" / "0" / "cameras.bin")
    gt_cam = next(iter(gt_cams.values()))
    gt_K = _camera_to_K(gt_cam)
    gt_w, gt_h = int(gt_cam.width), int(gt_cam.height)

    if v2_dir.exists():
        shutil.rmtree(v2_dir)
    sparse_0 = v2_dir / "sparse" / "0"
    sparse_0.mkdir(parents=True, exist_ok=True)
    _sync_dir(gt_dir / "images", v2_dir / "images")
    _ensure_downscaled_images(v2_dir, factor=2)

    image_path_list = sorted(glob.glob(str(v2_dir / "images" / "*")))
    base_names = [os.path.basename(p) for p in image_path_list]
    print(f"\n[VGGT-v2] Running clean VGGT export on {len(base_names)} images...", flush=True)

    device = "cuda"
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    t_load0 = time.time()
    model = VGGT()
    _URL = "https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt"
    model.load_state_dict(torch.hub.load_state_dict_from_url(_URL))
    model.eval().to(device)
    print(f"[VGGT-v2] Model loaded in {time.time() - t_load0:.2f}s (dtype={dtype})", flush=True)

    img_load_res = 1024
    vggt_res = 518
    images, original_coords = load_and_preprocess_images_square(image_path_list, img_load_res)
    images = images.to(device)
    orig_coords_np = original_coords.cpu().numpy()

    torch.cuda.synchronize()
    t_inf0 = time.time()
    imgs_in = F.interpolate(images, size=(vggt_res, vggt_res), mode="bilinear", align_corners=False)
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=dtype):
            imgs_b = imgs_in[None]
            aggregated_tokens_list, ps_idx = model.aggregator(imgs_b)
        pose_enc = model.camera_head(aggregated_tokens_list)[-1]
        extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, imgs_b.shape[-2:])
        depth_map, depth_conf = model.depth_head(aggregated_tokens_list, imgs_b, ps_idx)
    torch.cuda.synchronize()
    t_inf = time.time() - t_inf0

    extrinsic_np = extrinsic.squeeze(0).cpu().numpy()
    intrinsic_np = intrinsic.squeeze(0).cpu().numpy()
    depth_np = depth_map.squeeze(0).cpu().numpy()
    if depth_np.ndim == 4 and depth_np.shape[-1] == 1:
        depth_np = depth_np[..., 0]
    conf_np = depth_conf.squeeze(0).cpu().numpy()
    if conf_np.ndim == 4 and conf_np.shape[-1] == 1:
        conf_np = conf_np[..., 0]

    # Free GPU memory before gsplat subprocess
    del model, images, imgs_in, imgs_b, aggregated_tokens_list, pose_enc, extrinsic, intrinsic, depth_map, depth_conf
    torch.cuda.empty_cache()

    # Build unpadded masks & exact calibrated K_gt_518 per frame
    pad_masks = []
    K_gt_518_list = []
    vggt_orig_fxs = []
    vggt_orig_fys = []
    for fidx in range(len(base_names)):
        row = orig_coords_np[fidx]
        real_w, real_h = float(row[4]), float(row[5])
        resize_ratio = max(real_w, real_h) / float(vggt_res)
        vggt_orig_fxs.append(float(intrinsic_np[fidx, 0, 0]) * resize_ratio)
        vggt_orig_fys.append(float(intrinsic_np[fidx, 1, 1]) * resize_ratio)
        pmask, K518 = compute_unpadded_mask_and_scaled_K(
            row, img_load_res, vggt_res, gt_K, margin=2
        )
        pad_masks.append(pmask)
        K_gt_518_list.append(K518)

    pad_masks_np = np.stack(pad_masks, axis=0)  # (N, H, W)
    K_gt_518_np = np.stack(K_gt_518_list, axis=0).astype(np.float32)  # (N, 3, 3)

    fx_med = float(np.median(vggt_orig_fxs))
    fy_med = float(np.median(vggt_orig_fys))
    f_ratio = 0.5 * (float(gt_K[0, 0]) / max(fx_med, 1e-6) + float(gt_K[1, 1]) / max(fy_med, 1e-6))
    depth_adj = (depth_np * f_ratio).astype(np.float32)

    # Unproject using adjusted depth + shared calibrated K_gt_518
    depth_for_unproj = depth_adj[..., None] if depth_adj.ndim == 3 else depth_adj
    points_3d = unproject_depth_map_to_point_map(depth_for_unproj, extrinsic_np, K_gt_518_np)
    # Use already-resized RGB colors (load directly from images_2 / images to avoid stale var)
    from PIL import Image

    rgb_list = []
    for p in image_path_list:
        with Image.open(p) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        rgb_list.append(arr)
    # Map each unpadded (y, x) pixel in 518x518 back to the original image RGB
    valid_depths = depth_adj[pad_masks_np & np.isfinite(depth_adj) & (depth_adj > 0.0)]
    valid_confs = conf_np[pad_masks_np & np.isfinite(conf_np)]
    if valid_depths.size == 0 or valid_confs.size == 0:
        raise RuntimeError("No valid unpadded depth pixels produced by VGGT.")

    depth_cap = float(np.percentile(valid_depths, 98.5))
    conf_thres = float(np.percentile(valid_confs, 35.0))
    keep_mask = (
        pad_masks_np
        & np.isfinite(depth_adj)
        & (depth_adj > 0.0)
        & (depth_adj <= depth_cap)
        & np.isfinite(conf_np)
        & (conf_np >= conf_thres)
    )
    print(
        f"[VGGT-v2] fwd={t_inf:.3f}s | f_ratio={f_ratio:.4f} "
        f"(fx_med={fx_med:.1f} vs gt={gt_K[0,0]:.1f}) | "
        f"pad_keep_frac={pad_masks_np.mean():.3f} | "
        f"depth_cap={depth_cap:.3f} | conf_p35={conf_thres:.3f} | "
        f"raw_kept={int(keep_mask.sum()):,}",
        flush=True,
    )

    xyz_chunks = []
    rgb_chunks = []
    for fidx in range(len(base_names)):
        m = keep_mask[fidx]
        if not np.any(m):
            continue
        ys, xs = np.nonzero(m)
        row = orig_coords_np[fidx]
        real_w, real_h = float(row[4]), float(row[5])
        scale_to_vggt = float(vggt_res) / float(img_load_res)
        u1 = float(row[0]) * scale_to_vggt
        v1 = float(row[1]) * scale_to_vggt
        resize_ratio = max(real_w, real_h) / float(vggt_res)
        orig_u = np.clip(np.round((xs.astype(np.float64) - u1) * resize_ratio).astype(np.int32), 0, rgb_list[fidx].shape[1] - 1)
        orig_v = np.clip(np.round((ys.astype(np.float64) - v1) * resize_ratio).astype(np.int32), 0, rgb_list[fidx].shape[0] - 1)
        xyz_chunks.append(points_3d[fidx][m].astype(np.float64))
        rgb_chunks.append(rgb_list[fidx][orig_v, orig_u])

    all_xyz = np.concatenate(xyz_chunks, axis=0)
    all_rgb = np.concatenate(rgb_chunks, axis=0)
    pts_xyz, pts_rgb, voxel_size = voxel_downsample_points(
        all_xyz, all_rgb, target_max_points=80000, grid_div=220, seed=42
    )

    # Export single shared calibrated PINHOLE camera
    shared_cam = Camera(
        id=1,
        model="PINHOLE",
        width=gt_w,
        height=gt_h,
        params=np.array([gt_K[0, 0], gt_K[1, 1], gt_K[0, 2], gt_K[1, 2]], dtype=np.float64),
    )
    images_bin: Dict[int, ImagePose] = {}
    for fidx, name in enumerate(base_names):
        img_id = fidx + 1
        R_wc = extrinsic_np[fidx, :3, :3].astype(np.float64)
        t_wc = extrinsic_np[fidx, :3, 3].astype(np.float64)
        images_bin[img_id] = ImagePose(
            id=img_id,
            qvec=rotmat2qvec(R_wc),
            tvec=t_wc,
            camera_id=1,
            name=name,
        )

    write_cameras_binary({1: shared_cam}, sparse_0 / "cameras.bin")
    write_images_binary(images_bin, sparse_0 / "images.bin")
    write_points3D_from_arrays(pts_xyz, pts_rgb, sparse_0 / "points3D.bin")

    # Verify pycolmap compatibility
    try:
        import pycolmap

        rec = pycolmap.Reconstruction(str(sparse_0))
        print(
            f"[VGGT-v2] pycolmap verified: {len(rec.cameras)} shared cam, "
            f"{len(rec.images)} imgs, {len(rec.points3D)} pts",
            flush=True,
        )
    except Exception as exc:
        print(f"[WARN] pycolmap check skipped/failed: {exc}", flush=True)

    v2_rad = _trajectory_radius(images_bin)
    v2_3nn = median_3nn_distance(pts_xyz)
    meta = {
        "vggt_forward_time_s": round(float(t_inf), 3),
        "raw_kept_points": int(all_xyz.shape[0]),
        "num_points": int(pts_xyz.shape[0]),
        "num_images": len(base_names),
        "shared_camera": True,
        "f_ratio_depth_scale": round(float(f_ratio), 5),
        "vggt_fx_median_orig": round(fx_med, 2),
        "vggt_fy_median_orig": round(fy_med, 2),
        "gt_fx": round(float(gt_K[0, 0]), 2),
        "gt_fy": round(float(gt_K[1, 1]), 2),
        "pad_keep_fraction": round(float(pad_masks_np.mean()), 4),
        "depth_cap_p98_5": round(depth_cap, 4),
        "conf_thres_p35": round(conf_thres, 4),
        "voxel_size": round(float(voxel_size), 6),
        "traj_radius": round(v2_rad, 4),
        "median_3nn": round(v2_3nn, 6),
        "median_3nn_over_radius": round(v2_3nn / v2_rad, 6),
        "dtype": str(dtype),
    }
    (v2_dir / "vggt_timing.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Compute Sim(3) pose metrics vs GT
    gt_payload = json.loads((gt_dir / "gt_poses.json").read_text(encoding="utf-8"))
    name_to_pose = {im.name: im for im in images_bin.values()}
    gt_c2ws, pred_c2ws, matched_names = [], [], []
    for frame in gt_payload["frames"]:
        nm = Path(frame["name"]).name
        if nm in name_to_pose:
            gt_c2ws.append(np.asarray(frame["c2w"], dtype=np.float64))
            pred_c2ws.append(name_to_pose[nm].c2w_matrix())
            matched_names.append(nm)
    pm = compute_pose_metrics(gt_c2ws, pred_c2ws, names=matched_names, estimate_scale=True)
    pose_eval_dir.mkdir(parents=True, exist_ok=True)
    (pose_eval_dir / "pose_metrics.json").write_text(json.dumps(pm, indent=2), encoding="utf-8")
    meta["sim3_scale"] = round(float(pm["sim3_scale"]), 4)
    meta["ate_rmse_m"] = round(float(pm["ate_rmse_m"]), 4)
    meta["rpe_rot_rmse_deg"] = round(float(pm["rpe_rot_rmse_deg"]), 4)
    (v2_dir / "vggt_timing.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(
        f"[VGGT-v2] Exported {pts_xyz.shape[0]:,} voxelized pts (voxel={voxel_size:.5f}, "
        f"3NN/rad={v2_3nn / v2_rad:.6f}) | ATE={pm['ate_rmse_m']:.4f}m | "
        f"RPE_rot={pm['rpe_rot_rmse_deg']:.4f}deg | scale={pm['sim3_scale']:.4f}",
        flush=True,
    )

    _sync_dir(v2_dir, drive_v2_dir)
    _sync_dir(pose_eval_dir, drive_pose_eval_dir)
    os.sync()
    return meta


# ---------------------------------------------------------------------------
# Stage 2: Fast-TTO MCMC Run (exp_b_vggt_v2_5k)
# ---------------------------------------------------------------------------


def _ensure_gsplat(drive_lab: Path, repos_root: Path) -> Tuple[Path, str]:
    gsplat_dir = repos_root / "gsplat"
    if not gsplat_dir.is_dir():
        _run_cmd(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/nerfstudio-project/gsplat.git",
                str(gsplat_dir),
            ]
        )
        _run_cmd(
            ["git", "submodule", "update", "--init", "--recursive", "--depth", "1"],
            cwd=gsplat_dir,
        )
    try:
        import gsplat

        print(f"[OK] gsplat already installed: {gsplat.__version__}", flush=True)
    except ImportError:
        import torch

        props = torch.cuda.get_device_properties(0)
        pyver = f"{sys.version_info.major}{sys.version_info.minor}"
        cu_nodot = (torch.version.cuda or "cpu").replace(".", "")
        cc_nodot = f"{props.major}{props.minor}"
        cache_dir = drive_lab / "wheels" / f"cp{pyver}_cu{cu_nodot}_sm{cc_nodot}_fast"
        whls = sorted(cache_dir.glob("gsplat-*.whl"))
        if not whls:
            raise RuntimeError(f"gsplat not installed and no cached wheel found in {cache_dir}")
        _run_cmd(["pip", "install", "--no-deps", "--force-reinstall", str(whls[-1])])

    trainer = gsplat_dir / "examples" / "simple_trainer.py"
    help_proc = subprocess.run(
        ["python", str(trainer), "mcmc", "--help"],
        cwd=str(gsplat_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    return gsplat_dir, help_proc.stdout + "\n" + help_proc.stderr


def _run_exp_b_v2(
    gsplat_dir: Path,
    help_text: str,
    work_prep: Path,
    work_exp: Path,
    drive_exp: Path,
    force: bool = False,
) -> float:
    exp_name = "exp_b_vggt_v2_5k"
    res_dir = work_exp / exp_name
    drive_res_dir = drive_exp / exp_name
    if (
        not force
        and (drive_res_dir / "stats" / "val_step5000.json").is_file()
        and _sorted_ckpts(drive_res_dir / "ckpts")
    ):
        print(f"\n[SKIP] {exp_name} already completed on Drive; staging locally.", flush=True)
        _sync_dir(drive_res_dir, res_dir)
        return 0.0

    if res_dir.exists():
        shutil.rmtree(res_dir)
    res_dir.mkdir(parents=True, exist_ok=True)

    trainer = gsplat_dir / "examples" / "simple_trainer.py"
    cmd = [
        "python",
        str(trainer),
        "mcmc",
        "--data_dir",
        str(work_prep / "vggt_colmap_v2"),
        "--data_factor",
        "2",
        "--result_dir",
        str(res_dir),
        "--strategy.cap-max",
        "300000",
        "--max_steps",
        "5000",
        "--eval_steps",
        "500",
        "1000",
        "2000",
        "5000",
        "--save_steps",
        "2000",
        "5000",
        "--pose_opt",
        "--pose_opt_lr",
        "2e-4",
        "--disable_viewer",
    ]

    init_scale_flag = _match_flag(help_text, ["--init-scale", "--init_scale"])
    if init_scale_flag:
        cmd.extend([init_scale_flag, "0.5"])

    refine_start_flag = _match_flag(
        help_text,
        ["--strategy.refine-start-iter", "--strategy.refine_start_iter"],
    )
    if refine_start_flag:
        cmd.extend([refine_start_flag, "200"])

    refine_every_flag = _match_flag(
        help_text,
        ["--strategy.refine-every", "--strategy.refine_every"],
    )
    if refine_every_flag:
        cmd.extend([refine_every_flag, "100"])

    save_ply_flag = _match_flag(help_text, ["--save-ply", "--save_ply"])
    ply_steps_flag = _match_flag(help_text, ["--ply-steps", "--ply_steps"])
    if save_ply_flag:
        cmd.append(save_ply_flag)
        if ply_steps_flag:
            cmd.extend([ply_steps_flag, "5000"])

    print(f"\n========== Running {exp_name} ==========", flush=True)
    dt, _ = _run_cmd(cmd, cwd=gsplat_dir)
    for sub in ("stats", "ckpts", "ply"):
        if (res_dir / sub).is_dir():
            _sync_dir(res_dir / sub, drive_res_dir / sub)
    os.sync()
    print(f"[SYNCED] {exp_name} saved to Drive ({dt:.1f}s).", flush=True)
    return dt


# ---------------------------------------------------------------------------
# Stage 3: Lateral Shift Renders (with pose_adjust!) + Train/Val + Previews
# ---------------------------------------------------------------------------


def _load_pose_adjust_module(ckpt: Dict[str, Any], gsplat_dir: Path):
    """Safely reconstruct CameraOptModule from checkpoint if present."""
    if "pose_adjust" not in ckpt or not ckpt["pose_adjust"]:
        return None
    examples_dir = str(gsplat_dir / "examples")
    if examples_dir not in sys.path:
        sys.path.insert(0, examples_dir)
    try:
        import torch
        from utils import CameraOptModule

        state = ckpt["pose_adjust"]
        if "embeds.weight" not in state:
            return None
        num_views = int(state["embeds.weight"].shape[0])
        mod = CameraOptModule(num_views).cuda()
        mod.load_state_dict(state)
        mod.eval()
        return mod
    except Exception as exc:
        print(f"[WARN] Could not load CameraOptModule from ckpt: {exc}", flush=True)
        return None


def _render_shift_grid(
    gsplat_dir: Path,
    work_prep: Path,
    work_exp: Path,
    drive_exp: Path,
    exp_name: str,
    data_subdir: str,
    pose_metrics_path: Optional[Path] = None,
    shifts: Sequence[float] = (-1.5, 0.0, 1.5, 3.0),
    downsample: float = 2.0,
    apply_pose_opt: bool = False,
) -> Dict[str, Any]:
    import torch
    from gsplat import rasterization
    from PIL import Image, ImageDraw

    examples_dir = str(gsplat_dir / "examples")
    if examples_dir not in sys.path:
        sys.path.insert(0, examples_dir)
    from datasets.colmap import Dataset, Parser

    ckpts = _sorted_ckpts(work_exp / exp_name / "ckpts")
    if not ckpts:
        print(f"[SKIP] No ckpt found for {exp_name}", flush=True)
        return {"exp_name": exp_name, "error": "no_ckpt"}
    latest_ckpt = ckpts[-1]

    data_dir = work_prep / data_subdir
    _ensure_downscaled_images(data_dir, factor=int(round(downsample)))
    parser = Parser(data_dir=str(data_dir), factor=int(round(downsample)), normalize=True)
    norm_scale = float(np.linalg.norm(parser.transform[0, :3]))

    if pose_metrics_path is not None and pose_metrics_path.is_file():
        pm = json.loads(pose_metrics_path.read_text(encoding="utf-8"))
        sim3_scale = float(pm["sim3_scale"])
        metric_to_norm = norm_scale / max(sim3_scale, 1e-8)
    else:
        metric_to_norm = norm_scale

    trainset = Dataset(parser, split="train")
    train_pidx_to_embed = {
        int(pidx): int(embed_i) for embed_i, pidx in enumerate(trainset.indices)
    }

    ckpt = torch.load(str(latest_ckpt), map_location="cuda", weights_only=False)
    splats = ckpt["splats"] if "splats" in ckpt else ckpt
    means = splats["means"].cuda().float()
    quats = splats["quats"].cuda().float()
    scales = torch.exp(splats["scales"].cuda().float())
    opacities = torch.sigmoid(splats["opacities"].cuda().float())
    colors = torch.cat([splats["sh0"], splats["shN"]], dim=1).cuda().float()
    sh_degree = int(round(math.sqrt(colors.shape[1]) - 1))

    pose_adjust = _load_pose_adjust_module(ckpt, gsplat_dir) if apply_pose_opt else None
    print(
        f"[RENDER] {exp_name} using {latest_ckpt.name} "
        f"(num_gs={means.shape[0]:,}, sh_deg={sh_degree}, "
        f"pose_adjust={'ON' if pose_adjust is not None else 'OFF'})",
        flush=True,
    )

    gt_payload = json.loads((work_prep / "gt_colmap" / "gt_poses.json").read_text(encoding="utf-8"))
    gt_names = [Path(f["name"]).name for f in gt_payload["frames"]]
    name_to_pidx = {Path(n).name: i for i, n in enumerate(parser.image_names)}
    frame_indices = [0, len(gt_names) // 2, max(len(gt_names) - 1, 0)]

    rows: List[Image.Image] = []
    row_by_fi: Dict[int, Image.Image] = {}
    for fi in frame_indices:
        nm = gt_names[fi]
        if nm not in name_to_pidx:
            continue
        pidx = name_to_pidx[nm]
        c2w_base = parser.camtoworlds[pidx].copy()
        split_tag = "tr" if pidx in train_pidx_to_embed else "val"

        if pose_adjust is not None and pidx in train_pidx_to_embed:
            embed_idx = torch.tensor([train_pidx_to_embed[pidx]], device="cuda", dtype=torch.long)
            with torch.no_grad():
                c2w_t = torch.from_numpy(c2w_base).cuda().float().unsqueeze(0)
                c2w_opt = pose_adjust(c2w_t, embed_idx)[0].cpu().numpy()
            c2w_base = c2w_opt
            split_tag = "tr+opt"

        cam_id = parser.camera_ids[pidx]
        K = parser.Ks_dict[cam_id].copy()
        W, H = parser.imsize_dict[cam_id]
        right_axis = c2w_base[:3, 0]

        tiles: List[Image.Image] = []
        for shift_m in shifts:
            c2w = c2w_base.copy()
            c2w[:3, 3] = c2w[:3, 3] + (float(shift_m) * metric_to_norm) * right_axis
            w2c = np.linalg.inv(c2w)
            viewmat = torch.from_numpy(w2c).cuda().float().unsqueeze(0)
            Kt = torch.from_numpy(K).cuda().float().unsqueeze(0)
            with torch.no_grad():
                renders, _, _ = rasterization(
                    means=means,
                    quats=quats,
                    scales=scales,
                    opacities=opacities,
                    colors=colors,
                    viewmats=viewmat,
                    Ks=Kt,
                    width=int(W),
                    height=int(H),
                    sh_degree=sh_degree,
                )
            rgb_np = (renders[0, :, :, :3].clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
            tile = Image.fromarray(rgb_np)
            draw = ImageDraw.Draw(tile)
            draw.rectangle([0, 0, 235, 28], fill=(0, 0, 0))
            draw.text((8, 7), f"f={fi}[{split_tag}] shift={shift_m:+.1f}m", fill=(255, 255, 255))
            tiles.append(tile)

        row_img = Image.new("RGB", (sum(t.width for t in tiles), max(t.height for t in tiles)))
        x = 0
        for t in tiles:
            row_img.paste(t, (x, 0))
            x += t.width
        rows.append(row_img)
        row_by_fi[fi] = row_img

    canvas = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows)))
    y = 0
    for r in rows:
        canvas.paste(r, (0, y))
        y += r.height

    out_dir = work_exp / f"shift_{exp_name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "lane_shift_compare.png"
    canvas.save(out_path)

    # Save compact JPEG preview (safe for inline display)
    max_w = 1400
    if canvas.width > max_w:
        scale = max_w / float(canvas.width)
        preview = canvas.resize(
            (max_w, max(int(round(canvas.height * scale)), 1)), Image.Resampling.LANCZOS
        )
    else:
        preview = canvas
    preview_path = out_dir / "preview.jpg"
    preview.save(preview_path, quality=88)

    # Compute train vs val PSNR breakdown on the checkpoint
    train_psnrs: List[float] = []
    val_psnrs: List[float] = []
    valset = Dataset(parser, split="val")
    for split_name, ds, bucket in (("train", trainset, train_psnrs), ("val", valset, val_psnrs)):
        for i in range(len(ds)):
            item = ds[i]
            c2w_t = item["camtoworld"].cuda().float().unsqueeze(0)
            if split_name == "train" and pose_adjust is not None:
                eidx = torch.tensor([i], device="cuda", dtype=torch.long)
                with torch.no_grad():
                    c2w_t = pose_adjust(c2w_t, eidx)
            w2c_t = torch.linalg.inv(c2w_t)
            K_t = item["K"].cuda().float().unsqueeze(0)
            gt_img = item["image"].cuda().float() / 255.0
            H_i, W_i = gt_img.shape[:2]
            with torch.no_grad():
                pred, _, _ = rasterization(
                    means=means,
                    quats=quats,
                    scales=scales,
                    opacities=opacities,
                    colors=colors,
                    viewmats=w2c_t,
                    Ks=K_t,
                    width=int(W_i),
                    height=int(H_i),
                    sh_degree=sh_degree,
                )
            mse = float(torch.mean((pred[0, :, :, :3].clamp(0.0, 1.0) - gt_img) ** 2).item())
            psnr = -10.0 * math.log10(max(mse, 1e-10))
            bucket.append(psnr)

    info = {
        "exp_name": exp_name,
        "ckpt": latest_ckpt.name,
        "num_gs": int(means.shape[0]),
        "norm_scale": round(norm_scale, 5),
        "metric_to_norm": round(metric_to_norm, 6),
        "pose_adjust_applied": pose_adjust is not None,
        "train_psnr_mean": round(float(np.mean(train_psnrs)), 2) if train_psnrs else None,
        "val_psnr_mean": round(float(np.mean(val_psnrs)), 2) if val_psnrs else None,
        "mid_row_img": row_by_fi.get(frame_indices[1], rows[0]),
        "png_path": str(drive_exp / f"shift_{exp_name}" / "lane_shift_compare.png"),
        "preview_path": str(drive_exp / f"shift_{exp_name}" / "preview.jpg"),
    }
    _sync_dir(out_dir, drive_exp / f"shift_{exp_name}")
    os.sync()
    print(
        f"[SHIFT] {exp_name} ({latest_ckpt.name}) | train_PSNR={info['train_psnr_mean']} dB | "
        f"val_PSNR={info['val_psnr_mean']} dB | saved={drive_exp / f'shift_{exp_name}' / 'preview.jpg'}",
        flush=True,
    )
    return info


def _build_side_by_side_preview(
    entries: Sequence[Tuple[str, Any]],
    out_path_local: Path,
    out_path_drive: Path,
) -> None:
    from PIL import Image, ImageDraw

    panels = []
    target_w = 1400
    label_h = 34
    for title, img in entries:
        scale = target_w / float(img.width)
        resized = img.resize(
            (target_w, max(int(round(img.height * scale)), 1)), Image.Resampling.LANCZOS
        )
        strip = Image.new("RGB", (target_w, label_h + resized.height), color=(20, 20, 20))
        draw = ImageDraw.Draw(strip)
        draw.text((12, 9), title, fill=(255, 230, 120))
        strip.paste(resized, (0, label_h))
        panels.append(strip)

    canvas = Image.new("RGB", (target_w, sum(p.height for p in panels)))
    y = 0
    for p in panels:
        canvas.paste(p, (0, y))
        y += p.height

    out_path_local.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path_local, quality=88)
    out_path_drive.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out_path_local, out_path_drive)
    os.sync()
    print(f"[PREVIEW] Saved comparison strip: {out_path_drive} ({out_path_drive.stat().st_size:,} bytes)", flush=True)


def _collect_stats(work_exp: Path, exp_name: str) -> List[Dict[str, Any]]:
    stats_dir = work_exp / exp_name / "stats"
    if not stats_dir.is_dir():
        return []
    rows = []
    for vf in sorted(stats_dir.glob("val_step*.json")):
        step = int(vf.stem.replace("val_step", ""))
        d = json.loads(vf.read_text(encoding="utf-8"))
        rows.append(
            {
                "experiment": exp_name,
                "step": step,
                "num_GS": int(d.get("num_GS", 0)),
                "psnr": round(float(d.get("psnr", 0.0)), 3),
                "ssim": round(float(d.get("ssim", 0.0)), 3),
                "lpips": round(float(d.get("lpips", 0.0)), 3),
            }
        )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Round-2 VGGT fix + fast-TTO MCMC benchmark.")
    parser.add_argument("--scene_name", type=str, default="scene-0061")
    parser.add_argument("--drive_lab", type=str, default="/content/drive/MyDrive/3dgs_hybrid_lab")
    parser.add_argument("--work_root", type=str, default="/content/work")
    parser.add_argument("--repos_root", type=str, default="/content/repos")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--auto_disconnect", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    drive_lab = Path(args.drive_lab)
    work_root = Path(args.work_root)
    repos_root = Path(args.repos_root)
    drive_exp = drive_lab / "experiments" / args.scene_name
    log_dir = Path("/content/logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    reason = "unknown"
    exit_code = 0
    try:
        drive_prep, drive_exp, work_prep, work_exp, diag = _stage_and_diagnose(
            args.scene_name, drive_lab, work_root
        )
        v2_meta = _export_vggt_v2(
            repos_root, drive_prep, work_prep, work_exp, drive_exp, force=args.force
        )
        gsplat_dir, help_text = _ensure_gsplat(drive_lab, repos_root)
        train_time_s = _run_exp_b_v2(
            gsplat_dir, help_text, work_prep, work_exp, drive_exp, force=args.force
        )

        # Render corrected grids
        info_a = _render_shift_grid(
            gsplat_dir, work_prep, work_exp, drive_exp,
            exp_name="exp_a_gt_15k",
            data_subdir="gt_colmap",
            pose_metrics_path=None,
            apply_pose_opt=False,
        )
        info_b1 = _render_shift_grid(
            gsplat_dir, work_prep, work_exp, drive_exp,
            exp_name="exp_b_vggt_hybrid_2k",
            data_subdir="vggt_colmap",
            pose_metrics_path=work_exp / "vggt_pose_eval" / "pose_metrics.json",
            apply_pose_opt=True,
        )
        info_b2 = _render_shift_grid(
            gsplat_dir, work_prep, work_exp, drive_exp,
            exp_name="exp_b_vggt_v2_5k",
            data_subdir="vggt_colmap_v2",
            pose_metrics_path=work_exp / "vggt_v2_pose_eval" / "pose_metrics.json",
            apply_pose_opt=True,
        )

        # Build compact side-by-side comparison preview (f=10 across A, B-v1, B-v2)
        preview_entries = []
        for label, inf in (
            (f"GT LiDAR 15k ({info_a.get('ckpt', '?')}) | tr={info_a.get('train_psnr_mean')} / val={info_a.get('val_psnr_mean')} dB", info_a),
            (f"Round-1 VGGT 2k ({info_b1.get('ckpt', '?')}) | tr={info_b1.get('train_psnr_mean')} / val={info_b1.get('val_psnr_mean')} dB", info_b1),
            (f"Round-2 VGGT-v2 5k ({info_b2.get('ckpt', '?')}) | tr={info_b2.get('train_psnr_mean')} / val={info_b2.get('val_psnr_mean')} dB", info_b2),
        ):
            if "mid_row_img" in inf:
                preview_entries.append((label, inf["mid_row_img"]))
        if preview_entries:
            _build_side_by_side_preview(
                preview_entries,
                work_exp / "round1_vs_round2_preview.jpg",
                drive_exp / "round1_vs_round2_preview.jpg",
            )

        # Print comparison table
        stats_all = (
            _collect_stats(work_exp, "exp_a_gt_15k")
            + _collect_stats(work_exp, "exp_b_vggt_hybrid_2k")
            + _collect_stats(work_exp, "exp_b_vggt_v2_5k")
        )
        print("\n" + "=" * 72, flush=True)
        print(f"{'Experiment':<24} {'Step':>6} {'NumGS':>9} {'PSNR':>7} {'SSIM':>7} {'LPIPS':>7}", flush=True)
        print("-" * 72, flush=True)
        for r in stats_all:
            print(
                f"{r['experiment']:<24} {r['step']:>6} {r['num_GS']:>9,} "
                f"{r['psnr']:>7.2f} {r['ssim']:>7.3f} {r['lpips']:>7.3f}",
                flush=True,
            )
        print("=" * 72, flush=True)

        summary = {
            "diagnostics": diag,
            "vggt_v2_meta": v2_meta,
            "exp_b_v2_train_time_s": round(float(train_time_s), 2),
            "render_diagnostics": {
                k: {kk: vv for kk, vv in v.items() if kk != "mid_row_img"}
                for k, v in (
                    ("exp_a_gt_15k", info_a),
                    ("exp_b_vggt_hybrid_2k", info_b1),
                    ("exp_b_vggt_v2_5k", info_b2),
                )
            },
            "results": stats_all,
        }
        (work_exp / "round2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        shutil.copy2(work_exp / "round2_summary.json", drive_exp / "round2_summary.json")
        os.sync()
        print(f"\n[DONE] Saved {drive_exp / 'round2_summary.json'}", flush=True)
        reason = "round2_complete"
    except Exception as exc:
        exit_code = 1
        reason = f"error_{type(exc).__name__}"
        tb = traceback.format_exc()
        print(f"\n[ERROR] {tb}", flush=True)
        (log_dir / "round2_error.log").write_text(tb, encoding="utf-8")
    finally:
        if args.auto_disconnect:
            _flush_and_disconnect(log_dir, drive_exp, reason)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
