"""Evaluation & diagnostic CLI for SLAM x 3DGS Hybrid experiments.

Modes:
    1. pose          : Sim(3) Umeyama alignment + ATE/RPE metrics + BEV trajectory plot.
    2. mcmc_budget   : Principled static vs actor MCMC Gaussian budget & LR planner.
    3. lateral_shift : Closed-loop lateral lane-shift stress test renderer (requires GPU/gsplat).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from colmap_io import load_colmap_poses


def umeyama_sim3(
    src: np.ndarray, dst: np.ndarray, estimate_scale: bool = True
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Compute Sim(3) alignment (scale, R, t) mapping src -> dst.

    Minimizes sum_i || dst_i - (scale * R @ src_i + t) ||^2
    where src and dst have shape (N, 3).
    """
    src = np.asarray(src, dtype=np.float64).reshape(-1, 3)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 3)
    if src.shape != dst.shape:
        raise ValueError(f"Shape mismatch: src {src.shape} vs dst {dst.shape}")
    n = src.shape[0]
    if n < 3:
        raise ValueError(f"Need at least 3 corresponding points for Sim(3), got {n}")

    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst

    var_src = float(np.mean(np.sum(src_c * src_c, axis=1)))
    if var_src < 1e-12:
        raise ValueError("Degenerate source trajectory (near-zero variance).")

    cov = (dst_c.T @ src_c) / float(n)
    U, D, Vt = np.linalg.svd(cov)

    S = np.eye(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0.0:
        S[2, 2] = -1.0

    R = U @ S @ Vt
    if estimate_scale:
        scale = float(np.sum(D * np.diag(S)) / var_src)
    else:
        scale = 1.0
    t = mu_dst - scale * (R @ mu_src)
    return scale, R, t


def _rotation_angle_deg(R: np.ndarray) -> float:
    trace = float(np.trace(R))
    cos_theta = np.clip((trace - 1.0) * 0.5, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta)))


def compute_pose_metrics(
    gt_c2ws: Sequence[np.ndarray],
    pred_c2ws: Sequence[np.ndarray],
    names: Optional[Sequence[str]] = None,
    estimate_scale: bool = True,
) -> Dict[str, Any]:
    """Compute Sim(3)-aligned ATE and consecutive-pair RPE metrics."""
    if len(gt_c2ws) != len(pred_c2ws):
        raise ValueError("gt_c2ws and pred_c2ws must have the same length.")
    if len(gt_c2ws) < 3:
        raise ValueError(f"Need at least 3 matched frames, got {len(gt_c2ws)}")

    gt_mats = [np.asarray(T, dtype=np.float64).reshape(4, 4) for T in gt_c2ws]
    pred_mats = [np.asarray(T, dtype=np.float64).reshape(4, 4) for T in pred_c2ws]

    gt_centers = np.stack([T[:3, 3] for T in gt_mats], axis=0)
    pred_centers = np.stack([T[:3, 3] for T in pred_mats], axis=0)

    scale, R_sim3, t_sim3 = umeyama_sim3(pred_centers, gt_centers, estimate_scale=estimate_scale)

    aligned_mats: List[np.ndarray] = []
    aligned_centers = np.empty_like(pred_centers)
    for i, T_p in enumerate(pred_mats):
        T_a = np.eye(4, dtype=np.float64)
        T_a[:3, :3] = R_sim3 @ T_p[:3, :3]
        T_a[:3, 3] = scale * (R_sim3 @ T_p[:3, 3]) + t_sim3
        aligned_mats.append(T_a)
        aligned_centers[i] = T_a[:3, 3]

    trans_errs = np.linalg.norm(aligned_centers - gt_centers, axis=1)
    ate_rmse = float(np.sqrt(np.mean(trans_errs ** 2)))
    ate_mean = float(np.mean(trans_errs))
    ate_median = float(np.median(trans_errs))
    ate_max = float(np.max(trans_errs))

    rpe_trans_list: List[float] = []
    rpe_rot_list: List[float] = []
    for i in range(len(gt_mats) - 1):
        dT_gt = np.linalg.inv(gt_mats[i]) @ gt_mats[i + 1]
        dT_pred = np.linalg.inv(aligned_mats[i]) @ aligned_mats[i + 1]
        E = np.linalg.inv(dT_gt) @ dT_pred
        rpe_trans_list.append(float(np.linalg.norm(E[:3, 3])))
        rpe_rot_list.append(_rotation_angle_deg(E[:3, :3]))

    rpe_trans = np.asarray(rpe_trans_list, dtype=np.float64)
    rpe_rot = np.asarray(rpe_rot_list, dtype=np.float64)

    return {
        "num_matched": len(gt_mats),
        "estimate_scale": bool(estimate_scale),
        "sim3_scale": float(scale),
        "sim3_rotation": R_sim3.tolist(),
        "sim3_translation": t_sim3.tolist(),
        "ate_rmse_m": ate_rmse,
        "ate_mean_m": ate_mean,
        "ate_median_m": ate_median,
        "ate_max_m": ate_max,
        "rpe_trans_rmse_m": float(np.sqrt(np.mean(rpe_trans ** 2))) if rpe_trans.size else 0.0,
        "rpe_trans_mean_m": float(np.mean(rpe_trans)) if rpe_trans.size else 0.0,
        "rpe_rot_rmse_deg": float(np.sqrt(np.mean(rpe_rot ** 2))) if rpe_rot.size else 0.0,
        "rpe_rot_mean_deg": float(np.mean(rpe_rot)) if rpe_rot.size else 0.0,
        "per_frame_ate_m": trans_errs.tolist(),
        "names": list(names) if names is not None else [str(i) for i in range(len(gt_mats))],
        "gt_centers": gt_centers.tolist(),
        "aligned_pred_centers": aligned_centers.tolist(),
    }


def compute_mcmc_budget(
    actor_metadata: Dict[str, Any],
    total_cap: int = 1_000_000,
    actor_ratio_cap: float = 0.35,
    min_per_actor: int = 2000,
    alpha_volume: float = 0.5,
    beta_visibility: float = 0.5,
    max_lr_scale: float = 4.0,
) -> Dict[str, Any]:
    """Compute a principled static vs dynamic actor MCMC Gaussian budget plan.

    Addresses the core SplatAD / dynamic 3DGS imbalance:
        - Static nodes observe nearly 100% of frames.
        - Dynamic actor nodes often appear in only 15%-50% of frames, receiving
          proportionally fewer gradient steps and starving inside a shared MCMC pool.
    """
    if total_cap <= 0:
        raise ValueError(f"total_cap must be positive, got {total_cap}")
    if not (0.0 <= actor_ratio_cap <= 1.0):
        raise ValueError(f"actor_ratio_cap must be in [0, 1], got {actor_ratio_cap}")

    actors = actor_metadata.get("actors", [])
    total_keyframes = max(int(actor_metadata.get("total_keyframes", 1)), 1)
    max_actor_budget = int(round(total_cap * actor_ratio_cap))

    if not actors or max_actor_budget == 0:
        return {
            "total_cap": int(total_cap),
            "actor_ratio_cap": float(actor_ratio_cap),
            "static_budget": int(total_cap),
            "actor_budget_total": 0,
            "num_actors": 0,
            "actors": [],
            "notes": "No visible dynamic actors (or actor_ratio_cap == 0); full budget goes to static.",
        }

    # Raw importance weight combines physical size (volume) and observation coverage.
    weights = []
    for actor in actors:
        vol = max(float(actor.get("volume", 1.0)), 1e-3)
        vis_ratio = float(
            actor.get(
                "visibility_ratio",
                actor.get("visible_keyframes", 1) / float(total_keyframes),
            )
        )
        vis_ratio = max(min(vis_ratio, 1.0), 1e-3)
        w = (vol ** alpha_volume) * (vis_ratio ** beta_visibility)
        weights.append(w)
    weights_arr = np.asarray(weights, dtype=np.float64)
    norm_weights = weights_arr / np.sum(weights_arr)

    # Initial proportional allocation.
    alloc = norm_weights * max_actor_budget
    effective_min = min(min_per_actor, max_actor_budget // len(actors))

    # Enforce per-actor floor while keeping sum <= max_actor_budget.
    if effective_min > 0:
        alloc = np.maximum(alloc, float(effective_min))
        if np.sum(alloc) > max_actor_budget:
            # Rescale excess above floor proportionally so floors stay intact.
            excess = alloc - effective_min
            avail_excess = max_actor_budget - effective_min * len(actors)
            excess_sum = float(np.sum(excess))
            if excess_sum > 0:
                alloc = effective_min + excess * (avail_excess / excess_sum)
            else:
                alloc = np.full(len(actors), float(max_actor_budget) / len(actors))

    int_alloc = np.floor(alloc).astype(np.int64)
    remainder = int(max_actor_budget - int(np.sum(int_alloc)))
    if remainder > 0:
        frac_order = np.argsort(-(alloc - int_alloc))
        for idx in frac_order[:remainder]:
            int_alloc[idx] += 1

    actor_budget_total = int(np.sum(int_alloc))
    static_budget = int(total_cap - actor_budget_total)

    plan_actors: List[Dict[str, Any]] = []
    for actor, cap, w in zip(actors, int_alloc.tolist(), norm_weights.tolist()):
        vis_kf = int(actor.get("visible_keyframes", 0))
        vis_ratio = float(
            actor.get("visibility_ratio", vis_kf / float(total_keyframes))
        )
        obs_imbalance = 1.0 / max(vis_ratio, 1e-6)
        # Square-root scaling compensates sparser gradient updates without blowing up Adam momentum.
        lr_scale = float(np.clip(math.sqrt(obs_imbalance), 1.0, max_lr_scale))
        relocation_prob_scale = float(np.clip(vis_ratio, 0.2, 1.0))
        plan_actors.append(
            {
                "instance_token": actor.get("instance_token", "unknown"),
                "category": actor.get("category", "unknown"),
                "volume_m3": round(float(actor.get("volume", 0.0)), 3),
                "visible_keyframes": vis_kf,
                "total_keyframes": total_keyframes,
                "visibility_ratio": round(vis_ratio, 4),
                "obs_imbalance_ratio": round(obs_imbalance, 2),
                "weight": round(float(w), 4),
                "cap_max": int(cap),
                "share_of_total_pct": round(100.0 * cap / float(total_cap), 2),
                "recommended_lr_scale": round(lr_scale, 3),
                "recommended_reloc_scale": round(relocation_prob_scale, 3),
                "isolate_relocation_pool": True,
            }
        )

    return {
        "total_cap": int(total_cap),
        "actor_ratio_cap": float(actor_ratio_cap),
        "alpha_volume": float(alpha_volume),
        "beta_visibility": float(beta_visibility),
        "static_budget": static_budget,
        "static_share_pct": round(100.0 * static_budget / float(total_cap), 2),
        "actor_budget_total": actor_budget_total,
        "actor_share_pct": round(100.0 * actor_budget_total / float(total_cap), 2),
        "num_actors": len(plan_actors),
        "actors": plan_actors,
    }


def _run_pose_mode(args: argparse.Namespace) -> int:
    gt_payload = json.loads(Path(args.gt_poses).read_text(encoding="utf-8"))
    gt_frames = gt_payload["frames"]
    pred_poses = load_colmap_poses(args.pred_sparse_dir)

    gt_c2ws: List[np.ndarray] = []
    pred_c2ws: List[np.ndarray] = []
    matched_names: List[str] = []
    missing_names: List[str] = []

    for frame in gt_frames:
        name = Path(frame["name"]).name
        if name in pred_poses:
            gt_c2ws.append(np.asarray(frame["c2w"], dtype=np.float64))
            pred_c2ws.append(pred_poses[name].c2w_matrix())
            matched_names.append(name)
        else:
            missing_names.append(name)

    if len(matched_names) < 3:
        raise RuntimeError(
            f"Only {len(matched_names)} matched poses between GT and {args.pred_sparse_dir}. "
            f"Missing: {missing_names[:5]}"
        )

    metrics = compute_pose_metrics(
        gt_c2ws,
        pred_c2ws,
        names=matched_names,
        estimate_scale=not args.no_scale,
    )
    metrics["missing_count"] = len(missing_names)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "pose_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("=" * 64)
    print(f"Pose Evaluation ({metrics['num_matched']} matched, {len(missing_names)} missing)")
    print(f"  Sim(3) scale      : {metrics['sim3_scale']:.4f}")
    print(f"  ATE RMSE (m)      : {metrics['ate_rmse_m']:.4f}")
    print(f"  ATE Mean (m)      : {metrics['ate_mean_m']:.4f}")
    print(f"  ATE Max  (m)      : {metrics['ate_max_m']:.4f}")
    print(f"  RPE Trans RMSE (m): {metrics['rpe_trans_rmse_m']:.4f}")
    print(f"  RPE Rot RMSE (deg): {metrics['rpe_rot_rmse_deg']:.4f}")
    print(f"  Saved JSON        : {metrics_path}")
    print("=" * 64)

    # Save BEV trajectory plot if matplotlib is available.
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        gt_xyz = np.asarray(metrics["gt_centers"])
        pr_xyz = np.asarray(metrics["aligned_pred_centers"])

        fig, ax = plt.subplots(figsize=(7, 6), dpi=150)
        ax.plot(gt_xyz[:, 0], gt_xyz[:, 1], "o-", label="GT (nuScenes Ego/Cam)", linewidth=2)
        ax.plot(
            pr_xyz[:, 0],
            pr_xyz[:, 1],
            "x--",
            label=f"Pred Sim(3) Aligned (ATE={metrics['ate_rmse_m']:.3f}m)",
            linewidth=1.8,
        )
        for i in range(len(gt_xyz)):
            ax.plot(
                [gt_xyz[i, 0], pr_xyz[i, 0]],
                [gt_xyz[i, 1], pr_xyz[i, 1]],
                color="gray",
                alpha=0.35,
                linewidth=0.8,
            )
        ax.scatter([gt_xyz[0, 0]], [gt_xyz[0, 1]], c="green", s=80, zorder=5, label="Start")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_title(f"BEV Trajectory Comparison — {gt_payload.get('scene_name', '')}")
        ax.axis("equal")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()
        plot_path = out_dir / "bev_trajectory.png"
        fig.tight_layout()
        fig.savefig(plot_path)
        plt.close(fig)
        print(f"  Saved BEV plot    : {plot_path}")
    except ImportError:
        print("  [NOTE] matplotlib not installed; skipping bev_trajectory.png")

    return 0


def _run_mcmc_budget_mode(args: argparse.Namespace) -> int:
    metadata = json.loads(Path(args.actor_metadata).read_text(encoding="utf-8"))
    plan = compute_mcmc_budget(
        metadata,
        total_cap=args.total_cap,
        actor_ratio_cap=args.actor_ratio_cap,
        min_per_actor=args.min_per_actor,
        alpha_volume=args.alpha_volume,
        beta_visibility=args.beta_visibility,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "mcmc_budget_plan.json"
    out_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")

    print("=" * 84)
    print(
        f"Static vs Actor MCMC Budget Plan | total_cap={plan['total_cap']:,} | "
        f"static={plan['static_budget']:,} ({plan.get('static_share_pct', 100.0)}%) | "
        f"actors={plan['actor_budget_total']:,} ({plan.get('actor_share_pct', 0.0)}%)"
    )
    print("-" * 84)
    print(
        f"{'Token':<10} {'Category':<26} {'Vol(m3)':>7} {'Vis':>7} "
        f"{'Imbal':>6} {'CapMax':>9} {'LR_x':>6}"
    )
    for row in plan["actors"][:20]:
        vis_str = f"{row['visible_keyframes']}/{row['total_keyframes']}"
        print(
            f"{row['instance_token'][:8]:<10} {row['category'][:25]:<26} "
            f"{row['volume_m3']:>7.1f} {vis_str:>7} {row['obs_imbalance_ratio']:>5.1f}x "
            f"{row['cap_max']:>9,} {row['recommended_lr_scale']:>5.2f}x"
        )
    if len(plan["actors"]) > 20:
        print(f"... ({len(plan['actors']) - 20} more actors written to JSON)")
    print("=" * 84)
    print(f"[INFO] Saved budget plan to: {out_path}")
    return 0


def _run_lateral_shift_mode(args: argparse.Namespace) -> int:
    try:
        import torch
        from gsplat import rasterization
        from PIL import Image, ImageDraw
    except ImportError as exc:
        print(
            f"[SKIP] lateral_shift requires GPU dependencies ({exc}). "
            "Run this mode on Google Colab Pro after installing torch, gsplat, and pillow."
        )
        return 0

    if not torch.cuda.is_available():
        print("[SKIP] CUDA GPU not available. Run lateral_shift on Google Colab Pro GPU.")
        return 0

    gt_payload = json.loads(Path(args.gt_poses).read_text(encoding="utf-8"))
    frames = gt_payload["frames"]
    frame_indices = args.frame_indices or [0, len(frames) // 2, max(len(frames) - 1, 0)]
    shifts = [float(s) for s in args.shifts]

    ckpt = torch.load(args.ckpt, map_location="cuda", weights_only=False)
    splats = ckpt["splats"] if "splats" in ckpt else ckpt
    means = splats["means"].cuda().float()
    quats = splats["quats"].cuda().float()
    scales = torch.exp(splats["scales"].cuda().float())
    opacities = torch.sigmoid(splats["opacities"].cuda().float())
    colors = torch.cat([splats["sh0"], splats["shN"]], dim=1).cuda().float()
    sh_degree = int(round(math.sqrt(colors.shape[1]) - 1))

    # Optional Sim(3) alignment when rendering a VGGT-pose-space checkpoint with GT poses.
    scale_s, R_s, t_s = 1.0, np.eye(3), np.zeros(3)
    if args.pose_metrics:
        pm = json.loads(Path(args.pose_metrics).read_text(encoding="utf-8"))
        # pose_metrics maps pred -> gt; invert to map gt -> pred space.
        scale_pg = float(pm["sim3_scale"])
        R_pg = np.asarray(pm["sim3_rotation"], dtype=np.float64)
        t_pg = np.asarray(pm["sim3_translation"], dtype=np.float64)
        scale_s = 1.0 / scale_pg
        R_s = R_pg.T
        t_s = -scale_s * (R_pg.T @ t_pg)

    rows: List[Image.Image] = []
    downsample = float(args.downsample)
    for fi in frame_indices:
        frame = frames[fi]
        c2w_gt = np.asarray(frame["c2w"], dtype=np.float64)
        K = np.asarray(frame["K"], dtype=np.float64).copy()
        K[:2, :] /= downsample
        W = max(int(round(frame["width"] / downsample)), 1)
        H = max(int(round(frame["height"] / downsample)), 1)

        # OpenCV camera frame: +X is right, +Y is down, +Z is forward.
        right_axis_gt = c2w_gt[:3, 0]
        tiles: List[Image.Image] = []
        for shift_m in shifts:
            c2w = c2w_gt.copy()
            c2w[:3, 3] = c2w[:3, 3] + shift_m * right_axis_gt
            if args.pose_metrics:
                c2w_pred = np.eye(4, dtype=np.float64)
                c2w_pred[:3, :3] = R_s @ c2w[:3, :3]
                c2w_pred[:3, 3] = scale_s * (R_s @ c2w[:3, 3]) + t_s
                c2w = c2w_pred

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
                    width=W,
                    height=H,
                    sh_degree=sh_degree,
                )
            rgb_np = (
                renders[0, :, :, :3].clamp(0.0, 1.0).cpu().numpy() * 255.0
            ).astype(np.uint8)
            tile = Image.fromarray(rgb_np)
            draw = ImageDraw.Draw(tile)
            draw.rectangle([0, 0, 185, 26], fill=(0, 0, 0))
            draw.text((8, 6), f"f={fi} shift={shift_m:+.1f}m", fill=(255, 255, 255))
            tiles.append(tile)

        row_w = sum(t.width for t in tiles)
        row_h = max(t.height for t in tiles)
        row_img = Image.new("RGB", (row_w, row_h))
        x = 0
        for t in tiles:
            row_img.paste(t, (x, 0))
            x += t.width
        rows.append(row_img)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    canvas = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows)))
    y = 0
    for r in rows:
        canvas.paste(r, (0, y))
        y += r.height
    out_path = out_dir / "lane_shift_compare.png"
    canvas.save(out_path)
    print(f"[DONE] Saved lateral lane-shift stress test grid to: {out_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluation and diagnostic utilities for SLAM x 3DGS Hybrid experiments."
    )
    parser.add_argument(
        "--mode",
        choices=["pose", "mcmc_budget", "lateral_shift"],
        required=True,
        help="Execution mode",
    )
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory")

    # pose mode args
    parser.add_argument("--gt_poses", type=str, help="Path to gt_poses.json")
    parser.add_argument("--pred_sparse_dir", type=str, help="Predicted COLMAP sparse dir")
    parser.add_argument(
        "--no_scale", action="store_true", help="Use SE(3) instead of Sim(3) alignment"
    )

    # mcmc_budget mode args
    parser.add_argument("--actor_metadata", type=str, help="Path to actor_metadata.json")
    parser.add_argument("--total_cap", type=int, default=1_000_000)
    parser.add_argument("--actor_ratio_cap", type=float, default=0.35)
    parser.add_argument("--min_per_actor", type=int, default=2000)
    parser.add_argument("--alpha_volume", type=float, default=0.5)
    parser.add_argument("--beta_visibility", type=float, default=0.5)

    # lateral_shift mode args
    parser.add_argument("--ckpt", type=str, help="Path to gsplat checkpoint ckpt_*.pt")
    parser.add_argument(
        "--pose_metrics",
        type=str,
        default=None,
        help="Optional pose_metrics.json to align GT cameras into a VGGT-space checkpoint",
    )
    parser.add_argument(
        "--shifts",
        nargs="+",
        type=float,
        default=[-1.5, 0.0, 1.5, 3.0],
        help="Lateral shifts in meters along camera right axis (+X)",
    )
    parser.add_argument(
        "--frame_indices",
        nargs="+",
        type=int,
        default=None,
        help="Frame indices to render from gt_poses.json",
    )
    parser.add_argument("--downsample", type=float, default=2.0)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.mode == "pose":
        if not args.gt_poses or not args.pred_sparse_dir:
            parser.error("--mode pose requires --gt_poses and --pred_sparse_dir")
        return _run_pose_mode(args)
    if args.mode == "mcmc_budget":
        if not args.actor_metadata:
            parser.error("--mode mcmc_budget requires --actor_metadata")
        return _run_mcmc_budget_mode(args)
    if args.mode == "lateral_shift":
        if not args.gt_poses or not args.ckpt:
            parser.error("--mode lateral_shift requires --gt_poses and --ckpt")
        return _run_lateral_shift_mode(args)
    raise ValueError(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    raise SystemExit(main())
