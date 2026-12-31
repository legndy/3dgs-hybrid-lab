"""Self-contained Phase 2 runner for Google Colab GPU (skips VGGT if already done).

Builds gsplat quickly using official build-time feature flags to avoid the
CUDA 13.0 `cicc` hang on unused 3DGUT / 2DGS / 23-channel template kernels:
    BUILD_EXPERIMENTAL=0 BUILD_3DGUT=0 BUILD_2DGS=0 NUM_CHANNELS=1,3,4

Features:
    - Reuses persisted Phase 1 + VGGT outputs from Google Drive (stages to SSD).
    - Caches the compiled gsplat wheel on Google Drive for instant future runs.
    - Runs all 4 controlled gsplat MCMC experiments and syncs each to Drive.
    - Aggregates val_step*.json into benchmark_summary.json.
    - Renders lateral lane-shift stress-test grids in gsplat's normalized space.
    - Optionally flushes Drive and calls runtime.unassign() in a finally block
      so no GPU Compute Units are ever wasted on completion or failure.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from typing import Any, Dict, List, Optional, Sequence, Tuple


FAST_DEPS: List[str] = [
    "ninja",
    "pycolmap>=3.10.0",
    "viser",
    "git+https://github.com/nerfstudio-project/nerfview@4538024fe0d15fd1a0e4d760f3695fc44ca72787",
    "imageio[ffmpeg]",
    "scipy",
    "scikit-learn",
    "tqdm",
    "torchmetrics>=1.5.0",
    "lpips",
    "tyro>=0.8.8,!=1.0.9,!=1.0.10",
    "piexif",
    "tensorboard",
    "tensorly",
    "pyyaml",
    "splines",
    "opencv-python-headless",
    "jaxtyping",
    "rich",
]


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
        print(f"[WARN] Could not copy debug logs before disconnect: {exc}", flush=True)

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


def _verify_and_stage(
    scene_name: str,
    drive_lab: Path,
    work_root: Path,
) -> Tuple[Path, Path, Path, Path]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is NOT available. Switch Colab runtime to L4/T4 GPU first."
        )
    props = torch.cuda.get_device_properties(0)
    print(
        f"[GPU] {props.name} | VRAM={props.total_memory / 1e9:.2f} GB | "
        f"CC={props.major}.{props.minor} | torch={torch.__version__} | "
        f"cuda={torch.version.cuda}",
        flush=True,
    )

    if not Path("/content/drive/MyDrive").is_dir():
        print("[INFO] /content/drive/MyDrive not mounted yet; mounting...", flush=True)
        from google.colab import drive

        drive.mount("/content/drive")
        if not Path("/content/drive/MyDrive").is_dir():
            raise RuntimeError("Google Drive mount failed.")

    drive_prep = drive_lab / "prepared" / scene_name
    drive_exp = drive_lab / "experiments" / scene_name
    required = [
        drive_prep / "gt_colmap/sparse/0/cameras.bin",
        drive_prep / "gt_colmap/sparse/0/images.bin",
        drive_prep / "gt_colmap/sparse/0/points3D.bin",
        drive_prep / "gt_colmap/gt_poses.json",
        drive_prep / "vggt_colmap/sparse/0/cameras.bin",
        drive_prep / "vggt_colmap/sparse/0/images.bin",
        drive_prep / "vggt_colmap/sparse/0/points3D.bin",
        drive_prep / "vggt_colmap/vggt_timing.json",
        drive_exp / "vggt_pose_eval/pose_metrics.json",
    ]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing required Phase 1 / VGGT artifacts on Google Drive:\n  "
            + "\n  ".join(missing)
        )

    work_prep = work_root / "prepared" / scene_name
    work_exp = work_root / "experiments" / scene_name
    work_exp.mkdir(parents=True, exist_ok=True)

    print(f"[STAGE] Copying {drive_prep} -> {work_prep} ...", flush=True)
    _sync_dir(drive_prep, work_prep)
    _sync_dir(drive_exp / "vggt_pose_eval", work_exp / "vggt_pose_eval")
    print("[OK] Local SSD staging complete.", flush=True)
    return drive_prep, drive_exp, work_prep, work_exp


def _install_fast_gsplat(
    drive_lab: Path,
    repos_root: Path,
    log_dir: Path,
) -> Tuple[Path, str]:
    import torch

    props = torch.cuda.get_device_properties(0)
    cc_dotted = f"{props.major}.{props.minor}"
    cc_nodot = f"{props.major}{props.minor}"
    pyver = f"{sys.version_info.major}{sys.version_info.minor}"
    cu_nodot = (torch.version.cuda or "cpu").replace(".", "")
    cache_tag = f"cp{pyver}_cu{cu_nodot}_sm{cc_nodot}_fast"
    drive_wheel_dir = drive_lab / "wheels" / cache_tag
    local_wheel_dir = Path("/content/wheels") / cache_tag
    local_wheel_dir.mkdir(parents=True, exist_ok=True)

    print("[DEPS] Installing pure-Python / binary dependencies (keeping torch untouched)...", flush=True)
    _run_cmd(["pip", "install", "-q", *FAST_DEPS])

    gsplat_dir = repos_root / "gsplat"
    repos_root.mkdir(parents=True, exist_ok=True)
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

    cached_wheels = sorted(drive_wheel_dir.glob("gsplat-*.whl")) if drive_wheel_dir.is_dir() else []
    if cached_wheels:
        whl = cached_wheels[-1]
        print(f"[CACHE HIT] Installing cached wheel from Drive: {whl}", flush=True)
        _run_cmd(["pip", "install", "--no-deps", "--force-reinstall", str(whl)])
    else:
        print(
            "[BUILD] Building fast gsplat wheel "
            f"(BUILD_EXPERIMENTAL=0 BUILD_3DGUT=0 BUILD_2DGS=0 NUM_CHANNELS=1,3,4 "
            f"TORCH_CUDA_ARCH_LIST={cc_dotted})...",
            flush=True,
        )
        env = os.environ.copy()
        env.update(
            {
                "BUILD_EXPERIMENTAL": "0",
                "BUILD_3DGUT": "0",
                "BUILD_2DGS": "0",
                "NUM_CHANNELS": "1,3,4",
                "TORCH_CUDA_ARCH_LIST": cc_dotted,
                "MAX_JOBS": str(min(os.cpu_count() or 4, 8)),
            }
        )
        _run_cmd(
            [
                "pip",
                "wheel",
                "--no-build-isolation",
                "--no-deps",
                "--wheel-dir",
                str(local_wheel_dir),
                str(gsplat_dir),
            ],
            env=env,
        )
        built_wheels = sorted(local_wheel_dir.glob("gsplat-*.whl"))
        if not built_wheels:
            raise RuntimeError(f"Expected built wheel in {local_wheel_dir}, found none.")
        whl = built_wheels[-1]
        _run_cmd(["pip", "install", "--no-deps", "--force-reinstall", str(whl)])
        drive_wheel_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(whl, drive_wheel_dir / whl.name)
        os.sync()
        print(f"[CACHED] Saved wheel to Drive: {drive_wheel_dir / whl.name}", flush=True)

    # Sanity-check import and inspect simple_trainer.py mcmc --help
    _run_cmd(
        [
            "python",
            "-c",
            "import torch, torchvision, numpy, gsplat; "
            "print('[OK] gsplat:', gsplat.__version__, 'torch:', torch.__version__, "
            "'np:', numpy.__version__, 'cuda:', torch.cuda.is_available())",
        ]
    )
    trainer = gsplat_dir / "examples" / "simple_trainer.py"
    help_proc = subprocess.run(
        ["python", str(trainer), "mcmc", "--help"],
        cwd=str(gsplat_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    help_text = help_proc.stdout + "\n" + help_proc.stderr
    (log_dir / "gsplat_help.txt").write_text(help_text, encoding="utf-8")
    return gsplat_dir, help_text


def _ensure_downscaled_images(data_dir: Path, factor: int = 2) -> Path:
    """Create COLMAP-style `images_{factor}/` directory if missing."""
    src_dir = data_dir / "images"
    dst_dir = data_dir / f"images_{factor}"
    if factor <= 1:
        return src_dir
    if dst_dir.is_dir() and len(list(dst_dir.glob("*"))) == len(list(src_dir.glob("*"))):
        return dst_dir
    from PIL import Image

    dst_dir.mkdir(parents=True, exist_ok=True)
    src_files = sorted(p for p in src_dir.iterdir() if p.is_file())
    for p in src_files:
        with Image.open(p) as im:
            w, h = im.size
            new_w = max(w // factor, 1)
            new_h = max(h // factor, 1)
            resized = im.resize((new_w, new_h), Image.Resampling.LANCZOS)
            resized.save(dst_dir / p.name, quality=95)
    print(f"[IMAGES] Created {dst_dir} ({len(src_files)} images, factor={factor}).", flush=True)
    return dst_dir


def _run_experiments(
    gsplat_dir: Path,
    help_text: str,
    work_prep: Path,
    work_exp: Path,
    drive_exp: Path,
    force: bool,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    trainer = gsplat_dir / "examples" / "simple_trainer.py"
    gt_dir = work_prep / "gt_colmap"
    vggt_dir = work_prep / "vggt_colmap"
    _ensure_downscaled_images(gt_dir, factor=2)
    _ensure_downscaled_images(vggt_dir, factor=2)

    has_save_ply = "--save-ply" in help_text or "--save_ply" in help_text
    has_ply_steps = "--ply-steps" in help_text or "--ply_steps" in help_text
    print(f"[CLI] save_ply={has_save_ply}, ply_steps={has_ply_steps}", flush=True)

    vggt_timing_path = vggt_dir / "vggt_timing.json"
    vggt_timing = json.loads(vggt_timing_path.read_text(encoding="utf-8"))
    timing_path = work_exp / "timing_log.json"
    timing_log: Dict[str, Any] = {}
    if (drive_exp / "timing_log.json").is_file() and not force:
        timing_log = json.loads((drive_exp / "timing_log.json").read_text(encoding="utf-8"))
    timing_log["vggt_inference_s"] = round(float(vggt_timing.get("vggt_forward_time_s", 0.0)), 3)

    experiments: List[Dict[str, Any]] = [
        {
            "name": "exp_a_gt_15k",
            "data_dir": gt_dir,
            "max_steps": 15000,
            "eval_steps": [2000, 7000, 15000],
            "save_steps": [2000, 15000],
            "ply_steps": [15000],
            "extra": [],
        },
        {
            "name": "exp_b_vggt_hybrid_2k",
            "data_dir": vggt_dir,
            "max_steps": 2000,
            "eval_steps": [500, 1000, 2000],
            "save_steps": [2000],
            "ply_steps": [2000],
            "extra": ["--pose_opt", "--pose_opt_lr", "1e-4"],
        },
        {
            "name": "exp_c1_noise_no_opt",
            "data_dir": gt_dir,
            "max_steps": 3000,
            "eval_steps": [1000, 3000],
            "save_steps": [3000],
            "ply_steps": [3000],
            "extra": ["--pose_noise", "0.05"],
        },
        {
            "name": "exp_c2_noise_with_opt",
            "data_dir": gt_dir,
            "max_steps": 3000,
            "eval_steps": [1000, 3000],
            "save_steps": [3000],
            "ply_steps": [3000],
            "extra": ["--pose_noise", "0.05", "--pose_opt", "--pose_opt_lr", "1e-4"],
        },
    ]

    for exp in experiments:
        name = exp["name"]
        res_dir = work_exp / name
        drive_res_dir = drive_exp / name
        final_val_step = exp["eval_steps"][-1]
        drive_stats_file = drive_res_dir / "stats" / f"val_step{final_val_step:04d}.json"
        drive_ckpts = sorted((drive_res_dir / "ckpts").glob("ckpt_*.pt")) if (drive_res_dir / "ckpts").is_dir() else []

        if not force and drive_stats_file.is_file() and drive_ckpts:
            print(f"\n[SKIP] {name} already completed on Drive; copying back for aggregation.", flush=True)
            _sync_dir(drive_res_dir, res_dir)
            continue

        if res_dir.exists():
            shutil.rmtree(res_dir)
        res_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            "python",
            str(trainer),
            "mcmc",
            "--data_dir",
            str(exp["data_dir"]),
            "--data_factor",
            "2",
            "--result_dir",
            str(res_dir),
            "--strategy.cap-max",
            "500000",
            "--max_steps",
            str(exp["max_steps"]),
            "--eval_steps",
            *[str(s) for s in exp["eval_steps"]],
            "--save_steps",
            *[str(s) for s in exp["save_steps"]],
            "--disable_viewer",
            *exp["extra"],
        ]
        if has_save_ply:
            cmd.append("--save_ply")
            if has_ply_steps:
                cmd.extend(["--ply_steps", *[str(s) for s in exp["ply_steps"]]])

        print(f"\n========== Running {name} ==========", flush=True)
        dt, _ = _run_cmd(cmd, cwd=gsplat_dir)
        timing_log[name] = round(dt, 2)

        # Immediately persist this experiment to Google Drive
        timing_path.write_text(json.dumps(timing_log, indent=2), encoding="utf-8")
        drive_exp.mkdir(parents=True, exist_ok=True)
        shutil.copy2(timing_path, drive_exp / "timing_log.json")
        for sub in ("stats", "ckpts", "ply"):
            if (res_dir / sub).is_dir():
                _sync_dir(res_dir / sub, drive_res_dir / sub)
        os.sync()
        print(f"[SYNCED] {name} saved to Drive ({dt:.1f}s).", flush=True)

    return experiments, timing_log


def _aggregate_summary(
    experiments: List[Dict[str, Any]],
    timing_log: Dict[str, Any],
    work_exp: Path,
    drive_exp: Path,
) -> Dict[str, Any]:
    pose_metrics = json.loads(
        (work_exp / "vggt_pose_eval" / "pose_metrics.json").read_text(encoding="utf-8")
    )
    rows: List[Dict[str, Any]] = []
    print("\n" + "=" * 78)
    print(f"{'Experiment':<24} {'Step':>6} {'Time(s)':>8} {'NumGS':>9} {'PSNR':>7} {'SSIM':>7} {'LPIPS':>7}")
    print("-" * 78)
    for exp in experiments:
        name = exp["name"]
        stats_dir = work_exp / name / "stats"
        if not stats_dir.is_dir():
            continue
        for vf in sorted(stats_dir.glob("val_step*.json")):
            step_str = vf.stem.replace("val_step", "")
            data = json.loads(vf.read_text(encoding="utf-8"))
            row = {
                "experiment": name,
                "step": int(step_str),
                "time_s": float(timing_log.get(name, 0.0)),
                "num_GS": int(data.get("num_GS", 0)),
                "psnr": float(data.get("psnr", 0.0)),
                "ssim": float(data.get("ssim", 0.0)),
                "lpips": float(data.get("lpips", 0.0)),
                "ellipse_time_s": float(data.get("ellipse_time", 0.0)),
            }
            rows.append(row)
            print(
                f"{name:<24} {step_str:>6} {row['time_s']:>8.1f} {row['num_GS']:>9,} "
                f"{row['psnr']:>7.2f} {row['ssim']:>7.3f} {row['lpips']:>7.3f}"
            )
    print("=" * 78, flush=True)

    summary = {
        "pose_metrics": {
            k: pose_metrics.get(k)
            for k in (
                "num_matched",
                "sim3_scale",
                "ate_rmse_m",
                "ate_mean_m",
                "ate_max_m",
                "rpe_trans_rmse_m",
                "rpe_rot_rmse_deg",
            )
        },
        "timing_log": timing_log,
        "results": rows,
    }
    summary_path = work_exp / "benchmark_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    shutil.copy2(summary_path, drive_exp / "benchmark_summary.json")
    os.sync()
    return summary


def _render_lateral_shift_in_norm_space(
    gsplat_dir: Path,
    work_prep: Path,
    work_exp: Path,
    drive_exp: Path,
    exp_name: str,
    data_subdir: str,
    shifts: Sequence[float] = (-1.5, 0.0, 1.5, 3.0),
    downsample: float = 2.0,
) -> Optional[Path]:
    import numpy as np
    import torch
    from gsplat import rasterization
    from PIL import Image, ImageDraw

    examples_dir = str(gsplat_dir / "examples")
    if examples_dir not in sys.path:
        sys.path.insert(0, examples_dir)
    from datasets.colmap import Parser

    def _ckpt_step(p: Path) -> int:
        m = re.search(r"ckpt_(\d+)", p.stem)
        return int(m.group(1)) if m else -1

    ckpt_dir = work_exp / exp_name / "ckpts"
    ckpts = sorted(ckpt_dir.glob("ckpt_*.pt"), key=_ckpt_step) if ckpt_dir.is_dir() else []
    if not ckpts:
        print(f"[SKIP] No ckpt found for {exp_name} in {ckpt_dir}", flush=True)
        return None
    latest_ckpt = ckpts[-1]

    data_dir = work_prep / data_subdir
    parser = Parser(data_dir=str(data_dir), factor=int(round(downsample)), normalize=True)
    norm_scale = float(np.linalg.norm(parser.transform[0, :3]))

    gt_payload = json.loads((work_prep / "gt_colmap" / "gt_poses.json").read_text(encoding="utf-8"))
    gt_names = [Path(f["name"]).name for f in gt_payload["frames"]]
    parser_name_to_idx = {Path(n).name: i for i, n in enumerate(parser.image_names)}

    if data_subdir == "vggt_colmap":
        pm = json.loads((work_exp / "vggt_pose_eval" / "pose_metrics.json").read_text(encoding="utf-8"))
        sim3_scale = float(pm["sim3_scale"])
        metric_to_norm = norm_scale / max(sim3_scale, 1e-8)
    else:
        metric_to_norm = norm_scale

    frame_indices = [0, len(gt_names) // 2, max(len(gt_names) - 1, 0)]
    ckpt = torch.load(str(latest_ckpt), map_location="cuda", weights_only=False)
    splats = ckpt["splats"] if "splats" in ckpt else ckpt
    means = splats["means"].cuda().float()
    quats = splats["quats"].cuda().float()
    scales = torch.exp(splats["scales"].cuda().float())
    opacities = torch.sigmoid(splats["opacities"].cuda().float())
    colors = torch.cat([splats["sh0"], splats["shN"]], dim=1).cuda().float()
    sh_degree = int(round(math.sqrt(colors.shape[1]) - 1))

    rows: List[Image.Image] = []
    for fi in frame_indices:
        name = gt_names[fi]
        if name not in parser_name_to_idx:
            print(f"[WARN] Frame {name} not in parser image_names for {exp_name}", flush=True)
            continue
        pidx = parser_name_to_idx[name]
        c2w_base = parser.camtoworlds[pidx].copy()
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
            draw.rectangle([0, 0, 195, 26], fill=(0, 0, 0))
            draw.text((8, 6), f"f={fi} shift={shift_m:+.1f}m", fill=(255, 255, 255))
            tiles.append(tile)

        row_img = Image.new("RGB", (sum(t.width for t in tiles), max(t.height for t in tiles)))
        x = 0
        for t in tiles:
            row_img.paste(t, (x, 0))
            x += t.width
        rows.append(row_img)

    if not rows:
        print(f"[WARN] No frames rendered for {exp_name}", flush=True)
        return None

    canvas = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows)))
    y = 0
    for r in rows:
        canvas.paste(r, (0, y))
        y += r.height

    arr = np.asarray(canvas, dtype=np.float32)
    mean_val = float(arr.mean())
    std_val = float(arr.std())
    out_dir = work_exp / f"shift_{exp_name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "lane_shift_compare.png"
    canvas.save(out_path)
    print(
        f"[SHIFT] {exp_name} ({latest_ckpt.name}) norm_scale={norm_scale:.4f} "
        f"metric_to_norm={metric_to_norm:.5f} | mean={mean_val:.1f} std={std_val:.1f} | "
        f"saved={out_path}",
        flush=True,
    )
    if std_val <= 10.0:
        print(f"[WARN] Rendered image for {exp_name} looks unusually flat (std={std_val:.1f}).", flush=True)

    drive_shift_dir = drive_exp / f"shift_{exp_name}"
    _sync_dir(out_dir, drive_shift_dir)
    os.sync()
    return drive_shift_dir / "lane_shift_compare.png"


def _verify_drive_outputs(drive_exp: Path) -> None:
    print("\n=== Google Drive Persistence Verification ===", flush=True)
    check_paths = [
        drive_exp / "vggt_pose_eval/pose_metrics.json",
        drive_exp / "vggt_pose_eval/bev_trajectory.png",
        drive_exp / "timing_log.json",
        drive_exp / "benchmark_summary.json",
        drive_exp / "exp_a_gt_15k/stats",
        drive_exp / "exp_b_vggt_hybrid_2k/stats",
        drive_exp / "exp_c1_noise_no_opt/stats",
        drive_exp / "exp_c2_noise_with_opt/stats",
        drive_exp / "shift_exp_a_gt_15k/lane_shift_compare.png",
        drive_exp / "shift_exp_b_vggt_hybrid_2k/lane_shift_compare.png",
    ]
    for p in check_paths:
        if p.is_file():
            print(f"  [OK FILE] {p} ({p.stat().st_size:,} bytes)", flush=True)
        elif p.is_dir():
            files = sorted(f.name for f in p.glob("*"))
            print(f"  [OK DIR ] {p} ({len(files)} files: {files})", flush=True)
        else:
            print(f"  [MISSING] {p}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fast Phase 2 gsplat MCMC benchmark runner for Google Colab GPU."
    )
    parser.add_argument("--scene_name", type=str, default="scene-0061")
    parser.add_argument("--drive_lab", type=str, default="/content/drive/MyDrive/3dgs_hybrid_lab")
    parser.add_argument("--work_root", type=str, default="/content/work")
    parser.add_argument("--repos_root", type=str, default="/content/repos")
    parser.add_argument("--auto_disconnect", action="store_true")
    parser.add_argument("--force", action="store_true")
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
        _, drive_exp, work_prep, work_exp = _verify_and_stage(
            args.scene_name, drive_lab, work_root
        )
        gsplat_dir, help_text = _install_fast_gsplat(drive_lab, repos_root, log_dir)
        experiments, timing_log = _run_experiments(
            gsplat_dir, help_text, work_prep, work_exp, drive_exp, args.force
        )
        _aggregate_summary(experiments, timing_log, work_exp, drive_exp)
        _render_lateral_shift_in_norm_space(
            gsplat_dir, work_prep, work_exp, drive_exp, "exp_a_gt_15k", "gt_colmap"
        )
        _render_lateral_shift_in_norm_space(
            gsplat_dir, work_prep, work_exp, drive_exp, "exp_b_vggt_hybrid_2k", "vggt_colmap"
        )
        _verify_drive_outputs(drive_exp)
        reason = "phase2_complete"
        print("\n[DONE] Phase 2 complete!", flush=True)
    except Exception as exc:
        exit_code = 1
        reason = f"error_{type(exc).__name__}"
        tb = traceback.format_exc()
        print(f"\n[ERROR] {tb}", flush=True)
        (log_dir / "phase2_error.log").write_text(tb, encoding="utf-8")
    finally:
        if args.auto_disconnect:
            _flush_and_disconnect(log_dir, drive_exp, reason)
        elif exit_code != 0:
            print(
                "[REMINDER] Script failed with --auto_disconnect off. "
                "Disconnect your Colab GPU runtime manually if idle.",
                flush=True,
            )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
