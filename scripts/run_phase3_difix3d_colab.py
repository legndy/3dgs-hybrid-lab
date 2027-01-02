"""Phase 3 end-to-end runner for Colab L4: 3-Cam Track A + Difix3D+ Distillation.

Runs both portfolio tracks on nuScenes `v1.0-mini` (`scene-0061`) using the cached
fast `gsplat 1.6.0` wheel and cached `nvidia/difix_ref` weights on Google Drive:
    - Track A (Industrial SLAM/GT + LiDAR):
        1. 1-Cam GT+LiDAR 15k (`exp_a_gt_15k`) + 1-step Difix3D+ post-fix baseline.
        2. 3-Cam Rig Upgrade (`CAM_FRONT + FRONT_LEFT + FRONT_RIGHT`, `exp_a_gt_3cam_10k`).
        3. 3-Cam Progressive Difix3D+ Distillation (`exp_a_gt_3cam_difix`).
    - Track B (2026 Feed-Forward VGGT-1B, zero GT poses & zero LiDAR):
        1. Round-1 VGGT 2k & Round-2 VGGT-v2 5k summary staging.
        2. VGGT-v2 Progressive Difix3D+ Distillation (`exp_b_vggt_v2_difix`).

Pure-Python image/geometry helpers live at module top level without importing
torch/gsplat/diffusers so they remain unit-testable on CPU.
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))


# ---------------------------------------------------------------------------
# Pure-Python CPU-testable helpers
# ---------------------------------------------------------------------------


def pad_to_multiple(
    img_arr: np.ndarray, mult: int = 16
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Reflect-pad an (H, W, C) image on bottom/right to a multiple of `mult`.

    Preserves exact 1:1 pixel coordinates at the top-left origin so cropping back
    to `(orig_h, orig_w)` keeps exact camera intrinsics alignment for 3DGS
    distillation (e.g. nuScenes factor=2 is 800x450 -> 800x464 -> 800x450).
    """
    arr = np.asarray(img_arr)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}")
    if mult <= 0:
        raise ValueError(f"mult must be positive, got {mult}")
    h, w = int(arr.shape[0]), int(arr.shape[1])
    pad_h = (mult - (h % mult)) % mult
    pad_w = (mult - (w % mult)) % mult
    if pad_h == 0 and pad_w == 0:
        return arr.copy(), (h, w)

    mode = "reflect" if (pad_h < h and pad_w < w) else "edge"
    if arr.ndim == 3:
        pad_width = ((0, pad_h), (0, pad_w), (0, 0))
    else:
        pad_width = ((0, pad_h), (0, pad_w))
    padded = np.pad(arr, pad_width, mode=mode)
    return padded, (h, w)


def unpad_from_multiple(
    img_arr: np.ndarray, orig_h: int, orig_w: int
) -> np.ndarray:
    """Crop a padded image back to its exact original `(orig_h, orig_w)` size."""
    arr = np.asarray(img_arr)
    if arr.shape[0] < orig_h or arr.shape[1] < orig_w:
        raise ValueError(
            f"Cannot unpad shape {arr.shape} to ({orig_h}, {orig_w})"
        )
    return arr[:orig_h, :orig_w].copy()


def select_nearest_reference_idx(
    target_c2w: np.ndarray, ref_c2ws: np.ndarray, rot_weight: float = 0.5
) -> int:
    """Pick the training camera closest in position and viewing direction.

    Score = ||t_ref - t_target||_2 + rot_weight * angle_rad(z_ref, z_target).
    """
    tgt = np.asarray(target_c2w, dtype=np.float64).reshape(4, 4)
    refs = np.asarray(ref_c2ws, dtype=np.float64).reshape(-1, 4, 4)
    if refs.shape[0] == 0:
        raise ValueError("ref_c2ws must be non-empty")

    t_tgt = tgt[:3, 3]
    z_tgt = tgt[:3, 2]
    z_tgt_norm = np.linalg.norm(z_tgt)
    if z_tgt_norm > 1e-12:
        z_tgt = z_tgt / z_tgt_norm

    t_diffs = refs[:, :3, 3] - t_tgt[None, :]
    dists = np.linalg.norm(t_diffs, axis=1)

    z_refs = refs[:, :3, 2]
    z_ref_norms = np.maximum(np.linalg.norm(z_refs, axis=1, keepdims=True), 1e-12)
    z_refs = z_refs / z_ref_norms
    cos_ang = np.clip(np.sum(z_refs * z_tgt[None, :], axis=1), -1.0, 1.0)
    angles = np.arccos(cos_ang)

    scores = dists + float(rot_weight) * angles
    return int(np.argmin(scores))


def build_lateral_shift_c2w(
    base_c2w: np.ndarray, shift_m: float, metric_to_norm: float
) -> np.ndarray:
    """Shift a camera-to-world pose laterally along its local +X (right) axis."""
    c2w = np.asarray(base_c2w, dtype=np.float64).reshape(4, 4).copy()
    right_axis = c2w[:3, 0]
    c2w[:3, 3] = c2w[:3, 3] + (float(shift_m) * float(metric_to_norm)) * right_axis
    return c2w


def compute_image_sharpness_laplacian(img_rgb: np.ndarray) -> float:
    """Compute discrete 2D Laplacian variance on grayscale (pure NumPy)."""
    arr = np.asarray(img_rgb, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    elif arr.ndim == 2:
        gray = arr
    else:
        raise ValueError(f"Unexpected image shape for sharpness: {arr.shape}")
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * gray[1:-1, 1:-1]
    )
    return float(np.var(lap))


def _is_cam_match(image_name: str, cam_filter: Optional[str]) -> bool:
    if not cam_filter:
        return True
    stem = Path(image_name).stem
    return stem.endswith(f"_{cam_filter}") or stem == cam_filter


def resolve_gt_poses_path(data_dir: Path, work_prep: Path) -> Path:
    """Resolve `gt_poses.json` from `data_dir`, falling back to `gt_colmap`."""
    direct = Path(data_dir) / "gt_poses.json"
    if direct.is_file():
        return direct
    fallback = Path(work_prep) / "gt_colmap" / "gt_poses.json"
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(
        f"Could not find gt_poses.json at {direct} or {fallback}"
    )


def _ckpt_step(path: Path) -> int:
    m = re.search(r"ckpt_(\d+)", path.stem)
    return int(m.group(1)) if m else -1


def _sorted_ckpts(ckpt_dir: Path) -> List[Path]:
    if not ckpt_dir.is_dir():
        return []
    return sorted(ckpt_dir.glob("ckpt_*.pt"), key=_ckpt_step)


def _match_flag(help_text: str, candidates: Sequence[str]) -> Optional[str]:
    for flag in candidates:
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


def _save_compact_jpeg(
    img_pil: Any,
    out_path: Path,
    max_width: int = 1280,
    max_bytes: int = 240_000,
    init_quality: int = 82,
) -> Path:
    from PIL import Image

    out_path.parent.mkdir(parents=True, exist_ok=True)
    work = img_pil.convert("RGB")
    if work.width > max_width:
        scale = max_width / float(work.width)
        work = work.resize(
            (max_width, max(int(round(work.height * scale)), 1)),
            Image.Resampling.LANCZOS,
        )

    quality = init_quality
    while True:
        work.save(out_path, format="JPEG", quality=quality, optimize=True)
        size = out_path.stat().st_size
        if size <= max_bytes or (quality <= 50 and work.width <= 960):
            break
        if quality > 58:
            quality -= 8
        else:
            new_w = max(int(round(work.width * 0.85)), 640)
            scale = new_w / float(work.width)
            work = work.resize(
                (new_w, max(int(round(work.height * scale)), 1)),
                Image.Resampling.LANCZOS,
            )
            quality = 72
    print(
        f"[JPEG] Saved {out_path} ({work.width}x{work.height}, q={quality}, "
        f"{out_path.stat().st_size:,} bytes)",
        flush=True,
    )
    return out_path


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
# Stage 0: Dependencies, Staging & Existing Summary Capture
# ---------------------------------------------------------------------------


def _pip_install_pinned(packages: Sequence[str]) -> None:
    """Install packages WITHOUT modifying Colab's preinstalled torch/torchvision."""
    if not packages:
        return
    import torch

    pins = [
        f"torch=={torch.__version__.split('+')[0]}",
        f"numpy=={np.__version__}",
    ]
    try:
        import torchvision

        pins.append(f"torchvision=={torchvision.__version__.split('+')[0]}")
    except ImportError:
        pass

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        tf.write("\n".join(pins) + "\n")
        constraint_path = tf.name
    try:
        cmd = [
            "pip",
            "install",
            "-q",
            "--no-input",
            "-c",
            constraint_path,
            *packages,
        ]
        _run_cmd(cmd)
    finally:
        try:
            os.unlink(constraint_path)
        except OSError:
            pass


def _ensure_dependencies(drive_lab: Path, repos_root: Path) -> Path:
    import torch

    # Ensure gsplat repo (for examples/simple_trainer.py, datasets/colmap.py, and optional wheel build)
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

    # Check pure-Python / non-torch deps first (ninja needed if building wheel)
    req_map = {
        "torchmetrics": "torchmetrics>=1.5.0",
        "lpips": "lpips",
        "diffusers": "diffusers",
        "transformers": "transformers",
        "accelerate": "accelerate",
        "safetensors": "safetensors",
        "einops": "einops",
        "scipy": "scipy",
        "sklearn": "scikit-learn",
        "imageio": "imageio[ffmpeg]",
        "cv2": "opencv-python-headless",
        "yaml": "pyyaml",
        "jaxtyping": "jaxtyping",
        "tyro": "tyro>=0.8.8,!=1.0.9,!=1.0.10",
        "piexif": "piexif",
        "tensorboard": "tensorboard",
        "tensorly": "tensorly",
        "splines": "splines",
        "viser": "viser",
        "rich": "rich",
        "tqdm": "tqdm",
        "pycolmap": "pycolmap>=3.10.0",
        "nerfview": "git+https://github.com/nerfstudio-project/nerfview@4538024fe0d15fd1a0e4d760f3695fc44ca72787",
        "ninja": "ninja",
    }
    missing = [pkg for mod, pkg in req_map.items() if importlib.util.find_spec(mod) is None]
    if missing:
        print(f"[DEPS] Installing missing packages (torch pinned): {missing}", flush=True)
        _pip_install_pinned(missing)
    else:
        print("[OK] All Phase 3 Python dependencies already available.", flush=True)

    # Install gsplat from cached fast wheel for this GPU arch, or build & cache it
    try:
        import gsplat

        print(f"[OK] gsplat already installed: {gsplat.__version__}", flush=True)
    except ImportError:
        props = torch.cuda.get_device_properties(0)
        pyver = f"{sys.version_info.major}{sys.version_info.minor}"
        cu_nodot = (torch.version.cuda or "cpu").replace(".", "")
        cc_nodot = f"{props.major}{props.minor}"
        cache_dir = drive_lab / "wheels" / f"cp{pyver}_cu{cu_nodot}_sm{cc_nodot}_fast"
        whls = sorted(cache_dir.glob("gsplat-*.whl"))
        if not whls:
            cache_dir.mkdir(parents=True, exist_ok=True)
            print(
                f"[BUILD] No cached gsplat wheel for sm_{cc_nodot}; building fast wheel "
                f"into {cache_dir} ...",
                flush=True,
            )
            env = os.environ.copy()
            env["BUILD_EXPERIMENTAL"] = "0"
            env["BUILD_3DGUT"] = "0"
            env["BUILD_2DGS"] = "0"
            env["NUM_CHANNELS"] = "1,3,4"
            env["TORCH_CUDA_ARCH_LIST"] = f"{props.major}.{props.minor}"
            env["MAX_JOBS"] = "4"
            build_dt, _ = _run_cmd(
                [
                    "pip",
                    "wheel",
                    "--no-build-isolation",
                    "--no-deps",
                    "-w",
                    str(cache_dir),
                    str(gsplat_dir),
                ],
                env=env,
            )
            os.sync()
            whls = sorted(cache_dir.glob("gsplat-*.whl"))
            if not whls:
                raise RuntimeError(f"gsplat wheel build completed ({build_dt:.1f}s) but no .whl in {cache_dir}")
            print(f"[BUILD] Cached {whls[-1]} ({build_dt:.1f}s)", flush=True)
        _run_cmd(["pip", "install", "--no-deps", "--force-reinstall", str(whls[-1])])

    # Confirm torch was NOT downgraded
    print(f"[CHECK] torch={torch.__version__} | cuda={torch.version.cuda}", flush=True)
    return gsplat_dir


def _stage_all(
    scene_name: str,
    drive_lab: Path,
    work_root: Path,
) -> Tuple[Path, Path, Path, Path, Path, Dict[str, Any]]:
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

    # Capture existing summaries
    prior_summaries: Dict[str, Any] = {}
    for key, fname in (
        ("round1_benchmark", "benchmark_summary.json"),
        ("round2_summary", "round2_summary.json"),
        ("round1_timing", "timing_log.json"),
    ):
        p = drive_exp / fname
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                prior_summaries[key] = data
                print(f"[PRIOR] Loaded {p}", flush=True)
            except Exception as exc:
                print(f"[WARN] Failed reading {p}: {exc}", flush=True)

    if "round2_summary" in prior_summaries:
        print("\n=== Captured Round-2 Summary ===", flush=True)
        print(json.dumps(prior_summaries["round2_summary"], indent=2), flush=True)

    # Stage prepared datasets
    for sub in ("gt_colmap", "vggt_colmap", "vggt_colmap_v2"):
        src = drive_prep / sub
        dst = work_prep / sub
        if (src / "sparse" / "0" / "cameras.bin").is_file() and not (
            dst / "sparse" / "0" / "cameras.bin"
        ).is_file():
            print(f"[STAGE] {src} -> {dst}", flush=True)
            _sync_dir(src, dst)
        if (dst / "images").is_dir():
            _ensure_downscaled_images(dst, factor=2)

    # Stage experiments
    for sub in (
        "vggt_pose_eval",
        "vggt_v2_pose_eval",
        "exp_a_gt_15k",
        "exp_b_vggt_hybrid_2k",
        "exp_b_vggt_v2_5k",
    ):
        src = drive_exp / sub
        dst = work_exp / sub
        if src.is_dir() and not dst.is_dir():
            print(f"[STAGE] {src} -> {dst}", flush=True)
            _sync_dir(src, dst)

    # Stage cached nvidia/difix_ref weights to local SSD
    drive_difix = drive_lab / "models" / "difix_ref"
    local_difix = work_root / "models" / "difix_ref"
    if not local_difix.is_dir():
        if not drive_difix.is_dir():
            raise FileNotFoundError(
                f"Cached Difix3D+ weights not found at {drive_difix}"
            )
        t0 = time.time()
        print(f"[STAGE] Copying {drive_difix} -> {local_difix} ...", flush=True)
        _sync_dir(drive_difix, local_difix)
        print(f"[STAGE] Difix weights staged in {time.time() - t0:.1f}s", flush=True)
    else:
        print(f"[OK] Local Difix weights already staged at {local_difix}", flush=True)

    return drive_prep, drive_exp, work_prep, work_exp, local_difix, prior_summaries


# ---------------------------------------------------------------------------
# Stage 1: Track A 3-Cam Rig Upgrade (`gt_colmap_3cam` + `exp_a_gt_3cam_10k`)
# ---------------------------------------------------------------------------


def _locate_nuscenes_mini(drive_lab: Path, work_root: Path) -> Path:
    candidates = [
        work_root / "nuscenes_mini",
        drive_lab / "data" / "nuscenes_mini",
        drive_lab / "data" / "v1.0-mini",
        drive_lab / "data",
        Path("/content/data/nuscenes_mini"),
        Path("/content/nuscenes_mini"),
    ]
    for c in candidates:
        if (c / "v1.0-mini" / "scene.json").is_file():
            return c

    # Extract cached tarball if available
    tar_candidates = [
        drive_lab / "data" / "v1.0-mini.tgz",
        work_root / "v1.0-mini.tgz",
        Path("/content/data/v1.0-mini.tgz"),
        Path("/content/drive/MyDrive/datasets/v1.0-mini.tgz"),
    ]
    tar_path = next((tp for tp in tar_candidates if tp.is_file() and tp.stat().st_size >= 100_000_000), None)
    downloaded_local = False
    if tar_path is None:
        tar_path = work_root / "v1.0-mini.tgz"
        work_root.mkdir(parents=True, exist_ok=True)
        url = "https://www.nuscenes.org/data/v1.0-mini.tgz"
        print(f"[DOWNLOAD] Fetching {url} -> {tar_path} ...", flush=True)
        dl_dt, rc = _run_cmd(["wget", "-c", "-q", "--show-progress", "-O", str(tar_path), url], check=False)
        if rc != 0 or not tar_path.is_file() or tar_path.stat().st_size < 100_000_000:
            print(f"[WARN] wget failed (rc={rc}, dt={dl_dt:.1f}s); trying curl...", flush=True)
            _run_cmd(["curl", "-L", "-f", "-o", str(tar_path), url], check=False)
        if tar_path.is_file() and tar_path.stat().st_size >= 100_000_000:
            downloaded_local = True
            print(f"[DOWNLOAD] Got {tar_path.stat().st_size / 1e9:.2f} GB", flush=True)
        else:
            raise FileNotFoundError(
                "Could not locate or download nuScenes v1.0-mini.tgz."
            )

    dst = work_root / "nuscenes_mini"
    dst.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[EXTRACT] Extracting {tar_path} -> {dst} ...", flush=True)
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(dst)
    print(f"[EXTRACT] Done in {time.time() - t0:.1f}s", flush=True)
    if downloaded_local:
        try:
            tar_path.unlink()
            print(f"[CLEAN] Removed temporary tarball {tar_path}", flush=True)
        except OSError:
            pass
    if (dst / "v1.0-mini" / "scene.json").is_file():
        return dst
    raise FileNotFoundError(
        f"Extracted {tar_path} to {dst} but v1.0-mini/scene.json was not found."
    )


def _prepare_and_train_3cam(
    scene_name: str,
    gsplat_dir: Path,
    drive_lab: Path,
    work_root: Path,
    drive_prep: Path,
    work_prep: Path,
    drive_exp: Path,
    work_exp: Path,
    force: bool = False,
) -> Dict[str, Any]:
    out_data_local = work_prep / "gt_colmap_3cam"
    out_data_drive = drive_prep / "gt_colmap_3cam"
    exp_name = "exp_a_gt_3cam_10k"
    out_exp_local = work_exp / exp_name
    out_exp_drive = drive_exp / exp_name

    prep_time_s = 0.0
    if (
        not force
        and (out_data_drive / "sparse" / "0" / "cameras.bin").is_file()
        and (out_data_drive / "gt_poses.json").is_file()
    ):
        print("\n[SKIP] gt_colmap_3cam already on Drive; staging locally.", flush=True)
        if not (out_data_local / "sparse" / "0" / "cameras.bin").is_file():
            _sync_dir(out_data_drive, out_data_local)
        _ensure_downscaled_images(out_data_local, factor=2)
    else:
        missing_nusc = [
            pkg
            for mod, pkg in (
                ("pyquaternion", "pyquaternion"),
                ("nuscenes", "nuscenes-devkit"),
            )
            if importlib.util.find_spec(mod) is None
        ]
        if missing_nusc:
            _pip_install_pinned(missing_nusc)

        nusc_root = _locate_nuscenes_mini(drive_lab, work_root)
        if out_data_local.exists():
            shutil.rmtree(out_data_local)
        prep_script = _SCRIPT_DIR / "prepare_nuscenes_colmap.py"
        prep_time_s, _ = _run_cmd(
            [
                "python",
                str(prep_script),
                "--dataroot",
                str(nusc_root),
                "--version",
                "v1.0-mini",
                "--scene_name",
                scene_name,
                "--cameras",
                "CAM_FRONT",
                "CAM_FRONT_LEFT",
                "CAM_FRONT_RIGHT",
                "--max_frames",
                "20",
                "--out_gt_dir",
                str(out_data_local),
                "--max_lidar_points",
                "80000",
                "--copy_images",
            ]
        )
        _ensure_downscaled_images(out_data_local, factor=2)
        _sync_dir(out_data_local, out_data_drive)
        os.sync()

    train_time_s = 0.0
    if (
        not force
        and (out_exp_drive / "stats" / "val_step10000.json").is_file()
        and _sorted_ckpts(out_exp_drive / "ckpts")
    ):
        print(f"\n[SKIP] {exp_name} already on Drive; staging locally.", flush=True)
        if not _sorted_ckpts(out_exp_local / "ckpts"):
            _sync_dir(out_exp_drive, out_exp_local)
    else:
        trainer = gsplat_dir / "examples" / "simple_trainer.py"
        help_proc = subprocess.run(
            ["python", str(trainer), "mcmc", "--help"],
            cwd=str(gsplat_dir),
            capture_output=True,
            text=True,
            check=True,
        )
        help_text = help_proc.stdout + "\n" + help_proc.stderr
        if out_exp_local.exists():
            shutil.rmtree(out_exp_local)
        out_exp_local.mkdir(parents=True, exist_ok=True)
        cmd = [
            "python",
            str(trainer),
            "mcmc",
            "--data_dir",
            str(out_data_local),
            "--data_factor",
            "2",
            "--result_dir",
            str(out_exp_local),
            "--strategy.cap-max",
            "500000",
            "--max_steps",
            "10000",
            "--eval_steps",
            "2000",
            "5000",
            "10000",
            "--save_steps",
            "5000",
            "10000",
            "--disable_viewer",
        ]
        save_ply_flag = _match_flag(help_text, ["--save-ply", "--save_ply"])
        ply_steps_flag = _match_flag(help_text, ["--ply-steps", "--ply_steps"])
        if save_ply_flag:
            cmd.append(save_ply_flag)
            if ply_steps_flag:
                cmd.extend([ply_steps_flag, "10000"])
        print(f"\n========== Training {exp_name} (3-Cam GT+LiDAR) ==========", flush=True)
        train_time_s, _ = _run_cmd(cmd, cwd=gsplat_dir)
        for sub in ("stats", "ckpts", "ply"):
            if (out_exp_local / sub).is_dir():
                _sync_dir(out_exp_local / sub, out_exp_drive / sub)
        os.sync()

    return {
        "exp_name": exp_name,
        "prep_time_s": round(float(prep_time_s), 2),
        "train_time_s": round(float(train_time_s), 2),
    }


# ---------------------------------------------------------------------------
# Stage 2: Load & Smoke-Test NVIDIA Difix3D+ (`nvidia/difix_ref`)
# ---------------------------------------------------------------------------


def _apply_diffusers_compat_shims(local_difix_dir: Path) -> None:
    """Patch local Difix3D+ custom modules for modern diffusers>=0.43 without downgrading."""
    vae_py = local_difix_dir / "vae" / "autoencoder_kl.py"
    if vae_py.is_file():
        txt = vae_py.read_text(encoding="utf-8")
        if "PeftAdapterMixin" not in txt:
            txt = txt.replace(
                "from diffusers.loaders import FromOriginalVAEMixin",
                "from diffusers.loaders import FromOriginalModelMixin as FromOriginalVAEMixin, PeftAdapterMixin",
            )
            txt = txt.replace(
                "class AutoencoderKL(ModelMixin, ConfigMixin, FromOriginalVAEMixin):",
                "class AutoencoderKL(ModelMixin, ConfigMixin, FromOriginalVAEMixin, PeftAdapterMixin):\n    _hf_peft_config_loaded = False",
            )
            vae_py.write_text(txt, encoding="utf-8")
            print("[DIFIX] Patched local vae/autoencoder_kl.py for PeftAdapterMixin.", flush=True)

    import importlib as _importlib
    import diffusers.loaders as _loaders
    import diffusers.models.embeddings as _emb

    if not hasattr(_emb, "PositionNet"):
        class _PositionNetStub:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                raise RuntimeError("PositionNet (GLIGEN) is unused by Difix.")

        _emb.PositionNet = _PositionNetStub
    if not hasattr(_loaders, "FromOriginalVAEMixin") and hasattr(_loaders, "FromOriginalModelMixin"):
        _loaders.FromOriginalVAEMixin = _loaders.FromOriginalModelMixin
    if "diffusers.models.unet_2d_blocks" not in sys.modules:
        try:
            sys.modules["diffusers.models.unet_2d_blocks"] = _importlib.import_module(
                "diffusers.models.unets.unet_2d_blocks"
            )
        except Exception:
            pass


def _load_difix_pipeline(
    local_difix_dir: Path, repos_root: Path
) -> Tuple[Any, Dict[str, Any]]:
    import torch

    files = sorted(p.relative_to(local_difix_dir).as_posix() for p in local_difix_dir.rglob("*") if p.is_file())
    print(f"[DIFIX] Found {len(files)} files in {local_difix_dir}. Sample: {files[:12]}", flush=True)

    # Apply diffusers>=0.43 compatibility shims on local copy before importing custom modules
    _apply_diffusers_compat_shims(local_difix_dir)

    # Check if DifixPipeline class needs cloning nv-tlabs/Difix3D
    pipeline_cls = None
    difix_repo = repos_root / "Difix3D"
    if not (local_difix_dir / "pipeline_difix.py").is_file():
        if not difix_repo.is_dir():
            _run_cmd(
                [
                    "git",
                    "clone",
                    "--depth",
                    "1",
                    "https://github.com/nv-tlabs/Difix3D.git",
                    str(difix_repo),
                ]
            )
        src_dir = str(difix_repo / "src")
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)
        try:
            from pipeline_difix import DifixPipeline

            pipeline_cls = DifixPipeline
            print("[DIFIX] Imported DifixPipeline from nv-tlabs/Difix3D/src", flush=True)
        except Exception as exc:
            print(f"[WARN] Could not import pipeline_difix from repo: {exc}", flush=True)

    def _try_load(dtype: Any) -> Any:
        from diffusers import DiffusionPipeline

        kwargs: Dict[str, Any] = {"trust_remote_code": True}
        if dtype is not None:
            kwargs["torch_dtype"] = dtype
        if pipeline_cls is not None:
            try:
                return pipeline_cls.from_pretrained(str(local_difix_dir), **kwargs).to("cuda")
            except Exception as exc:
                print(f"[WARN] DifixPipeline.from_pretrained failed ({exc}); falling back to DiffusionPipeline.", flush=True)
        return DiffusionPipeline.from_pretrained(str(local_difix_dir), **kwargs).to("cuda")

    dtype_pref = (
        torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    )
    pipe = _try_load(dtype_pref)
    try:
        pipe.set_progress_bar_config(disable=True)
    except Exception:
        pass

    # Inspect __call__ signature so we only pass supported kwargs
    sig = inspect.signature(pipe.__call__)
    print(f"[DIFIX] Loaded with dtype={dtype_pref} (cc={torch.cuda.get_device_capability()}), call params={list(sig.parameters.keys())}", flush=True)
    info = {
        "dtype": str(dtype_pref),
        "call_params": list(sig.parameters.keys()),
        "num_model_files": len(files),
        "reloaded_fp32": False,
    }
    return pipe, info


def _run_difix_single(
    pipe: Any,
    render_rgb_u8: np.ndarray,
    ref_rgb_u8: np.ndarray,
    prompt: str = "remove degradation",
) -> np.ndarray:
    from PIL import Image

    r_pad, (orig_h, orig_w) = pad_to_multiple(render_rgb_u8, mult=16)
    f_pad, _ = pad_to_multiple(ref_rgb_u8, mult=16)
    pad_h, pad_w = int(r_pad.shape[0]), int(r_pad.shape[1])

    render_pil = Image.fromarray(r_pad.astype(np.uint8))
    ref_pil = Image.fromarray(f_pad.astype(np.uint8))

    params = inspect.signature(pipe.__call__).parameters
    kwargs: Dict[str, Any] = {
        "prompt": prompt,
        "image": render_pil,
        "num_inference_steps": 1,
        "timesteps": [199],
        "guidance_scale": 0.0,
    }
    if "ref_image" in params:
        kwargs["ref_image"] = ref_pil
    if "height" in params and "width" in params:
        kwargs["height"] = pad_h
        kwargs["width"] = pad_w

    out_pil = pipe(**kwargs).images[0]
    if out_pil.size != (pad_w, pad_h):
        out_pil = out_pil.resize((pad_w, pad_h), Image.Resampling.LANCZOS)
    out_np = np.asarray(out_pil.convert("RGB"), dtype=np.uint8)
    return unpad_from_multiple(out_np, orig_h, orig_w)


def _smoke_test_difix(
    pipe: Any,
    difix_info: Dict[str, Any],
    local_difix_dir: Path,
    repos_root: Path,
    work_prep: Path,
) -> Tuple[Any, Dict[str, Any]]:
    import torch
    from PIL import Image

    imgs_2 = sorted((work_prep / "gt_colmap" / "images_2").glob("*"))
    if not imgs_2:
        raise FileNotFoundError("No images_2 found for Difix smoke test")
    sample_np = np.asarray(Image.open(imgs_2[0]).convert("RGB"), dtype=np.uint8)
    ref_np = np.asarray(Image.open(imgs_2[min(1, len(imgs_2) - 1)]).convert("RGB"), dtype=np.uint8)

    torch.cuda.synchronize()
    t0 = time.time()
    out_np = _run_difix_single(pipe, sample_np, ref_np)
    torch.cuda.synchronize()
    ms = (time.time() - t0) * 1000.0

    # Warmed timing
    torch.cuda.synchronize()
    t1 = time.time()
    out_np = _run_difix_single(pipe, sample_np, ref_np)
    torch.cuda.synchronize()
    warm_ms = (time.time() - t1) * 1000.0

    ok = (
        out_np.shape == sample_np.shape
        and bool(np.all(np.isfinite(out_np)))
        and float(out_np.std()) > 5.0
    )
    if not ok:
        print(
            f"[WARN] Difix bfloat16 smoke test looked bad (shape={out_np.shape}, std={out_np.std():.2f}); retrying float32...",
            flush=True,
        )
        del pipe
        torch.cuda.empty_cache()
        from diffusers import DiffusionPipeline

        pipe = DiffusionPipeline.from_pretrained(
            str(local_difix_dir), trust_remote_code=True, torch_dtype=torch.float32
        ).to("cuda")
        try:
            pipe.set_progress_bar_config(disable=True)
        except Exception:
            pass
        difix_info["dtype"] = "torch.float32"
        difix_info["reloaded_fp32"] = True
        torch.cuda.synchronize()
        t2 = time.time()
        out_np = _run_difix_single(pipe, sample_np, ref_np)
        torch.cuda.synchronize()
        warm_ms = (time.time() - t2) * 1000.0
        if float(out_np.std()) <= 5.0:
            raise RuntimeError(f"Difix3D+ smoke test failed even in float32 (std={out_np.std():.2f})")

    difix_info["smoke_shape"] = list(out_np.shape)
    difix_info["smoke_std"] = round(float(out_np.std()), 2)
    difix_info["smoke_first_ms"] = round(ms, 1)
    difix_info["smoke_warm_ms"] = round(warm_ms, 1)
    print(f"[DIFIX] Smoke test PASSED: {difix_info}", flush=True)
    return pipe, difix_info


# ---------------------------------------------------------------------------
# Stage 3: Evaluation, Rasterization & Progressive Difix3D+ Distillation
# ---------------------------------------------------------------------------


def _load_pose_adjust_module(ckpt: Dict[str, Any], gsplat_dir: Path):
    if "pose_adjust" not in ckpt or not ckpt["pose_adjust"]:
        return None
    examples_dir = str(gsplat_dir / "examples")
    if examples_dir not in sys.path:
        sys.path.insert(0, examples_dir)
    try:
        from utils import CameraOptModule

        state = ckpt["pose_adjust"]
        if "embeds.weight" not in state:
            return None
        num_views = int(state["embeds.weight"].shape[0])
        mod = CameraOptModule(num_views).cuda()
        mod.load_state_dict(state)
        mod.eval()
        for p in mod.parameters():
            p.requires_grad_(False)
        return mod
    except Exception as exc:
        print(f"[WARN] Could not load CameraOptModule: {exc}", flush=True)
        return None


def _render_rgb_tensor(
    means, quats, scales_log, opacities_logit, sh0, shN, w2c_t, K_t, W: int, H: int, sh_degree: int
):
    import torch
    from gsplat import rasterization

    colors = torch.cat([sh0, shN], dim=1)
    renders, _, _ = rasterization(
        means=means,
        quats=quats,
        scales=torch.exp(scales_log),
        opacities=torch.sigmoid(opacities_logit),
        colors=colors,
        viewmats=w2c_t,
        Ks=K_t,
        width=int(W),
        height=int(H),
        sh_degree=sh_degree,
    )
    return renders[0, :, :, :3]


def _render_rgb_u8(
    means, quats, scales_log, opacities_logit, sh0, shN, w2c_np: np.ndarray, K_np: np.ndarray, W: int, H: int, sh_degree: int
) -> np.ndarray:
    import torch

    w2c_t = torch.from_numpy(w2c_np).cuda().float().unsqueeze(0)
    K_t = torch.from_numpy(K_np).cuda().float().unsqueeze(0)
    with torch.no_grad():
        rgb = _render_rgb_tensor(
            means, quats, scales_log, opacities_logit, sh0, shN, w2c_t, K_t, W, H, sh_degree
        )
    return (rgb.clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)


def _eval_split_metrics(
    ds: Any,
    means,
    quats,
    scales_log,
    opacities_logit,
    sh0,
    shN,
    sh_degree: int,
    pose_adjust: Any = None,
    is_train: bool = False,
) -> Dict[str, Any]:
    import torch
    from torchmetrics.image import StructuralSimilarityIndexMeasure
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

    ssim_fn = StructuralSimilarityIndexMeasure(data_range=1.0).cuda()
    lpips_fn = LearnedPerceptualImagePatchSimilarity(net_type="vgg", normalize=True).cuda()

    psnrs, ssims, lpipss, times_ms = [], [], [], []
    with torch.no_grad():
        for i in range(len(ds)):
            item = ds[i]
            c2w_t = item["camtoworld"].cuda().float().unsqueeze(0)
            if is_train and pose_adjust is not None:
                eidx = torch.tensor([i], device="cuda", dtype=torch.long)
                c2w_t = pose_adjust(c2w_t, eidx)
            w2c_t = torch.linalg.inv(c2w_t)
            K_t = item["K"].cuda().float().unsqueeze(0)
            gt_img = item["image"].cuda().float() / 255.0
            H_i, W_i = gt_img.shape[:2]

            torch.cuda.synchronize()
            t0 = time.time()
            pred = _render_rgb_tensor(
                means, quats, scales_log, opacities_logit, sh0, shN, w2c_t, K_t, W_i, H_i, sh_degree
            ).clamp(0.0, 1.0)
            torch.cuda.synchronize()
            times_ms.append((time.time() - t0) * 1000.0)

            mse = float(torch.mean((pred - gt_img) ** 2).item())
            psnrs.append(-10.0 * math.log10(max(mse, 1e-10)))
            pred_nchw = pred.permute(2, 0, 1).unsqueeze(0)
            gt_nchw = gt_img.permute(2, 0, 1).unsqueeze(0)
            ssims.append(float(ssim_fn(pred_nchw, gt_nchw).item()))
            lpipss.append(float(lpips_fn(pred_nchw, gt_nchw).item()))

    del ssim_fn, lpips_fn
    mean_ms = float(np.mean(times_ms)) if times_ms else 0.0
    return {
        "num_views": len(ds),
        "psnr": round(float(np.mean(psnrs)), 3) if psnrs else None,
        "ssim": round(float(np.mean(ssims)), 4) if ssims else None,
        "lpips": round(float(np.mean(lpipss)), 4) if lpipss else None,
        "render_ms_per_frame": round(mean_ms, 2),
        "render_fps": round(1000.0 / max(mean_ms, 1e-6), 1) if mean_ms > 0 else 0.0,
    }


def _make_labeled_row(
    tiles: Sequence[Any], title: str, target_w: int = 1280
) -> Any:
    from PIL import Image, ImageDraw

    row_raw = Image.new(
        "RGB", (sum(t.width for t in tiles), max(t.height for t in tiles))
    )
    x = 0
    for t in tiles:
        row_raw.paste(t, (x, 0))
        x += t.width
    scale = target_w / float(row_raw.width)
    resized = row_raw.resize(
        (target_w, max(int(round(row_raw.height * scale)), 1)),
        Image.Resampling.LANCZOS,
    )
    bar_h = 26
    out = Image.new("RGB", (target_w, bar_h + resized.height), color=(18, 20, 24))
    draw = ImageDraw.Draw(out)
    draw.text((10, 6), title, fill=(255, 224, 120))
    out.paste(resized, (0, bar_h))
    return out


def _annotate_tile(rgb_u8: np.ndarray, text: str) -> Any:
    from PIL import Image, ImageDraw

    tile = Image.fromarray(rgb_u8)
    draw = ImageDraw.Draw(tile)
    w_box = min(tile.width, max(120, len(text) * 7 + 14))
    draw.rectangle([0, 0, w_box, 24], fill=(0, 0, 0))
    draw.text((6, 5), text, fill=(255, 255, 255))
    return tile


def _stack_rows(rows: Sequence[Any]) -> Any:
    from PIL import Image

    canvas = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows)))
    y = 0
    for r in rows:
        canvas.paste(r, (0, y))
        y += r.height
    return canvas


def _get_cam_front_keyframe_records(
    parser: Any,
    trainset: Any,
    pose_adjust: Any,
    gt_names_front: Sequence[str],
) -> List[Dict[str, Any]]:
    import torch

    name_to_pidx = {Path(n).name: i for i, n in enumerate(parser.image_names)}
    train_pidx_to_embed = {
        int(pidx): int(embed_i) for embed_i, pidx in enumerate(trainset.indices)
    }
    records: List[Dict[str, Any]] = []
    for fi, nm in enumerate(gt_names_front):
        if nm not in name_to_pidx:
            continue
        pidx = name_to_pidx[nm]
        c2w_base = parser.camtoworlds[pidx].copy()
        split_tag = "tr" if pidx in train_pidx_to_embed else "val"
        if pose_adjust is not None and pidx in train_pidx_to_embed:
            with torch.no_grad():
                eidx = torch.tensor([train_pidx_to_embed[pidx]], device="cuda", dtype=torch.long)
                c2w_t = torch.from_numpy(c2w_base).cuda().float().unsqueeze(0)
                c2w_base = pose_adjust(c2w_t, eidx)[0].cpu().numpy()
            split_tag = "tr+opt"
        cam_id = parser.camera_ids[pidx]
        K = parser.Ks_dict[cam_id].copy()
        W, H = parser.imsize_dict[cam_id]
        records.append(
            {
                "fi": fi,
                "name": nm,
                "pidx": pidx,
                "c2w": c2w_base,
                "K": K,
                "W": int(W),
                "H": int(H),
                "split_tag": split_tag,
                "is_train": pidx in train_pidx_to_embed,
            }
        )
    return records


def _collect_all_train_refs(
    parser: Any, trainset: Any, pose_adjust: Any
) -> Tuple[np.ndarray, List[np.ndarray]]:
    import torch

    c2ws = []
    imgs = []
    for embed_i in range(len(trainset)):
        item = trainset[embed_i]
        c2w_t = item["camtoworld"].cuda().float().unsqueeze(0)
        if pose_adjust is not None:
            with torch.no_grad():
                eidx = torch.tensor([embed_i], device="cuda", dtype=torch.long)
                c2w_t = pose_adjust(c2w_t, eidx)
        c2ws.append(c2w_t[0].cpu().numpy().astype(np.float64))
        img_np = item["image"].cpu().numpy()
        if img_np.max() <= 1.5:
            img_np = (np.clip(img_np, 0.0, 1.0) * 255.0).astype(np.uint8)
        else:
            img_np = img_np.astype(np.uint8)
        imgs.append(img_np)
    return np.stack(c2ws, axis=0), imgs


def _render_postfix_only_1cam(
    gsplat_dir: Path,
    pipe: Any,
    work_prep: Path,
    work_exp: Path,
    drive_exp: Path,
    shifts: Sequence[float] = (-1.5, 0.0, 1.5, 3.0),
) -> Dict[str, Any]:
    import torch

    examples_dir = str(gsplat_dir / "examples")
    if examples_dir not in sys.path:
        sys.path.insert(0, examples_dir)
    from datasets.colmap import Dataset, Parser

    exp_name = "exp_a_gt_15k"
    out_dir = work_exp / "exp_a_gt_1cam_difix_postfix"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpts = _sorted_ckpts(work_exp / exp_name / "ckpts")
    if not ckpts:
        return {"error": f"No ckpt for {exp_name}"}

    data_dir = work_prep / "gt_colmap"
    parser = Parser(data_dir=str(data_dir), factor=2, normalize=True)
    norm_scale = float(np.linalg.norm(parser.transform[0, :3]))
    trainset = Dataset(parser, split="train")
    valset = Dataset(parser, split="val")

    ckpt = torch.load(str(ckpts[-1]), map_location="cuda", weights_only=False)
    splats = ckpt["splats"]
    means = splats["means"].cuda().float()
    quats = splats["quats"].cuda().float()
    scales_log = splats["scales"].cuda().float()
    opacities_logit = splats["opacities"].cuda().float()
    sh0 = splats["sh0"].cuda().float()
    shN = splats["shN"].cuda().float()
    sh_degree = int(round(math.sqrt(sh0.shape[1] + shN.shape[1]) - 1))

    val_metrics = _eval_split_metrics(
        valset, means, quats, scales_log, opacities_logit, sh0, shN, sh_degree
    )
    train_c2ws, train_imgs = _collect_all_train_refs(parser, trainset, None)
    gt_payload = json.loads((data_dir / "gt_poses.json").read_text(encoding="utf-8"))
    gt_names = [Path(f["name"]).name for f in gt_payload["frames"]]
    records = _get_cam_front_keyframe_records(parser, trainset, None, gt_names)
    sel_indices = [0, len(records) // 2, max(len(records) - 1, 0)]
    mid_rec = records[sel_indices[1]]

    sharp_raw, sharp_fix = [], []
    raw_mid_tiles, fix_mid_tiles = [], []
    for sh_m in shifts:
        c2w_s = build_lateral_shift_c2w(mid_rec["c2w"], sh_m, norm_scale)
        w2c_s = np.linalg.inv(c2w_s)
        raw_np = _render_rgb_u8(
            means, quats, scales_log, opacities_logit, sh0, shN,
            w2c_s, mid_rec["K"], mid_rec["W"], mid_rec["H"], sh_degree
        )
        ridx = select_nearest_reference_idx(c2w_s, train_c2ws)
        fix_np = _run_difix_single(pipe, raw_np, train_imgs[ridx])
        if abs(sh_m) > 0.1:
            sharp_raw.append(compute_image_sharpness_laplacian(raw_np))
            sharp_fix.append(compute_image_sharpness_laplacian(fix_np))
        raw_mid_tiles.append(_annotate_tile(raw_np, f"f={mid_rec['fi']}[{mid_rec['split_tag']}] {sh_m:+.1f}m"))
        fix_mid_tiles.append(_annotate_tile(fix_np, f"Difix {sh_m:+.1f}m"))

    raw_row = _make_labeled_row(
        raw_mid_tiles,
        f"Track A | GT+LiDAR 1-Cam 15k Raw (val PSNR={val_metrics['psnr']} LPIPS={val_metrics['lpips']})",
    )
    fix_row = _make_labeled_row(
        fix_mid_tiles,
        "Track A | GT+LiDAR 1-Cam 15k + 1-Step Difix3D+ Post-Fix",
    )
    _save_compact_jpeg(_stack_rows([raw_row, fix_row]), out_dir / "compare.jpg")
    _sync_dir(out_dir, drive_exp / "exp_a_gt_1cam_difix_postfix")
    os.sync()

    res = {
        "exp_name": exp_name,
        "ckpt": ckpts[-1].name,
        "num_gs": int(means.shape[0]),
        "val_metrics": val_metrics,
        "off_traj_laplacian_raw": round(float(np.mean(sharp_raw)), 2),
        "off_traj_laplacian_postfix": round(float(np.mean(sharp_fix)), 2),
        "raw_mid_row": raw_row,
        "fix_mid_row": fix_row,
    }
    print(f"[TRACK-A 1CAM] { {k: v for k, v in res.items() if not k.endswith('_row')} }", flush=True)
    return res


def _run_difix_distillation(
    gsplat_dir: Path,
    pipe: Any,
    work_prep: Path,
    work_exp: Path,
    drive_exp: Path,
    exp_name: str,
    out_name: str,
    data_subdir: str,
    pose_metrics_path: Optional[Path] = None,
    apply_pose_opt: bool = False,
    cam_filter: Optional[str] = "CAM_FRONT",
    wave1_steps: int = 400,
    wave2_steps: int = 400,
    shifts_eval: Sequence[float] = (-1.5, 0.0, 1.5, 3.0),
    force: bool = False,
) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from torchmetrics.image import StructuralSimilarityIndexMeasure

    examples_dir = str(gsplat_dir / "examples")
    if examples_dir not in sys.path:
        sys.path.insert(0, examples_dir)
    from datasets.colmap import Dataset, Parser

    t_all0 = time.time()
    ckpts = _sorted_ckpts(work_exp / exp_name / "ckpts")
    if not ckpts:
        raise FileNotFoundError(f"No ckpt found for {exp_name}")
    src_ckpt_path = ckpts[-1]

    data_dir = work_prep / data_subdir
    _ensure_downscaled_images(data_dir, factor=2)
    parser = Parser(data_dir=str(data_dir), factor=2, normalize=True)
    norm_scale = float(np.linalg.norm(parser.transform[0, :3]))
    scene_scale = float(parser.scene_scale) if hasattr(parser, "scene_scale") else 1.0

    if pose_metrics_path is not None and pose_metrics_path.is_file():
        pm = json.loads(pose_metrics_path.read_text(encoding="utf-8"))
        sim3_scale = float(pm["sim3_scale"])
        metric_to_norm = norm_scale / max(sim3_scale, 1e-8)
    else:
        sim3_scale = 1.0
        metric_to_norm = norm_scale

    trainset = Dataset(parser, split="train")
    valset = Dataset(parser, split="val")

    ckpt = torch.load(str(src_ckpt_path), map_location="cuda", weights_only=False)
    splats = ckpt["splats"]
    means_orig = splats["means"].cuda().float().detach()
    quats_orig = splats["quats"].cuda().float().detach()
    scales_orig = splats["scales"].cuda().float().detach()
    opac_orig = splats["opacities"].cuda().float().detach()
    sh0_orig = splats["sh0"].cuda().float().detach()
    shN_orig = splats["shN"].cuda().float().detach()
    sh_degree = int(round(math.sqrt(sh0_orig.shape[1] + shN_orig.shape[1]) - 1))

    pose_adjust = _load_pose_adjust_module(ckpt, gsplat_dir) if apply_pose_opt else None

    print(
        f"\n========== Progressive Difix3D+ Distillation: {out_name} ==========\n"
        f"  src={exp_name}/{src_ckpt_path.name} | num_gs={means_orig.shape[0]:,} | "
        f"sh_deg={sh_degree} | pose_adjust={'ON' if pose_adjust else 'OFF'} | "
        f"metric_to_norm={metric_to_norm:.5f} | train={len(trainset)} val={len(valset)}",
        flush=True,
    )

    # Pre-distillation train & val metrics
    pre_train = _eval_split_metrics(
        trainset, means_orig, quats_orig, scales_orig, opac_orig, sh0_orig, shN_orig, sh_degree,
        pose_adjust=pose_adjust, is_train=True
    )
    pre_val = _eval_split_metrics(
        valset, means_orig, quats_orig, scales_orig, opac_orig, sh0_orig, shN_orig, sh_degree
    )
    print(f"  [PRE-TRAIN] {pre_train}", flush=True)
    print(f"  [PRE-VAL]   {pre_val}", flush=True)

    # Collect ALL clean training references (on CPU to save VRAM)
    train_c2ws, train_imgs_u8 = _collect_all_train_refs(parser, trainset, pose_adjust)
    train_Ks = [trainset[i]["K"].cpu().numpy().astype(np.float64) for i in range(len(trainset))]
    train_HWs = [(int(im.shape[0]), int(im.shape[1])) for im in train_imgs_u8]

    # Select CAM_FRONT training poses for pseudo-GT generation
    cam_front_train_indices = [
        embed_i
        for embed_i, pidx in enumerate(trainset.indices)
        if _is_cam_match(parser.image_names[int(pidx)], cam_filter)
    ]
    if not cam_front_train_indices:
        cam_front_train_indices = list(range(len(trainset)))

    def _evenly_pick(seq: List[int], k: int) -> List[int]:
        if len(seq) <= k:
            return list(seq)
        idxs = np.linspace(0, len(seq) - 1, k).round().astype(int)
        return [seq[int(j)] for j in idxs]

    # Keep frozen copy of raw_before renders for comparison
    gt_payload = json.loads(resolve_gt_poses_path(data_dir, work_prep).read_text(encoding="utf-8"))
    gt_names_front = [
        Path(f["name"]).name
        for f in gt_payload["frames"]
        if _is_cam_match(Path(f["name"]).name, cam_filter)
    ]
    eval_records = _get_cam_front_keyframe_records(parser, trainset, pose_adjust, gt_names_front)
    eval_sel = [0, len(eval_records) // 2, max(len(eval_records) - 1, 0)]
    eval_mid = eval_records[eval_sel[1]]

    # Reuse completed distillation from Drive if available (renders 4 mid rows in ~8s)
    out_dir = work_exp / out_name
    drive_out_dir = drive_exp / out_name
    cached_metrics_p = drive_out_dir / "difix_metrics.json"
    cached_ckpt_p = drive_out_dir / "ckpts" / "ckpt_difix_distilled.pt"
    if not force and cached_metrics_p.is_file() and cached_ckpt_p.is_file():
        print(f"\n[SKIP] {out_name} already completed on Drive; loading cache & rendering mid rows.", flush=True)
        if not (out_dir / "ckpts" / "ckpt_difix_distilled.pt").is_file():
            _sync_dir(drive_out_dir, out_dir)
        metrics_out = json.loads((out_dir / "difix_metrics.json").read_text(encoding="utf-8"))
        d_ckpt = torch.load(str(out_dir / "ckpts" / "ckpt_difix_distilled.pt"), map_location="cuda", weights_only=False)
        d_sp = d_ckpt["splats"]
        dm = d_sp["means"].cuda().float().detach()
        dq = d_sp["quats"].cuda().float().detach()
        ds = d_sp["scales"].cuda().float().detach()
        do = d_sp["opacities"].cuda().float().detach()
        dsh0 = d_sp["sh0"].cuda().float().detach()
        dshN = d_sp["shN"].cuda().float().detach()
        pv = metrics_out.get("pre_val", {})
        qv = metrics_out.get("post_val", {})

        pipe.to("cuda")
        t_rb, t_fb, t_rd, t_fd = [], [], [], []
        for sh_m in shifts_eval:
            c2w_s = build_lateral_shift_c2w(eval_mid["c2w"], sh_m, metric_to_norm)
            w2c_s = np.linalg.inv(c2w_s)
            ridx = select_nearest_reference_idx(c2w_s, train_c2ws)
            raw_b = _render_rgb_u8(
                means_orig, quats_orig, scales_orig, opac_orig, sh0_orig, shN_orig,
                w2c_s, eval_mid["K"], eval_mid["W"], eval_mid["H"], sh_degree
            )
            fix_b = _run_difix_single(pipe, raw_b, train_imgs_u8[ridx])
            raw_d = _render_rgb_u8(
                dm, dq, ds, do, dsh0, dshN,
                w2c_s, eval_mid["K"], eval_mid["W"], eval_mid["H"], sh_degree
            )
            fix_d = _run_difix_single(pipe, raw_d, train_imgs_u8[ridx])
            t_rb.append(_annotate_tile(raw_b, f"Raw f={eval_mid['fi']} {sh_m:+.1f}m"))
            t_fb.append(_annotate_tile(fix_b, f"Fix f={eval_mid['fi']} {sh_m:+.1f}m"))
            t_rd.append(_annotate_tile(raw_d, f"DistRaw f={eval_mid['fi']} {sh_m:+.1f}m"))
            t_fd.append(_annotate_tile(fix_d, f"DistFix f={eval_mid['fi']} {sh_m:+.1f}m"))
        pipe.to("cpu")
        torch.cuda.empty_cache()

        return {
            **metrics_out,
            "rows": {
                "raw_before": _make_labeled_row(
                    t_rb,
                    f"{out_name} | 1) Before Distillation (Raw {pv.get('render_fps')} FPS | val PSNR={pv.get('psnr')} LPIPS={pv.get('lpips')})",
                ),
                "postfix_before": _make_labeled_row(
                    t_fb,
                    f"{out_name} | 2) Before Distillation + 1-Step Difix3D+ Post-Fix",
                ),
                "distilled_raw": _make_labeled_row(
                    t_rd,
                    f"{out_name} | 3) Difix3D+ Distilled (Raw {qv.get('render_fps')} FPS | val PSNR={qv.get('psnr')} LPIPS={qv.get('lpips')})",
                ),
                "distilled_postfix": _make_labeled_row(
                    t_fd,
                    f"{out_name} | 4) Difix3D+ Distilled + 1-Step Difix3D+ Post-Fix",
                ),
            },
        }

    pipe.to("cuda")
    raw_before_cache: Dict[Tuple[int, float], np.ndarray] = {}
    postfix_before_cache: Dict[Tuple[int, float], np.ndarray] = {}
    for rec in [eval_records[i] for i in eval_sel]:
        for sh_m in shifts_eval:
            c2w_s = build_lateral_shift_c2w(rec["c2w"], sh_m, metric_to_norm)
            w2c_s = np.linalg.inv(c2w_s)
            raw_np = _render_rgb_u8(
                means_orig, quats_orig, scales_orig, opac_orig, sh0_orig, shN_orig,
                w2c_s, rec["K"], rec["W"], rec["H"], sh_degree
            )
            ridx = select_nearest_reference_idx(c2w_s, train_c2ws)
            fix_np = _run_difix_single(pipe, raw_np, train_imgs_u8[ridx])
            raw_before_cache[(rec["fi"], sh_m)] = raw_np
            postfix_before_cache[(rec["fi"], sh_m)] = fix_np

    # Create trainable parameters
    means = means_orig.clone().requires_grad_(True)
    quats = quats_orig.clone().requires_grad_(True)
    scales_log = scales_orig.clone().requires_grad_(True)
    opacities_logit = opac_orig.clone().requires_grad_(True)
    sh0 = sh0_orig.clone().requires_grad_(True)
    shN = shN_orig.clone().requires_grad_(True)

    optimizer = torch.optim.Adam(
        [
            {"params": [means], "lr": 4e-5 * max(scene_scale, 0.1)},
            {"params": [sh0], "lr": 1.5e-3},
            {"params": [shN], "lr": 1e-4},
            {"params": [scales_log], "lr": 1e-3},
            {"params": [quats], "lr": 5e-4},
            {"params": [opacities_logit], "lr": 1.5e-2},
        ]
    )
    ssim_loss_mod = StructuralSimilarityIndexMeasure(data_range=1.0).cuda()
    pseudo_gt_bank: List[Dict[str, Any]] = []
    rng = np.random.default_rng(42)

    def _generate_wave(wave_tag: str, pose_count: int, shifts_w: Sequence[float]) -> float:
        pipe.to("cuda")
        t_w0 = time.time()
        chosen = _evenly_pick(cam_front_train_indices, pose_count)
        added = 0
        for eidx in chosen:
            base_c2w = train_c2ws[eidx]
            K = train_Ks[eidx]
            H_i, W_i = train_HWs[eidx]
            for sh_m in shifts_w:
                c2w_s = build_lateral_shift_c2w(base_c2w, sh_m, metric_to_norm)
                w2c_s = np.linalg.inv(c2w_s)
                with torch.no_grad():
                    raw_np = _render_rgb_u8(
                        means, quats, scales_log, opacities_logit, sh0, shN,
                        w2c_s, K, W_i, H_i, sh_degree
                    )
                ridx = select_nearest_reference_idx(c2w_s, train_c2ws)
                fix_np = _run_difix_single(pipe, raw_np, train_imgs_u8[ridx])
                pseudo_gt_bank.append(
                    {
                        "w2c": w2c_s.astype(np.float32),
                        "K": K.astype(np.float32),
                        "H": H_i,
                        "W": W_i,
                        "rgb_u8": fix_np,  # kept on CPU
                    }
                )
                added += 1
        dt = time.time() - t_w0
        print(f"  [{wave_tag}] Generated {added} Difix pseudo-GT views in {dt:.1f}s (bank={len(pseudo_gt_bank)})", flush=True)
        return dt

    def _optimize_wave(wave_tag: str, steps: int, difix_weight: float) -> float:
        pipe.to("cpu")
        torch.cuda.empty_cache()
        t_o0 = time.time()
        loss_hist: List[float] = []
        for step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            # Clean GT anchor view
            gt_idx = int(rng.integers(0, len(train_c2ws)))
            w2c_gt = torch.from_numpy(np.linalg.inv(train_c2ws[gt_idx])).cuda().float().unsqueeze(0)
            K_gt_t = torch.from_numpy(train_Ks[gt_idx]).cuda().float().unsqueeze(0)
            H_g, W_g = train_HWs[gt_idx]
            gt_rgb = torch.from_numpy(train_imgs_u8[gt_idx]).cuda().float() / 255.0
            pred_gt = _render_rgb_tensor(
                means, quats, scales_log, opacities_logit, sh0, shN, w2c_gt, K_gt_t, W_g, H_g, sh_degree
            ).clamp(0.0, 1.0)
            l1_gt = F.l1_loss(pred_gt, gt_rgb)
            ssim_gt = 1.0 - ssim_loss_mod(
                pred_gt.permute(2, 0, 1).unsqueeze(0),
                gt_rgb.permute(2, 0, 1).unsqueeze(0),
            )
            loss_gt = 0.8 * l1_gt + 0.2 * ssim_gt

            # Difix3D+ pseudo-GT shifted view
            pg = pseudo_gt_bank[int(rng.integers(0, len(pseudo_gt_bank)))]
            w2c_d = torch.from_numpy(pg["w2c"]).cuda().float().unsqueeze(0)
            K_d = torch.from_numpy(pg["K"]).cuda().float().unsqueeze(0)
            d_rgb = torch.from_numpy(pg["rgb_u8"]).cuda().float() / 255.0
            pred_d = _render_rgb_tensor(
                means, quats, scales_log, opacities_logit, sh0, shN, w2c_d, K_d, pg["W"], pg["H"], sh_degree
            ).clamp(0.0, 1.0)
            l1_d = F.l1_loss(pred_d, d_rgb)
            ssim_d = 1.0 - ssim_loss_mod(
                pred_d.permute(2, 0, 1).unsqueeze(0),
                d_rgb.permute(2, 0, 1).unsqueeze(0),
            )
            loss_difix = 0.8 * l1_d + 0.2 * ssim_d

            loss = loss_gt + float(difix_weight) * loss_difix
            loss.backward()
            optimizer.step()
            loss_hist.append(float(loss.item()))
            if (step + 1) % 100 == 0 or step == steps - 1:
                print(
                    f"  [{wave_tag}] step {step+1}/{steps} | loss={np.mean(loss_hist[-50:]):.4f} "
                    f"(gt={float(loss_gt.item()):.4f}, difix={float(loss_difix.item()):.4f})",
                    flush=True,
                )
        dt = time.time() - t_o0
        print(f"  [{wave_tag}] Distilled {steps} steps in {dt:.1f}s", flush=True)
        return dt

    t_w1_gen = _generate_wave("WAVE-1", pose_count=10, shifts_w=(-1.0, 1.0))
    t_w1_opt = _optimize_wave("WAVE-1", steps=wave1_steps, difix_weight=0.5)
    t_w2_gen = _generate_wave("WAVE-2", pose_count=8, shifts_w=(-1.5, 1.5, 3.0))
    t_w2_opt = _optimize_wave("WAVE-2", steps=wave2_steps, difix_weight=0.4)

    del ssim_loss_mod, optimizer
    torch.cuda.empty_cache()

    # Post-distillation val metrics
    with torch.no_grad():
        means_f = means.detach()
        quats_f = quats.detach()
        scales_f = scales_log.detach()
        opac_f = opacities_logit.detach()
        sh0_f = sh0.detach()
        shN_f = shN.detach()

    post_train = _eval_split_metrics(
        trainset, means_f, quats_f, scales_f, opac_f, sh0_f, shN_f, sh_degree,
        pose_adjust=pose_adjust, is_train=True
    )
    post_val = _eval_split_metrics(
        valset, means_f, quats_f, scales_f, opac_f, sh0_f, shN_f, sh_degree
    )
    print(f"  [POST-TRAIN] {post_train}", flush=True)
    print(f"  [POST-VAL]   {post_val}", flush=True)

    # Save distilled checkpoint
    out_dir = work_exp / out_name
    ckpt_out_dir = out_dir / "ckpts"
    ckpt_out_dir.mkdir(parents=True, exist_ok=True)
    save_payload: Dict[str, Any] = {
        "splats": {
            "means": means_f.cpu(),
            "quats": quats_f.cpu(),
            "scales": scales_f.cpu(),
            "opacities": opac_f.cpu(),
            "sh0": sh0_f.cpu(),
            "shN": shN_f.cpu(),
        },
        "source_exp": exp_name,
        "source_ckpt": src_ckpt_path.name,
        "difix_wave1_steps": wave1_steps,
        "difix_wave2_steps": wave2_steps,
        "num_pseudo_gt_views": len(pseudo_gt_bank),
    }
    if "pose_adjust" in ckpt:
        save_payload["pose_adjust"] = ckpt["pose_adjust"]
    torch.save(save_payload, str(ckpt_out_dir / "ckpt_difix_distilled.pt"))

    # Render evaluation shift grids (all 4 variants!)
    pipe.to("cuda")
    dist_raw_cache: Dict[Tuple[int, float], np.ndarray] = {}
    dist_fix_cache: Dict[Tuple[int, float], np.ndarray] = {}
    sharp_stats = {"raw_before": [], "postfix_before": [], "distilled_raw": [], "distilled_postfix": []}

    for rec in [eval_records[i] for i in eval_sel]:
        for sh_m in shifts_eval:
            c2w_s = build_lateral_shift_c2w(rec["c2w"], sh_m, metric_to_norm)
            w2c_s = np.linalg.inv(c2w_s)
            d_raw = _render_rgb_u8(
                means_f, quats_f, scales_f, opac_f, sh0_f, shN_f,
                w2c_s, rec["K"], rec["W"], rec["H"], sh_degree
            )
            ridx = select_nearest_reference_idx(c2w_s, train_c2ws)
            d_fix = _run_difix_single(pipe, d_raw, train_imgs_u8[ridx])
            dist_raw_cache[(rec["fi"], sh_m)] = d_raw
            dist_fix_cache[(rec["fi"], sh_m)] = d_fix
            if abs(sh_m) > 0.1:
                sharp_stats["raw_before"].append(compute_image_sharpness_laplacian(raw_before_cache[(rec["fi"], sh_m)]))
                sharp_stats["postfix_before"].append(compute_image_sharpness_laplacian(postfix_before_cache[(rec["fi"], sh_m)]))
                sharp_stats["distilled_raw"].append(compute_image_sharpness_laplacian(d_raw))
                sharp_stats["distilled_postfix"].append(compute_image_sharpness_laplacian(d_fix))

    # Build 4-row comparison for the middle keyframe
    def _row_from_cache(cache: Dict[Tuple[int, float], np.ndarray], tag: str, title: str):
        tiles = [
            _annotate_tile(
                cache[(eval_mid["fi"], sh_m)],
                f"{tag} f={eval_mid['fi']} {sh_m:+.1f}m",
            )
            for sh_m in shifts_eval
        ]
        return _make_labeled_row(tiles, title)

    r_raw_b = _row_from_cache(
        raw_before_cache, "Raw",
        f"{out_name} | 1) Before Distillation (Raw {pre_val['render_fps']} FPS | val PSNR={pre_val['psnr']} LPIPS={pre_val['lpips']})",
    )
    r_fix_b = _row_from_cache(
        postfix_before_cache, "Fix",
        f"{out_name} | 2) Before Distillation + 1-Step Difix3D+ Post-Fix",
    )
    r_raw_d = _row_from_cache(
        dist_raw_cache, "DistRaw",
        f"{out_name} | 3) Difix3D+ Distilled (Raw {post_val['render_fps']} FPS | val PSNR={post_val['psnr']} LPIPS={post_val['lpips']})",
    )
    r_fix_d = _row_from_cache(
        dist_fix_cache, "DistFix",
        f"{out_name} | 4) Difix3D+ Distilled + 1-Step Difix3D+ Post-Fix",
    )

    comp_img = _stack_rows([r_raw_b, r_fix_b, r_raw_d, r_fix_d])
    comp_img.save(out_dir / "lane_shift_difix_compare.png")
    _save_compact_jpeg(comp_img, out_dir / "preview.jpg")

    # Save 3-frame strip of distilled_raw vs raw_before for completeness
    multi_rows = []
    for idx in eval_sel:
        rec = eval_records[idx]
        multi_rows.append(
            _make_labeled_row(
                [_annotate_tile(raw_before_cache[(rec["fi"], s)], f"f={rec['fi']} raw {s:+.1f}m") for s in shifts_eval],
                f"{exp_name} Raw (f={rec['fi']}[{rec['split_tag']}])",
            )
        )
        multi_rows.append(
            _make_labeled_row(
                [_annotate_tile(dist_raw_cache[(rec["fi"], s)], f"f={rec['fi']} dist {s:+.1f}m") for s in shifts_eval],
                f"{out_name} Distilled Raw (f={rec['fi']}[{rec['split_tag']}])",
            )
        )
    _stack_rows(multi_rows).save(out_dir / "multiframe_raw_vs_distilled.png")

    metrics_out = {
        "out_name": out_name,
        "source_exp": exp_name,
        "source_ckpt": src_ckpt_path.name,
        "num_gs": int(means_f.shape[0]),
        "sim3_scale": round(sim3_scale, 4),
        "metric_to_norm": round(metric_to_norm, 6),
        "pose_adjust_applied": pose_adjust is not None,
        "num_pseudo_gt_views": len(pseudo_gt_bank),
        "timings_s": {
            "wave1_difix_gen": round(t_w1_gen, 2),
            "wave1_opt": round(t_w1_opt, 2),
            "wave2_difix_gen": round(t_w2_gen, 2),
            "wave2_opt": round(t_w2_opt, 2),
            "total": round(time.time() - t_all0, 2),
        },
        "pre_train": pre_train,
        "post_train": post_train,
        "pre_val": pre_val,
        "post_val": post_val,
        "off_traj_laplacian_mean": {
            k: round(float(np.mean(v)), 2) for k, v in sharp_stats.items() if v
        },
    }
    (out_dir / "difix_metrics.json").write_text(
        json.dumps(metrics_out, indent=2), encoding="utf-8"
    )
    _sync_dir(out_dir, drive_exp / out_name)
    os.sync()

    # Keep pipe on CPU after exiting so next step controls VRAM explicitly
    pipe.to("cpu")
    torch.cuda.empty_cache()

    return {
        **metrics_out,
        "rows": {
            "raw_before": r_raw_b,
            "postfix_before": r_fix_b,
            "distilled_raw": r_raw_d,
            "distilled_postfix": r_fix_d,
        },
    }


def _render_single_mid_row(
    gsplat_dir: Path,
    work_prep: Path,
    work_exp: Path,
    exp_name: str,
    data_subdir: str,
    title: str,
    pose_metrics_path: Optional[Path] = None,
    apply_pose_opt: bool = False,
    shifts: Sequence[float] = (-1.5, 0.0, 1.5, 3.0),
) -> Optional[Any]:
    import torch

    ckpts = _sorted_ckpts(work_exp / exp_name / "ckpts")
    if not ckpts:
        return None
    examples_dir = str(gsplat_dir / "examples")
    if examples_dir not in sys.path:
        sys.path.insert(0, examples_dir)
    from datasets.colmap import Dataset, Parser

    data_dir = work_prep / data_subdir
    _ensure_downscaled_images(data_dir, factor=2)
    parser = Parser(data_dir=str(data_dir), factor=2, normalize=True)
    norm_scale = float(np.linalg.norm(parser.transform[0, :3]))
    if pose_metrics_path is not None and pose_metrics_path.is_file():
        pm = json.loads(pose_metrics_path.read_text(encoding="utf-8"))
        metric_to_norm = norm_scale / max(float(pm["sim3_scale"]), 1e-8)
    else:
        metric_to_norm = norm_scale

    trainset = Dataset(parser, split="train")
    ckpt = torch.load(str(ckpts[-1]), map_location="cuda", weights_only=False)
    splats = ckpt["splats"]
    means = splats["means"].cuda().float()
    quats = splats["quats"].cuda().float()
    scales_log = splats["scales"].cuda().float()
    opacities_logit = splats["opacities"].cuda().float()
    sh0 = splats["sh0"].cuda().float()
    shN = splats["shN"].cuda().float()
    sh_degree = int(round(math.sqrt(sh0.shape[1] + shN.shape[1]) - 1))
    pose_adjust = _load_pose_adjust_module(ckpt, gsplat_dir) if apply_pose_opt else None

    gt_payload = json.loads(resolve_gt_poses_path(data_dir, work_prep).read_text(encoding="utf-8"))
    gt_names = [Path(f["name"]).name for f in gt_payload["frames"] if _is_cam_match(Path(f["name"]).name, "CAM_FRONT")]
    records = _get_cam_front_keyframe_records(parser, trainset, pose_adjust, gt_names)
    mid_rec = records[len(records) // 2]
    tiles = []
    for sh_m in shifts:
        c2w_s = build_lateral_shift_c2w(mid_rec["c2w"], sh_m, metric_to_norm)
        raw_np = _render_rgb_u8(
            means, quats, scales_log, opacities_logit, sh0, shN,
            np.linalg.inv(c2w_s), mid_rec["K"], mid_rec["W"], mid_rec["H"], sh_degree
        )
        tiles.append(_annotate_tile(raw_np, f"f={mid_rec['fi']} {sh_m:+.1f}m"))
    return _make_labeled_row(tiles, title)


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
                "ssim": round(float(d.get("ssim", 0.0)), 4),
                "lpips": round(float(d.get("lpips", 0.0)), 4),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Main Orchestration
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 3: 3-Cam Track A + Difix3D+ Distillation")
    parser.add_argument("--scene_name", type=str, default="scene-0061")
    parser.add_argument("--drive_lab", type=str, default="/content/drive/MyDrive/3dgs_hybrid_lab")
    parser.add_argument("--work_root", type=str, default="/content/work")
    parser.add_argument("--repos_root", type=str, default="/content/repos")
    parser.add_argument("--skip_3cam", action="store_true")
    parser.add_argument("--distill_steps_wave1", type=int, default=400)
    parser.add_argument("--distill_steps_wave2", type=int, default=400)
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
    t_total0 = time.time()
    try:
        drive_prep, drive_exp, work_prep, work_exp, local_difix, prior_summaries = _stage_all(
            args.scene_name, drive_lab, work_root
        )
        gsplat_dir = _ensure_dependencies(drive_lab, repos_root)

        # Stage 1: Track A 3-Cam Rig Upgrade (graceful fallback to 1-Cam distillation if download fails)
        track_a_3cam_meta: Dict[str, Any] = {"skipped": True}
        has_3cam = False
        if not args.skip_3cam:
            try:
                track_a_3cam_meta = _prepare_and_train_3cam(
                    args.scene_name, gsplat_dir, drive_lab, work_root,
                    drive_prep, work_prep, drive_exp, work_exp, force=args.force
                )
                has_3cam = bool(_sorted_ckpts(work_exp / "exp_a_gt_3cam_10k" / "ckpts"))
            except Exception as exc:
                print(
                    f"[WARN] 3-Cam upgrade skipped due to error: {exc}\n"
                    f"       Falling back to full Difix3D+ distillation on 1-Cam exp_a_gt_15k.",
                    flush=True,
                )
                track_a_3cam_meta = {"skipped": True, "error": str(exc)}

        # Stage 2: Load & smoke-test nvidia/difix_ref
        pipe, difix_info = _load_difix_pipeline(local_difix, repos_root)
        pipe, difix_info = _smoke_test_difix(pipe, difix_info, local_difix, repos_root, work_prep)

        # Stage 4A: Track A 1-Cam 15k + 1-step Difix post-fix
        track_a_1cam_res = _render_postfix_only_1cam(
            gsplat_dir, pipe, work_prep, work_exp, drive_exp
        )

        # Stage 4B: Track A Full Progressive Difix3D+ Distillation (3-Cam if available, else 1-Cam fallback)
        track_a_3cam_difix_res: Optional[Dict[str, Any]] = None
        if has_3cam:
            track_a_3cam_difix_res = _run_difix_distillation(
                gsplat_dir, pipe, work_prep, work_exp, drive_exp,
                exp_name="exp_a_gt_3cam_10k",
                out_name="exp_a_gt_3cam_difix",
                data_subdir="gt_colmap_3cam",
                pose_metrics_path=None,
                apply_pose_opt=False,
                cam_filter="CAM_FRONT",
                wave1_steps=args.distill_steps_wave1,
                wave2_steps=args.distill_steps_wave2,
                force=args.force,
            )
        elif _sorted_ckpts(work_exp / "exp_a_gt_15k" / "ckpts"):
            track_a_3cam_difix_res = _run_difix_distillation(
                gsplat_dir, pipe, work_prep, work_exp, drive_exp,
                exp_name="exp_a_gt_15k",
                out_name="exp_a_gt_1cam_difix",
                data_subdir="gt_colmap",
                pose_metrics_path=None,
                apply_pose_opt=False,
                cam_filter="CAM_FRONT",
                wave1_steps=args.distill_steps_wave1,
                wave2_steps=args.distill_steps_wave2,
                force=args.force,
            )

        # Stage 4C: Track B VGGT-v2 Full Progressive Difix3D+ Distillation (zero GT poses / zero LiDAR)
        track_b_v2_difix_res = _run_difix_distillation(
            gsplat_dir, pipe, work_prep, work_exp, drive_exp,
            exp_name="exp_b_vggt_v2_5k",
            out_name="exp_b_vggt_v2_difix",
            data_subdir="vggt_colmap_v2",
            pose_metrics_path=work_exp / "vggt_v2_pose_eval" / "pose_metrics.json",
            apply_pose_opt=True,
            cam_filter="CAM_FRONT",
            wave1_steps=args.distill_steps_wave1,
            wave2_steps=args.distill_steps_wave2,
            force=args.force,
        )

        # Release Difix before final thumbnail rendering
        del pipe
        import torch
        torch.cuda.empty_cache()

        # Render Round-1 VGGT 2k raw mid row
        r1_row = _render_single_mid_row(
            gsplat_dir, work_prep, work_exp,
            exp_name="exp_b_vggt_hybrid_2k",
            data_subdir="vggt_colmap",
            title="Track B | 1) Round-1 VGGT 2k (Raw Baseline)",
            pose_metrics_path=work_exp / "vggt_pose_eval" / "pose_metrics.json",
            apply_pose_opt=True,
        )

        # Build Grand 8-row comparison JPEG & 4-row Hero JPEG
        grand_rows = []
        if r1_row is not None:
            grand_rows.append(r1_row)
        grand_rows.extend([
            track_b_v2_difix_res["rows"]["raw_before"],
            track_b_v2_difix_res["rows"]["distilled_raw"],
            track_b_v2_difix_res["rows"]["distilled_postfix"],
        ])
        if "raw_mid_row" in track_a_1cam_res:
            grand_rows.append(track_a_1cam_res["raw_mid_row"])
        if track_a_3cam_difix_res is not None:
            grand_rows.extend([
                track_a_3cam_difix_res["rows"]["raw_before"],
                track_a_3cam_difix_res["rows"]["distilled_raw"],
                track_a_3cam_difix_res["rows"]["distilled_postfix"],
            ])

        grand_jpg_local = work_exp / "grand_lane_shift_comparison.jpg"
        grand_jpg_drive = drive_exp / "grand_lane_shift_comparison.jpg"
        _save_compact_jpeg(_stack_rows(grand_rows), grand_jpg_local, max_width=1280, max_bytes=240_000, init_quality=80)
        shutil.copy2(grand_jpg_local, grand_jpg_drive)

        hero_rows = [
            track_b_v2_difix_res["rows"]["raw_before"],
            track_b_v2_difix_res["rows"]["distilled_raw"],
        ]
        if track_a_3cam_difix_res is not None:
            hero_rows.extend([
                track_a_3cam_difix_res["rows"]["raw_before"],
                track_a_3cam_difix_res["rows"]["distilled_raw"],
            ])
        hero_jpg_local = work_exp / "track_a_vs_track_b_hero.jpg"
        hero_jpg_drive = drive_exp / "track_a_vs_track_b_hero.jpg"
        _save_compact_jpeg(_stack_rows(hero_rows), hero_jpg_local, max_width=1280, max_bytes=220_000, init_quality=82)
        shutil.copy2(hero_jpg_local, hero_jpg_drive)

        # Compact BEV trajectory preview if available
        bev_src = work_exp / "vggt_pose_eval" / "bev_trajectory.png"
        if bev_src.is_file():
            from PIL import Image

            with Image.open(bev_src) as bev_im:
                bev_jpg_local = work_exp / "bev_trajectory_preview.jpg"
                _save_compact_jpeg(bev_im, bev_jpg_local, max_width=960, max_bytes=160_000, init_quality=84)
                shutil.copy2(bev_jpg_local, drive_exp / "bev_trajectory_preview.jpg")

        # Save consolidated benchmark JSON
        all_gsplat_stats = (
            _collect_stats(work_exp, "exp_a_gt_15k")
            + _collect_stats(work_exp, "exp_a_gt_3cam_10k")
            + _collect_stats(work_exp, "exp_b_vggt_hybrid_2k")
            + _collect_stats(work_exp, "exp_b_vggt_v2_5k")
        )
        full_bench = {
            "scene_name": args.scene_name,
            "total_phase3_time_s": round(time.time() - t_total0, 2),
            "difix_info": difix_info,
            "prior_summaries": prior_summaries,
            "gsplat_training_stats": all_gsplat_stats,
            "track_a_3cam_train": track_a_3cam_meta,
            "track_a_1cam_postfix": {
                k: v for k, v in track_a_1cam_res.items() if not k.endswith("_row")
            },
            "track_a_3cam_difix": (
                {k: v for k, v in track_a_3cam_difix_res.items() if k != "rows"}
                if track_a_3cam_difix_res is not None
                else None
            ),
            "track_b_vggt_v2_difix": {
                k: v for k, v in track_b_v2_difix_res.items() if k != "rows"
            },
            "artifacts": {
                "grand_comparison_jpg": str(grand_jpg_drive),
                "hero_jpg": str(hero_jpg_drive),
                "grand_bytes": int(grand_jpg_drive.stat().st_size),
                "hero_bytes": int(hero_jpg_drive.stat().st_size),
            },
        }
        bench_local = work_exp / "phase3_full_benchmark.json"
        bench_drive = drive_exp / "phase3_full_benchmark.json"
        bench_local.write_text(json.dumps(full_bench, indent=2), encoding="utf-8")
        shutil.copy2(bench_local, bench_drive)
        os.sync()

        def _brief(d: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
            if not d:
                return None
            keys = ("out_name", "exp_name", "num_gs", "pre_train", "post_train", "pre_val", "post_val", "val_metrics", "off_traj_laplacian_mean", "off_traj_laplacian_raw", "off_traj_laplacian_postfix", "timings_s")
            return {k: d[k] for k in keys if k in d}

        compact_summary = {
            "track_a_1cam_postfix": _brief(full_bench["track_a_1cam_postfix"]),
            "track_a_3cam_difix": _brief(full_bench["track_a_3cam_difix"]),
            "track_b_vggt_v2_difix": _brief(full_bench["track_b_vggt_v2_difix"]),
        }
        print("\n=== COMPACT BENCHMARK SUMMARY ===", flush=True)
        print(json.dumps(compact_summary, indent=2), flush=True)
        print("\n=== PHASE 3 COMPLETE ===", flush=True)
        print(f"Saved: {bench_drive}", flush=True)
        print(f"Saved: {grand_jpg_drive} ({grand_jpg_drive.stat().st_size:,} bytes)", flush=True)
        print(f"Saved: {hero_jpg_drive} ({hero_jpg_drive.stat().st_size:,} bytes)", flush=True)
        print(f"Total time: {time.time() - t_total0:.1f}s", flush=True)
        reason = "phase3_complete"
    except Exception as exc:
        exit_code = 1
        reason = f"error_{type(exc).__name__}"
        tb = traceback.format_exc()
        print(f"\n[ERROR] {tb}", flush=True)
        (log_dir / "phase3_error.log").write_text(tb, encoding="utf-8")
    finally:
        if args.auto_disconnect:
            _flush_and_disconnect(log_dir, drive_exp, reason)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
