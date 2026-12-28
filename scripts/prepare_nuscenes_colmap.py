"""Convert a nuScenes v1.0-mini scene into COLMAP format for gsplat & VGGT.

Key SLAM / SplatAD engineering details:
1. Centers the world coordinate frame at keyframe 0's ego translation to avoid
   float32 precision loss on large UTM/city coordinates.
2. Computes exact camera-to-world and world-to-camera extrinsics:
       T_world_cam = T_world_ego @ T_ego_cam
       T_cam_world = inv(T_world_cam)
3. Accumulates LIDAR_TOP sweeps into the centered world frame, removes ego-car
   returns (< lidar_min_dist) and points inside dynamic 3D actor boxes
   (vehicle.*, human.*, animal) expanded by box_margin so static init is clean.
4. Projects static LiDAR points into keyframe cameras for RGB coloring.
5. Exports gt_poses.json and actor_metadata.json (dimensions, volume, frame
   visibility ratios) for downstream pose evaluation and MCMC budget planning.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Allow importing sibling colmap_io.py when executed as a standalone script.
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from colmap_io import (
    Camera,
    ImagePose,
    rotmat2qvec,
    write_cameras_binary,
    write_images_binary,
    write_points3D_from_arrays,
)

DYNAMIC_CATEGORY_PREFIXES = ("vehicle.", "human.", "animal")


def transform_points(points: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Apply a 4x4 rigid transform T to (N, 3) points."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] == 0:
        return pts
    return (T[:3, :3] @ pts.T).T + T[:3, 3]


def filter_points_in_boxes(
    points: np.ndarray,
    boxes: Sequence[Dict[str, Any]],
    margin: float = 0.3,
) -> np.ndarray:
    """Return boolean mask of points that lie OUTSIDE all 3D boxes.

    Each box dict requires:
        - center: array-like (3,)
        - rot_box_to_world: 3x3 array-like (columns are box axes)
        - size_wlh: (width_y, length_x, height_z) matching nuScenes Box.wlh
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    keep = np.ones((pts.shape[0],), dtype=bool)
    if pts.shape[0] == 0 or not boxes:
        return keep

    for box in boxes:
        if not np.any(keep):
            break
        center = np.asarray(box["center"], dtype=np.float64).reshape(3)
        R_bw = np.asarray(box["rot_box_to_world"], dtype=np.float64).reshape(3, 3)
        w, l, h = [float(x) for x in box["size_wlh"]]
        # nuScenes Box convention: x=length, y=width, z=height
        half = np.array([l * 0.5 + margin, w * 0.5 + margin, h * 0.5 + margin])
        local = (pts[keep] - center) @ R_bw
        inside = np.all(np.abs(local) <= half[None, :], axis=1)
        keep_indices = np.flatnonzero(keep)
        keep[keep_indices[inside]] = False
    return keep


def _make_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64).reshape(3, 3)
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


def _is_dynamic_category(category_name: str) -> bool:
    return category_name.startswith(DYNAMIC_CATEGORY_PREFIXES)


def _link_or_copy(src: Path, dst: Path, force_copy: bool = False) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if force_copy:
        shutil.copy2(src, dst)
        return
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        shutil.copy2(src, dst)


def _colorize_points(
    xyz_world: np.ndarray,
    frame_records: Sequence[Dict[str, Any]],
    image_loader,
) -> np.ndarray:
    """Color 3D world points by projecting into keyframe images."""
    n_pts = xyz_world.shape[0]
    color_sum = np.zeros((n_pts, 3), dtype=np.float64)
    color_cnt = np.zeros((n_pts,), dtype=np.int32)

    for rec in frame_records:
        img = image_loader(rec["src_path"])  # (H, W, 3) uint8
        H, W = img.shape[:2]
        w2c = np.asarray(rec["w2c"], dtype=np.float64)
        K = np.asarray(rec["K"], dtype=np.float64)
        p_cam = transform_points(xyz_world, w2c)
        z = p_cam[:, 2]
        valid = z > 0.5
        if not np.any(valid):
            continue
        p_valid = p_cam[valid]
        u = (K[0, 0] * p_valid[:, 0] / p_valid[:, 2]) + K[0, 2]
        v = (K[1, 1] * p_valid[:, 1] / p_valid[:, 2]) + K[1, 2]
        in_fov = (u >= 0.0) & (u < W - 1) & (v >= 0.0) & (v < H - 1)
        if not np.any(in_fov):
            continue
        valid_idx = np.flatnonzero(valid)[in_fov]
        ui = np.round(u[in_fov]).astype(np.int32)
        vi = np.round(v[in_fov]).astype(np.int32)
        color_sum[valid_idx] += img[vi, ui].astype(np.float64)
        color_cnt[valid_idx] += 1

    rgb = np.full((n_pts, 3), 128, dtype=np.uint8)
    has_color = color_cnt > 0
    rgb[has_color] = np.clip(
        np.round(color_sum[has_color] / color_cnt[has_color, None]), 0, 255
    ).astype(np.uint8)
    return rgb


def convert_nuscenes_scene(args: argparse.Namespace) -> None:
    try:
        from nuscenes.nuscenes import NuScenes
        from nuscenes.utils.data_classes import LidarPointCloud
        from pyquaternion import Quaternion
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "Missing runtime dependency for nuScenes conversion. "
            "Install on Colab with: pip install nuscenes-devkit pillow pyquaternion"
        ) from exc

    dataroot = Path(args.dataroot)
    out_gt_dir = Path(args.out_gt_dir)
    out_images_dir = out_gt_dir / "images"
    out_sparse_dir = out_gt_dir / "sparse" / "0"
    out_images_dir.mkdir(parents=True, exist_ok=True)
    out_sparse_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading nuScenes {args.version} from {dataroot} ...")
    nusc = NuScenes(version=args.version, dataroot=str(dataroot), verbose=False)

    scene = next((s for s in nusc.scene if s["name"] == args.scene_name), None)
    if scene is None:
        avail = [s["name"] for s in nusc.scene]
        raise ValueError(
            f"Scene '{args.scene_name}' not found in {args.version}. Available: {avail}"
        )

    # Walk keyframe sample tokens.
    sample_tokens: List[str] = []
    cur_token = scene["first_sample_token"]
    while cur_token and len(sample_tokens) < args.max_frames:
        sample_tokens.append(cur_token)
        sample = nusc.get("sample", cur_token)
        cur_token = sample["next"]

    if not sample_tokens:
        raise RuntimeError(f"No samples found in scene {args.scene_name}")

    # Center world coordinate frame at keyframe 0's ego translation.
    first_sample = nusc.get("sample", sample_tokens[0])
    first_lidar_sd = nusc.get("sample_data", first_sample["data"]["LIDAR_TOP"])
    first_ego = nusc.get("ego_pose", first_lidar_sd["ego_pose_token"])
    origin = np.asarray(first_ego["translation"], dtype=np.float64)
    print(
        f"[INFO] Scene={args.scene_name}, keyframes={len(sample_tokens)}, "
        f"cameras={args.cameras}, origin={origin.round(2).tolist()}"
    )

    colmap_cameras: Dict[int, Camera] = {}
    cam_name_to_id: Dict[str, int] = {}
    colmap_images: Dict[int, ImagePose] = {}
    frame_records: List[Dict[str, Any]] = []
    actor_map: Dict[str, Dict[str, Any]] = {}
    static_lidar_chunks: List[np.ndarray] = []

    image_id_counter = 1
    rng = np.random.default_rng(args.seed)

    for frame_idx, sample_token in enumerate(sample_tokens):
        sample = nusc.get("sample", sample_token)
        lidar_sd_token = sample["data"]["LIDAR_TOP"]
        lidar_sd = nusc.get("sample_data", lidar_sd_token)
        lidar_cs = nusc.get("calibrated_sensor", lidar_sd["calibrated_sensor_token"])
        lidar_ego = nusc.get("ego_pose", lidar_sd["ego_pose_token"])

        T_ego_lidar = _make_T(
            Quaternion(lidar_cs["rotation"]).rotation_matrix,
            lidar_cs["translation"],
        )
        T_world_ego_lidar = _make_T(
            Quaternion(lidar_ego["rotation"]).rotation_matrix,
            np.asarray(lidar_ego["translation"], dtype=np.float64) - origin,
        )
        T_world_lidar = T_world_ego_lidar @ T_ego_lidar

        # Collect dynamic 3D actor annotations in centered world frame.
        dynamic_boxes_for_filter: List[Dict[str, Any]] = []
        frame_actors_seen: Dict[str, Dict[str, Any]] = {}
        for ann_token in sample["anns"]:
            ann = nusc.get("sample_annotation", ann_token)
            cat = ann["category_name"]
            if not _is_dynamic_category(cat):
                continue
            center = np.asarray(ann["translation"], dtype=np.float64) - origin
            q_bw = Quaternion(ann["rotation"])
            R_bw = q_bw.rotation_matrix
            size_wlh = [float(x) for x in ann["size"]]  # nuScenes: (w, l, h)
            box_entry = {
                "center": center,
                "rot_box_to_world": R_bw,
                "size_wlh": size_wlh,
            }
            dynamic_boxes_for_filter.append(box_entry)
            inst_token = ann["instance_token"]
            vol = float(size_wlh[0] * size_wlh[1] * size_wlh[2])
            if inst_token not in actor_map:
                actor_map[inst_token] = {
                    "instance_token": inst_token,
                    "category": cat,
                    "size_wlh": size_wlh,
                    "volume": vol,
                    "visible_keyframes": 0,
                    "total_keyframes": len(sample_tokens),
                    "visibility_ratio": 0.0,
                    "frames": [],
                }
            frame_actors_seen[inst_token] = {
                "frame_idx": frame_idx,
                "timestamp": int(sample["timestamp"]),
                "center": center.tolist(),
                "rotation_quat_wxyz": [float(q_bw.w), float(q_bw.x), float(q_bw.y), float(q_bw.z)],
                "size_wlh": size_wlh,
                "num_visible_cams": 0,
            }

        # Load & filter LIDAR_TOP sweep for this keyframe.
        lidar_path = dataroot / lidar_sd["filename"]
        pc = LidarPointCloud.from_file(str(lidar_path))
        pts_lidar = pc.points[:3, :].T.astype(np.float64)
        dists = np.linalg.norm(pts_lidar, axis=1)
        pts_lidar = pts_lidar[dists >= args.lidar_min_dist]
        pts_world = transform_points(pts_lidar, T_world_lidar)
        static_mask = filter_points_in_boxes(
            pts_world, dynamic_boxes_for_filter, margin=args.box_margin
        )
        static_lidar_chunks.append(pts_world[static_mask])

        # Process selected cameras for this keyframe.
        for cam_name in args.cameras:
            if cam_name not in sample["data"]:
                raise ValueError(
                    f"Camera '{cam_name}' not found in sample data. "
                    f"Available: {list(sample['data'].keys())}"
                )
            cam_sd = nusc.get("sample_data", sample["data"][cam_name])
            cam_cs = nusc.get("calibrated_sensor", cam_sd["calibrated_sensor_token"])
            cam_ego = nusc.get("ego_pose", cam_sd["ego_pose_token"])

            T_ego_cam = _make_T(
                Quaternion(cam_cs["rotation"]).rotation_matrix,
                cam_cs["translation"],
            )
            T_world_ego_cam = _make_T(
                Quaternion(cam_ego["rotation"]).rotation_matrix,
                np.asarray(cam_ego["translation"], dtype=np.float64) - origin,
            )
            T_world_cam = T_world_ego_cam @ T_ego_cam
            T_cam_world = np.linalg.inv(T_world_cam)

            K = np.asarray(cam_cs["camera_intrinsic"], dtype=np.float64)
            width = int(cam_sd["width"])
            height = int(cam_sd["height"])

            if cam_name not in cam_name_to_id:
                cam_id = len(cam_name_to_id) + 1
                cam_name_to_id[cam_name] = cam_id
                colmap_cameras[cam_id] = Camera(
                    id=cam_id,
                    model="PINHOLE",
                    width=width,
                    height=height,
                    params=np.array([K[0, 0], K[1, 1], K[0, 2], K[1, 2]], dtype=np.float64),
                )
            cam_id = cam_name_to_id[cam_name]

            src_img_path = dataroot / cam_sd["filename"]
            dst_name = f"{frame_idx:04d}_{cam_name}{src_img_path.suffix}"
            dst_img_path = out_images_dir / dst_name
            _link_or_copy(src_img_path, dst_img_path, force_copy=args.copy_images)

            if args.out_vggt_dir:
                vggt_img_path = Path(args.out_vggt_dir) / "images" / dst_name
                _link_or_copy(src_img_path, vggt_img_path, force_copy=args.copy_images)

            qvec = rotmat2qvec(T_cam_world[:3, :3])
            tvec = T_cam_world[:3, 3]
            colmap_images[image_id_counter] = ImagePose(
                id=image_id_counter,
                qvec=qvec,
                tvec=tvec,
                camera_id=cam_id,
                name=dst_name,
            )
            frame_records.append(
                {
                    "image_id": image_id_counter,
                    "name": dst_name,
                    "src_path": str(src_img_path),
                    "camera": cam_name,
                    "frame_idx": frame_idx,
                    "timestamp": int(cam_sd["timestamp"]),
                    "c2w": T_world_cam.tolist(),
                    "w2c": T_cam_world.tolist(),
                    "K": K.tolist(),
                    "width": width,
                    "height": height,
                }
            )
            image_id_counter += 1

            # Check approximate actor center visibility inside this camera frustum.
            for inst_token, f_actor in frame_actors_seen.items():
                p_c = transform_points(np.asarray(f_actor["center"]), T_cam_world)[0]
                if p_c[2] <= 0.5:
                    continue
                u = K[0, 0] * p_c[0] / p_c[2] + K[0, 2]
                v = K[1, 1] * p_c[1] / p_c[2] + K[1, 2]
                if 0.0 <= u < width and 0.0 <= v < height:
                    f_actor["num_visible_cams"] += 1

        # Record actors that appeared in at least one selected camera view.
        for inst_token, f_actor in frame_actors_seen.items():
            if f_actor["num_visible_cams"] > 0:
                actor_map[inst_token]["frames"].append(f_actor)
                actor_map[inst_token]["visible_keyframes"] += 1

    # Merge, subsample, and color static LiDAR points.
    all_static_pts = np.concatenate(static_lidar_chunks, axis=0)
    print(f"[INFO] Accumulated static LiDAR points (before subsample): {all_static_pts.shape[0]}")
    if all_static_pts.shape[0] > args.max_lidar_points:
        choice = rng.choice(all_static_pts.shape[0], size=args.max_lidar_points, replace=False)
        all_static_pts = all_static_pts[choice]
    print(f"[INFO] Subsampled static LiDAR points: {all_static_pts.shape[0]}")

    def _load_rgb(path_str: str) -> np.ndarray:
        return np.asarray(Image.open(path_str).convert("RGB"), dtype=np.uint8)

    pts_rgb = _colorize_points(all_static_pts, frame_records, _load_rgb)

    # Write COLMAP binary files.
    write_cameras_binary(colmap_cameras, out_sparse_dir / "cameras.bin")
    write_images_binary(colmap_images, out_sparse_dir / "images.bin")
    write_points3D_from_arrays(all_static_pts, pts_rgb, out_sparse_dir / "points3D.bin")

    # Save gt_poses.json (drop internal src_path field).
    clean_frames = [{k: v for k, v in rec.items() if k != "src_path"} for rec in frame_records]
    gt_poses_payload = {
        "scene_name": args.scene_name,
        "version": args.version,
        "origin_world": origin.tolist(),
        "cameras": {
            cam_name: {
                "camera_id": cam_id,
                "model": colmap_cameras[cam_id].model,
                "width": colmap_cameras[cam_id].width,
                "height": colmap_cameras[cam_id].height,
                "params": colmap_cameras[cam_id].params.tolist(),
            }
            for cam_name, cam_id in cam_name_to_id.items()
        },
        "frames": clean_frames,
    }
    (out_gt_dir / "gt_poses.json").write_text(
        json.dumps(gt_poses_payload, indent=2), encoding="utf-8"
    )

    # Keep only actors visible in at least 1 selected camera frame.
    visible_actors = []
    for actor in actor_map.values():
        if actor["visible_keyframes"] == 0:
            continue
        actor["visibility_ratio"] = actor["visible_keyframes"] / float(
            max(actor["total_keyframes"], 1)
        )
        visible_actors.append(actor)
    visible_actors.sort(key=lambda a: (a["visible_keyframes"], a["volume"]), reverse=True)

    actor_metadata_payload = {
        "scene_name": args.scene_name,
        "total_keyframes": len(sample_tokens),
        "total_images": len(frame_records),
        "cameras": list(args.cameras),
        "num_visible_actors": len(visible_actors),
        "actors": visible_actors,
    }
    (out_gt_dir / "actor_metadata.json").write_text(
        json.dumps(actor_metadata_payload, indent=2), encoding="utf-8"
    )

    print(f"[DONE] Wrote COLMAP GT dataset to: {out_gt_dir}")
    print(f"       images: {len(colmap_images)}, cameras: {len(colmap_cameras)}, points3D: {all_static_pts.shape[0]}")
    print(f"       visible dynamic actors: {len(visible_actors)}")
    if args.out_vggt_dir:
        print(f"       VGGT image dir ready at: {Path(args.out_vggt_dir) / 'images'}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert a nuScenes mini scene to COLMAP format for gsplat & VGGT."
    )
    parser.add_argument("--dataroot", type=str, required=True, help="nuScenes root directory")
    parser.add_argument("--version", type=str, default="v1.0-mini", help="nuScenes version")
    parser.add_argument("--scene_name", type=str, default="scene-0061", help="Scene name")
    parser.add_argument(
        "--cameras",
        nargs="+",
        default=["CAM_FRONT"],
        help="Camera names, e.g. CAM_FRONT CAM_FRONT_LEFT CAM_FRONT_RIGHT",
    )
    parser.add_argument(
        "--max_frames",
        type=int,
        default=20,
        help="Maximum number of keyframes (total images = max_frames * len(cameras))",
    )
    parser.add_argument(
        "--out_gt_dir",
        type=str,
        required=True,
        help="Output dir for COLMAP GT dataset, gt_poses.json, and actor_metadata.json",
    )
    parser.add_argument(
        "--out_vggt_dir",
        type=str,
        default=None,
        help="Optional output dir containing images/ for facebookresearch/vggt/demo_colmap.py",
    )
    parser.add_argument(
        "--max_lidar_points",
        type=int,
        default=80000,
        help="Max number of static LiDAR points written to points3D.bin",
    )
    parser.add_argument(
        "--lidar_min_dist",
        type=float,
        default=2.5,
        help="Drop ego-vehicle LiDAR returns closer than this distance (meters)",
    )
    parser.add_argument(
        "--box_margin",
        type=float,
        default=0.3,
        help="Padding margin (meters) added to dynamic actor boxes when filtering LiDAR",
    )
    parser.add_argument(
        "--copy_images",
        action="store_true",
        help="Copy image files instead of creating symlinks (safer on Google Drive)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for subsampling")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    convert_nuscenes_scene(args)


if __name__ == "__main__":
    main()
