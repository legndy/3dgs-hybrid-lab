"""Local unit tests for SLAM x 3DGS Hybrid pipeline core utilities.

Runs purely on CPU with standard library + numpy (no GPU, torch, gsplat, or
nuScenes dataset required).
"""

from __future__ import annotations

import ast
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from colmap_io import (
    Camera,
    ImagePose,
    Point3D,
    load_colmap_poses,
    qvec2rotmat,
    read_cameras_binary,
    read_images_binary,
    read_points3D_binary,
    rotmat2qvec,
    write_cameras_binary,
    write_images_binary,
    write_points3D_binary,
    write_points3D_from_arrays,
)
from eval_pose_and_lateral_shift import (
    compute_mcmc_budget,
    compute_pose_metrics,
    umeyama_sim3,
)
from prepare_nuscenes_colmap import filter_points_in_boxes
from run_phase2_round2_vggt_fix import (
    compute_unpadded_mask_and_scaled_K,
    median_3nn_distance,
    voxel_downsample_points,
)
from run_phase3_difix3d_colab import (
    _is_cam_match,
    build_lateral_shift_c2w,
    compute_image_sharpness_laplacian,
    pad_to_multiple,
    resolve_gt_poses_path,
    select_nearest_reference_idx,
    unpad_from_multiple,
)


def _random_rotation_matrix(rng: np.random.Generator) -> np.ndarray:
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1.0
    return Q


class TestColmapIO(unittest.TestCase):
    def test_quaternion_rotation_roundtrip(self) -> None:
        rng = np.random.default_rng(123)
        for _ in range(20):
            R = _random_rotation_matrix(rng)
            q = rotmat2qvec(R)
            self.assertAlmostEqual(float(np.linalg.norm(q)), 1.0, places=10)
            self.assertGreaterEqual(q[0], 0.0)
            R_rec = qvec2rotmat(q)
            np.testing.assert_allclose(R_rec, R, atol=1e-10)

    def test_binary_roundtrip(self) -> None:
        rng = np.random.default_rng(7)
        R_wc = _random_rotation_matrix(rng)
        qvec = rotmat2qvec(R_wc)
        tvec = np.array([1.25, -2.5, 4.75], dtype=np.float64)

        cameras = {
            1: Camera(id=1, model="PINHOLE", width=1600, height=900, params=[1266.4, 1266.4, 816.2, 491.5]),
            2: Camera(id=2, model="SIMPLE_PINHOLE", width=800, height=600, params=[500.0, 400.0, 300.0]),
        }
        images = {
            1: ImagePose(
                id=1,
                qvec=qvec,
                tvec=tvec,
                camera_id=1,
                name="0000_CAM_FRONT.jpg",
                xys=np.array([[10.5, 20.5], [30.0, 40.0]]),
                point3D_ids=np.array([1, -1], dtype=np.int64),
            ),
            2: ImagePose(
                id=2,
                qvec=np.array([1.0, 0.0, 0.0, 0.0]),
                tvec=np.array([0.0, 0.0, 0.0]),
                camera_id=2,
                name="0001_CAM_FRONT.jpg",
            ),
        }
        points3D = {
            1: Point3D(
                id=1,
                xyz=np.array([3.0, 4.0, 5.0]),
                rgb=np.array([255, 128, 0], dtype=np.uint8),
                error=0.25,
                image_ids=np.array([1], dtype=np.int32),
                point2D_idxs=np.array([0], dtype=np.int32),
            )
        }

        with tempfile.TemporaryDirectory() as tmp:
            sparse_dir = Path(tmp) / "sparse" / "0"
            write_cameras_binary(cameras, sparse_dir / "cameras.bin")
            write_images_binary(images, sparse_dir / "images.bin")
            write_points3D_binary(points3D, sparse_dir / "points3D.bin")

            cams_r = read_cameras_binary(sparse_dir / "cameras.bin")
            imgs_r = read_images_binary(sparse_dir / "images.bin")
            pts_r = read_points3D_binary(sparse_dir / "points3D.bin")

            self.assertEqual(set(cams_r.keys()), {1, 2})
            self.assertEqual(cams_r[1].model, "PINHOLE")
            np.testing.assert_allclose(cams_r[1].params, cameras[1].params)

            self.assertEqual(imgs_r[1].name, "0000_CAM_FRONT.jpg")
            np.testing.assert_allclose(imgs_r[1].qvec, qvec, atol=1e-12)
            np.testing.assert_allclose(imgs_r[1].tvec, tvec, atol=1e-12)
            np.testing.assert_allclose(imgs_r[1].xys, images[1].xys)
            np.testing.assert_array_equal(imgs_r[1].point3D_ids, images[1].point3D_ids)

            # Check camera center / w2c / c2w consistency
            np.testing.assert_allclose(
                imgs_r[1].w2c_matrix() @ imgs_r[1].c2w_matrix(), np.eye(4), atol=1e-12
            )

            self.assertEqual(pts_r[1].id, 1)
            np.testing.assert_allclose(pts_r[1].xyz, points3D[1].xyz)
            np.testing.assert_array_equal(pts_r[1].rgb, points3D[1].rgb)
            np.testing.assert_array_equal(pts_r[1].image_ids, points3D[1].image_ids)

            # Auto-resolve via parent directory
            loaded = load_colmap_poses(tmp)
            self.assertIn("0000_CAM_FRONT.jpg", loaded)
            self.assertIn("0001_CAM_FRONT.jpg", loaded)

            # Vectorized points3D writer round-trip
            arr_xyz = rng.normal(size=(15, 3))
            arr_rgb = rng.integers(0, 256, size=(15, 3), dtype=np.uint8)
            arr_path = sparse_dir / "points3D_arr.bin"
            write_points3D_from_arrays(arr_xyz, arr_rgb, arr_path)
            pts_arr = read_points3D_binary(arr_path)
            self.assertEqual(len(pts_arr), 15)
            np.testing.assert_allclose(pts_arr[1].xyz, arr_xyz[0])
            np.testing.assert_array_equal(pts_arr[1].rgb, arr_rgb[0])


class TestLidarBoxFilter(unittest.TestCase):
    def test_filter_points_in_boxes(self) -> None:
        pts = np.array(
            [
                [10.0, 0.0, 0.0],   # inside box
                [12.1, 0.0, 0.0],   # inside margin (length=4 -> half=2.0, margin=0.3 -> 2.3)
                [12.5, 0.0, 0.0],   # outside margin
                [0.0, 5.0, 0.0],    # far outside
            ]
        )
        boxes = [
            {
                "center": np.array([10.0, 0.0, 0.0]),
                "rot_box_to_world": np.eye(3),
                "size_wlh": [2.0, 4.0, 1.5],
            }
        ]
        keep = filter_points_in_boxes(pts, boxes, margin=0.3)
        np.testing.assert_array_equal(keep, np.array([False, False, True, True]))


class TestUmeyamaAndPoseMetrics(unittest.TestCase):
    def test_umeyama_exact_recovery(self) -> None:
        rng = np.random.default_rng(99)
        src = rng.uniform(-10.0, 10.0, size=(25, 3))
        true_scale = 2.75
        true_R = _random_rotation_matrix(rng)
        true_t = np.array([3.5, -4.2, 1.8])
        dst = true_scale * (true_R @ src.T).T + true_t

        scale, R, t = umeyama_sim3(src, dst, estimate_scale=True)
        self.assertAlmostEqual(scale, true_scale, places=9)
        np.testing.assert_allclose(R, true_R, atol=1e-9)
        np.testing.assert_allclose(t, true_t, atol=1e-9)

    def test_compute_pose_metrics_with_noise(self) -> None:
        rng = np.random.default_rng(42)
        gt_c2ws = []
        pred_c2ws = []
        true_scale = 0.4
        true_R = _random_rotation_matrix(rng)
        true_t = np.array([-2.0, 5.0, 1.0])
        noise_sigma = 0.02

        for i in range(20):
            T_gt = np.eye(4)
            T_gt[:3, :3] = np.eye(3)
            T_gt[:3, 3] = np.array([i * 1.5, 0.3 * np.sin(i * 0.4), 0.1 * np.cos(i * 0.2)])
            gt_c2ws.append(T_gt)

            T_p = np.eye(4)
            T_p[:3, :3] = true_R.T @ T_gt[:3, :3]
            noisy_p = T_gt[:3, 3] + rng.normal(scale=noise_sigma, size=3)
            T_p[:3, 3] = (true_R.T @ (noisy_p - true_t)) / true_scale
            pred_c2ws.append(T_p)

        metrics = compute_pose_metrics(gt_c2ws, pred_c2ws, estimate_scale=True)
        self.assertEqual(metrics["num_matched"], 20)
        self.assertAlmostEqual(metrics["sim3_scale"], true_scale, delta=0.05)
        self.assertLess(metrics["ate_rmse_m"], noise_sigma * 3.0)
        self.assertLess(metrics["rpe_rot_rmse_deg"], 1e-6)


class TestMCMCBudget(unittest.TestCase):
    def test_budget_invariants_and_proportionality(self) -> None:
        metadata = {
            "total_keyframes": 20,
            "actors": [
                {"instance_token": "actor_big_long", "category": "vehicle.truck", "volume": 40.0, "visible_keyframes": 16, "visibility_ratio": 0.8},
                {"instance_token": "actor_small_short", "category": "vehicle.car", "volume": 10.0, "visible_keyframes": 4, "visibility_ratio": 0.2},
            ],
        }
        plan = compute_mcmc_budget(
            metadata, total_cap=500_000, actor_ratio_cap=0.35, min_per_actor=2000
        )
        actor_sum = sum(a["cap_max"] for a in plan["actors"])
        self.assertEqual(plan["static_budget"] + actor_sum, 500_000)
        self.assertLessEqual(actor_sum, int(round(500_000 * 0.35)))
        self.assertGreater(plan["actors"][0]["cap_max"], plan["actors"][1]["cap_max"])
        self.assertAlmostEqual(plan["actors"][1]["obs_imbalance_ratio"], 5.0, places=2)
        self.assertGreater(
            plan["actors"][1]["recommended_lr_scale"],
            plan["actors"][0]["recommended_lr_scale"],
        )

    def test_no_actors_gives_all_to_static(self) -> None:
        plan = compute_mcmc_budget({"total_keyframes": 20, "actors": []}, total_cap=100_000)
        self.assertEqual(plan["static_budget"], 100_000)
        self.assertEqual(plan["actor_budget_total"], 0)


class TestColabNotebookStructure(unittest.TestCase):
    def test_notebook_valid_json_and_ast(self) -> None:
        nb_path = PROJECT_ROOT / "notebooks" / "01_hybrid_vggt_vs_gt_gsplat_colab.ipynb"
        self.assertTrue(nb_path.is_file(), f"Missing notebook: {nb_path}")
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertGreater(len(nb.get("cells", [])), 5)

        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        self.assertGreater(len(code_cells), 4)
        for idx, cell in enumerate(code_cells):
            src = "".join(cell["source"])
            # Parse every non-magic Python cell cleanly
            ast.parse(src, filename=f"{nb_path.name}#cell_{idx}")


class TestRound2VGGTFixHelpers(unittest.TestCase):
    def test_unpadded_mask_and_scaled_K_reprojection(self) -> None:
        # Simulate nuScenes 1600x900 padded vertically into 1024x1024:
        # scaled height = 900 * (1024 / 1600) = 576, top/bottom pad = 224 px each
        orig_w, orig_h = 1600.0, 900.0
        img_load_res = 1024
        vggt_res = 518
        orig_coords_row = [0.0, 224.0, 1024.0, 800.0, orig_w, orig_h]
        gt_K = np.array(
            [
                [1266.417, 0.0, 816.267],
                [0.0, 1266.417, 491.507],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

        margin = 2
        mask, K_518 = compute_unpadded_mask_and_scaled_K(
            orig_coords_row, img_load_res, vggt_res, gt_K, margin=margin
        )
        self.assertEqual(mask.shape, (vggt_res, vggt_res))
        self.assertEqual(mask.dtype, np.bool_)

        scale_to_vggt = vggt_res / float(img_load_res)
        u1, v1 = orig_coords_row[0] * scale_to_vggt, orig_coords_row[1] * scale_to_vggt
        u2, v2 = orig_coords_row[2] * scale_to_vggt, orig_coords_row[3] * scale_to_vggt

        # Top/bottom padding strips and left/right margin must be strictly False
        self.assertFalse(np.any(mask[: int(np.floor(v1 + margin)), :]))
        self.assertFalse(np.any(mask[int(np.ceil(v2 - margin)) :, :]))
        self.assertFalse(np.any(mask[:, :margin]))
        self.assertFalse(np.any(mask[:, vggt_res - margin :]))
        # Interior center pixel must be True
        self.assertTrue(mask[vggt_res // 2, vggt_res // 2])

        # Exact ray/reprojection identity: unproject (u_518, v_518) with K_518 at Z
        # and reproject with gt_K must recover (u_orig, v_orig) within 1e-9 px.
        resize_ratio = max(orig_w, orig_h) / float(vggt_res)
        test_orig_pts = np.array(
            [[100.0, 50.0], [800.0, 450.0], [1499.5, 845.25], [816.267, 491.507]]
        )
        depths = np.array([2.5, 10.0, 35.7, 1.2])
        for (u_orig, v_orig), Z in zip(test_orig_pts, depths):
            u_518 = u1 + u_orig / resize_ratio
            v_518 = v1 + v_orig / resize_ratio
            X = (u_518 - K_518[0, 2]) * Z / K_518[0, 0]
            Y = (v_518 - K_518[1, 2]) * Z / K_518[1, 1]
            u_rec = gt_K[0, 0] * X / Z + gt_K[0, 2]
            v_rec = gt_K[1, 1] * Y / Z + gt_K[1, 2]
            self.assertAlmostEqual(float(u_rec), float(u_orig), delta=1e-9)
            self.assertAlmostEqual(float(v_rec), float(v_orig), delta=1e-9)

    def test_voxel_downsample_spreads_clusters_and_caps(self) -> None:
        rng = np.random.default_rng(7)
        # Create dense micro-clusters scattered across a 10x10x10 volume
        centers = rng.uniform(-5.0, 5.0, size=(300, 3))
        jitter = rng.normal(scale=1e-4, size=(300, 12, 3))
        pts = (centers[:, None, :] + jitter).reshape(-1, 3)
        # Inject a NaN point to confirm non-finite filtering
        pts = np.vstack([pts, np.array([[np.nan, 0.0, 0.0], [np.inf, 1.0, 2.0]])])
        rgb = rng.integers(0, 256, size=(pts.shape[0], 3), dtype=np.uint8)

        d_before = median_3nn_distance(pts, sample_size=512, seed=42)
        ds_xyz, ds_rgb, voxel_size = voxel_downsample_points(
            pts, rgb, target_max_points=200, grid_div=60, seed=42
        )
        d_after = median_3nn_distance(ds_xyz, sample_size=512, seed=42)

        self.assertTrue(np.all(np.isfinite(ds_xyz)))
        self.assertGreater(voxel_size, 0.0)
        self.assertLessEqual(ds_xyz.shape[0], 200)
        self.assertEqual(ds_xyz.shape[0], ds_rgb.shape[0])
        self.assertGreater(d_after, d_before * 10.0)

    def test_round2_script_ast_valid(self) -> None:
        script_path = PROJECT_ROOT / "scripts" / "run_phase2_round2_vggt_fix.py"
        self.assertTrue(script_path.is_file(), f"Missing script: {script_path}")
        ast.parse(script_path.read_text(encoding="utf-8"), filename=script_path.name)


class TestPhase3DifixHelpers(unittest.TestCase):
    def test_pad_and_unpad_multiple_exact_800x450(self) -> None:
        rng = np.random.default_rng(11)
        img = rng.integers(0, 256, size=(450, 800, 3), dtype=np.uint8)
        padded, (orig_h, orig_w) = pad_to_multiple(img, mult=16)
        self.assertEqual((orig_h, orig_w), (450, 800))
        self.assertEqual(padded.shape, (464, 800, 3))
        self.assertEqual(padded.shape[0] % 16, 0)
        self.assertEqual(padded.shape[1] % 16, 0)
        restored = unpad_from_multiple(padded, orig_h, orig_w)
        np.testing.assert_array_equal(restored, img)

    def test_select_nearest_reference_idx(self) -> None:
        refs = []
        for x in (0.0, 2.0, 5.0):
            T = np.eye(4, dtype=np.float64)
            T[0, 3] = x
            refs.append(T)
        # Same translation as idx 1, flipped viewing direction
        T_flip = np.eye(4, dtype=np.float64)
        T_flip[0, 3] = 2.0
        T_flip[2, 2] = -1.0
        T_flip[0, 0] = -1.0
        refs.append(T_flip)

        tgt = np.eye(4, dtype=np.float64)
        tgt[0, 3] = 2.1
        self.assertEqual(select_nearest_reference_idx(tgt, np.stack(refs)), 1)

    def test_build_lateral_shift_c2w(self) -> None:
        base = np.eye(4, dtype=np.float64)
        # Rotate 90 deg around Y so local +X points along -Z
        base[:3, :3] = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
        shifted = build_lateral_shift_c2w(base, shift_m=1.5, metric_to_norm=0.2)
        np.testing.assert_allclose(shifted[:3, 3], np.array([0.0, 0.0, -0.3]), atol=1e-12)
        np.testing.assert_allclose(base[:3, 3], np.zeros(3), atol=1e-12)

    def test_laplacian_sharpness_and_cam_match(self) -> None:
        flat = np.full((64, 64, 3), 128, dtype=np.uint8)
        rng = np.random.default_rng(5)
        textured = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
        self.assertAlmostEqual(compute_image_sharpness_laplacian(flat), 0.0, places=9)
        self.assertGreater(compute_image_sharpness_laplacian(textured), 100.0)
        self.assertTrue(_is_cam_match("0000_CAM_FRONT.jpg", "CAM_FRONT"))
        self.assertFalse(_is_cam_match("0000_CAM_FRONT_LEFT.jpg", "CAM_FRONT"))
        self.assertFalse(_is_cam_match("0000_CAM_FRONT_RIGHT.jpg", "CAM_FRONT"))

    def test_phase3_script_ast_valid(self) -> None:
        script_path = PROJECT_ROOT / "scripts" / "run_phase3_difix3d_colab.py"
        self.assertTrue(script_path.is_file(), f"Missing script: {script_path}")
        ast.parse(script_path.read_text(encoding="utf-8"), filename=script_path.name)

    def test_resolve_gt_poses_path_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work_prep = Path(tmp)
            gt_dir = work_prep / "gt_colmap"
            vggt_dir = work_prep / "vggt_colmap_v2"
            gt_dir.mkdir(parents=True)
            vggt_dir.mkdir(parents=True)
            gt_poses = gt_dir / "gt_poses.json"
            gt_poses.write_text('{"frames": []}', encoding="utf-8")

            # vggt_colmap_v2 lacks gt_poses.json -> must fall back to gt_colmap/gt_poses.json
            self.assertEqual(resolve_gt_poses_path(vggt_dir, work_prep), gt_poses)

            # When data_dir has its own gt_poses.json -> prefer direct
            custom_poses = vggt_dir / "gt_poses.json"
            custom_poses.write_text('{"frames": [1]}', encoding="utf-8")
            self.assertEqual(resolve_gt_poses_path(vggt_dir, work_prep), custom_poses)


if __name__ == "__main__":
    unittest.main()
