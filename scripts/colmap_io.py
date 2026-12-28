"""Pure-Python COLMAP binary/text I/O utilities (stdlib struct + numpy).

Supports official COLMAP binary format for cameras.bin, images.bin, and
points3D.bin, plus fallback readers for text format (.txt) and unified pose
loading that auto-detects sparse/0/ vs sparse/.

Convention (COLMAP world-to-camera):
    p_cam = R_wc @ p_world + t_wc
    camera_center_world = -R_wc.T @ t_wc
    qvec = (qw, qx, qy, qz)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import struct
from typing import Dict, List, Optional, Tuple

import numpy as np

CAMERA_MODELS: Dict[str, Tuple[int, int]] = {
    "SIMPLE_PINHOLE": (0, 3),
    "PINHOLE": (1, 4),
    "SIMPLE_RADIAL": (2, 4),
    "RADIAL": (3, 5),
    "OPENCV": (4, 8),
    "OPENCV_FISHEYE": (5, 8),
    "FULL_OPENCV": (6, 12),
    "FOV": (7, 5),
    "SIMPLE_RADIAL_FISHEYE": (8, 4),
    "RADIAL_FISHEYE": (9, 5),
    "THIN_PRISM_FISHEYE": (10, 12),
}

CAMERA_MODEL_IDS: Dict[int, Tuple[str, int]] = {
    model_id: (name, num_params) for name, (model_id, num_params) in CAMERA_MODELS.items()
}


@dataclass
class Camera:
    id: int
    model: str
    width: int
    height: int
    params: np.ndarray  # shape (num_params,), float64

    def __post_init__(self) -> None:
        self.params = np.asarray(self.params, dtype=np.float64).reshape(-1)
        if self.model not in CAMERA_MODELS:
            raise ValueError(f"Unsupported COLMAP camera model: {self.model}")
        expected = CAMERA_MODELS[self.model][1]
        if self.params.size != expected:
            raise ValueError(
                f"Model {self.model} expects {expected} params, got {self.params.size}"
            )


@dataclass
class ImagePose:
    id: int
    qvec: np.ndarray  # (qw, qx, qy, qz), world-to-camera
    tvec: np.ndarray  # (tx, ty, tz), world-to-camera
    camera_id: int
    name: str
    xys: np.ndarray = field(default_factory=lambda: np.empty((0, 2), dtype=np.float64))
    point3D_ids: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.int64))

    def __post_init__(self) -> None:
        self.qvec = np.asarray(self.qvec, dtype=np.float64).reshape(4)
        self.tvec = np.asarray(self.tvec, dtype=np.float64).reshape(3)
        self.xys = np.asarray(self.xys, dtype=np.float64).reshape(-1, 2)
        self.point3D_ids = np.asarray(self.point3D_ids, dtype=np.int64).reshape(-1)

    def w2c_matrix(self) -> np.ndarray:
        """Return 4x4 world-to-camera transformation matrix."""
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = qvec2rotmat(self.qvec)
        T[:3, 3] = self.tvec
        return T

    def c2w_matrix(self) -> np.ndarray:
        """Return 4x4 camera-to-world transformation matrix."""
        R_wc = qvec2rotmat(self.qvec)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R_wc.T
        T[:3, 3] = -R_wc.T @ self.tvec
        return T

    def camera_center(self) -> np.ndarray:
        """Return camera center in world coordinates."""
        R_wc = qvec2rotmat(self.qvec)
        return -R_wc.T @ self.tvec


@dataclass
class Point3D:
    id: int
    xyz: np.ndarray  # shape (3,), float64
    rgb: np.ndarray  # shape (3,), uint8
    error: float = 0.0
    image_ids: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.int32))
    point2D_idxs: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.int32))

    def __post_init__(self) -> None:
        self.xyz = np.asarray(self.xyz, dtype=np.float64).reshape(3)
        self.rgb = np.asarray(self.rgb, dtype=np.uint8).reshape(3)
        self.image_ids = np.asarray(self.image_ids, dtype=np.int32).reshape(-1)
        self.point2D_idxs = np.asarray(self.point2D_idxs, dtype=np.int32).reshape(-1)


def qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    """Convert COLMAP quaternion (qw, qx, qy, qz) to a 3x3 rotation matrix."""
    q = np.asarray(qvec, dtype=np.float64).reshape(4)
    norm = np.linalg.norm(q)
    if norm == 0.0:
        raise ValueError("Zero-norm quaternion cannot be converted to a rotation matrix.")
    qw, qx, qy, qz = q / norm
    return np.array(
        [
            [
                1.0 - 2.0 * (qy * qy + qz * qz),
                2.0 * (qx * qy - qw * qz),
                2.0 * (qx * qz + qw * qy),
            ],
            [
                2.0 * (qx * qy + qw * qz),
                1.0 - 2.0 * (qx * qx + qz * qz),
                2.0 * (qy * qz - qw * qx),
            ],
            [
                2.0 * (qx * qz - qw * qy),
                2.0 * (qy * qz + qw * qx),
                1.0 - 2.0 * (qx * qx + qy * qy),
            ],
        ],
        dtype=np.float64,
    )


def rotmat2qvec(R: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to a unit COLMAP quaternion (qw, qx, qy, qz).

    Uses the symmetric K-matrix eigenvalue method (matches COLMAP's convention).
    """
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    Rxx, Ryx, Rzx, Rxy, Ryy, Rzy, Rxz, Ryz, Rzz = R.flat
    K = (
        np.array(
            [
                [Rxx - Ryy - Rzz, 0.0, 0.0, 0.0],
                [Ryx + Rxy, Ryy - Rxx - Rzz, 0.0, 0.0],
                [Rzx + Rxz, Rzy + Ryz, Rzz - Rxx - Ryy, 0.0],
                [Ryz - Rzy, Rzx - Rxz, Rxy - Ryx, Rxx + Ryy + Rzz],
            ],
            dtype=np.float64,
        )
        / 3.0
    )
    eigvals, eigvecs = np.linalg.eigh(K)
    q_xyzw = eigvecs[:, np.argmax(eigvals)]
    qvec = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)
    qvec /= np.linalg.norm(qvec)
    if qvec[0] < 0.0:
        qvec = -qvec
    return qvec


def write_cameras_binary(cameras: Dict[int, Camera], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fid:
        fid.write(struct.pack("<Q", len(cameras)))
        for cam in cameras.values():
            model_id, num_params = CAMERA_MODELS[cam.model]
            fid.write(
                struct.pack("<iiQQ", cam.id, model_id, cam.width, cam.height)
            )
            fid.write(struct.pack(f"<{num_params}d", *cam.params.tolist()))


def read_cameras_binary(path: str | Path) -> Dict[int, Camera]:
    cameras: Dict[int, Camera] = {}
    with Path(path).open("rb") as fid:
        num_cameras = struct.unpack("<Q", fid.read(8))[0]
        for _ in range(num_cameras):
            cam_id, model_id, width, height = struct.unpack("<iiQQ", fid.read(24))
            model_name, num_params = CAMERA_MODEL_IDS[model_id]
            params = struct.unpack(f"<{num_params}d", fid.read(8 * num_params))
            cameras[cam_id] = Camera(
                id=cam_id,
                model=model_name,
                width=int(width),
                height=int(height),
                params=np.asarray(params, dtype=np.float64),
            )
    return cameras


def write_images_binary(images: Dict[int, ImagePose], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fid:
        fid.write(struct.pack("<Q", len(images)))
        for img in images.values():
            fid.write(struct.pack("<i", img.id))
            fid.write(struct.pack("<4d", *img.qvec.tolist()))
            fid.write(struct.pack("<3d", *img.tvec.tolist()))
            fid.write(struct.pack("<i", img.camera_id))
            fid.write(img.name.encode("ascii") + b"\x00")
            num_points2D = img.xys.shape[0]
            fid.write(struct.pack("<Q", num_points2D))
            for idx in range(num_points2D):
                fid.write(
                    struct.pack(
                        "<ddq",
                        float(img.xys[idx, 0]),
                        float(img.xys[idx, 1]),
                        int(img.point3D_ids[idx]),
                    )
                )


def read_images_binary(path: str | Path) -> Dict[int, ImagePose]:
    images: Dict[int, ImagePose] = {}
    with Path(path).open("rb") as fid:
        num_reg_images = struct.unpack("<Q", fid.read(8))[0]
        for _ in range(num_reg_images):
            header = struct.unpack("<idddddddi", fid.read(64))
            img_id = header[0]
            qvec = np.asarray(header[1:5], dtype=np.float64)
            tvec = np.asarray(header[5:8], dtype=np.float64)
            camera_id = header[8]
            name_bytes = bytearray()
            while True:
                ch = fid.read(1)
                if ch == b"\x00" or ch == b"":
                    break
                name_bytes.extend(ch)
            name = name_bytes.decode("utf-8")
            num_points2D = struct.unpack("<Q", fid.read(8))[0]
            if num_points2D > 0:
                raw = fid.read(24 * num_points2D)
                xys = np.empty((num_points2D, 2), dtype=np.float64)
                p3d_ids = np.empty((num_points2D,), dtype=np.int64)
                for idx, (x, y, p3d_id) in enumerate(
                    struct.iter_unpack("<ddq", raw)
                ):
                    xys[idx, 0] = x
                    xys[idx, 1] = y
                    p3d_ids[idx] = p3d_id
            else:
                xys = np.empty((0, 2), dtype=np.float64)
                p3d_ids = np.empty((0,), dtype=np.int64)
            images[img_id] = ImagePose(
                id=img_id,
                qvec=qvec,
                tvec=tvec,
                camera_id=camera_id,
                name=name,
                xys=xys,
                point3D_ids=p3d_ids,
            )
    return images


def write_points3D_binary(points3D: Dict[int, Point3D], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fid:
        fid.write(struct.pack("<Q", len(points3D)))
        for pt in points3D.values():
            fid.write(struct.pack("<Q", int(pt.id)))
            fid.write(struct.pack("<3d", *pt.xyz.tolist()))
            fid.write(struct.pack("<3B", int(pt.rgb[0]), int(pt.rgb[1]), int(pt.rgb[2])))
            fid.write(struct.pack("<d", float(pt.error)))
            track_len = int(pt.image_ids.size)
            fid.write(struct.pack("<Q", track_len))
            for idx in range(track_len):
                fid.write(
                    struct.pack("<ii", int(pt.image_ids[idx]), int(pt.point2D_idxs[idx]))
                )


def read_points3D_binary(path: str | Path) -> Dict[int, Point3D]:
    points3D: Dict[int, Point3D] = {}
    with Path(path).open("rb") as fid:
        num_points = struct.unpack("<Q", fid.read(8))[0]
        for _ in range(num_points):
            p3d_id, x, y, z, r, g, b, error = struct.unpack("<QdddBBBd", fid.read(43))
            track_len = struct.unpack("<Q", fid.read(8))[0]
            if track_len > 0:
                raw = fid.read(8 * track_len)
                img_ids = np.empty((track_len,), dtype=np.int32)
                p2d_idxs = np.empty((track_len,), dtype=np.int32)
                for idx, (img_id, p2d_idx) in enumerate(struct.iter_unpack("<ii", raw)):
                    img_ids[idx] = img_id
                    p2d_idxs[idx] = p2d_idx
            else:
                img_ids = np.empty((0,), dtype=np.int32)
                p2d_idxs = np.empty((0,), dtype=np.int32)
            points3D[p3d_id] = Point3D(
                id=int(p3d_id),
                xyz=np.array([x, y, z], dtype=np.float64),
                rgb=np.array([r, g, b], dtype=np.uint8),
                error=float(error),
                image_ids=img_ids,
                point2D_idxs=p2d_idxs,
            )
    return points3D


def read_cameras_text(path: str | Path) -> Dict[int, Camera]:
    cameras: Dict[int, Camera] = {}
    with Path(path).open("r", encoding="utf-8") as fid:
        for line in fid:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            elems = line.split()
            cam_id = int(elems[0])
            model = elems[1]
            width = int(elems[2])
            height = int(elems[3])
            params = np.asarray([float(x) for x in elems[4:]], dtype=np.float64)
            cameras[cam_id] = Camera(
                id=cam_id, model=model, width=width, height=height, params=params
            )
    return cameras


def read_images_text(path: str | Path) -> Dict[int, ImagePose]:
    images: Dict[int, ImagePose] = {}
    with Path(path).open("r", encoding="utf-8") as fid:
        lines = [line.strip() for line in fid if line.strip() and not line.startswith("#")]
    for idx in range(0, len(lines), 2):
        elems = lines[idx].split()
        img_id = int(elems[0])
        qvec = np.asarray([float(x) for x in elems[1:5]], dtype=np.float64)
        tvec = np.asarray([float(x) for x in elems[5:8]], dtype=np.float64)
        camera_id = int(elems[8])
        name = " ".join(elems[9:])
        images[img_id] = ImagePose(
            id=img_id, qvec=qvec, tvec=tvec, camera_id=camera_id, name=name
        )
    return images


def resolve_sparse_dir(sparse_dir: str | Path) -> Path:
    """Resolve COLMAP sparse directory, auto-detecting sparse/0/ vs sparse/."""
    p = Path(sparse_dir)
    if (p / "0").is_dir() and (
        (p / "0" / "images.bin").is_file() or (p / "0" / "images.txt").is_file()
    ):
        return p / "0"
    if (p / "sparse" / "0").is_dir() and (
        (p / "sparse" / "0" / "images.bin").is_file()
        or (p / "sparse" / "0" / "images.txt").is_file()
    ):
        return p / "sparse" / "0"
    if (p / "sparse").is_dir() and (
        (p / "sparse" / "images.bin").is_file()
        or (p / "sparse" / "images.txt").is_file()
    ):
        return p / "sparse"
    return p


def load_colmap_poses(sparse_dir: str | Path) -> Dict[str, ImagePose]:
    """Load COLMAP image poses keyed by image filename (handles .bin and .txt)."""
    resolved = resolve_sparse_dir(sparse_dir)
    bin_path = resolved / "images.bin"
    txt_path = resolved / "images.txt"
    if bin_path.is_file():
        images = read_images_binary(bin_path)
    elif txt_path.is_file():
        images = read_images_text(txt_path)
    else:
        raise FileNotFoundError(
            f"Neither images.bin nor images.txt found under {resolved}"
        )
    return {Path(img.name).name: img for img in images.values()}


def write_points3D_from_arrays(
    xyz: np.ndarray, rgb: np.ndarray, path: str | Path
) -> None:
    """Fast vectorized writer for points3D.bin when points have empty tracks."""
    xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    rgb = np.asarray(rgb, dtype=np.uint8).reshape(-1, 3)
    if xyz.shape[0] != rgb.shape[0]:
        raise ValueError(f"xyz count {xyz.shape[0]} != rgb count {rgb.shape[0]}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    packer = struct.Struct("<QdddBBBdQ")
    with path.open("wb") as fid:
        fid.write(struct.pack("<Q", xyz.shape[0]))
        for idx in range(xyz.shape[0]):
            fid.write(
                packer.pack(
                    idx + 1,
                    float(xyz[idx, 0]),
                    float(xyz[idx, 1]),
                    float(xyz[idx, 2]),
                    int(rgb[idx, 0]),
                    int(rgb[idx, 1]),
                    int(rgb[idx, 2]),
                    0.0,
                    0,
                )
            )
