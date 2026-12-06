"""
Boxer 2D-to-3D Oriented Bounding Box Lifting and Image Annotation Utilities.

This module wraps the Boxer (`BoxerNet` + `OWLv2`) pipeline from `/home/olel/Projects/TA/boxer`
into two ready-to-use functions that work directly on arbitrary OpenCV images, 2D bounding
boxes, and optional LiDAR point clouds without requiring pre-installed dataset loaders:
1. `predict_3d_boxes`: Takes an image and 2D bounding boxes (or auto-detects 2D boxes via
   OWLv2 if omitted) and returns the lifted 3D oriented bounding boxes.
2. `annotate_image`: Draws 3D oriented bounding boxes and/or 2D bounding boxes with labels
   and confidence scores onto an image.
"""

import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch

# Ensure /home/olel/Projects/TA/boxer is importable and its `utils` package shares
# the namespace with `/home/olel/Projects/TA/utils` without collision.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_BOXER_ROOT = _PROJECT_ROOT / "boxer"
_BOXER_UTILS = _BOXER_ROOT / "utils"

if str(_BOXER_ROOT) not in sys.path:
    sys.path.insert(0, str(_BOXER_ROOT))

if "utils" in sys.modules and hasattr(sys.modules["utils"], "__path__"):
    _utils_path = sys.modules["utils"].__path__
    if str(_BOXER_UTILS) not in _utils_path:
        _utils_path.append(str(_BOXER_UTILS))

from thirdparty.boxer.boxernet.boxernet import BoxerNet  # noqa: E402
from thirdparty.boxer.loaders.base_loader import BaseLoader  # noqa: E402
from thirdparty.boxer.utils.demo_utils import CKPT_PATH, DEFAULT_BOXERNET_CKPT  # noqa: E402
from thirdparty.boxer.utils.image import draw_bb3s, put_text, render_bb2  # noqa: E402
from thirdparty.boxer.utils.taxonomy import load_text_labels  # noqa: E402
from thirdparty.boxer.utils.tw.obb import BB3D_LINE_ORDERS, ObbTW  # noqa: E402
from thirdparty.boxer.utils.tw.pose import PoseTW  # noqa: E402
from thirdparty.boxer.utils.tw.tensor_utils import pad_string, string2tensor  # noqa: E402

# Default Leopard camera FOV (degrees) matching utils/leopard_camera.py
DEFAULT_CAMERA_FOV: float = 120.0

# Default target classes extracted from 2D YOLO detection results
DEFAULT_ALLOWED_CLASSES: Tuple[str, ...] = ("person", "bicycle", "car", "motorcycle")

# Cached singleton model instances so repeated calls do not reload weights from disk
_MODEL_CACHE: Dict[str, Any] = {
    "boxernet": None,
    "boxernet_device": None,
    "boxernet_ckpt": None,
    "owl": None,
    "owl_device": None,
}


class BoxerBoxes3D(np.ndarray):
    """
    NumPy `ndarray` subclass of shape `(M, 7)` representing 3D Oriented Bounding Boxes.

    Each row is `[x, y, z, dx, dy, dz, yaw]`:
        - `x, y, z`: 3D center coordinates in meters (in `coord_frame`, default `"ros"` where
          `+X` is front, `+Y` is left, `+Z` is up).
        - `dx, dy, dz`: 3D box dimensions (extents along local X, Y, Z axes) in meters.
        - `yaw`: Heading angle around the vertical axis in radians.

    Because `BoxerBoxes3D` subclasses `np.ndarray`, it behaves like a standard `(M, 7)` NumPy
    array for indexing, slicing, math, and `.shape`, while also exposing extra attributes:
        - `corners` (`np.ndarray`): 8 corner coordinates per box of shape `(M, 8, 3)`, `float32`.
        - `bboxes_2d` (`np.ndarray`): Corresponding 2D boxes `[x1, y1, x2, y2]` in original image
          pixel coordinates, shape `(M, 4)`, `float32`.
        - `scores` (`np.ndarray`): Confidence scores in `[0, 1]`, shape `(M,)`, `float32`.
        - `labels` (`List[str]`): Class name strings of length `M`.
        - `coord_frame` (`str`): Coordinate frame of the 3D boxes (`"ros"` or `"camera"`).
    """

    def __new__(
        cls,
        boxes_7d: np.ndarray,
        corners: Optional[np.ndarray] = None,
        bboxes_2d: Optional[np.ndarray] = None,
        scores: Optional[np.ndarray] = None,
        labels: Optional[List[str]] = None,
        coord_frame: str = "ros",
        obbs_tw: Optional[Any] = None,
        cam_tw: Optional[Any] = None,
        t_world_rig: Optional[Any] = None,
        orig_hw: Optional[Tuple[int, int]] = None,
        lidar_offset: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        in_lidar_frame: bool = True,
        intrinsics_k: Optional[Tuple[float, float, float, float]] = None,
    ) -> "BoxerBoxes3D":
        """
        Construct a `BoxerBoxes3D` array of shape `(M, 7)` with attached 3D/2D metadata.

        Parameters:
            boxes_7d (np.ndarray): 2D array of shape `(M, 7)` (`[x, y, z, dx, dy, dz, yaw]`).
            corners (Optional[np.ndarray]): Array of 8 3D corners per box, shape `(M, 8, 3)`.
            bboxes_2d (Optional[np.ndarray]): Array of 2D boxes `[x1, y1, x2, y2]`, shape `(M, 4)`.
            scores (Optional[np.ndarray]): 1D array of confidence scores, shape `(M,)`.
            labels (Optional[List[str]]): List of `M` class name strings.
            coord_frame (str): Coordinate frame name (`"ros"` or `"camera"`).
            obbs_tw (Optional[ObbTW]): Internal Boxer `ObbTW` tensor wrapper for rendering.
            cam_tw (Optional[CameraTW]): Internal Boxer `CameraTW` scaled to `orig_hw`.
            t_world_rig (Optional[PoseTW]): Internal Boxer `PoseTW` world-from-rig transform.
            orig_hw (Optional[Tuple[int, int]]): Original image `(H, W)` resolution.
            lidar_offset (Sequence[float]): 6-DoF camera-to-LiDAR offset `(x, y, z, r, p, y)`.
            in_lidar_frame (bool): Whether `boxes_7d` / `corners` are expressed in the LiDAR frame.
            intrinsics_k (Optional[Tuple[float, float, float, float]]): `(fx, fy, cx, cy)` tuple.

        Output:
            BoxerBoxes3D: `np.ndarray` subclass of shape `(M, 7)` and dtype `np.float32`.
        """
        obj = np.asarray(boxes_7d, dtype=np.float32).view(cls)
        num_boxes = obj.shape[0] if obj.ndim == 2 else 0
        obj.corners = (
            np.asarray(corners, dtype=np.float32)
            if corners is not None
            else np.zeros((num_boxes, 8, 3), dtype=np.float32)
        )
        obj.bboxes_2d = (
            np.asarray(bboxes_2d, dtype=np.float32)
            if bboxes_2d is not None
            else np.zeros((num_boxes, 4), dtype=np.float32)
        )
        obj.scores = (
            np.asarray(scores, dtype=np.float32)
            if scores is not None
            else np.ones((num_boxes,), dtype=np.float32)
        )
        obj.labels = list(labels) if labels is not None else [f"obj_{i}" for i in range(num_boxes)]
        obj.coord_frame = coord_frame
        obj._obbs_tw = obbs_tw
        obj._cam_tw = cam_tw
        obj._t_world_rig = t_world_rig
        obj._orig_hw = orig_hw
        obj._lidar_offset = tuple(float(v) for v in lidar_offset)
        obj._in_lidar_frame = bool(in_lidar_frame)
        obj._intrinsics_k = intrinsics_k
        return obj

    def __array_finalize__(self, obj: Optional[np.ndarray]) -> None:
        if obj is None:
            return
        self.corners = getattr(obj, "corners", None)
        self.bboxes_2d = getattr(obj, "bboxes_2d", None)
        self.scores = getattr(obj, "scores", None)
        self.labels = getattr(obj, "labels", None)
        self.coord_frame = getattr(obj, "coord_frame", "ros")
        self._obbs_tw = getattr(obj, "_obbs_tw", None)
        self._cam_tw = getattr(obj, "_cam_tw", None)
        self._t_world_rig = getattr(obj, "_t_world_rig", None)
        self._orig_hw = getattr(obj, "_orig_hw", None)
        self._lidar_offset = getattr(obj, "_lidar_offset", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        self._in_lidar_frame = getattr(obj, "_in_lidar_frame", True)
        self._intrinsics_k = getattr(obj, "_intrinsics_k", None)


def _resolve_device(device: Optional[str] = None) -> str:
    """
    Resolve the PyTorch compute device string (`"cuda"`, `"mps"`, or `"cpu"`).

    Parameters:
        device (Optional[str]): Requested device name or `None` for auto-detection.

    Output:
        str: Validated compute device string (`"cuda"`, `"mps"`, or `"cpu"`).
    """
    if device is not None:
        return device
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _get_boxernet(ckpt_path: Optional[str] = None, device: Optional[str] = None) -> BoxerNet:
    """
    Lazily load and cache the `BoxerNet` 3D lifting model singleton.

    Parameters:
        ckpt_path (Optional[str]): Path to BoxerNet checkpoint file. If `None`, uses
            `boxer/ckpts/boxernet_hw960in2x6d768-c88128f8.ckpt`.
        device (Optional[str]): Compute device (`"cuda"`, `"mps"`, or `"cpu"`).

    Output:
        BoxerNet: Loaded and cached `BoxerNet` model in evaluation mode.
    """
    target_device = _resolve_device(device)
    target_ckpt = ckpt_path or os.path.join(CKPT_PATH, DEFAULT_BOXERNET_CKPT)
    if (
        _MODEL_CACHE["boxernet"] is None
        or _MODEL_CACHE["boxernet_device"] != target_device
        or _MODEL_CACHE["boxernet_ckpt"] != target_ckpt
    ):
        _MODEL_CACHE["boxernet"] = BoxerNet.load_from_checkpoint(target_ckpt, device=target_device)
        _MODEL_CACHE["boxernet_device"] = target_device
        _MODEL_CACHE["boxernet_ckpt"] = target_ckpt
    return _MODEL_CACHE["boxernet"]


def _get_owl(
    text_labels: List[str],
    min_confidence: float = 0.25,
    device: Optional[str] = None,
) -> Any:
    """
    Lazily load and cache the `OwlWrapper` open-vocabulary 2D object detector singleton.

    Parameters:
        text_labels (List[str]): List of text prompt strings to detect.
        min_confidence (float): Minimum 2D detection score threshold in `[0, 1]`.
        device (Optional[str]): Compute device (`"cuda"`, `"mps"`, or `"cpu"`).

    Output:
        OwlWrapper: Loaded and cached `OwlWrapper` 2D detector instance.
    """
    from owl.owl_wrapper import OwlWrapper

    target_device = _resolve_device(device)
    owl = _MODEL_CACHE["owl"]
    if owl is None or _MODEL_CACHE["owl_device"] != target_device:
        owl = OwlWrapper(
            device=target_device,
            text_prompts=text_labels,
            min_confidence=min_confidence,
            precision=None,
            warmup=False,
        )
        _MODEL_CACHE["owl"] = owl
        _MODEL_CACHE["owl_device"] = target_device
    else:
        owl.min_confidence = min_confidence
        if list(owl.text_prompts) != list(text_labels):
            owl.set_text_prompts(text_labels)
    return owl


def _parse_intrinsics(
    img_w: int,
    img_h: int,
    fov: float = DEFAULT_CAMERA_FOV,
    intrinsics: Optional[Union[np.ndarray, Sequence[float]]] = None,
) -> Tuple[float, float, float, float]:
    """
    Extract pinhole camera intrinsics `(fx, fy, cx, cy)` for an image of size `(img_h, img_w)`.

    Parameters:
        img_w (int): Image width in pixels.
        img_h (int): Image height in pixels.
        fov (float): Horizontal/major-axis field of view in degrees (used if `intrinsics` is `None`).
        intrinsics (Optional[Union[np.ndarray, Sequence[float]]]): Optional `(3, 3)` camera matrix `K`
            or 4-element sequence `(fx, fy, cx, cy)`.

    Output:
        Tuple[float, float, float, float]: `(fx, fy, cx, cy)` in pixels.
    """
    if intrinsics is not None:
        arr = np.asarray(intrinsics, dtype=np.float64)
        if arr.shape == (3, 3):
            return float(arr[0, 0]), float(arr[1, 1]), float(arr[0, 2]), float(arr[1, 2])
        flat = arr.flatten()
        if flat.size == 4:
            return float(flat[0]), float(flat[1]), float(flat[2]), float(flat[3])
        raise ValueError(
            f"Expected 'intrinsics' to be a (3, 3) matrix K or 4-tuple (fx, fy, cx, cy), got shape {arr.shape}."
        )

    max_dim = float(max(img_w, img_h))
    f = max_dim / (2.0 * math.tan((float(fov) / 2.0) * math.pi / 180.0))
    return f, f, img_w / 2.0, img_h / 2.0


def _euler_to_rot_mat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """
    Compute the 3x3 ROS extrinsic rotation matrix `R = R_z(yaw) @ R_y(pitch) @ R_x(roll)`.

    Parameters:
        roll (float): Roll angle about `+X` in radians.
        pitch (float): Pitch angle about `+Y` in radians.
        yaw (float): Yaw angle about `+Z` in radians.

    Output:
        np.ndarray: Rotation matrix of shape `(3, 3)` and dtype `np.float32`.
    """
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float32,
    )


def _boxes7d_to_corners(boxes_7d: np.ndarray) -> np.ndarray:
    """
    Compute the 8 3D corner coordinates `(M, 8, 3)` from `(M, 7)` 3D boxes `[x, y, z, dx, dy, dz, yaw]`.

    Description:
        Uses the same corner ordering as Boxer's `ObbTW` / `BB3D_LINE_ORDERS` (corners 0..3
        on the bottom face `-dz/2`, corners 4..7 on the top face `+dz/2`).

    Parameters:
        boxes_7d (np.ndarray): Array of 3D boxes `[x, y, z, dx, dy, dz, yaw]` of shape `(M, 7)`.

    Output:
        np.ndarray: 3D corner coordinates of shape `(M, 8, 3)` and dtype `np.float32`.
    """
    boxes = np.asarray(boxes_7d, dtype=np.float32)
    if boxes.ndim == 1:
        boxes = boxes[None, :]
    num_boxes = boxes.shape[0]
    if num_boxes == 0:
        return np.zeros((0, 8, 3), dtype=np.float32)

    centers = boxes[:, :3]
    dx = boxes[:, 3] / 2.0
    dy = boxes[:, 4] / 2.0
    dz = boxes[:, 5] / 2.0
    yaw = boxes[:, 6]

    # Local corners matching ObbTW.bb3corners_object ordering
    x_signs = np.array([-1, 1, 1, -1, -1, 1, 1, -1], dtype=np.float32)
    y_signs = np.array([-1, -1, 1, 1, -1, -1, 1, 1], dtype=np.float32)
    z_signs = np.array([-1, -1, -1, -1, 1, 1, 1, 1], dtype=np.float32)

    lx = dx[:, None] * x_signs[None, :]
    ly = dy[:, None] * y_signs[None, :]
    lz = dz[:, None] * z_signs[None, :]

    cos_y = np.cos(yaw)[:, None]
    sin_y = np.sin(yaw)[:, None]

    rx = lx * cos_y - ly * sin_y + centers[:, 0:1]
    ry = lx * sin_y + ly * cos_y + centers[:, 1:2]
    rz = lz + centers[:, 2:3]

    return np.stack([rx, ry, rz], axis=-1).astype(np.float32, copy=False)


class Boxer:
    """
    YOLO-style wrapper around BoxerNet (and optional OWLv2) for 2D-to-3D bounding box lifting.

    Loads the BoxerNet checkpoint once at initialization (before any inference loop) and
    exposes a `__call__` / `predict` interface matching Ultralytics `YOLO`:

    Example:
        ```python
        model_3d = Boxer()
        boxes_3d = model_3d(rectified, boxes, pointcloud=cropped_pcd_np, lidar_offset=lidar_offset, labels=labels)
        ```
    """

    def __init__(
        self,
        ckpt_path: Optional[str] = None,
        device: Optional[str] = None,
        fov: float = DEFAULT_CAMERA_FOV,
        intrinsics: Optional[Union[np.ndarray, Sequence[float]]] = None,
        use_owl: bool = False,
        owl_labels: Optional[Union[str, Sequence[str]]] = None,
        thresh2d: float = 0.25,
        thresh3d: Optional[float] = None,
        bbox_format: str = "xyxy",
        image_is_bgr: bool = True,
        coord_frame: str = "ros",
        return_in_lidar_frame: bool = True,
        warmup: bool = True,
    ) -> None:
        """
        Initialize and load the `BoxerNet` model (and optionally `OWLv2`) onto the target device.

        Description:
            Loads the `BoxerNet` weights directly into this instance (no global cache lookup
            during inference) and optionally runs a single CUDA/autocast warmup pass so the
            first frame in a loop incurs no JIT/cuDNN compilation delay.

        Parameters:
            ckpt_path (Optional[str]): Path to the BoxerNet `.ckpt` file. Defaults to `None`
                (`boxer/ckpts/boxernet_hw960in2x6d768-c88128f8.ckpt`).
            device (Optional[str]): Compute device (`"cuda"`, `"mps"`, or `"cpu"`). If `None`,
                auto-selects `"cuda"` if available. Defaults to `None`.
            fov (float): Default camera field of view in degrees. Defaults to `120.0`.
            intrinsics (Optional[Union[np.ndarray, Sequence[float]]]): Default `(3, 3)` camera
                matrix `K` or 4-tuple `(fx, fy, cx, cy)`. Defaults to `None`.
            use_owl (bool): Whether to preload `OWLv2` during `__init__` for open-vocabulary 2D
                detection when `bboxes_2d=None` is passed at call time. Defaults to `False`.
            owl_labels (Optional[Union[str, Sequence[str]]]): Default text prompts for `OWLv2`
                if `use_owl=True`. Defaults to `None` (`"lvisplus"`).
            thresh2d (float): Default 2D confidence threshold for `OWLv2`. Defaults to `0.25`.
            thresh3d (Optional[float]): Default 3D confidence threshold. Defaults to `None`.
            bbox_format (str): Default 2D box format (`"xyxy"`, `"xywh"`, or `"xxyy"`).
                Defaults to `"xyxy"`.
            image_is_bgr (bool): Default input image color order (`True` for OpenCV BGR).
                Defaults to `True`.
            coord_frame (str): Default 3D output frame (`"ros"` or `"camera"`). Defaults to `"ros"`.
            return_in_lidar_frame (bool): Default flag controlling whether ROS-frame boxes are
                returned in the LiDAR frame. Defaults to `True`.
            warmup (bool): Whether to run a tiny dummy forward pass during `__init__` to warm up
                GPU kernels before the inference loop starts. Defaults to `True`.

        Output:
            None
        """
        self.device: str = _resolve_device(device)
        self.ckpt_path: str = ckpt_path or os.path.join(CKPT_PATH, DEFAULT_BOXERNET_CKPT)
        self.fov: float = float(fov)
        self.intrinsics = intrinsics
        self.thresh2d: float = float(thresh2d)
        self.thresh3d: Optional[float] = thresh3d
        self.bbox_format: str = bbox_format
        self.image_is_bgr: bool = bool(image_is_bgr)
        self.coord_frame: str = coord_frame
        self.return_in_lidar_frame: bool = bool(return_in_lidar_frame)

        self.boxernet: BoxerNet = BoxerNet.load_from_checkpoint(self.ckpt_path, device=self.device)
        self.owl: Optional[Any] = None
        if use_owl:
            prompt_arg = (
                [owl_labels]
                if isinstance(owl_labels, str)
                else (list(owl_labels) if owl_labels is not None else ["lvisplus"])
            )
            from owl.owl_wrapper import OwlWrapper

            self.owl = OwlWrapper(
                device=self.device,
                text_prompts=load_text_labels(prompt_arg),
                min_confidence=self.thresh2d,
                precision=None,
                warmup=warmup,
            )

        if warmup:
            self._warmup()

    def _warmup(self) -> None:
        """
        Run a dummy forward pass on `self.boxernet` to warm up GPU/autocast kernels.

        Output:
            None
        """
        hw = int(self.boxernet.hw)
        dummy_img = torch.zeros((1, 3, hw, hw), dtype=torch.float32)
        dummy_cam = BaseLoader.pinhole_from_K(hw, hw, float(hw), float(hw), hw / 2.0, hw / 2.0).float()
        dummy_pose = PoseTW(torch.tensor([1, 0, 0, 0, 0, 1, 0, -1, 0, 0, 0, 0], dtype=torch.float32))
        dummy_datum = {
            "img0": dummy_img,
            "cam0": dummy_cam,
            "T_world_rig0": dummy_pose,
            "sdp_w": torch.zeros((0, 3), dtype=torch.float32),
            "bb2d": torch.tensor([[0.0, float(hw) * 0.5, 0.0, float(hw) * 0.5]], dtype=torch.float32),
        }
        if self.device == "cuda" and torch.cuda.is_bf16_supported():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                self.boxernet.forward(dummy_datum)
        else:
            self.boxernet.forward(dummy_datum)

    def _get_or_load_owl(self, text_labels: List[str], min_confidence: float) -> Any:
        """
        Return this instance's `OwlWrapper`, loading or updating prompts on demand.

        Parameters:
            text_labels (List[str]): Text prompt labels for OWLv2.
            min_confidence (float): Minimum 2D detection score threshold.

        Output:
            OwlWrapper: Ready-to-run `OwlWrapper` instance.
        """
        if self.owl is None:
            from owl.owl_wrapper import OwlWrapper

            self.owl = OwlWrapper(
                device=self.device,
                text_prompts=text_labels,
                min_confidence=min_confidence,
                precision=None,
                warmup=False,
            )
        else:
            self.owl.min_confidence = min_confidence
            if list(self.owl.text_prompts) != list(text_labels):
                self.owl.set_text_prompts(text_labels)
        return self.owl

    def predict(
        self,
        image: np.ndarray,
        bboxes_2d: Optional[Union[np.ndarray, Sequence[Any]]] = None,
        pointcloud: Optional[np.ndarray] = None,
        lidar_offset: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        fov: Optional[float] = None,
        intrinsics: Optional[Union[np.ndarray, Sequence[float]]] = None,
        labels: Optional[Union[str, Sequence[str]]] = None,
        thresh2d: Optional[float] = None,
        thresh3d: Optional[float] = None,
        bbox_format: Optional[str] = None,
        image_is_bgr: Optional[bool] = None,
        coord_frame: Optional[str] = None,
        return_in_lidar_frame: Optional[bool] = None,
    ) -> BoxerBoxes3D:
        """
        Run 3D bounding box lifting inference on an image using this preloaded `Boxer` model.

        Description:
            Executes BoxerNet (and OWLv2 if `bboxes_2d` is `None`) using the instance's preloaded
            model weights (`self.boxernet`). See `predict_3d_boxes()` for full parameter and output
            format/shape specifications.

        Parameters:
            image (np.ndarray): Input image of shape `(H, W, 3)` and dtype `np.uint8`.
            bboxes_2d (Optional[Union[np.ndarray, Sequence[Any]]]): Optional 2D boxes of shape
                `(M, 4)` or `(4,)`. If `None`, runs OWLv2 first. Defaults to `None`.
            pointcloud (Optional[np.ndarray]): Optional LiDAR point cloud of shape `(N, 3)` or
                `(N, 4)` in ROS frame. Defaults to `None`.
            lidar_offset (Sequence[float]): Optional camera-to-LiDAR offset `(x, y, z, r, p, y)`
                in ROS frame. Defaults to `(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)`.
            fov (Optional[float]): Camera FOV in degrees (defaults to `self.fov`).
            intrinsics (Optional[Union[np.ndarray, Sequence[float]]]): Optional `(3, 3)` matrix `K`
                or `(fx, fy, cx, cy)` (defaults to `self.intrinsics`).
            labels (Optional[Union[str, Sequence[str]]]): Class labels for `bboxes_2d` or prompts
                for OWLv2. Defaults to `None`.
            thresh2d (Optional[float]): 2D threshold for OWLv2 (defaults to `self.thresh2d`).
            thresh3d (Optional[float]): 3D threshold (defaults to `self.thresh3d`).
            bbox_format (Optional[str]): 2D box format (defaults to `self.bbox_format`).
            image_is_bgr (Optional[bool]): BGR flag (defaults to `self.image_is_bgr`).
            coord_frame (Optional[str]): Output frame (defaults to `self.coord_frame`).
            return_in_lidar_frame (Optional[bool]): Whether ROS boxes are returned in LiDAR frame
                (defaults to `self.return_in_lidar_frame`).

        Output:
            BoxerBoxes3D: Array subclass of shape `(M, 7)` (`[x, y, z, dx, dy, dz, yaw]`) with
            `.corners`, `.bboxes_2d`, `.scores`, and `.labels`.
        """
        return _run_boxernet_inference(
            boxernet=self.boxernet,
            owl_getter=self._get_or_load_owl,
            image=image,
            bboxes_2d=bboxes_2d,
            pointcloud=pointcloud,
            lidar_offset=lidar_offset,
            fov=self.fov if fov is None else float(fov),
            intrinsics=self.intrinsics if intrinsics is None else intrinsics,
            labels=labels,
            thresh2d=self.thresh2d if thresh2d is None else float(thresh2d),
            thresh3d=self.thresh3d if thresh3d is None else thresh3d,
            bbox_format=self.bbox_format if bbox_format is None else bbox_format,
            image_is_bgr=self.image_is_bgr if image_is_bgr is None else bool(image_is_bgr),
            coord_frame=self.coord_frame if coord_frame is None else coord_frame,
            return_in_lidar_frame=(
                self.return_in_lidar_frame
                if return_in_lidar_frame is None
                else bool(return_in_lidar_frame)
            ),
        )

    def __call__(
        self,
        image: np.ndarray,
        bboxes_2d: Optional[Union[np.ndarray, Sequence[Any]]] = None,
        pointcloud: Optional[np.ndarray] = None,
        lidar_offset: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        fov: Optional[float] = None,
        intrinsics: Optional[Union[np.ndarray, Sequence[float]]] = None,
        labels: Optional[Union[str, Sequence[str]]] = None,
        thresh2d: Optional[float] = None,
        thresh3d: Optional[float] = None,
        bbox_format: Optional[str] = None,
        image_is_bgr: Optional[bool] = None,
        coord_frame: Optional[str] = None,
        return_in_lidar_frame: Optional[bool] = None,
    ) -> BoxerBoxes3D:
        """
        Callable alias for `predict()` enabling `model_3d(image, bboxes_2d, ...)` YOLO-style usage.

        Parameters:
            Same as `Boxer.predict()`.

        Output:
            BoxerBoxes3D: Array subclass of shape `(M, 7)` (`[x, y, z, dx, dy, dz, yaw]`).
        """
        return self.predict(
            image=image,
            bboxes_2d=bboxes_2d,
            pointcloud=pointcloud,
            lidar_offset=lidar_offset,
            fov=fov,
            intrinsics=intrinsics,
            labels=labels,
            thresh2d=thresh2d,
            thresh3d=thresh3d,
            bbox_format=bbox_format,
            image_is_bgr=image_is_bgr,
            coord_frame=coord_frame,
            return_in_lidar_frame=return_in_lidar_frame,
        )


def _run_boxernet_inference(
    boxernet: BoxerNet,
    owl_getter: Any,
    image: np.ndarray,
    bboxes_2d: Optional[Union[np.ndarray, Sequence[Any]]] = None,
    pointcloud: Optional[np.ndarray] = None,
    lidar_offset: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    fov: float = DEFAULT_CAMERA_FOV,
    intrinsics: Optional[Union[np.ndarray, Sequence[float]]] = None,
    labels: Optional[Union[str, Sequence[str]]] = None,
    thresh2d: float = 0.25,
    thresh3d: Optional[float] = None,
    bbox_format: str = "xyxy",
    image_is_bgr: bool = True,
    coord_frame: str = "ros",
    return_in_lidar_frame: bool = True,
) -> BoxerBoxes3D:
    """
    Core shared inference routine used by both `Boxer.predict()` and `predict_3d_boxes()`.
    """
    if image is None or not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f"Expected 'image' to be an (H, W, 3) numpy.ndarray, got {getattr(image, 'shape', None)}."
        )
    if coord_frame not in ("ros", "camera"):
        raise ValueError(f"Expected 'coord_frame' to be 'ros' or 'camera', got {coord_frame!r}.")

    orig_h, orig_w = int(image.shape[0]), int(image.shape[1])
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if image_is_bgr else image.copy()

    target_device = boxernet.device
    target_hw = int(boxernet.hw)

    # Aspect-preserving resize + center letterbox pad to (target_hw, target_hw) so fx == fy
    scale = float(target_hw) / float(max(orig_w, orig_h))
    resized_w = max(1, int(round(orig_w * scale)))
    resized_h = max(1, int(round(orig_h * scale)))
    pad_left = (target_hw - resized_w) // 2
    pad_top = (target_hw - resized_h) // 2
    eff_sx = float(resized_w) / float(orig_w)
    eff_sy = float(resized_h) / float(orig_h)

    if resized_w == target_hw and resized_h == target_hw:
        img_resized_rgb = cv2.resize(img_rgb, (target_hw, target_hw), interpolation=cv2.INTER_LINEAR)
    else:
        img_scaled = cv2.resize(img_rgb, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
        img_resized_rgb = np.zeros((target_hw, target_hw, 3), dtype=img_rgb.dtype)
        img_resized_rgb[pad_top : pad_top + resized_h, pad_left : pad_left + resized_w] = img_scaled
    img_torch = BaseLoader.img_to_tensor(img_resized_rgb).float()

    fx_orig, fy_orig, cx_orig, cy_orig = _parse_intrinsics(
        img_w=orig_w, img_h=orig_h, fov=fov, intrinsics=intrinsics
    )
    cam_orig = BaseLoader.pinhole_from_K(
        orig_w, orig_h, fx_orig, fy_orig, cx_orig, cy_orig
    ).float()
    cam_resized = BaseLoader.pinhole_from_K(
        target_hw,
        target_hw,
        fx_orig * eff_sx,
        fy_orig * eff_sy,
        cx_orig * eff_sx + pad_left,
        cy_orig * eff_sy + pad_top,
    ).float()

    # World-from-camera transform matching OmniLoader:
    # Camera optical (+X_c right, +Y_c down, +Z_c front) -> Boxer world (+X_w right, +Y_w front, +Z_w up)
    t_wr_data = torch.tensor([1, 0, 0, 0, 0, 1, 0, -1, 0, 0, 0, 0], dtype=torch.float32)
    t_world_rig = PoseTW(t_wr_data)

    # 1. Obtain 2D bounding boxes (either user-provided or detected via OWLv2)
    if bboxes_2d is not None:
        raw_boxes = np.asarray(bboxes_2d, dtype=np.float32)
        if raw_boxes.size == 0:
            return BoxerBoxes3D(
                np.zeros((0, 7), dtype=np.float32),
                coord_frame=coord_frame,
                cam_tw=cam_orig,
                t_world_rig=t_world_rig,
                orig_hw=(orig_h, orig_w),
            )
        if raw_boxes.ndim == 1:
            raw_boxes = raw_boxes[None, :]
        if raw_boxes.ndim != 2 or raw_boxes.shape[1] not in (4, 5):
            raise ValueError(
                f"Expected 'bboxes_2d' to have shape (M, 4), (M, 5), or (4,), got {raw_boxes.shape}."
            )

        if raw_boxes.shape[1] == 5:
            scores2d = torch.from_numpy(raw_boxes[:, 4].copy()).float()
            raw_boxes = raw_boxes[:, :4]
        else:
            scores2d = torch.ones(raw_boxes.shape[0], dtype=torch.float32)

        fmt = bbox_format.lower()
        if fmt == "xyxy":
            x1, y1, x2, y2 = raw_boxes[:, 0], raw_boxes[:, 1], raw_boxes[:, 2], raw_boxes[:, 3]
        elif fmt == "xywh":
            x1, y1 = raw_boxes[:, 0], raw_boxes[:, 1]
            x2, y2 = x1 + raw_boxes[:, 2], y1 + raw_boxes[:, 3]
        elif fmt == "xxyy":
            x1, x2, y1, y2 = raw_boxes[:, 0], raw_boxes[:, 1], raw_boxes[:, 2], raw_boxes[:, 3]
        else:
            raise ValueError(
                f"Unsupported 'bbox_format' {bbox_format!r}. Choose from 'xyxy', 'xywh', or 'xxyy'."
            )

        bboxes_xyxy_orig = np.stack([x1, y1, x2, y2], axis=-1).astype(np.float32)
        # Scale + letterbox-shift to (target_hw, target_hw) and convert to BoxerNet's [xmin, xmax, ymin, ymax]
        bb2d_resized_xxyy = np.stack(
            [
                x1 * eff_sx + pad_left,
                x2 * eff_sx + pad_left,
                y1 * eff_sy + pad_top,
                y2 * eff_sy + pad_top,
            ],
            axis=-1,
        ).astype(np.float32)
        bb2d_tensor = torch.from_numpy(bb2d_resized_xxyy).float()

        num_boxes = bboxes_xyxy_orig.shape[0]
        if labels is None:
            labels2d = [f"obj_{i}" for i in range(num_boxes)]
        elif isinstance(labels, str):
            labels2d = [labels] * num_boxes
        else:
            labels2d = [str(x) for x in labels]
            if len(labels2d) < num_boxes:
                labels2d.extend([f"obj_{i}" for i in range(len(labels2d), num_boxes)])

        effective_thresh3d = 0.0 if thresh3d is None else float(thresh3d)
    else:
        prompt_arg = [labels] if isinstance(labels, str) else (list(labels) if labels is not None else ["lvisplus"])
        text_labels = load_text_labels(prompt_arg)
        owl = owl_getter(text_labels=text_labels, min_confidence=thresh2d)

        img_orig_torch_255 = BaseLoader.img_to_tensor(img_rgb).float() * 255.0
        bb2d_orig_xxyy, scores2d, label_ints, _ = owl.forward(
            img_orig_torch_255,
            resize_to_HW=(target_hw, target_hw),
        )
        if bb2d_orig_xxyy.shape[0] == 0:
            return BoxerBoxes3D(
                np.zeros((0, 7), dtype=np.float32),
                coord_frame=coord_frame,
                cam_tw=cam_orig,
                t_world_rig=t_world_rig,
                orig_hw=(orig_h, orig_w),
            )

        bb2d_orig_np = bb2d_orig_xxyy.cpu().numpy().astype(np.float32)
        # Convert Boxer's [x1, x2, y1, y2] -> standard [x1, y1, x2, y2] in original resolution
        bboxes_xyxy_orig = bb2d_orig_np[:, [0, 2, 1, 3]]
        bb2d_resized_xxyy = np.stack(
            [
                bb2d_orig_np[:, 0] * eff_sx + pad_left,
                bb2d_orig_np[:, 1] * eff_sx + pad_left,
                bb2d_orig_np[:, 2] * eff_sy + pad_top,
                bb2d_orig_np[:, 3] * eff_sy + pad_top,
            ],
            axis=-1,
        ).astype(np.float32)
        bb2d_tensor = torch.from_numpy(bb2d_resized_xxyy).float()
        labels2d = [text_labels[int(idx)] for idx in label_ints]
        effective_thresh3d = 0.5 if thresh3d is None else float(thresh3d)

    # 2. Prepare optional 3D point cloud (sdp_w) in Boxer's world frame
    offset_arr = np.asarray(lidar_offset, dtype=np.float64).flatten()
    if offset_arr.size != 6:
        raise ValueError(
            f"Expected 'lidar_offset' to have 6 elements (x, y, z, r, p, y), got {offset_arr.size}."
        )
    tx, ty, tz, roll, pitch, yaw = [float(v) for v in offset_arr]
    has_rot_offset = roll != 0.0 or pitch != 0.0 or yaw != 0.0
    has_trans_offset = tx != 0.0 or ty != 0.0 or tz != 0.0
    rot_cam_from_lidar = _euler_to_rot_mat(roll, pitch, yaw) if has_rot_offset else np.eye(3, dtype=np.float32)

    if pointcloud is not None:
        pc_arr = np.asarray(pointcloud, dtype=np.float32)
        if pc_arr.ndim != 2 or pc_arr.shape[1] not in (3, 4):
            raise ValueError(
                f"Expected 'pointcloud' to have shape (N, 3) or (N, 4), got {pc_arr.shape}."
            )
        if pc_arr.shape[0] > 0:
            xyz_lidar = pc_arr[:, :3]
            finite_mask = np.isfinite(xyz_lidar).all(axis=1)
            xyz_lidar = xyz_lidar[finite_mask]

            if has_rot_offset:
                xyz_cam_ros = xyz_lidar @ rot_cam_from_lidar.T
            else:
                xyz_cam_ros = xyz_lidar.copy()
            if has_trans_offset:
                xyz_cam_ros[:, 0] += np.float32(tx)
                xyz_cam_ros[:, 1] += np.float32(ty)
                xyz_cam_ros[:, 2] += np.float32(tz)

            # Filter to points in front of camera (+X_ros > 0)
            in_front = xyz_cam_ros[:, 0] > 0.05
            xyz_cam_ros = xyz_cam_ros[in_front]

            # Convert Camera ROS (+X front, +Y left, +Z up) -> Boxer World (+X_w right, +Y_w front, +Z_w up)
            # X_w = -Y_ros, Y_w = +X_ros, Z_w = +Z_ros
            sdp_w_np = np.stack(
                [-xyz_cam_ros[:, 1], xyz_cam_ros[:, 0], xyz_cam_ros[:, 2]], axis=-1
            ).astype(np.float32)
            sdp_w = torch.from_numpy(sdp_w_np).float()
        else:
            sdp_w = torch.zeros(0, 3, dtype=torch.float32)
    else:
        sdp_w = torch.zeros(0, 3, dtype=torch.float32)

    # 3. Run BoxerNet forward pass
    datum = {
        "img0": img_torch,
        "cam0": cam_resized,
        "T_world_rig0": t_world_rig,
        "sdp_w": sdp_w,
        "bb2d": bb2d_tensor,
    }

    if target_device == "cuda" and torch.cuda.is_bf16_supported():
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            outputs = boxernet.forward(datum)
    else:
        outputs = boxernet.forward(datum)

    obb_pr_w: ObbTW = outputs["obbs_pr_w"].cpu()[0]

    # Populate semantic IDs and text labels
    sem_name_to_id = {lab: idx for idx, lab in enumerate(dict.fromkeys(labels2d))}
    sem_ids = torch.tensor([sem_name_to_id[lab] for lab in labels2d], dtype=torch.int32)
    obb_pr_w.set_sem_id(sem_ids)

    scores3d = obb_pr_w.prob.squeeze(-1).clone()
    keepers = scores3d >= effective_thresh3d

    obb_pr_w = obb_pr_w[keepers].clone()
    scores3d_kept = scores3d[keepers].cpu().numpy().astype(np.float32)
    bboxes_2d_kept = bboxes_xyxy_orig[keepers.cpu().numpy()]
    labels_kept = [labels2d[i] for i in range(len(labels2d)) if bool(keepers[i])]

    if len(labels_kept) > 0:
        text_data = torch.stack(
            [string2tensor(pad_string(lab, max_len=128)) for lab in labels_kept]
        )
        obb_pr_w.set_text(text_data)

    num_kept = len(labels_kept)
    if num_kept == 0:
        return BoxerBoxes3D(
            np.zeros((0, 7), dtype=np.float32),
            coord_frame=coord_frame,
            obbs_tw=obb_pr_w,
            cam_tw=cam_orig,
            t_world_rig=t_world_rig,
            orig_hw=(orig_h, orig_w),
        )

    # 4. Extract 3D bounding box parameters and corners in the requested coordinate frame
    # In Boxer world frame: +X_w is right, +Y_w is front, +Z_w is up
    centers_w = obb_pr_w.T_world_object.t.cpu().numpy().astype(np.float32)  # (M, 3)
    rot_w = obb_pr_w.T_world_object.R.cpu().numpy().astype(np.float32)  # (M, 3, 3)
    dims_obj = obb_pr_w.bb3_diagonal.cpu().numpy().astype(np.float32)  # (M, 3): [width_x, depth_y, height_z]
    corners_w = obb_pr_w.bb3corners_world.cpu().numpy().astype(np.float32)  # (M, 8, 3)
    yaw_w = np.arctan2(rot_w[:, 1, 0], rot_w[:, 0, 0]).astype(np.float32)

    if coord_frame == "ros":
        # Convert Boxer World (+X_w right, +Y_w front, +Z_w up)
        # -> Camera ROS (+X_ros front, +Y_ros left, +Z_ros up):
        # X_ros = Y_w, Y_ros = -X_w, Z_ros = Z_w
        centers_ros = np.stack(
            [centers_w[:, 1], -centers_w[:, 0], centers_w[:, 2]], axis=-1
        )
        # Along local +X_ros (front) is dims_obj[:, 1]; along local +Y_ros (left) is dims_obj[:, 0]
        dims_ros = np.stack([dims_obj[:, 1], dims_obj[:, 0], dims_obj[:, 2]], axis=-1)
        yaw_ros = yaw_w.copy()
        corners_ros = np.stack(
            [corners_w[..., 1], -corners_w[..., 0], corners_w[..., 2]], axis=-1
        )

        if return_in_lidar_frame and (has_trans_offset or has_rot_offset):
            # Transform from Camera ROS frame back to LiDAR ROS frame:
            # p_lidar = R^T @ (p_cam_ros - t)
            t_vec = np.array([tx, ty, tz], dtype=np.float32)
            centers_ros = (centers_ros - t_vec) @ rot_cam_from_lidar
            corners_ros = (corners_ros - t_vec) @ rot_cam_from_lidar
            if has_rot_offset:
                yaw_ros = yaw_ros - np.float32(yaw)

        boxes_7d = np.concatenate([centers_ros, dims_ros, yaw_ros[:, None]], axis=-1)
        out_corners = corners_ros
    else:
        # Camera Optical frame (+X_c right, +Y_c down, +Z_c front):
        # X_c = X_w, Y_c = -Z_w, Z_c = Y_w
        centers_cam = np.stack(
            [centers_w[:, 0], -centers_w[:, 2], centers_w[:, 1]], axis=-1
        )
        dims_cam = np.stack([dims_obj[:, 0], dims_obj[:, 2], dims_obj[:, 1]], axis=-1)
        corners_cam = np.stack(
            [corners_w[..., 0], -corners_w[..., 2], corners_w[..., 1]], axis=-1
        )
        boxes_7d = np.concatenate([centers_cam, dims_cam, yaw_w[:, None]], axis=-1)
        out_corners = corners_cam

    return BoxerBoxes3D(
        boxes_7d=boxes_7d,
        corners=out_corners,
        bboxes_2d=bboxes_2d_kept,
        scores=scores3d_kept,
        labels=labels_kept,
        coord_frame=coord_frame,
        obbs_tw=obb_pr_w,
        cam_tw=cam_orig,
        t_world_rig=t_world_rig,
        orig_hw=(orig_h, orig_w),
        lidar_offset=offset_arr,
        in_lidar_frame=(coord_frame == "ros" and return_in_lidar_frame),
        intrinsics_k=(fx_orig, fy_orig, cx_orig, cy_orig),
    )


def predict_3d_boxes(
    image: np.ndarray,
    bboxes_2d: Optional[Union[np.ndarray, Sequence[Any]]] = None,
    pointcloud: Optional[np.ndarray] = None,
    lidar_offset: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    fov: float = DEFAULT_CAMERA_FOV,
    intrinsics: Optional[Union[np.ndarray, Sequence[float]]] = None,
    labels: Optional[Union[str, Sequence[str]]] = None,
    thresh2d: float = 0.25,
    thresh3d: Optional[float] = None,
    bbox_format: str = "xyxy",
    image_is_bgr: bool = True,
    coord_frame: str = "ros",
    return_in_lidar_frame: bool = True,
    ckpt_path: Optional[str] = None,
    device: Optional[str] = None,
) -> BoxerBoxes3D:
    """
    Predict 3D oriented bounding boxes from a single image and 2D bounding boxes using BoxerNet.

    Description:
        Lifts 2D object bounding boxes into 3D oriented bounding boxes (OBBs) using Meta's
        `BoxerNet` model (DINOv3 backbone + cross-attention + 3D aleatoric box head) without
        needing any pre-installed dataset loader.
        - If `bboxes_2d` is provided, lifts each provided 2D box directly into a 3D bounding box.
        - If `bboxes_2d` is `None`, automatically runs Boxer's built-in `OWLv2` open-vocabulary
          2D detector on `image` first (using `labels`, defaulting to `"lvisplus"`), and then
          lifts the detected 2D boxes to 3D.
        - If a 3D `pointcloud` (`(N, 3)` or `(N, 4)`) is optionally provided, projects the 3D
          points into BoxerNet's depth patches (`sdp_w`) so the 3D boxes snap accurately to
          measured LiDAR depth.

    Parameters:
        image (np.ndarray): Input camera image (preferably rectified via `Ocam.calibrate()`).
            Format & Shape: `np.ndarray` of shape `(H, W, 3)`, `dtype=np.uint8` (BGR by default
            when `image_is_bgr=True`, or RGB when `image_is_bgr=False`).
        bboxes_2d (Optional[Union[np.ndarray, Sequence[Any]]]): Input 2D bounding box(es) in the
            original `(H, W)` image pixel coordinates. If `None`, OWLv2 is run automatically to
            detect 2D bounding boxes.
            Format & Shape:
            - Single 2D box: 1D array/list/tuple of shape `(4,)` (or `(5,)` with score).
            - Multiple 2D boxes: 2D array/list of shape `(M, 4)` (or `(M, 5)` with scores).
            Coordinate order is controlled by `bbox_format` (default `"xyxy"` = `[x1, y1, x2, y2]`).
            Defaults to `None`.
        pointcloud (Optional[np.ndarray]): Optional 3D LiDAR point cloud in the standard ROS
            frame (`+X` front, `+Y` left, `+Z` up) to supply depth cues (`sdp_w`) to BoxerNet.
            Format & Shape: 2D `np.ndarray` of shape `(N, 3)` (`[x, y, z]`) or `(N, 4)`
            (`[x, y, z, intensity]`), or `None`. Defaults to `None`.
        lidar_offset (Sequence[float]): Optional 6-DoF offset `(x, y, z, r, p, y)` from the
            camera to the LiDAR in the standard ROS frame (`+X` front, `+Y` left, `+Z` up),
            with `x, y, z` in meters and `r, p, y` in radians.
            Format & Shape: Sequence of 6 floats of shape `(6,)`.
            Defaults to `(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)`.
        fov (float): Camera field of view in degrees used to compute default pinhole intrinsics
            when `intrinsics` is `None`. Format: float scalar. Defaults to `120.0`.
        intrinsics (Optional[Union[np.ndarray, Sequence[float]]]): Optional pinhole camera
            intrinsics as either a `(3, 3)` matrix `K` or a 4-tuple `(fx, fy, cx, cy)`.
            If `None`, computed automatically from `image.shape` and `fov`. Defaults to `None`.
        labels (Optional[Union[str, Sequence[str]]]):
            - When `bboxes_2d` is provided: optional list of `M` class name strings for each box.
            - When `bboxes_2d` is `None`: text prompts for OWLv2 (e.g., `["car", "person"]` or
              `"lvisplus"`). Defaults to `None`.
        thresh2d (float): Minimum 2D detection confidence threshold in `[0, 1]` when running
            OWLv2 (`bboxes_2d=None`). Format: float scalar. Defaults to `0.25`.
        thresh3d (Optional[float]): Minimum 3D confidence score threshold in `[0, 1]`.
            If `None`, defaults to `0.0` when `bboxes_2d` is explicitly provided (keeping all
            queried boxes) and `0.5` when auto-detecting with OWLv2. Defaults to `None`.
        bbox_format (str): Format of input `bboxes_2d`:
            - `"xyxy"`: `[xmin, ymin, xmax, ymax]` (standard OpenCV / YOLO / Pascal VOC format).
            - `"xywh"`: `[xmin, ymin, width, height]`.
            - `"xxyy"`: `[xmin, xmax, ymin, ymax]` (Boxer internal format).
            Format: string. Defaults to `"xyxy"`.
        image_is_bgr (bool): Whether `image` is in OpenCV BGR channel order (`True`) or RGB
            order (`False`). Format: boolean scalar. Defaults to `True`.
        coord_frame (str): Output 3D coordinate frame for the returned boxes:
            - `"ros"`: Standard ROS frame (`+X` front, `+Y` left, `+Z` up).
            - `"camera"`: Camera optical frame (`+X` right, `+Y` down, `+Z` front).
            Format: string. Defaults to `"ros"`.
        return_in_lidar_frame (bool): When `coord_frame == "ros"` and `lidar_offset` is non-zero,
            if `True`, transforms the predicted 3D boxes back into the LiDAR's ROS coordinate
            frame (undoing `lidar_offset`) so they align directly with the original LiDAR point
            cloud. Format: boolean scalar. Defaults to `True`.
        ckpt_path (Optional[str]): Optional custom path to the BoxerNet `.ckpt` file.
            Defaults to `None` (uses `boxer/ckpts/boxernet_hw960in2x6d768-c88128f8.ckpt`).
        device (Optional[str]): PyTorch device (`"cuda"`, `"mps"`, or `"cpu"`). If `None`,
            auto-selects `"cuda"` if available. Defaults to `None`.

    Output:
        BoxerBoxes3D: A `BoxerBoxes3D` object (subclass of `np.ndarray`) of shape `(M, 7)` and
        dtype `np.float32`, where each row is `[x, y, z, dx, dy, dz, yaw]`:
            - `x, y, z`: 3D box center in meters in `coord_frame`.
            - `dx, dy, dz`: 3D box dimensions (length, width, height) in meters.
            - `yaw`: Heading angle around the vertical axis in radians.
        Also provides attributes:
            - `.corners`: `np.ndarray` of shape `(M, 8, 3)` with the 8 3D corners of each box.
            - `.bboxes_2d`: `np.ndarray` of shape `(M, 4)` with `[x1, y1, x2, y2]` in pixels.
            - `.scores`: `np.ndarray` of shape `(M,)` with 3D confidence scores in `[0, 1]`.
            - `.labels`: `List[str]` of length `M` with class names.
    """
    boxernet = _get_boxernet(ckpt_path=ckpt_path, device=device)
    return _run_boxernet_inference(
        boxernet=boxernet,
        owl_getter=lambda text_labels, min_confidence: _get_owl(
            text_labels=text_labels, min_confidence=min_confidence, device=boxernet.device
        ),
        image=image,
        bboxes_2d=bboxes_2d,
        pointcloud=pointcloud,
        lidar_offset=lidar_offset,
        fov=fov,
        intrinsics=intrinsics,
        labels=labels,
        thresh2d=thresh2d,
        thresh3d=thresh3d,
        bbox_format=bbox_format,
        image_is_bgr=image_is_bgr,
        coord_frame=coord_frame,
        return_in_lidar_frame=return_in_lidar_frame,
    )


def annotate_image(
    image: np.ndarray,
    boxes: Optional[Union[BoxerBoxes3D, np.ndarray, Sequence[Any]]] = None,
    bboxes_2d: Optional[Union[np.ndarray, Sequence[Any]]] = None,
    labels: Optional[Sequence[str]] = None,
    scores: Optional[Sequence[float]] = None,
    draw_3d: bool = True,
    draw_2d: bool = False,
    draw_axes: bool = False,
    fov: float = DEFAULT_CAMERA_FOV,
    intrinsics: Optional[Union[np.ndarray, Sequence[float]]] = None,
    lidar_offset: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    coord_frame: str = "ros",
    boxes_in_lidar_frame: bool = True,
    color: Optional[Tuple[int, int, int]] = None,
    thickness: int = 2,
) -> np.ndarray:
    """
    Annotate an image with 3D oriented bounding boxes and/or 2D bounding boxes, labels, and scores.

    Description:
        Draws 3D wireframe bounding boxes and/or 2D bounding boxes onto a copy of `image`.
        Accepts the `BoxerBoxes3D` output from `predict_3d_boxes()` directly, or any plain
        NumPy array of:
        - 3D boxes of shape `(M, 7)` (`[x, y, z, dx, dy, dz, yaw]`),
        - 3D box corners of shape `(M, 8, 3)`, or
        - 2D bounding boxes of shape `(M, 4)` (`[x1, y1, x2, y2]`).

    Parameters:
        image (np.ndarray): Input image to annotate (not modified in-place).
            Format & Shape: `np.ndarray` of shape `(H, W, 3)` and dtype `np.uint8` (BGR or RGB).
        boxes (Optional[Union[BoxerBoxes3D, np.ndarray, Sequence[Any]]]): Bounding boxes to draw.
            Format & Shape:
            - `BoxerBoxes3D` returned by `predict_3d_boxes()` (automatically uses attached
              3D boxes, 2D boxes, labels, scores, and camera projection), OR
            - 3D boxes of shape `(M, 7)` or `(7,)` (`[x, y, z, dx, dy, dz, yaw]`), OR
            - 3D box corners of shape `(M, 8, 3)` or `(8, 3)`, OR
            - 2D boxes of shape `(M, 4)` or `(4,)` (`[x1, y1, x2, y2]`).
            Defaults to `None`.
        bboxes_2d (Optional[Union[np.ndarray, Sequence[Any]]]): Optional explicit 2D bounding
            boxes `[x1, y1, x2, y2]` of shape `(M, 4)` to overlay in addition to `boxes`.
            If `None` and `boxes` is a `BoxerBoxes3D` with `draw_2d=True`, uses `boxes.bboxes_2d`.
            Defaults to `None`.
        labels (Optional[Sequence[str]]): Optional list of class label strings for each box.
            If `None` and `boxes` is a `BoxerBoxes3D`, uses `boxes.labels`. Defaults to `None`.
        scores (Optional[Sequence[float]]): Optional list/array of confidence scores in `[0, 1]`.
            If `None` and `boxes` is a `BoxerBoxes3D`, uses `boxes.scores`. Defaults to `None`.
        draw_3d (bool): Whether to draw the 3D wireframe bounding boxes when 3D boxes are provided.
            Format: boolean scalar. Defaults to `True`.
        draw_2d (bool): Whether to also draw the 2D bounding boxes `[x1, y1, x2, y2]`.
            Automatically enabled if `boxes` has shape `(M, 4)`.
            Format: boolean scalar. Defaults to `False`.
        draw_axes (bool): Whether to highlight the local X/Y/Z orientation axes on 3D boxes in
            red/green/blue. Format: boolean scalar. Defaults to `False`.
        fov (float): Camera field of view in degrees (used when projecting plain `(M, 7)` or
            `(M, 8, 3)` arrays if `intrinsics` is `None`). Defaults to `120.0`.
        intrinsics (Optional[Union[np.ndarray, Sequence[float]]]): Optional `(3, 3)` camera
            intrinsic matrix `K` or 4-tuple `(fx, fy, cx, cy)`. Defaults to `None`.
        lidar_offset (Sequence[float]): Optional 6-DoF camera-to-LiDAR offset `(x, y, z, r, p, y)`
            in the ROS frame (used when projecting plain `(M, 7)` / `(M, 8, 3)` boxes that are
            in the LiDAR frame). Defaults to `(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)`.
        coord_frame (str): Coordinate frame of plain 3D `boxes` (`"ros"` or `"camera"`).
            Defaults to `"ros"`.
        boxes_in_lidar_frame (bool): Whether plain ROS-frame 3D boxes are in the LiDAR frame
            (`True`, so `lidar_offset` is applied before projecting to camera) or already in the
            Camera ROS frame (`False`). Defaults to `True`.
        color (Optional[Tuple[int, int, int]]): Optional fixed `(B, G, R)` color tuple in
            `[0, 255]`. If `None`, colors are chosen automatically via a JET confidence colormap
            or distinct palette. Defaults to `None`.
        thickness (int): Line thickness in pixels for box edges. Format: positive integer.
            Defaults to `2`.

    Output:
        np.ndarray: Annotated copy of `image` with bounding boxes and labels drawn.
            Format & Shape: `np.ndarray` of shape `(H, W, 3)` and dtype `np.uint8`.
    """
    if image is None or not isinstance(image, np.ndarray) or image.ndim != 3:
        raise ValueError(
            f"Expected 'image' to be an (H, W, 3) numpy.ndarray, got {getattr(image, 'shape', None)}."
        )

    viz = image.copy()
    img_h, img_w = int(viz.shape[0]), int(viz.shape[1])

    # Extract metadata if `boxes` is a BoxerBoxes3D instance
    is_boxer_res = isinstance(boxes, BoxerBoxes3D)
    if is_boxer_res:
        if labels is None:
            labels = boxes.labels
        if scores is None:
            scores = boxes.scores
        if bboxes_2d is None and draw_2d:
            bboxes_2d = boxes.bboxes_2d
        if intrinsics is None and getattr(boxes, "_intrinsics_k", None) is not None:
            intrinsics = boxes._intrinsics_k
        if tuple(lidar_offset) == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0):
            lidar_offset = getattr(boxes, "_lidar_offset", lidar_offset)
        boxes_in_lidar_frame = getattr(boxes, "_in_lidar_frame", boxes_in_lidar_frame)

    def _build_texts_and_colors(n_items: int) -> Tuple[List[str], List[Tuple[int, int, int]]]:
        item_texts: List[str] = []
        for idx in range(n_items):
            lab = str(labels[idx])[:14] if (labels is not None and idx < len(labels)) else ""
            sc = float(scores[idx]) if (scores is not None and idx < len(scores)) else None
            if lab and sc is not None:
                item_texts.append(f"{lab} {sc:.2f}")
            elif lab:
                item_texts.append(lab)
            elif sc is not None:
                item_texts.append(f"{sc:.2f}")
            else:
                item_texts.append("")

        if color is not None:
            item_colors = [(int(color[0]), int(color[1]), int(color[2]))] * n_items
        elif scores is not None and len(scores) >= n_items and n_items > 0:
            vals = np.clip(np.asarray(scores[:n_items], dtype=np.float32), 0.0, 1.0)
            u8 = (vals * 255).astype(np.uint8).reshape(1, -1)
            bgr = cv2.applyColorMap(u8, cv2.COLORMAP_JET)[0]
            item_colors = [(int(row[0]), int(row[1]), int(row[2])) for row in bgr]
        else:
            item_colors = [(0, 255, 0)] * n_items
        return item_texts, item_colors

    # Check if `boxes` itself is a 2D bounding box array of shape (M, 4) or (4,)
    boxes_arr: Optional[np.ndarray] = None
    if boxes is not None and not is_boxer_res:
        boxes_arr = np.asarray(boxes, dtype=np.float32)
        if boxes_arr.ndim == 1 and boxes_arr.size in (4, 7):
            boxes_arr = boxes_arr[None, :]
        elif boxes_arr.ndim == 2 and boxes_arr.shape == (8, 3):
            boxes_arr = boxes_arr[None, :, :]

        if boxes_arr.ndim == 2 and boxes_arr.shape[1] == 4 and bboxes_2d is None:
            bboxes_2d = boxes_arr
            draw_2d = True
            boxes_arr = None

    # 1. Draw 2D bounding boxes if requested or if 2D boxes were supplied
    if bboxes_2d is not None and (draw_2d or boxes is None or boxes_arr is None):
        b2_arr = np.asarray(bboxes_2d, dtype=np.float32)
        if b2_arr.ndim == 1 and b2_arr.size == 4:
            b2_arr = b2_arr[None, :]
        if b2_arr.ndim == 2 and b2_arr.shape[0] > 0 and b2_arr.shape[1] >= 4:
            texts_2d, colors_2d = _build_texts_and_colors(b2_arr.shape[0])
            # Boxer's render_bb2 expects [xmin, xmax, ymin, ymax]
            b2_xxyy = b2_arr[:, [0, 2, 1, 3]]
            viz = render_bb2(
                viz,
                b2_xxyy,
                scale=float(thickness),
                clr=colors_2d,
                texts=texts_2d if any(texts_2d) else None,
            )

    # 2. Draw 3D bounding boxes if requested
    if not draw_3d or boxes is None:
        return viz

    # Fast path for BoxerBoxes3D using Boxer's native draw_bb3s renderer
    if (
        is_boxer_res
        and getattr(boxes, "_obbs_tw", None) is not None
        and getattr(boxes, "_cam_tw", None) is not None
        and getattr(boxes, "_t_world_rig", None) is not None
    ):
        obbs_tw: ObbTW = boxes._obbs_tw
        if len(obbs_tw) == 0:
            return viz
        cam_tw = boxes._cam_tw
        if boxes._orig_hw != (img_h, img_w):
            cam_tw = cam_tw.scale_to_size((img_w, img_h))
        texts_3d, colors_3d = _build_texts_and_colors(len(obbs_tw))
        viz = draw_bb3s(
            viz=viz,
            T_world_rig=boxes._t_world_rig,
            cam=cam_tw,
            obbs=obbs_tw,
            draw_cosy=draw_axes,
            colors=colors_3d,
            texts=texts_3d if any(texts_3d) else None,
            thickness=thickness,
        )
        return viz

    # General path for any (M, 7) [x, y, z, dx, dy, dz, yaw] or (M, 8, 3) corners array
    target_arr = np.asarray(boxes, dtype=np.float32) if is_boxer_res else boxes_arr
    if target_arr is None or target_arr.size == 0:
        return viz

    if target_arr.ndim == 2 and target_arr.shape[1] == 7:
        corners_3d = _boxes7d_to_corners(target_arr)
    elif target_arr.ndim == 3 and target_arr.shape[1:] == (8, 3):
        corners_3d = target_arr.copy()
    else:
        raise ValueError(
            f"Expected 3D 'boxes' to have shape (M, 7) or (M, 8, 3), got {target_arr.shape}."
        )

    num_boxes = corners_3d.shape[0]
    texts_3d, colors_3d = _build_texts_and_colors(num_boxes)

    # Convert corners_3d to Camera Optical frame (+X_c right, +Y_c down, +Z_c front)
    frame_name = getattr(boxes, "coord_frame", coord_frame) if is_boxer_res else coord_frame
    if frame_name == "ros":
        pts_ros = corners_3d.reshape(-1, 3)
        offset_arr = np.asarray(lidar_offset, dtype=np.float64).flatten()
        tx, ty, tz, roll, pitch, yaw = [float(v) for v in offset_arr]
        if boxes_in_lidar_frame and (roll != 0.0 or pitch != 0.0 or yaw != 0.0):
            rot_mat = _euler_to_rot_mat(roll, pitch, yaw)
            pts_ros = pts_ros @ rot_mat.T
        if boxes_in_lidar_frame and (tx != 0.0 or ty != 0.0 or tz != 0.0):
            pts_ros = pts_ros + np.array([tx, ty, tz], dtype=np.float32)

        corners_cam = np.stack(
            [-pts_ros[:, 1], -pts_ros[:, 2], pts_ros[:, 0]], axis=-1
        ).reshape(num_boxes, 8, 3)
    else:
        corners_cam = corners_3d

    fx, fy, cx, cy = _parse_intrinsics(img_w=img_w, img_h=img_h, fov=fov, intrinsics=intrinsics)

    axis_colors = {0: (255, 0, 0), 3: (0, 255, 0), 8: (0, 0, 255)}

    for box_idx in range(num_boxes):
        c_cam = corners_cam[box_idx]  # (8, 3)
        z_vals = c_cam[:, 2]
        valid_corners = z_vals > 0.05
        if not np.any(valid_corners):
            continue

        safe_z = np.where(valid_corners, z_vals, 1.0)
        u_px = (c_cam[:, 0] / safe_z) * fx + cx
        v_px = (c_cam[:, 1] / safe_z) * fy + cy
        pts_2d = np.stack([np.round(u_px), np.round(v_px)], axis=-1).astype(np.int32)

        box_color = colors_3d[box_idx]
        for edge_idx, (i0, i1) in enumerate(BB3D_LINE_ORDERS):
            if valid_corners[i0] and valid_corners[i1]:
                edge_color = axis_colors.get(edge_idx, box_color) if draw_axes else box_color
                cv2.line(
                    viz,
                    (int(pts_2d[i0, 0]), int(pts_2d[i0, 1])),
                    (int(pts_2d[i1, 0]), int(pts_2d[i1, 1])),
                    edge_color,
                    thickness,
                    lineType=cv2.LINE_AA,
                )

        if texts_3d[box_idx]:
            center_cam = c_cam.mean(axis=0)
            if center_cam[2] > 0.05:
                cu = int(round((center_cam[0] / center_cam[2]) * fx + cx))
                cv_y = int(round((center_cam[1] / center_cam[2]) * fy + cy))
                if 0 <= cu < img_w and 0 <= cv_y < img_h:
                    put_text(
                        viz,
                        texts_3d[box_idx],
                        scale=0.35,
                        font_pt=(cu, cv_y),
                        color=box_color,
                    )

    return viz


def extract_yolo_results(
    results: Any,
    allowed_classes: Optional[Sequence[str]] = DEFAULT_ALLOWED_CLASSES,
    min_conf: float = 0.0,
) -> Tuple[np.ndarray, List[str]]:
    """
    Extract 2D bounding boxes and class labels from Ultralytics YOLO detection results.

    Description:
        Parses an Ultralytics YOLO inference output (`results` list or single `Results` object),
        filters detections to only the classes in `allowed_classes` (defaulting to
        `("person", "bicycle", "car", "motorcycle")`) and optional `min_conf` confidence threshold,
        and returns `(bboxes_2d, labels)` ready to pass directly into `predict_3d_boxes()`.

    Parameters:
        results (Any): Output from a YOLO model call (`results = model_2d(image)` returning a
            list/sequence of `ultralytics.engine.results.Results`, or a single `Results` object
            `results[0]`).
        allowed_classes (Optional[Sequence[str]]): Sequence of class names to keep
            (case-insensitive). If `None`, keeps all detected classes.
            Format: tuple/list of strings.
            Defaults to `("person", "bicycle", "car", "motorcycle")`.
        min_conf (float): Minimum 2D detection confidence score in `[0.0, 1.0]` required to
            keep a detection. Format: float scalar. Defaults to `0.0`.

    Output:
        Tuple[np.ndarray, List[str]]: A 2-tuple `(bboxes_2d, labels)`:
            - `bboxes_2d`: 2D bounding boxes `[x1, y1, x2, y2]` in image pixel coordinates,
              `np.ndarray` of shape `(M, 4)` and `dtype=np.float32` (shape `(0, 4)` if empty).
            - `labels`: List of `M` matched class name strings (e.g., `["car", "person"]`).
    """
    if results is None:
        return np.zeros((0, 4), dtype=np.float32), []

    res = results[0] if isinstance(results, (list, tuple)) else results
    if res is None or getattr(res, "boxes", None) is None or len(res.boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32), []

    xyxy = res.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
    cls_ids = res.boxes.cls.detach().cpu().numpy().astype(np.int64)
    confs = (
        res.boxes.conf.detach().cpu().numpy().astype(np.float32)
        if getattr(res.boxes, "conf", None) is not None
        else np.ones(len(xyxy), dtype=np.float32)
    )
    names_map = getattr(res, "names", {}) or {}
    allowed_set = {str(c).lower() for c in allowed_classes} if allowed_classes is not None else None

    kept_boxes: List[np.ndarray] = []
    kept_labels: List[str] = []
    for box, cls_id, conf in zip(xyxy, cls_ids, confs):
        if float(conf) < float(min_conf):
            continue
        label = str(names_map.get(int(cls_id), str(int(cls_id))))
        if allowed_set is not None and label.lower() not in allowed_set:
            continue
        kept_boxes.append(box)
        kept_labels.append(label)

    if not kept_boxes:
        return np.zeros((0, 4), dtype=np.float32), []

    return np.stack(kept_boxes, axis=0).astype(np.float32, copy=False), kept_labels


# Convenient aliases
get_3d_boxes = predict_3d_boxes
draw_boxes = annotate_image
extract_boxes_and_labels = extract_yolo_results
