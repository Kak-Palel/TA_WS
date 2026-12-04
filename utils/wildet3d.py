"""Drop-in WildDet3D utility wrapper matching ``utils/boxer.py``."""

from __future__ import annotations

import gc
import math
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
from vis4d.op.box.box3d import AxisMode, boxes3d_to_corners
from vis4d.op.geometry.rotation import quaternion_to_matrix

# Ensure local WildDet3D repository is importable cleanly before importing its modules.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_WILDDET3D_ROOT = os.path.join(_PROJECT_ROOT, "WildDet3D")
if _WILDDET3D_ROOT not in sys.path:
    sys.path.insert(0, _WILDDET3D_ROOT)

from wilddet3d import preprocess  # noqa: E402
from wilddet3d.data_types import WildDet3DInput  # noqa: E402
from wilddet3d.depth import LingbotDepthBackend  # noqa: E402
from wilddet3d.depth.depth_fusion import EarlyDepthFusionLingbot  # noqa: E402
from wilddet3d.head import Det3DCoder, RoI2Det3D  # noqa: E402
from wilddet3d.inference import (  # noqa: E402
    WildDet3DPredictor,
    _orig_to_input_hw_box,
    _pairwise_iou,
)
from wilddet3d.model import WildDet3D as _WildDet3DModel  # noqa: E402

from utils.boxer import (  # noqa: E402
    DEFAULT_CAMERA_FOV,
    BoxerBoxes3D,
    _euler_to_rot_mat,
    _parse_intrinsics,
    _resolve_device,
    annotate_image as _boxer_annotate_image,
    extract_boxes_and_labels,
    extract_yolo_results,
)

DEFAULT_WILDDET3D_CKPT = os.path.join(
    _WILDDET3D_ROOT, "ckpt", "wilddet3d_alldata_all_prompt_v1.0.pt"
)

# WildDet3D uses vis4d AxisMode.OPENCV corner order:
#   0:(+l,+h,-w), 1:(+l,+h,+w), 2:(-l,+h,-w), 3:(-l,+h,+w),
#   4:(+l,-h,-w), 5:(+l,-h,+w), 6:(-l,-h,-w), 7:(-l,-h,+w)
# Boxer's BB3D_LINE_ORDERS traces closed bottom (0-1-2-3) and top (4-5-6-7) loops with
# vertical edges (0-4, 1-5, 2-6, 3-7). Reindexing by [2, 0, 1, 3, 6, 4, 5, 7] puts
# bottom (+h) in 0..3 and top (-h) in 4..7 without twisted diagonal edges.
_VIS4D_TO_BOXER_CORNER_ORDER = [2, 0, 1, 3, 6, 4, 5, 7]

_DEFAULT_TEXT_PROMPTS: Tuple[str, ...] = ("person", "bicycle", "car", "motorcycle")

_LOADED_PREDICTOR_CACHE: dict[tuple[str, str, bool, bool, float, float], Any] = {}


def _resolve_torch_dtype(dtype: Optional[Union[str, torch.dtype]], device: str) -> torch.dtype:
    """
    Resolve a precision string or `torch.dtype` to a concrete `torch.dtype` for `device`.

    Parameters:
        dtype (Optional[Union[str, torch.dtype]]): Precision identifier (`"bf16"`, `"fp16"`,
            `"fp32"`, or `torch.dtype`). If `None`, selects `torch.bfloat16` on bf16-capable
            CUDA GPUs, `torch.float16` on older CUDA GPUs, and `torch.float32` on CPU.
        device (str): Target compute device (`"cuda"`, `"mps"`, or `"cpu"`).

    Output:
        torch.dtype: Resolved PyTorch tensor dtype.
    """
    if isinstance(dtype, torch.dtype):
        return dtype
    if dtype is None:
        if device == "cuda" and torch.cuda.is_available():
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.float32

    key = str(dtype).strip().lower()
    mapping = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "half": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    if key not in mapping:
        raise ValueError(f"Unsupported dtype {dtype!r}. Expected 'bf16', 'fp16', or 'fp32'.")
    resolved = mapping[key]
    if device == "cpu" and resolved == torch.float16:
        return torch.float32
    return resolved


def _cast_module_preserving_fp32_norms(module: torch.nn.Module, dtype: torch.dtype) -> None:
    """
    Cast heavy encoder blocks to `dtype` while keeping `Fp32LayerNorm` and heads in float32.

    Description:
        SAM3's transformer decoder (`decoder.py:forward_ffn`) explicitly disables CUDA autocast
        when running FFN linear layers after `Fp32LayerNorm`. Keeping the small decoder/head
        modules (~220 MB) in `float32` while casting the heavy encoder backbones (~2.13 GB in
        bf16: `vision_backbone`, `language_backbone`, `geometry_backend`) prevents Float/BFloat16
        linear mismatches while preserving low memory usage.

    Parameters:
        module (torch.nn.Module): Target WildDet3D model or submodule.
        dtype (torch.dtype): Target floating-point dtype (`torch.bfloat16`, `torch.float16`, or
            `torch.float32`).

    Output:
        None
    """
    if dtype == torch.float32:
        return

    from wilddet3d.model import Fp32LayerNorm

    targets = []
    if getattr(module, "geometry_backend", None) is not None:
        targets.append(module.geometry_backend)
    sam3_mod = getattr(module, "sam3", None)
    backbone = getattr(sam3_mod, "backbone", None) if sam3_mod is not None else None
    if backbone is not None:
        if getattr(backbone, "vision_backbone", None) is not None:
            targets.append(backbone.vision_backbone)
        if getattr(backbone, "language_backbone", None) is not None:
            targets.append(backbone.language_backbone)
    if not targets:
        targets = [module]

    for root in targets:
        for sub in root.modules():
            if isinstance(sub, Fp32LayerNorm):
                sub.float()
                continue
            for param in sub.parameters(recurse=False):
                if param.is_floating_point():
                    param.data = param.data.to(dtype=dtype)
            for buf_name, buf in list(sub.named_buffers(recurse=False)):
                if buf is not None and buf.is_floating_point():
                    sub.register_buffer(buf_name, buf.to(dtype=dtype))


def _normalize_bboxes_to_xyxy(
    bboxes_2d: Union[np.ndarray, Sequence[Any]],
    bbox_format: str = "xyxy",
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Normalize user-provided 2D bounding boxes into `(M, 4)` pixel `[x1, y1, x2, y2]` coordinates.

    Parameters:
        bboxes_2d (Union[np.ndarray, Sequence[Any]]): 2D bounding box(es) of shape `(4,)`, `(5,)`,
            `(M, 4)`, or `(M, 5)` (optional trailing score column).
        bbox_format (str): Coordinate layout of input boxes: `"xyxy"`, `"xywh"`, or `"xxyy"`.

    Output:
        Tuple[np.ndarray, Optional[np.ndarray]]:
            - Normalized `(M, 4)` `float32` array in `[x1, y1, x2, y2]` pixel format.
            - Optional `(M,)` `float32` input confidence scores if a 5th column was provided.
    """
    bb_arr = np.asarray(bboxes_2d, dtype=np.float32)
    if bb_arr.ndim == 1:
        if bb_arr.size == 0:
            return np.zeros((0, 4), dtype=np.float32), None
        if bb_arr.size not in (4, 5):
            raise ValueError(
                f"Expected 1D 'bboxes_2d' of length 4 or 5, got shape {bb_arr.shape}."
            )
        bb_arr = bb_arr[None, :]
    elif bb_arr.ndim != 2 or (bb_arr.shape[0] > 0 and bb_arr.shape[1] not in (4, 5)):
        raise ValueError(
            f"Expected 'bboxes_2d' of shape (M, 4), (M, 5), (4,), or (5,), got {bb_arr.shape}."
        )

    if bb_arr.shape[0] == 0:
        return np.zeros((0, 4), dtype=np.float32), None

    input_scores = bb_arr[:, 4].astype(np.float32) if bb_arr.shape[1] == 5 else None
    coords = bb_arr[:, :4]

    fmt = bbox_format.lower()
    if fmt == "xyxy":
        xyxy = coords
    elif fmt == "xywh":
        xyxy = np.stack(
            [coords[:, 0], coords[:, 1], coords[:, 0] + coords[:, 2], coords[:, 1] + coords[:, 3]],
            axis=-1,
        )
    elif fmt == "xxyy":
        xyxy = coords[:, [0, 2, 1, 3]]
    else:
        raise ValueError(
            f"Unsupported bbox_format {bbox_format!r}. Choose from 'xyxy', 'xywh', or 'xxyy'."
        )
    return xyxy.astype(np.float32, copy=False), input_scores


def _project_pointcloud_to_depth_map(
    pointcloud: np.ndarray,
    img_h: int,
    img_w: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    lidar_offset: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
) -> Optional[np.ndarray]:
    """
    Rasterize a 3D LiDAR point cloud in ROS frame into a sparse `(H, W)` metric depth map.

    Description:
        Applies the camera-to-LiDAR `lidar_offset` (`(x, y, z, r, p, y)`), converts points from
        Camera ROS (`+X` front, `+Y` left, `+Z` up) to Camera Optical (`+X` right, `+Y` down,
        `+Z` front), projects valid points (`z > 0.1` m) onto the image plane using `(fx, fy,
        cx, cy)`, and resolves pixel collisions via nearest-depth z-buffering.

    Parameters:
        pointcloud (np.ndarray): LiDAR points of shape `(N, 3)` (`[x, y, z]`) or `(N, 4)`
            (`[x, y, z, intensity]`) in ROS coordinates.
        img_h (int): Image height in pixels.
        img_w (int): Image width in pixels.
        fx (float): Horizontal focal length in pixels.
        fy (float): Vertical focal length in pixels.
        cx (float): Principal point x-coordinate in pixels.
        cy (float): Principal point y-coordinate in pixels.
        lidar_offset (Sequence[float]): Camera-to-LiDAR 6-DoF offset `(x, y, z, r, p, y)` in
            ROS coordinates. Defaults to `(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)`.

    Output:
        Optional[np.ndarray]: Dense `(img_h, img_w)` `float32` depth map in meters (`0.0` for
        missing pixels), or `None` if no valid points project inside the image bounds.
    """
    pc_arr = np.asarray(pointcloud, dtype=np.float32)
    if pc_arr.ndim != 2 or pc_arr.shape[1] not in (3, 4):
        raise ValueError(
            f"Expected 'pointcloud' to have shape (N, 3) or (N, 4), got {pc_arr.shape}."
        )
    if pc_arr.shape[0] == 0:
        return None

    offset_arr = np.asarray(lidar_offset, dtype=np.float64).flatten()
    if offset_arr.size != 6:
        raise ValueError(
            f"Expected 'lidar_offset' to have 6 elements (x, y, z, r, p, y), got {offset_arr.size}."
        )
    tx, ty, tz, roll, pitch, yaw = [float(v) for v in offset_arr]

    xyz_lidar = pc_arr[:, :3]
    finite_mask = np.isfinite(xyz_lidar).all(axis=1)
    xyz_lidar = xyz_lidar[finite_mask]
    if xyz_lidar.shape[0] == 0:
        return None

    if roll != 0.0 or pitch != 0.0 or yaw != 0.0:
        rot_cam_from_lidar = _euler_to_rot_mat(roll, pitch, yaw)
        xyz_cam_ros = xyz_lidar @ rot_cam_from_lidar.T
    else:
        xyz_cam_ros = xyz_lidar.copy()

    if tx != 0.0 or ty != 0.0 or tz != 0.0:
        xyz_cam_ros[:, 0] += np.float32(tx)
        xyz_cam_ros[:, 1] += np.float32(ty)
        xyz_cam_ros[:, 2] += np.float32(tz)

    # Camera ROS (+X front, +Y left, +Z up) -> Camera Optical (+X right, +Y down, +Z front)
    x_c = -xyz_cam_ros[:, 1]
    y_c = -xyz_cam_ros[:, 2]
    z_c = xyz_cam_ros[:, 0]

    in_front = z_c > 0.1
    if not np.any(in_front):
        return None
    x_c = x_c[in_front]
    y_c = y_c[in_front]
    z_c = z_c[in_front]

    u = np.round((x_c / z_c) * fx + cx).astype(np.int64)
    v = np.round((y_c / z_c) * fy + cy).astype(np.int64)
    inside = (u >= 0) & (u < img_w) & (v >= 0) & (v < img_h)
    if not np.any(inside):
        return None

    u = u[inside]
    v = v[inside]
    z_c = z_c[inside]

    depth_map = np.zeros((img_h, img_w), dtype=np.float32)
    # Paint farthest points first so closer points win on pixel collisions.
    order = np.argsort(-z_c)
    depth_map[v[order], u[order]] = z_c[order]
    return depth_map


def _convert_opencv_boxes3d_to_output(
    boxes3d_cv: torch.Tensor,
    coord_frame: str,
    lidar_offset: Sequence[float],
    return_in_lidar_frame: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert WildDet3D `AxisMode.OPENCV` `(M, 10)` boxes into `(M, 7)` boxes and `(M, 8, 3)` corners.

    Description:
        Takes decoded `(M, 10)` OpenCV camera-frame boxes `[cx, cy, cz, W, L, H, qw, qx, qy, qz]`
        from `WildDet3D`, computes 3D corners in Boxer's `BB3D_LINE_ORDERS` corner indexing, and
        converts both box parameters `[x, y, z, dx, dy, dz, yaw]` and corners into either Camera/
        LiDAR ROS (`+X` front, `+Y` left, `+Z` up) or Camera Optical (`+X` right, `+Y` down,
        `+Z` front) coordinates.

    Parameters:
        boxes3d_cv (torch.Tensor): Decoded 3D boxes of shape `(M, 10)` in `AxisMode.OPENCV`.
        coord_frame (str): Output frame (`"ros"` or `"camera"`).
        lidar_offset (Sequence[float]): Camera-to-LiDAR offset `(x, y, z, r, p, y)` in ROS frame.
        return_in_lidar_frame (bool): If `True` and `coord_frame == "ros"`, undoes `lidar_offset`
            so coordinates match the original LiDAR ROS frame.

    Output:
        Tuple[np.ndarray, np.ndarray]:
            - `boxes_7d`: `(M, 7)` `float32` array `[x, y, z, dx, dy, dz, yaw]`.
            - `corners`: `(M, 8, 3)` `float32` corner array matching Boxer's `BB3D_LINE_ORDERS`.
    """
    num_boxes = int(boxes3d_cv.shape[0])
    if num_boxes == 0:
        return np.zeros((0, 7), dtype=np.float32), np.zeros((0, 8, 3), dtype=np.float32)

    boxes_t = boxes3d_cv.detach().float().cpu()
    # Full 3D corners in Camera Optical (+X right, +Y down, +Z front), reordered to match BB3D_LINE_ORDERS.
    corners_cam = (
        boxes3d_to_corners(boxes_t, AxisMode.OPENCV)[:, _VIS4D_TO_BOXER_CORNER_ORDER, :]
        .numpy()
        .astype(np.float32)
    )
    rot_cam_obj = quaternion_to_matrix(boxes_t[:, 6:10]).numpy().astype(np.float32)  # (M, 3, 3)

    centers_cam = boxes_t[:, 0:3].numpy().astype(np.float32)
    w_dim = boxes_t[:, 3].numpy().astype(np.float32)
    l_dim = boxes_t[:, 4].numpy().astype(np.float32)
    h_dim = boxes_t[:, 5].numpy().astype(np.float32)

    # Local +x_obj in WildDet3D AxisMode.OPENCV has extent `L` (see vis4d boxes3d_to_corners).
    if coord_frame == "ros":
        # Camera Optical (+X_c right, +Y_c down, +Z_c front) -> Camera ROS (+X front, +Y left, +Z up)
        # X_ros = +Z_c, Y_ros = -X_c, Z_ros = -Y_c
        centers_ros = np.stack(
            [centers_cam[:, 2], -centers_cam[:, 0], -centers_cam[:, 1]], axis=-1
        )
        corners_ros = np.stack(
            [corners_cam[..., 2], -corners_cam[..., 0], -corners_cam[..., 1]], axis=-1
        )
        # Heading vector of local +x_obj expressed in Camera ROS
        dir_x_ros = rot_cam_obj[:, 2, 0]
        dir_y_ros = -rot_cam_obj[:, 0, 0]
        yaw_ros = np.arctan2(dir_y_ros, dir_x_ros).astype(np.float32)

        # In ROS box convention (+X local = length L, +Y local = width W, +Z local = height H)
        dims_ros = np.stack([l_dim, w_dim, h_dim], axis=-1).astype(np.float32)

        offset_arr = np.asarray(lidar_offset, dtype=np.float64).flatten()
        if offset_arr.size != 6:
            raise ValueError(
                f"Expected 'lidar_offset' to have 6 elements (x, y, z, r, p, y), got {offset_arr.size}."
            )
        tx, ty, tz, roll, pitch, yaw_off = [float(v) for v in offset_arr]
        has_rot = roll != 0.0 or pitch != 0.0 or yaw_off != 0.0
        has_trans = tx != 0.0 or ty != 0.0 or tz != 0.0

        if return_in_lidar_frame and (has_rot or has_trans):
            rot_cam_from_lidar = (
                _euler_to_rot_mat(roll, pitch, yaw_off) if has_rot else np.eye(3, dtype=np.float32)
            )
            t_vec = np.array([tx, ty, tz], dtype=np.float32)
            centers_ros = ((centers_ros - t_vec) @ rot_cam_from_lidar).astype(np.float32)
            corners_ros = ((corners_ros - t_vec) @ rot_cam_from_lidar).astype(np.float32)
            if has_rot:
                yaw_ros = (yaw_ros - np.float32(yaw_off)).astype(np.float32)

        boxes_7d = np.concatenate([centers_ros, dims_ros, yaw_ros[:, None]], axis=-1).astype(
            np.float32
        )
        return boxes_7d, corners_ros

    # coord_frame == "camera": return OpenCV optical coordinates
    yaw_cam = np.arctan2(rot_cam_obj[:, 2, 0], rot_cam_obj[:, 0, 0]).astype(np.float32)
    dims_cam = np.stack([l_dim, h_dim, w_dim], axis=-1).astype(np.float32)
    boxes_7d = np.concatenate([centers_cam, dims_cam, yaw_cam[:, None]], axis=-1).astype(np.float32)
    return boxes_7d, corners_cam


def _should_enable_low_vram_offload(
    device: str,
    low_vram_offload: Optional[bool],
) -> bool:
    """
    Determine whether sequential CPU<->GPU offloading should be enabled for `device`.

    Parameters:
        device (str): Target compute device (`"cuda"`, `"mps"`, or `"cpu"`).
        low_vram_offload (Optional[bool]): Explicit user override (`True`/`False`) or `None` to
            auto-enable on CUDA GPUs with <= 6 GiB total VRAM.

    Output:
        bool: Whether to offload heavy WildDet3D submodules to CPU between forward stages.
    """
    if not device.startswith("cuda") or not torch.cuda.is_available():
        return False
    if low_vram_offload is not None:
        return bool(low_vram_offload)
    dev_idx = torch.device(device).index or 0
    total_bytes = torch.cuda.get_device_properties(dev_idx).total_memory
    return total_bytes <= 6 * (1024**3)


def _install_low_vram_offload_hooks(wilddet3d_mod: Any, target_device: str) -> None:
    """
    Register forward hooks to stream heavy WildDet3D blocks onto `target_device` one at a time.

    Description:
        Keeps `sam3.backbone.vision_backbone` (~870 MB in bf16), `sam3.backbone.language_backbone`
        (~675 MB), and `geometry_backend` (~613 MB) on CPU until their forward call runs, then
        synchronizes the active CUDA stream and returns them to CPU while leaving lightweight
        grounding/fusion/3D-head modules (~100 MB) resident on GPU.

    Parameters:
        wilddet3d_mod (WildDet3D): Underlying `WildDet3D` module instance.
        target_device (str): Active CUDA device string (e.g. `"cuda"` or `"cuda:0"`).

    Output:
        None
    """
    heavy_modules = []
    if getattr(wilddet3d_mod, "geometry_backend", None) is not None:
        heavy_modules.append(wilddet3d_mod.geometry_backend)
    sam3_mod = getattr(wilddet3d_mod, "sam3", None)
    backbone = getattr(sam3_mod, "backbone", None) if sam3_mod is not None else None
    if backbone is not None:
        if getattr(backbone, "vision_backbone", None) is not None:
            heavy_modules.append(backbone.vision_backbone)
        if getattr(backbone, "language_backbone", None) is not None:
            heavy_modules.append(backbone.language_backbone)

    dev_obj = torch.device(target_device)

    def _wrap_forward(mod: torch.nn.Module) -> None:
        orig_forward = mod.forward

        def _offloaded_forward(*args: Any, **kwargs: Any) -> Any:
            mod.to(dev_obj)
            try:
                return orig_forward(*args, **kwargs)
            finally:
                torch.cuda.current_stream(dev_obj).synchronize()
                mod.to("cpu")
                torch.cuda.empty_cache()

        mod.forward = _offloaded_forward  # type: ignore[method-assign]

    for mod in heavy_modules:
        mod.to("cpu")
        _wrap_forward(mod)


def _move_lightweight_submodules_to_device(wilddet3d_mod: Any, target_device: str) -> None:
    """
    Move lightweight WildDet3D submodules to `target_device` while keeping heavy encoders on CPU.

    Parameters:
        wilddet3d_mod (WildDet3D): Underlying `WildDet3D` module instance.
        target_device (str): Target CUDA device string.

    Output:
        None
    """
    heavy_ids = set()
    if getattr(wilddet3d_mod, "geometry_backend", None) is not None:
        heavy_ids.add(id(wilddet3d_mod.geometry_backend))
    sam3_mod = getattr(wilddet3d_mod, "sam3", None)
    backbone = getattr(sam3_mod, "backbone", None) if sam3_mod is not None else None
    if backbone is not None:
        if getattr(backbone, "vision_backbone", None) is not None:
            heavy_ids.add(id(backbone.vision_backbone))
        if getattr(backbone, "language_backbone", None) is not None:
            heavy_ids.add(id(backbone.language_backbone))

    def _move_recursive(mod: torch.nn.Module) -> None:
        if id(mod) in heavy_ids:
            return
        children = list(mod.children())
        if not children:
            mod.to(target_device)
            return
        # Move direct params/buffers on this container, then recurse on non-heavy children.
        for param in mod.parameters(recurse=False):
            param.data = param.data.to(target_device)
        for buf_name, buf in list(mod.named_buffers(recurse=False)):
            if buf is not None:
                mod.register_buffer(buf_name, buf.to(target_device))
        for child in children:
            _move_recursive(child)

    _move_recursive(wilddet3d_mod)


def _build_cached_predictor(
    ckpt_path: Optional[str] = None,
    device: Optional[str] = None,
    dtype: Optional[Union[str, torch.dtype]] = "bf16",
    canonical_rotation: bool = True,
    use_depth_input_test: bool = True,
    use_predicted_intrinsics: bool = False,
    score_threshold: float = 0.5,
    score_3d_threshold: float = 0.4,
    nms: bool = True,
    iou_threshold: float = 0.6,
    low_vram_offload: Optional[bool] = None,
) -> Tuple[Any, str, torch.dtype]:
    """
    Build or retrieve a cached `WildDet3DPredictor` instance for functional `predict_3d_boxes`.

    Parameters:
        ckpt_path (Optional[str]): Checkpoint file path. Defaults to `DEFAULT_WILDDET3D_CKPT`.
        device (Optional[str]): Compute device (`"cuda"` or `"cpu"`).
        dtype (Optional[Union[str, torch.dtype]]): Parameter/autocast dtype (`"bf16"`, `"fp16"`,
            or `"fp32"`).
        canonical_rotation (bool): Whether canonical rotation normalization is enabled (required for
            released WildDet3D checkpoints).
        use_depth_input_test (bool): Enable sparse depth conditioning when depth is provided.
        use_predicted_intrinsics (bool): Use geometry backend's predicted intrinsics `K_pred`.
        score_threshold (float): Default 2D detection threshold for open-vocabulary text mode.
        score_3d_threshold (float): Default 3D confidence floor for open-vocabulary text mode.
        nms (bool): Apply 2D NMS in standard text-prompt mode.
        iou_threshold (float): NMS IoU threshold.
        low_vram_offload (Optional[bool]): Enable CPU<->GPU sequential offload on <= 6 GB GPUs.

    Output:
        Tuple[WildDet3DPredictor, str, torch.dtype]: Preloaded predictor, resolved device string,
        and resolved `torch.dtype`.
    """
    resolved_ckpt = os.path.abspath(ckpt_path or DEFAULT_WILDDET3D_CKPT)
    resolved_dev = _resolve_device(device)
    resolved_dtype = _resolve_torch_dtype(dtype, resolved_dev)
    use_offload = _should_enable_low_vram_offload(resolved_dev, low_vram_offload)
    cache_key = (
        resolved_ckpt,
        resolved_dev,
        bool(canonical_rotation),
        bool(use_depth_input_test),
        float(score_threshold),
        float(score_3d_threshold),
        bool(use_offload),
    )
    if cache_key in _LOADED_PREDICTOR_CACHE:
        predictor = _LOADED_PREDICTOR_CACHE[cache_key]
        predictor.wilddet3d.use_predicted_intrinsics = bool(use_predicted_intrinsics)
        return predictor, resolved_dev, resolved_dtype

    predictor = _load_wilddet3d_predictor(
        ckpt_path=resolved_ckpt,
        device=resolved_dev,
        dtype=resolved_dtype,
        canonical_rotation=canonical_rotation,
        use_depth_input_test=use_depth_input_test,
        use_predicted_intrinsics=use_predicted_intrinsics,
        score_threshold=score_threshold,
        score_3d_threshold=score_3d_threshold,
        nms=nms,
        iou_threshold=iou_threshold,
        low_vram_offload=use_offload,
    )
    _LOADED_PREDICTOR_CACHE[cache_key] = predictor
    return predictor, resolved_dev, resolved_dtype


def _load_wilddet3d_predictor(
    ckpt_path: str,
    device: str,
    dtype: torch.dtype,
    canonical_rotation: bool = True,
    use_depth_input_test: bool = True,
    use_predicted_intrinsics: bool = False,
    score_threshold: float = 0.5,
    score_3d_threshold: float = 0.4,
    nms: bool = True,
    iou_threshold: float = 0.6,
    low_vram_offload: Optional[bool] = None,
) -> Any:
    """
    Construct and load `WildDet3DPredictor` with low CPU-RAM `mmap` loading and optional GPU offload.

    Description:
        Builds empty `SAM3` and `LingBot-Depth` structures on CPU, casts them immediately to
        `dtype` (`bf16`/`fp16`) *before* opening `ckpt_path`, and copies parameters tensor-by-tensor
        from `torch.load(..., mmap=True)`. This cuts peak system RAM from ~10 GB down to ~2.5 GB
        (critical on 14 GiB / 0-swap hosts). On <= 6 GB GPUs (`low_vram_offload=True`), registers
        sequential CPU<->GPU hooks on the 3 largest encoder blocks.

    Parameters:
        ckpt_path (str): Path to `wilddet3d_*.pt` checkpoint file.
        device (str): Target compute device (`"cuda"` or `"cpu"`).
        dtype (torch.dtype): Weight dtype (`torch.bfloat16`, `torch.float16`, or `torch.float32`).
        canonical_rotation (bool): Enable canonical rotation decoding (`True` for released ckpts).
        use_depth_input_test (bool): Enable optional depth conditioning at inference time.
        use_predicted_intrinsics (bool): Use LingBot-Depth predicted intrinsics instead of input `K`.
        score_threshold (float): Text-mode 2D confidence threshold.
        score_3d_threshold (float): Text-mode 3D confidence floor.
        nms (bool): Enable NMS in standard text mode.
        iou_threshold (float): NMS IoU threshold.
        low_vram_offload (Optional[bool]): Sequential offload toggle (`None` auto-detects <= 6 GB).

    Output:
        WildDet3DPredictor: Loaded model in eval mode ready for inference.
    """
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(
            f"WildDet3D checkpoint not found at {ckpt_path!r}. "
            f"Download it into {os.path.dirname(DEFAULT_WILDDET3D_CKPT)}."
        )

    from mdm.model.v2 import MDMModel
    from sam3.model_builder import build_sam3_image_model

    _orig_from_pretrained = MDMModel.from_pretrained

    @classmethod
    def _from_pretrained_config_only(cls: Any, path: str, **kwargs: Any) -> Any:
        from huggingface_hub import hf_hub_download

        cp = (
            path
            if Path(path).exists()
            else hf_hub_download(repo_id=path, repo_type="model", filename="model.pt", **kwargs)
        )
        cfg_ckpt = torch.load(cp, map_location="cpu", weights_only=True, mmap=True)
        model_cfg = dict(cfg_ckpt["model_config"])
        del cfg_ckpt
        gc.collect()
        return cls(**model_cfg)

    MDMModel.from_pretrained = _from_pretrained_config_only
    try:
        geometry_backend = LingbotDepthBackend(
            pretrained_model="robbyant/lingbot-depth-postrain-dc-vitl14",
            num_tokens=2400,
            target_latent_dim=256,
            depth_loss_weight=1.0,
            silog_loss_weight=0.5,
            monocular_prob=0.7,
            masked_prob=0.2,
            mask_ratio_range=(0.6, 0.9),
            mask_patch_size=14,
            camera_loss_weight=1.0,
            detach_depth_latents=True,
            encoder_freeze_blocks=21,
        )
    finally:
        MDMModel.from_pretrained = _orig_from_pretrained

    box_coder = Det3DCoder(
        ambiguous_rotation=False,
        canonical_rotation=bool(canonical_rotation),
    )
    roi2det3d = RoI2Det3D(
        box_coder=box_coder,
        score_threshold=0.0,
        nms=bool(nms),
        iou_threshold=float(iou_threshold),
    )
    early_depth_fusion = EarlyDepthFusionLingbot(visual_dim=256, depth_dim=256, zero_init=True)
    sam3_model = build_sam3_image_model(
        checkpoint_path=None,
        load_from_HF=False,
        device="cpu",
        eval_mode=False,
        enable_segmentation=False,
    )
    wilddet3d = _WildDet3DModel(
        sam3_model=sam3_model,
        sam3_checkpoint=None,
        box_coder=box_coder,
        geometry_backend=geometry_backend,
        roi2det3d=roi2det3d,
        early_depth_fusion=early_depth_fusion,
        backbone_freeze_blocks=28,
        use_depth_input_test=bool(use_depth_input_test),
        use_predicted_intrinsics=bool(use_predicted_intrinsics),
    )
    wilddet3d.eval()

    # Cast model BEFORE opening the 4.5 GB checkpoint so CPU RAM never holds FP32 model + FP32 ckpt.
    _cast_module_preserving_fp32_norms(wilddet3d, dtype)
    gc.collect()

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
    raw_sd = ckpt.get("state_dict", ckpt)
    target_sd = wilddet3d.state_dict()
    with torch.no_grad():
        for k, v in raw_sd.items():
            clean_k = k[len("model.") :] if k.startswith("model.") else k
            if clean_k in target_sd and isinstance(v, torch.Tensor):
                dst = target_sd[clean_k]
                if dst.shape == v.shape:
                    dst.copy_(v.to(dtype=dst.dtype))
    del raw_sd, ckpt, target_sd
    gc.collect()

    predictor = WildDet3DPredictor(
        wilddet3d,
        score_threshold=float(score_threshold),
        score_3d_threshold=float(score_3d_threshold),
    )
    predictor.eval()

    use_offload = _should_enable_low_vram_offload(device, low_vram_offload)
    if use_offload:
        _move_lightweight_submodules_to_device(wilddet3d, device)
        _install_low_vram_offload_hooks(wilddet3d, device)
    else:
        predictor = predictor.to(device)
    predictor.eval()
    return predictor


def _run_wilddet3d_inference(
    predictor: Any,
    device: str,
    dtype: torch.dtype,
    image: np.ndarray,
    bboxes_2d: Optional[Union[np.ndarray, Sequence[Any]]] = None,
    pointcloud: Optional[np.ndarray] = None,
    lidar_offset: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    fov: float = DEFAULT_CAMERA_FOV,
    intrinsics: Optional[Union[np.ndarray, Sequence[float]]] = None,
    labels: Optional[Union[str, Sequence[str]]] = None,
    thresh2d: float = 0.5,
    thresh3d: Optional[float] = None,
    bbox_format: str = "xyxy",
    image_is_bgr: bool = True,
    coord_frame: str = "ros",
    return_in_lidar_frame: bool = True,
) -> BoxerBoxes3D:
    """
    Core WildDet3D single-image inference routine supporting 2D box prompts and text prompts.

    Description:
        Preprocesses `image` (and optional `pointcloud` rasterized to a sparse `(H, W)` depth map)
        via `wilddet3d.preprocess`. When `bboxes_2d` is provided, runs all `M` box prompts in a
        single batched forward pass using `oracle_eval=True` for 1-to-1 per-box 3D lifting. When
        `bboxes_2d` is `None`, runs open-vocabulary text prompts and filters detections by `thresh2d`
        and `thresh3d`.

    Parameters:
        predictor (WildDet3DPredictor): Preloaded `WildDet3DPredictor` model instance.
        device (str): Compute device (`"cuda"` or `"cpu"`).
        dtype (torch.dtype): Inference autocast dtype (`torch.bfloat16`, `torch.float16`, or
            `torch.float32`).
        image (np.ndarray): Input camera image `(H, W, 3)` (`uint8` or `float32`).
        bboxes_2d (Optional[Union[np.ndarray, Sequence[Any]]]): Optional `(M, 4)`, `(M, 5)`, `(4,)`,
            or `(5,)` 2D boxes. If `None`, runs text-prompted detection.
        pointcloud (Optional[np.ndarray]): Optional `(N, 3)` or `(N, 4)` LiDAR point cloud in ROS
            frame (`+X` front, `+Y` left, `+Z` up).
        lidar_offset (Sequence[float]): 6-DoF camera-to-LiDAR offset `(x, y, z, r, p, y)` in ROS
            frame.
        fov (float): Camera field of view in degrees when `intrinsics` is `None`.
        intrinsics (Optional[Union[np.ndarray, Sequence[float]]]): `(3, 3)` camera matrix `K` or
            `(fx, fy, cx, cy)` tuple.
        labels (Optional[Union[str, Sequence[str]]]): Class labels matching `bboxes_2d`, or text
            prompts when `bboxes_2d` is `None`.
        thresh2d (float): 2D score threshold used when `bboxes_2d` is `None`.
        thresh3d (Optional[float]): Minimum 3D score threshold (`0.0` by default when `bboxes_2d`
            is provided, `0.1` when `bboxes_2d` is `None`).
        bbox_format (str): Format of input `bboxes_2d` (`"xyxy"`, `"xywh"`, or `"xxyy"`).
        image_is_bgr (bool): Whether input `image` uses BGR channel order.
        coord_frame (str): Output frame (`"ros"` or `"camera"`).
        return_in_lidar_frame (bool): Return ROS boxes in LiDAR frame when `lidar_offset != 0`.

    Output:
        BoxerBoxes3D: `(M, 7)` array `[x, y, z, dx, dy, dz, yaw]` with `.corners`, `.bboxes_2d`,
        `.scores`, `.labels`, and `.coord_frame`.
    """
    if image is None or not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected 'image' to be an HxWx3 numpy ndarray.")
    if coord_frame not in ("ros", "camera"):
        raise ValueError(f"Unsupported coord_frame {coord_frame!r}. Expected 'ros' or 'camera'.")

    img_h, img_w = int(image.shape[0]), int(image.shape[1])
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if image_is_bgr else image

    fx_orig, fy_orig, cx_orig, cy_orig = _parse_intrinsics(
        img_w=img_w, img_h=img_h, fov=fov, intrinsics=intrinsics
    )
    k_mat = np.array(
        [[fx_orig, 0.0, cx_orig], [0.0, fy_orig, cy_orig], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )

    depth_map: Optional[np.ndarray] = None
    if pointcloud is not None:
        depth_map = _project_pointcloud_to_depth_map(
            pointcloud=pointcloud,
            img_h=img_h,
            img_w=img_w,
            fx=fx_orig,
            fy=fy_orig,
            cx=cx_orig,
            cy=cy_orig,
            lidar_offset=lidar_offset,
        )

    use_box_prompt = bboxes_2d is not None
    if use_box_prompt:
        bboxes_xyxy_orig, _ = _normalize_bboxes_to_xyxy(bboxes_2d, bbox_format=bbox_format)
        num_boxes = bboxes_xyxy_orig.shape[0]
        if num_boxes == 0:
            return BoxerBoxes3D(
                np.zeros((0, 7), dtype=np.float32),
                coord_frame=coord_frame,
                orig_hw=(img_h, img_w),
                lidar_offset=lidar_offset,
                in_lidar_frame=(coord_frame == "ros" and return_in_lidar_frame),
                intrinsics_k=(fx_orig, fy_orig, cx_orig, cy_orig),
            )
        if labels is None:
            labels2d = ["object"] * num_boxes
        elif isinstance(labels, str):
            labels2d = [labels] * num_boxes
        else:
            labels2d = [str(x) for x in labels]
            if len(labels2d) != num_boxes:
                raise ValueError(
                    f"Length of 'labels' ({len(labels2d)}) must match number of boxes ({num_boxes})."
                )
        effective_thresh3d = 0.0 if thresh3d is None else float(thresh3d)
    else:
        if labels is None:
            text_prompts = list(_DEFAULT_TEXT_PROMPTS)
        elif isinstance(labels, str):
            text_prompts = [labels]
        else:
            text_prompts = [str(x) for x in labels]
            if len(text_prompts) == 0:
                text_prompts = list(_DEFAULT_TEXT_PROMPTS)
        effective_thresh3d = 0.4 if thresh3d is None else float(thresh3d)

    # Preprocess image (+ optional sparse depth) to WildDet3D padded 1008x1008 input
    data = preprocess(img_rgb, intrinsics=k_mat, depth=depth_map)
    images_t = data["images"]
    if images_t.dim() == 3:
        images_t = images_t.unsqueeze(0)
    images_t = images_t.to(device=device, dtype=dtype)

    intrinsics_t = data["intrinsics"]
    if intrinsics_t.dim() == 2:
        intrinsics_t = intrinsics_t.unsqueeze(0)
    intrinsics_t = intrinsics_t.to(device=device, dtype=torch.float32)

    depth_gt_t: Optional[torch.Tensor] = None
    if "depth_gt" in data:
        depth_gt_t = data["depth_gt"]
        if depth_gt_t.dim() == 3:
            depth_gt_t = depth_gt_t.unsqueeze(1)
        depth_gt_t = depth_gt_t.to(device=device, dtype=dtype)

    input_hw = tuple(int(v) for v in data["input_hw"])
    original_hw = tuple(int(v) for v in data["original_hw"])
    padding = tuple(int(v) for v in data["padding"])
    in_h, in_w = input_hw

    wilddet3d_mod = predictor.wilddet3d
    prev_oracle_eval = bool(getattr(wilddet3d_mod, "oracle_eval", False))

    autocast_ctx = (
        torch.autocast(device_type=device, dtype=dtype)
        if (device == "cuda" and dtype in (torch.bfloat16, torch.float16))
        else nullcontext()
    )

    try:
        with torch.inference_mode(), autocast_ctx:
            if use_box_prompt:
                # Encode all M 2D prompts on a single image so backbone/depth run once.
                prompt_strs = [
                    f"geometric: {lab}" if lab and lab != "object" else "geometric"
                    for lab in labels2d
                ]
                unique_texts = list(dict.fromkeys(prompt_strs))
                text_to_id = {txt: idx for idx, txt in enumerate(unique_texts)}
                text_ids = torch.tensor(
                    [text_to_id[txt] for txt in prompt_strs], dtype=torch.long, device=device
                )

                boxes_cxcywh = []
                boxes_input_xyxy = []
                for box_xyxy in bboxes_xyxy_orig.tolist():
                    px1, py1, px2, py2 = _orig_to_input_hw_box(
                        box_xyxy, original_hw=original_hw, padding=padding, input_hw=input_hw
                    )
                    boxes_input_xyxy.append([px1, py1, px2, py2])
                    cx_n = (px1 + px2) * 0.5 / in_w
                    cy_n = (py1 + py2) * 0.5 / in_h
                    w_n = max(1e-4, (px2 - px1) / in_w)
                    h_n = max(1e-4, (py2 - py1) / in_h)
                    boxes_cxcywh.append([cx_n, cy_n, w_n, h_n])

                num_prompts = len(boxes_cxcywh)
                geo_boxes = torch.tensor(boxes_cxcywh, dtype=torch.float32, device=device).unsqueeze(1)
                batch = WildDet3DInput(
                    images=images_t,
                    intrinsics=intrinsics_t,
                    img_ids=torch.zeros(num_prompts, dtype=torch.long, device=device),
                    text_ids=text_ids,
                    unique_texts=unique_texts,
                    geo_boxes=geo_boxes,
                    geo_boxes_mask=torch.zeros(num_prompts, 1, dtype=torch.bool, device=device),
                    geo_box_labels=torch.ones(num_prompts, 1, dtype=torch.long, device=device),
                    original_hw=[original_hw],
                    padding=[padding],
                    depth_gt=depth_gt_t,
                )

                # If WildDet3D returns one prediction per prompt (`oracle_eval=True`), select directly;
                # if it returns flattened proposals, match each prompt box to its best IoU proposal.
                wilddet3d_mod.oracle_eval = True
                output = wilddet3d_mod(batch)
                pred_boxes_2d_in = output.boxes[0]
                pred_boxes_3d = output.boxes3d[0]
                pred_scores = output.scores[0]
                pred_scores_3d = (
                    output.scores_3d[0]
                    if output.scores_3d is not None and len(output.scores_3d) > 0
                    else pred_scores
                )

                if pred_boxes_3d.shape[0] == num_prompts:
                    sel_idx = torch.arange(num_prompts, device=pred_boxes_3d.device)
                elif pred_boxes_3d.shape[0] > 0:
                    prompt_t = torch.tensor(
                        boxes_input_xyxy, dtype=torch.float32, device=pred_boxes_2d_in.device
                    )
                    ious = _pairwise_iou(prompt_t, pred_boxes_2d_in)
                    sel_idx = []
                    for row in range(num_prompts):
                        if ious[row].max() <= 0:
                            sel_idx.append(int(pred_scores.argmax().item()))
                        else:
                            k = min(10, ious.shape[1])
                            _, topk_idx = ious[row].topk(k)
                            best = topk_idx[pred_scores[topk_idx].argmax()]
                            sel_idx.append(int(best.item()))
                    sel_idx = torch.tensor(sel_idx, dtype=torch.long, device=pred_boxes_3d.device)
                else:
                    sel_idx = torch.zeros(0, dtype=torch.long, device=pred_boxes_3d.device)

                if sel_idx.numel() == 0:
                    return BoxerBoxes3D(
                        np.zeros((0, 7), dtype=np.float32),
                        coord_frame=coord_frame,
                        orig_hw=(img_h, img_w),
                        lidar_offset=lidar_offset,
                        in_lidar_frame=(coord_frame == "ros" and return_in_lidar_frame),
                        intrinsics_k=(fx_orig, fy_orig, cx_orig, cy_orig),
                    )

                boxes3d_kept_t = pred_boxes_3d[sel_idx]
                scores_kept_t = pred_scores_3d[sel_idx]
                keep_mask = scores_kept_t.detach().float().cpu().numpy() >= effective_thresh3d
                boxes3d_kept_t = boxes3d_kept_t[torch.as_tensor(keep_mask, device=boxes3d_kept_t.device)]
                scores_kept = scores_kept_t.detach().float().cpu().numpy()[keep_mask].astype(np.float32)
                bboxes_2d_kept = bboxes_xyxy_orig[keep_mask].astype(np.float32)
                labels_kept = [labels2d[i] for i, k in enumerate(keep_mask) if bool(k)]
            else:
                wilddet3d_mod.oracle_eval = False
                prev_score_thresh = float(predictor.score_threshold)
                prev_score3d_thresh = float(predictor.score_3d_threshold)
                predictor.score_threshold = float(thresh2d)
                predictor.score_3d_threshold = float(effective_thresh3d)
                try:
                    depth_kw = {"depth_gt": depth_gt_t} if depth_gt_t is not None else {}
                    out_tuple = predictor(
                        images=images_t,
                        intrinsics=intrinsics_t,
                        input_hw=[input_hw],
                        original_hw=[original_hw],
                        padding=[padding],
                        input_texts=text_prompts,
                        **depth_kw,
                    )
                finally:
                    predictor.score_threshold = prev_score_thresh
                    predictor.score_3d_threshold = prev_score3d_thresh

                boxes_out, boxes3d_out, scores_out, _, scores_3d_out, class_ids_out, _ = out_tuple[:7]
                bboxes_2d_kept = boxes_out[0].detach().float().cpu().numpy().astype(np.float32)
                boxes3d_kept_t = boxes3d_out[0]
                scores_kept = scores_out[0].detach().float().cpu().numpy().astype(np.float32)
                if scores_3d_out is not None and len(scores_3d_out[0]) == len(scores_kept):
                    # Combine/report standalone 3D confidence when present
                    scores_kept = scores_3d_out[0].detach().float().cpu().numpy().astype(np.float32)
                cls_ids_np = class_ids_out[0].detach().cpu().numpy().astype(np.int64)
                labels_kept = [
                    text_prompts[int(c)] if 0 <= int(c) < len(text_prompts) else f"obj_{int(c)}"
                    for c in cls_ids_np
                ]
    finally:
        wilddet3d_mod.oracle_eval = prev_oracle_eval

    if boxes3d_kept_t.shape[0] == 0:
        return BoxerBoxes3D(
            np.zeros((0, 7), dtype=np.float32),
            coord_frame=coord_frame,
            orig_hw=(img_h, img_w),
            lidar_offset=lidar_offset,
            in_lidar_frame=(coord_frame == "ros" and return_in_lidar_frame),
            intrinsics_k=(fx_orig, fy_orig, cx_orig, cy_orig),
        )

    boxes_7d, corners_out = _convert_opencv_boxes3d_to_output(
        boxes3d_cv=boxes3d_kept_t,
        coord_frame=coord_frame,
        lidar_offset=lidar_offset,
        return_in_lidar_frame=return_in_lidar_frame,
    )

    return BoxerBoxes3D(
        boxes_7d=boxes_7d,
        corners=corners_out,
        bboxes_2d=bboxes_2d_kept,
        scores=scores_kept,
        labels=labels_kept,
        coord_frame=coord_frame,
        obbs_tw=None,
        cam_tw=None,
        t_world_rig=None,
        orig_hw=(img_h, img_w),
        lidar_offset=lidar_offset,
        in_lidar_frame=(coord_frame == "ros" and return_in_lidar_frame),
        intrinsics_k=(fx_orig, fy_orig, cx_orig, cy_orig),
    )


class WilDet3D:
    """
    YOLO-style wrapper around AllenAI's `WildDet3D` for 2D-prompted or text-prompted 3D detection.

    Description:
        Drop-in replacement for `utils.boxer.Boxer`: loads the `WildDet3D` checkpoint once at
        initialization (before any inference loop) and runs `__call__` / `predict` per frame with
        optional 2D boxes and optional sparse LiDAR `pointcloud` depth conditioning.

    Example:
        ```python
        from utils.wildet3d import WilDet3D, annotate_image, extract_yolo_results

        model_3d = WilDet3D()
        boxes_3d = model_3d(
            rectified, boxes, pointcloud=cropped_pcd_np, lidar_offset=lidar_offset, labels=labels
        )
        vis_img = annotate_image(rectified, boxes_3d, draw_2d=False)
        ```
    """

    def __init__(
        self,
        ckpt_path: Optional[str] = None,
        device: Optional[str] = None,
        fov: float = DEFAULT_CAMERA_FOV,
        intrinsics: Optional[Union[np.ndarray, Sequence[float]]] = None,
        use_predicted_intrinsics: bool = False,
        thresh2d: float = 0.5,
        thresh3d: Optional[float] = None,
        nms: bool = True,
        iou_threshold: float = 0.6,
        canonical_rotation: bool = True,
        use_depth_input_test: bool = True,
        dtype: Optional[Union[str, torch.dtype]] = "bf16",
        low_vram_offload: Optional[bool] = None,
        bbox_format: str = "xyxy",
        image_is_bgr: bool = True,
        coord_frame: str = "ros",
        return_in_lidar_frame: bool = True,
        warmup: bool = False,
    ) -> None:
        """
        Initialize and load the `WildDet3D` model onto the target device.

        Parameters:
            ckpt_path (Optional[str]): Path to a `WildDet3D` `.pt` checkpoint. Defaults to
                `WildDet3D/ckpt/wilddet3d_alldata_all_prompt_v1.0.pt`.
            device (Optional[str]): Compute device (`"cuda"` or `"cpu"`). Auto-selects CUDA if
                available. Defaults to `None`.
            fov (float): Default horizontal/major camera FOV in degrees when `intrinsics` is `None`.
                Defaults to `120.0`.
            intrinsics (Optional[Union[np.ndarray, Sequence[float]]]): Default `(3, 3)` camera
                matrix `K` or `(fx, fy, cx, cy)`. Defaults to `None`.
            use_predicted_intrinsics (bool): Whether to let WildDet3D's LingBot-Depth head predict
                camera intrinsics instead of using `intrinsics`/`fov`. Defaults to `False`.
            thresh2d (float): Default 2D detection threshold when `bboxes_2d=None` (text mode).
                Defaults to `0.5`.
            thresh3d (Optional[float]): Default 3D confidence floor (`None` uses `0.0` for explicit
                2D box prompts and `0.4` for text prompts). Defaults to `None`.
            nms (bool): Enable 2D NMS in text-prompted mode. Defaults to `True`.
            iou_threshold (float): IoU threshold for 2D NMS in text-prompted mode. Defaults to `0.6`.
            canonical_rotation (bool): Enable canonical rotation decoding (`True` required for
                released WildDet3D checkpoints). Defaults to `True`.
            use_depth_input_test (bool): Feed optional LiDAR sparse depth into LingBot-Depth when
                `pointcloud` is provided (still runs monocularly when `pointcloud=None`). Defaults
                to `True`.
            dtype (Optional[Union[str, torch.dtype]]): Parameter & autocast precision (`"bf16"`,
                `"fp16"`, `"fp32"`, or `None` to auto-select). Defaults to `"bf16"`.
            low_vram_offload (Optional[bool]): Keep heavy encoder blocks on CPU between stages to
                fit inside <= 6 GB VRAM GPUs. If `None`, auto-enables when VRAM <= 6 GiB. Defaults
                to `None`.
            bbox_format (str): Default format for input `bboxes_2d` (`"xyxy"`, `"xywh"`, `"xxyy"`).
                Defaults to `"xyxy"`.
            image_is_bgr (bool): Whether input images are OpenCV BGR (`True`) or RGB (`False`).
                Defaults to `True`.
            coord_frame (str): Default output coordinate frame (`"ros"` or `"camera"`). Defaults to
                `"ros"`.
            return_in_lidar_frame (bool): Whether ROS outputs are transformed into the LiDAR frame
                by undoing `lidar_offset`. Defaults to `True`.
            warmup (bool): Whether to run a single dummy image pass at init time. Defaults to
                `False`.

        Output:
            None
        """
        self.ckpt_path: str = os.path.abspath(ckpt_path or DEFAULT_WILDDET3D_CKPT)
        self.device: str = _resolve_device(device)
        self.dtype: torch.dtype = _resolve_torch_dtype(dtype, self.device)
        self.low_vram_offload: bool = _should_enable_low_vram_offload(self.device, low_vram_offload)
        self.fov: float = float(fov)
        self.intrinsics = intrinsics
        self.use_predicted_intrinsics: bool = bool(use_predicted_intrinsics)
        self.thresh2d: float = float(thresh2d)
        self.thresh3d: Optional[float] = thresh3d
        self.nms: bool = bool(nms)
        self.iou_threshold: float = float(iou_threshold)
        self.canonical_rotation: bool = bool(canonical_rotation)
        self.use_depth_input_test: bool = bool(use_depth_input_test)
        self.bbox_format: str = bbox_format
        self.image_is_bgr: bool = bool(image_is_bgr)
        self.coord_frame: str = coord_frame
        self.return_in_lidar_frame: bool = bool(return_in_lidar_frame)

        self.predictor = _load_wilddet3d_predictor(
            ckpt_path=self.ckpt_path,
            device=self.device,
            dtype=self.dtype,
            canonical_rotation=self.canonical_rotation,
            use_depth_input_test=self.use_depth_input_test,
            use_predicted_intrinsics=self.use_predicted_intrinsics,
            score_threshold=self.thresh2d,
            score_3d_threshold=0.4 if self.thresh3d is None else float(self.thresh3d),
            nms=self.nms,
            iou_threshold=self.iou_threshold,
            low_vram_offload=self.low_vram_offload,
        )

        if warmup:
            self._warmup()

    def _warmup(self) -> None:
        """
        Run a lightweight dummy inference pass to initialize CUDA/cuDNN/flash kernels.

        Parameters:
            None

        Output:
            None
        """
        dummy_img = np.zeros((256, 256, 3), dtype=np.uint8)
        dummy_box = np.array([[32.0, 32.0, 128.0, 128.0]], dtype=np.float32)
        _ = self.predict(dummy_img, dummy_box, labels=["car"])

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
        Predict 3D oriented bounding boxes for `image` using `WildDet3D`.

        Description:
            Mirrors `utils.boxer.Boxer.predict`. When `bboxes_2d` is supplied, performs 1-to-1
            box-prompted 3D lifting for every 2D box (optionally using `labels` such as
            `"geometric: car"` conditioning). When `bboxes_2d` is `None`, performs open-vocabulary
            text-prompted 3D detection (`labels` or `("person", "bicycle", "car", "motorcycle")`).
            When `pointcloud` is provided, projects ROS-frame LiDAR points into a sparse depth
            map for LingBot-Depth metric depth conditioning.

        Parameters:
            image (np.ndarray): Input camera image `(H, W, 3)` (`dtype=np.uint8`, BGR by default).
            bboxes_2d (Optional[Union[np.ndarray, Sequence[Any]]]): Optional 2D boxes `(M, 4)`,
                `(M, 5)`, `(4,)`, or `(5,)`. If `None`, runs text-prompted detection.
            pointcloud (Optional[np.ndarray]): Optional LiDAR points `(N, 3)` or `(N, 4)` in ROS
                frame (`+X` front, `+Y` left, `+Z` up).
            lidar_offset (Sequence[float]): 6-DoF camera-to-LiDAR offset `(x, y, z, r, p, y)` in
                ROS frame. Defaults to `(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)`.
            fov (Optional[float]): Camera FOV in degrees (defaults to `self.fov`).
            intrinsics (Optional[Union[np.ndarray, Sequence[float]]]): `(3, 3)` matrix `K` or
                `(fx, fy, cx, cy)` (defaults to `self.intrinsics`).
            labels (Optional[Union[str, Sequence[str]]]): Labels corresponding to `bboxes_2d`, or
                open-vocabulary text prompts when `bboxes_2d` is `None`.
            thresh2d (Optional[float]): 2D confidence floor for text mode (defaults to `self.thresh2d`).
            thresh3d (Optional[float]): 3D confidence floor (defaults to `self.thresh3d`).
            bbox_format (Optional[str]): Input 2D box layout (`"xyxy"`, `"xywh"`, `"xxyy"`).
            image_is_bgr (Optional[bool]): BGR flag (defaults to `self.image_is_bgr`).
            coord_frame (Optional[str]): Output frame `"ros"` or `"camera"`.
            return_in_lidar_frame (Optional[bool]): Undo `lidar_offset` on ROS output.

        Output:
            BoxerBoxes3D: `(M, 7)` `float32` array `[x, y, z, dx, dy, dz, yaw]` with `.corners`
            `(M, 8, 3)`, `.bboxes_2d` `(M, 4)`, `.scores` `(M,)`, `.labels`, and `.coord_frame`.
        """
        return _run_wilddet3d_inference(
            predictor=self.predictor,
            device=self.device,
            dtype=self.dtype,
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
        Callable alias for `WilDet3D.predict()` supporting `model_3d(image, bboxes_2d, ...)` usage.

        Parameters:
            Same as `WilDet3D.predict()`.

        Output:
            BoxerBoxes3D: `(M, 7)` array `[x, y, z, dx, dy, dz, yaw]` with `.corners`, `.bboxes_2d`,
            `.scores`, and `.labels`.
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


# Accept both spellings seamlessly (`WilDet3D` requested by user, `WildDet3D` repo name)
WildDet3D = WilDet3D


def predict_3d_boxes(
    image: np.ndarray,
    bboxes_2d: Optional[Union[np.ndarray, Sequence[Any]]] = None,
    pointcloud: Optional[np.ndarray] = None,
    lidar_offset: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    fov: float = DEFAULT_CAMERA_FOV,
    intrinsics: Optional[Union[np.ndarray, Sequence[float]]] = None,
    labels: Optional[Union[str, Sequence[str]]] = None,
    thresh2d: float = 0.5,
    thresh3d: Optional[float] = None,
    bbox_format: str = "xyxy",
    image_is_bgr: bool = True,
    coord_frame: str = "ros",
    return_in_lidar_frame: bool = True,
    ckpt_path: Optional[str] = None,
    device: Optional[str] = None,
    dtype: Optional[Union[str, torch.dtype]] = "bf16",
) -> BoxerBoxes3D:
    """
    Functional API to predict 3D oriented bounding boxes with WildDet3D (cached model load).

    Description:
        Matches `utils.boxer.predict_3d_boxes()` while using a cached `WildDet3DPredictor` model.
        For tight loops, prefer instantiating `WilDet3D()` once before the loop and calling it
        per frame.

    Parameters:
        image (np.ndarray): Input camera image `(H, W, 3)` (`dtype=np.uint8`, BGR by default).
        bboxes_2d (Optional[Union[np.ndarray, Sequence[Any]]]): Optional 2D boxes `(M, 4)`, `(4,)`,
            etc. If `None`, runs text-prompted WildDet3D detection.
        pointcloud (Optional[np.ndarray]): Optional LiDAR point cloud `(N, 3)` or `(N, 4)` in ROS
            frame (`+X` front, `+Y` left, `+Z` up).
        lidar_offset (Sequence[float]): 6-DoF camera-to-LiDAR offset `(x, y, z, r, p, y)`.
        fov (float): Camera FOV in degrees when `intrinsics` is `None`. Defaults to `120.0`.
        intrinsics (Optional[Union[np.ndarray, Sequence[float]]]): `(3, 3)` camera matrix `K` or
            `(fx, fy, cx, cy)`.
        labels (Optional[Union[str, Sequence[str]]]): Per-box labels or open-vocab text prompts.
        thresh2d (float): 2D score threshold for text mode. Defaults to `0.5`.
        thresh3d (Optional[float]): Minimum 3D confidence floor (`0.0` with `bboxes_2d`, `0.4`
            without).
        bbox_format (str): 2D box format (`"xyxy"`, `"xywh"`, `"xxyy"`). Defaults to `"xyxy"`.
        image_is_bgr (bool): Whether `image` is OpenCV BGR. Defaults to `True`.
        coord_frame (str): Output frame (`"ros"` or `"camera"`). Defaults to `"ros"`.
        return_in_lidar_frame (bool): Undo `lidar_offset` on ROS boxes. Defaults to `True`.
        ckpt_path (Optional[str]): Path to WildDet3D checkpoint `.pt`. Defaults to
            `DEFAULT_WILDDET3D_CKPT`.
        device (Optional[str]): Device (`"cuda"` or `"cpu"`).
        dtype (Optional[Union[str, torch.dtype]]): Weight/autocast dtype (`"bf16"`, `"fp16"`,
            `"fp32"`). Defaults to `"bf16"`.

    Output:
        BoxerBoxes3D: `(M, 7)` array `[x, y, z, dx, dy, dz, yaw]` with `.corners`, `.bboxes_2d`,
        `.scores`, and `.labels`.
    """
    predictor, resolved_dev, resolved_dtype = _build_cached_predictor(
        ckpt_path=ckpt_path,
        device=device,
        dtype=dtype,
    )
    return _run_wilddet3d_inference(
        predictor=predictor,
        device=resolved_dev,
        dtype=resolved_dtype,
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
    boxes: Optional[Union[BoxerBoxes3D, np.ndarray]] = None,
    bboxes_2d: Optional[Union[np.ndarray, Sequence[Any]]] = None,
    labels: Optional[Sequence[str]] = None,
    scores: Optional[Sequence[float]] = None,
    fov: float = DEFAULT_CAMERA_FOV,
    intrinsics: Optional[Union[np.ndarray, Sequence[float]]] = None,
    lidar_offset: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    coord_frame: str = "ros",
    boxes_in_lidar_frame: bool = True,
    draw_3d: bool = True,
    draw_2d: bool = False,
    draw_axes: bool = True,
    thickness: int = 2,
    color: Optional[Tuple[int, int, int]] = None,
) -> np.ndarray:
    """
    Draw projected 3D oriented bounding boxes and/or 2D boxes onto an OpenCV image.

    Description:
        Wraps `utils.boxer.annotate_image` while ensuring WildDet3D predictions (which carry full
        3D pitch/roll/yaw quaternions in `boxes.corners` rather than Boxer's `ObbTW`) render using
        their exact 3D corners `(M, 8, 3)` instead of a yaw-only approximation.

    Parameters:
        image (np.ndarray): Base camera image `(H, W, 3)` (`dtype=np.uint8`, BGR or RGB).
        boxes (Optional[Union[BoxerBoxes3D, np.ndarray]]): `BoxerBoxes3D` output from `WilDet3D`,
            or raw `(M, 7)` / `(M, 8, 3)` / `(M, 4)` array.
        bboxes_2d (Optional[Union[np.ndarray, Sequence[Any]]]): Optional 2D boxes `(M, 4)` to draw
            when `draw_2d=True`.
        labels (Optional[Sequence[str]]): Optional label strings overriding `boxes.labels`.
        scores (Optional[Sequence[float]]): Optional confidence scores overriding `boxes.scores`.
        fov (float): Camera FOV in degrees if intrinsics cannot be inferred from `boxes`.
        intrinsics (Optional[Union[np.ndarray, Sequence[float]]]): `(3, 3)` `K` or `(fx, fy, cx,
            cy)` tuple.
        lidar_offset (Sequence[float]): Camera-to-LiDAR offset `(x, y, z, r, p, y)` if not embedded
            in `boxes`.
        coord_frame (str): Coordinate frame (`"ros"` or `"camera"`). Defaults to `"ros"`.
        boxes_in_lidar_frame (bool): Whether ROS boxes live in the LiDAR frame. Defaults to `True`.
        draw_3d (bool): Draw 3D wireframes. Defaults to `True`.
        draw_2d (bool): Draw 2D bounding boxes. Defaults to `False`.
        draw_axes (bool): Color-code local orientation axes on each 3D box. Defaults to `True`.
        thickness (int): Wireframe line thickness in pixels. Defaults to `2`.
        color (Optional[Tuple[int, int, int]]): Optional fixed BGR color override; otherwise colored
            by confidence score.

    Output:
        np.ndarray: Annotated image copy of shape `(H, W, 3)` and `dtype=np.uint8`.
    """
    boxes_for_render = boxes
    if (
        isinstance(boxes, BoxerBoxes3D)
        and getattr(boxes, "_obbs_tw", None) is None
        and draw_3d
    ):
        # Preserve exact full-3D (pitch/roll/yaw) corners computed from WildDet3D quaternions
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
        coord_frame = getattr(boxes, "coord_frame", coord_frame)
        boxes_in_lidar_frame = getattr(boxes, "_in_lidar_frame", boxes_in_lidar_frame)
        boxes_for_render = boxes.corners

    return _boxer_annotate_image(
        image=image,
        boxes=boxes_for_render,
        bboxes_2d=bboxes_2d,
        labels=labels,
        scores=scores,
        fov=fov,
        intrinsics=intrinsics,
        lidar_offset=lidar_offset,
        coord_frame=coord_frame,
        boxes_in_lidar_frame=boxes_in_lidar_frame,
        draw_3d=draw_3d,
        draw_2d=draw_2d,
        draw_axes=draw_axes,
        thickness=thickness,
        color=color,
    )


get_3d_boxes = predict_3d_boxes
draw_boxes = annotate_image

__all__ = [
    "DEFAULT_CAMERA_FOV",
    "DEFAULT_WILDDET3D_CKPT",
    "BoxerBoxes3D",
    "WilDet3D",
    "WildDet3D",
    "predict_3d_boxes",
    "annotate_image",
    "extract_yolo_results",
    "extract_boxes_and_labels",
    "get_3d_boxes",
    "draw_boxes",
]
