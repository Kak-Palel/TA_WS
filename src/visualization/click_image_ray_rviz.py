"""
Interactive Image-Click to RViz2 3D Ray Projection Tool.

Click anywhere on the rectified camera image to project that pixel `(u, v)` back into
a 3D ray in the LiDAR coordinate frame and publish it as a ROS2 `MarkerArray` line into
RViz2 alongside the point cloud.
"""

from __future__ import annotations

import argparse
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2 as cv
import numpy as np
import open3d as o3d
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from visualization_msgs.msg import MarkerArray

from utils.leopard_camera import (
    DEFAULT_CAMERA_CALIB_YAML,
    DEFAULT_LIDAR_OFFSET,
    DEFAULT_OCAM_CALIB_JSON,
    DEFAULT_PINHOLE_FOCAL,
    Ocam,
    PinholeYamlCamera,
    euler_to_rot_mat,
    load_camera_model,
)
from utils.lidar import publish_pcl, publish_ray

DEFAULT_DATA_DIR = "/home/olel/Projects/TA/data/mykitti_cvat/"
DEFAULT_CALIB_YAML = DEFAULT_CAMERA_CALIB_YAML
DEFAULT_CALIB_JSON = DEFAULT_OCAM_CALIB_JSON
_euler_to_rot_mat = euler_to_rot_mat


def pixel_to_lidar_ray(
    u: float,
    v: float,
    ocam: Ocam,
    lidar_offset: Sequence[float] = DEFAULT_LIDAR_OFFSET,
    ray_length: float = 40.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Back-project a rectified image pixel `(u, v)` into a 3D ray in the LiDAR ROS frame.

    Description:
        Uses the rectified pinhole camera intrinsics `(fx, fy, cx, cy)` from `ocam` to map `(u, v)`
        to a unit ray in Camera Optical coordinates (`+X` right, `+Y` down, `+Z` front), converts to
        Camera ROS (`+X` front, `+Y` left, `+Z` up), and applies the inverse camera-to-LiDAR
        extrinsic `lidar_offset = (x, y, z, r, p, y)` (`p_lidar = R^T @ (p_cam_ros - t)`).

    Parameters:
        u (float): Horizontal pixel coordinate in the rectified image.
        v (float): Vertical pixel coordinate in the rectified image.
        ocam (Ocam): Calibrated `Ocam` instance with built rectification maps / intrinsics.
        lidar_offset (Sequence[float]): 6-DoF extrinsic offset `(x, y, z, r, p, y)` where
            `p_cam_ros = R @ p_lidar + [x, y, z]`. Defaults to `DEFAULT_LIDAR_OFFSET`.
        ray_length (float): Length of the projected ray segment in meters. Defaults to `40.0`.

    Output:
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            - `origin_lidar`: `(3,)` `float32` camera optical center in LiDAR ROS frame.
            - `dir_lidar`: `(3,)` `float32` unit ray direction in LiDAR ROS frame.
            - `p_start`: `(3,)` `float32` ray start point (`origin_lidar`).
            - `p_end`: `(3,)` `float32` ray end point (`origin_lidar + ray_length * dir_lidar`).
    """
    if ocam.focal_length <= 0.0:
        ocam.build_rectify_maps()

    fx = float(ocam.focal_length)
    fy = float(ocam.focal_length)
    cx = float(ocam.cx)
    cy = float(ocam.cy)

    # Rectified pixel -> unit ray in Camera Optical (+X right, +Y down, +Z front)
    ray_opt = np.array([(float(u) - cx) / fx, (float(v) - cy) / fy, 1.0], dtype=np.float64)
    ray_opt /= np.linalg.norm(ray_opt)

    # Camera Optical -> Camera ROS (+X front, +Y left, +Z up)
    dir_cam_ros = np.array([ray_opt[2], -ray_opt[0], -ray_opt[1]], dtype=np.float64)

    offset_arr = np.asarray(lidar_offset, dtype=np.float64).flatten()
    if offset_arr.size != 6:
        raise ValueError(f"Expected 6-element 'lidar_offset', got {offset_arr.size}.")
    tx, ty, tz, roll, pitch, yaw = [float(val) for val in offset_arr]
    rot_cam_from_lidar = _euler_to_rot_mat(roll, pitch, yaw)
    t_vec = np.array([tx, ty, tz], dtype=np.float64)

    # Inverse extrinsic: p_lidar = R^T @ (p_cam_ros - t)
    origin_lidar = rot_cam_from_lidar.T @ (-t_vec)
    dir_lidar = rot_cam_from_lidar.T @ dir_cam_ros
    dir_lidar /= np.linalg.norm(dir_lidar)

    p_start = origin_lidar.astype(np.float32)
    p_end = (origin_lidar + float(ray_length) * dir_lidar).astype(np.float32)
    return (
        origin_lidar.astype(np.float32),
        dir_lidar.astype(np.float32),
        p_start,
        p_end,
    )


def find_closest_lidar_point_along_ray(
    pointcloud: np.ndarray,
    origin_lidar: np.ndarray,
    dir_lidar: np.ndarray,
    max_angle_deg: float = 1.5,
    min_depth: float = 0.5,
) -> Tuple[Optional[np.ndarray], Optional[float], Optional[float]]:
    """
    Find the nearest LiDAR point within a narrow angular cone around the clicked 3D ray.

    Parameters:
        pointcloud (np.ndarray): LiDAR points of shape `(N, 3)` or `(N, 4)` in LiDAR ROS frame.
        origin_lidar (np.ndarray): `(3,)` ray origin in LiDAR ROS frame.
        dir_lidar (np.ndarray): `(3,)` unit ray direction in LiDAR ROS frame.
        max_angle_deg (float): Maximum angular separation from the ray in degrees. Defaults to `1.5`.
        min_depth (float): Minimum distance along the ray in meters. Defaults to `0.5`.

    Output:
        Tuple[Optional[np.ndarray], Optional[float], Optional[float]]:
            - `hit_point`: Closest `(3,)` point in LiDAR ROS frame inside the cone, or `None`.
            - `depth_m`: Forward distance along the ray in meters, or `None`.
            - `perp_err_m`: Orthogonal distance from the ray to `hit_point` in meters, or `None`.
    """
    if pointcloud is None or pointcloud.shape[0] == 0:
        return None, None, None

    pts = np.asarray(pointcloud[:, :3], dtype=np.float64)
    rel = pts - origin_lidar.astype(np.float64)[None, :]
    t_along = rel @ dir_lidar.astype(np.float64)
    valid = t_along > float(min_depth)
    if not np.any(valid):
        return None, None, None

    rel_v = rel[valid]
    t_v = t_along[valid]
    pts_v = pts[valid]
    perp_vec = rel_v - t_v[:, None] * dir_lidar.astype(np.float64)[None, :]
    perp_dist = np.linalg.norm(perp_vec, axis=1)

    max_tan = math.tan(math.radians(float(max_angle_deg)))
    in_cone = perp_dist <= (t_v * max_tan)
    if not np.any(in_cone):
        return None, None, None

    cone_pts = pts_v[in_cone]
    cone_t = t_v[in_cone]
    cone_perp = perp_dist[in_cone]

    nearest_idx = int(np.argmin(cone_t))
    return (
        cone_pts[nearest_idx].astype(np.float32),
        float(cone_t[nearest_idx]),
        float(cone_perp[nearest_idx]),
    )


def _list_frame_indices(data_dir: str) -> List[int]:
    """
    Discover sorted integer frame indices present in `data_dir/pointcloud/*.pcd`.

    Parameters:
        data_dir (str): Dataset directory containing `pointcloud/` and `related_images/`.

    Output:
        List[int]: Sorted list of integer frame IDs.
    """
    pcd_dir = os.path.join(data_dir, "pointcloud")
    if not os.path.isdir(pcd_dir):
        raise FileNotFoundError(f"Point cloud directory not found: {pcd_dir}")
    indices = []
    for name in os.listdir(pcd_dir):
        if name.endswith(".pcd"):
            stem = os.path.splitext(name)[0]
            if stem.isdigit():
                indices.append(int(stem))
    indices.sort()
    if not indices:
        raise RuntimeError(f"No numbered .pcd files found in {pcd_dir}")
    return indices


def _load_frame(
    data_dir: str,
    frame_idx: int,
    cam_model: Any,
    lidar_offset: Sequence[float],
    crop_pov: bool,
    pcd_idx: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load and rectify the camera image and load (optionally POV-crop) the LiDAR point cloud.

    Parameters:
        data_dir (str): Root dataset directory.
        frame_idx (int): Integer image frame index (e.g. `150` -> `000150`).
        cam_model (Any): Calibrated `PinholeYamlCamera` or `Ocam` instance.
        lidar_offset (Sequence[float]): 6-DoF camera-to-LiDAR offset.
        crop_pov (bool): Whether to crop the point cloud to the camera POV.
        pcd_idx (Optional[int]): Optional override integer frame index for `.pcd`
            loading (used when compensating image-to-LiDAR timestamp skew).

    Output:
        Tuple[np.ndarray, np.ndarray]: `(rectified_bgr, pointcloud_np)`.
    """
    img_str = str(frame_idx).zfill(6)
    pcd_str = str(frame_idx if pcd_idx is None else pcd_idx).zfill(6)
    img_path = os.path.join(data_dir, "related_images", f"{img_str}_pcd", f"{img_str}.png")
    pcd_path = os.path.join(data_dir, "pointcloud", f"{pcd_str}.pcd")

    raw_img = cv.imread(img_path)
    if raw_img is None:
        raise FileNotFoundError(f"Image not found: {img_path}")
    rectified = cam_model.calibrate(raw_img)

    pcd = o3d.io.read_point_cloud(pcd_path)
    pcd_np = np.asarray(pcd.points, dtype=np.float32)
    if crop_pov:
        pcd_np = cam_model.crop_pointcloud_to_pov(pcd_np, lidar_offset=lidar_offset)
    return rectified, pcd_np


def _overlay_lidar_points(
    image: np.ndarray,
    pointcloud: np.ndarray,
    cam_model: Any,
    lidar_offset: Sequence[float],
    min_z: float = -1.75,
    max_depth: float = 28.0,
) -> np.ndarray:
    """
    Project depth-colored LiDAR points onto the rectified image for calibration verification.

    Parameters:
        image (np.ndarray): Rectified BGR image `(H, W, 3)`.
        pointcloud (np.ndarray): LiDAR points `(N, 3+)` in LiDAR ROS frame.
        cam_model (Any): Camera model with `cx`, `cy`, `focal_length`.
        lidar_offset (Sequence[float]): 6-DoF camera-to-LiDAR extrinsic offset.
        min_z (float): Minimum LiDAR Z height to draw (filters flat asphalt clutter).
        max_depth (float): Maximum camera-frame forward depth in meters.

    Output:
        np.ndarray: Copy of `image` with projected LiDAR points drawn.
    """
    if pointcloud is None or len(pointcloud) == 0:
        return image
    vis = image.copy()
    pts = np.asarray(pointcloud[:, :3], dtype=np.float64)
    pts = pts[pts[:, 2] >= min_z]
    if len(pts) == 0:
        return vis

    tx, ty, tz, roll, pitch, yaw = [float(v) for v in lidar_offset]
    rot = _euler_to_rot_mat(roll, pitch, yaw)
    cam_ros = (pts @ rot.T) + np.array([tx, ty, tz], dtype=np.float64)
    depth = cam_ros[:, 0]
    valid = (depth > 0.5) & (depth <= max_depth)
    if not np.any(valid):
        return vis

    cam_v = cam_ros[valid]
    d_v = depth[valid]
    u = np.round(float(cam_model.cx) + float(cam_model.focal_length) * (-cam_v[:, 1] / d_v)).astype(np.int32)
    v = np.round(float(cam_model.cy) + float(cam_model.focal_length) * (-cam_v[:, 2] / d_v)).astype(np.int32)

    h, w = vis.shape[:2]
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u, v, d_v = u[inside], v[inside], d_v[inside]

    # Color ramp from near (red) to far (blue/cyan) cleanly with vectorized NumPy indexing.
    t = np.clip((d_v - 3.0) / 14.0, 0.0, 1.0)
    b = (255.0 * t).astype(np.uint8)
    g = (255.0 * (1.0 - np.abs(t - 0.5) * 2.0)).astype(np.uint8)
    r = (255.0 * (1.0 - t)).astype(np.uint8)
    colors = np.stack([b, g, r], axis=1)
    for du, dv in ((0, 0), (1, 0), (0, 1), (1, 1)):
        uu = np.clip(u + du, 0, w - 1)
        vv = np.clip(v + dv, 0, h - 1)
        vis[vv, uu] = colors
    return vis


def _draw_ui_overlay(
    image: np.ndarray,
    clicks: List[Dict[str, Any]],
    frame_idx: int,
    pcd_idx: int,
    crop_pov: bool,
    multi_mode: bool,
    show_overlay: bool,
    lidar_offset: Sequence[float],
    cam_model: Any,
) -> np.ndarray:
    """
    Draw LiDAR overlay (optional), crosshairs, labels, and calibration status onto display.

    Parameters:
        image (np.ndarray): Rectified BGR image `(H, W, 3)`.
        clicks (List[Dict[str, Any]]): Active clicked ray records.
        frame_idx (int): Current image frame index.
        pcd_idx (int): Current point cloud frame index.
        crop_pov (bool): Whether point cloud is cropped to camera POV.
        multi_mode (bool): Whether multiple rays accumulate across clicks.
        show_overlay (bool): Whether LiDAR points are overlaid onto the image.
        lidar_offset (Sequence[float]): Current 6-DoF `(x, y, z, r, p, y)` extrinsics.
        cam_model (Any): Active camera model (`PinholeYamlCamera` or `Ocam`).

    Output:
        np.ndarray: Annotated BGR display copy.
    """
    vis = image.copy()
    for item in clicks:
        u, v = int(round(item["u"])), int(round(item["v"]))
        cv.drawMarker(vis, (u, v), (0, 255, 255), markerType=cv.MARKER_CROSS, markerSize=18, thickness=2)
        cv.circle(vis, (u, v), 5, (0, 0, 255), -1)
        label = item.get("label", f"({u},{v})")
        cv.putText(
            vis,
            label,
            (u + 10, max(24, v - 10)),
            cv.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
            cv.LINE_AA,
        )

    lag = pcd_idx - frame_idx
    tx, ty, tz, r, p, y = [float(val) for val in lidar_offset]
    line1 = (
        f"Img {str(frame_idx).zfill(6)} / Pcd {str(pcd_idx).zfill(6)} (lag {lag:+d}) | "
        f"f={float(cam_model.focal_length):.1f} | "
        f"t=({tx:+.3f},{ty:+.3f},{tz:+.3f}) rpy=({math.degrees(r):+.2f},{math.degrees(p):+.2f},{math.degrees(y):+.2f})deg"
    )
    line2 = (
        f"L-Click: ray | R-Click/c: clear | v: overlay={'ON' if show_overlay else 'OFF'} | "
        f"m: multi={'ON' if multi_mode else 'OFF'} | f: crop={'POV' if crop_pov else 'ALL'} | "
        f"g/h: lag -/+ | i/k,j/l,u/o: p/y/r | r: reset | a/d: frame | q: quit"
    )
    for y_pos, text in ((28, line1), (56, line2)):
        cv.putText(vis, text, (14, y_pos), cv.FONT_HERSHEY_SIMPLEX, 0.56, (0, 0, 0), 4, cv.LINE_AA)
        cv.putText(vis, text, (14, y_pos), cv.FONT_HERSHEY_SIMPLEX, 0.56, (0, 255, 0), 2, cv.LINE_AA)
    return vis


def main() -> None:
    """
    Run the interactive OpenCV image-click to ROS2 RViz ray projection viewer.

    Parameters:
        None

    Output:
        None
    """
    parser = argparse.ArgumentParser(
        description="Click pixels on a rectified camera image to project 3D rays into RViz2."
    )
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="Dataset root directory")
    parser.add_argument(
        "--calib",
        default=DEFAULT_CALIB_YAML,
        help="Path to ROS camera_center_calib.yaml or ocam_calib.json",
    )
    parser.add_argument("--fov", type=float, default=None, help="Optional horizontal FOV override in degrees")
    parser.add_argument("--index", type=int, default=150, help="Starting frame index")
    parser.add_argument("--pcd-lag", type=int, default=0, help="Initial integer frame offset applied to .pcd index")
    parser.add_argument("--frame-id", default="map", help="ROS2 TF frame_id (matches publish_pcl)")
    parser.add_argument("--pcl-topic", default="visual", help="ROS2 PointCloud2 topic")
    parser.add_argument("--ray-topic", default="label", help="ROS2 MarkerArray topic for rays")
    parser.add_argument("--ray-length", type=float, default=40.0, help="Ray length in meters")
    parser.add_argument(
        "--lidar-offset",
        type=float,
        nargs=6,
        default=list(DEFAULT_LIDAR_OFFSET),
        metavar=("X", "Y", "Z", "R", "P", "YAW"),
        help="6-DoF camera-to-LiDAR offset in ROS frame",
    )
    parser.add_argument(
        "--all-points",
        action="store_true",
        help="Publish full 360-degree point cloud instead of camera-POV cropped points",
    )
    parser.add_argument(
        "--overlay",
        action="store_true",
        help="Start with depth-colored LiDAR projection overlay enabled on the image",
    )
    args = parser.parse_args()

    cam_model = load_camera_model(args.calib, fov=args.fov)
    base_offset = tuple(float(v) for v in args.lidar_offset)
    lidar_offset = base_offset
    frame_indices = _list_frame_indices(args.data_dir)

    if args.index in frame_indices:
        pos = frame_indices.index(args.index)
    else:
        pos = min(range(len(frame_indices)), key=lambda i: abs(frame_indices[i] - args.index))

    pcd_lag = int(args.pcd_lag)
    crop_pov = not args.all_points
    multi_mode = False
    show_overlay = bool(args.overlay)
    clicks: List[Dict[str, Any]] = []

    def _current_pair() -> Tuple[int, int]:
        pcd_pos = max(0, min(len(frame_indices) - 1, pos + pcd_lag))
        return frame_indices[pos], frame_indices[pcd_pos]

    rclpy.init()
    node = Node("click_image_ray_rviz")
    pc_publisher = node.create_publisher(PointCloud2, args.pcl_topic, 10)
    ray_publisher = node.create_publisher(MarkerArray, args.ray_topic, 10)

    img_idx, pcd_idx = _current_pair()
    rectified, pcd_np = _load_frame(
        args.data_dir, img_idx, cam_model, lidar_offset, crop_pov=crop_pov, pcd_idx=pcd_idx
    )

    state = {"dirty_rays": True, "dirty_pcl": True}

    def _compute_click_entry(u: float, v: float) -> Dict[str, Any]:
        origin, direction, p_start, p_end = pixel_to_lidar_ray(
            u=u, v=v, ocam=cam_model, lidar_offset=lidar_offset, ray_length=args.ray_length
        )
        hit_pt, depth_m, perp_m = find_closest_lidar_point_along_ray(
            pcd_np, origin_lidar=origin, dir_lidar=direction
        )
        if hit_pt is not None and depth_m is not None:
            label = f"({int(round(u))},{int(round(v))}) d={depth_m:.2f}m"
            print(
                f"[Click ({int(round(u))}, {int(round(v))})] dir={np.round(direction, 4).tolist()} | "
                f"hit=({hit_pt[0]:.2f}, {hit_pt[1]:.2f}, {hit_pt[2]:.2f}) "
                f"depth={depth_m:.2f}m perp_err={perp_m:.3f}m"
            )
        else:
            label = f"({int(round(u))},{int(round(v))})"
            print(f"[Click ({int(round(u))}, {int(round(v))})] dir={np.round(direction, 4).tolist()} | no hit within 1.5 deg")
        return {"u": u, "v": v, "segment": np.stack([p_start, p_end]), "hit": hit_pt, "label": label}

    def _reload_current_frame(clear_clicks: bool = False) -> None:
        nonlocal img_idx, pcd_idx, rectified, pcd_np
        img_idx, pcd_idx = _current_pair()
        rectified, pcd_np = _load_frame(
            args.data_dir, img_idx, cam_model, lidar_offset, crop_pov=crop_pov, pcd_idx=pcd_idx
        )
        if clear_clicks:
            clicks.clear()
        elif clicks:
            clicks[:] = [_compute_click_entry(c["u"], c["v"]) for c in clicks]
        state["dirty_pcl"] = True
        state["dirty_rays"] = True

    def _publish_current() -> None:
        if state["dirty_pcl"]:
            publish_pcl(node, pc_publisher, pcd_np, frame_id=args.frame_id)
            state["dirty_pcl"] = False
        if clicks:
            rays = [c["segment"] for c in clicks]
            hits = [
                c["hit"] if c["hit"] is not None else np.array([np.nan, np.nan, np.nan], dtype=np.float32)
                for c in clicks
            ]
            labels = [c["label"] for c in clicks]
            publish_ray(
                node,
                ray_publisher,
                rays=rays,
                frame_id=args.frame_id,
                hit_points=hits,
                labels=labels,
            )
        else:
            publish_ray(node, ray_publisher, rays=[], frame_id=args.frame_id)
        state["dirty_rays"] = False

    def _on_mouse(event: int, x: int, y: int, _flags: int, _userdata: Any) -> None:
        if event == cv.EVENT_LBUTTONDOWN:
            entry = _compute_click_entry(float(x), float(y))
            if multi_mode:
                clicks.append(entry)
            else:
                clicks[:] = [entry]
            state["dirty_rays"] = True
            state["dirty_pcl"] = True
        elif event == cv.EVENT_RBUTTONDOWN:
            clicks.clear()
            state["dirty_rays"] = True

    win_name = "Click Image -> RViz Ray (q to quit)"
    cv.namedWindow(win_name, cv.WINDOW_NORMAL)
    cv.resizeWindow(win_name, 1280, 720)
    cv.setMouseCallback(win_name, _on_mouse)

    print(
        f"Publishing PointCloud2 on '{args.pcl_topic}' and MarkerArray rays on '{args.ray_topic}' "
        f"(frame_id='{args.frame_id}', calib='{args.calib}', lidar_offset={lidar_offset}, pcd_lag={pcd_lag})."
    )
    print(
        "Left-click image to shoot ray | Right-click/'c' clear | 'v' overlay | "
        "'g'/'h' pcd_lag -/+ | 'i'/'k','j'/'l','u'/'o' pitch/yaw/roll | 'r' reset | 'a'/'d' frame | 'q' quit"
    )

    step_rad = math.radians(0.25)
    rpy_adjust = {
        ord("u"): (3, -step_rad),
        ord("o"): (3, +step_rad),
        ord("i"): (4, +step_rad),
        ord("k"): (4, -step_rad),
        ord("j"): (5, +step_rad),
        ord("l"): (5, -step_rad),
    }

    try:
        tick = 0
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.0)
            # Re-publish periodically (~0.3s) so RViz always receives current point cloud & rays.
            if state["dirty_pcl"] or state["dirty_rays"] or (tick % 10 == 0):
                state["dirty_pcl"] = True
                _publish_current()

            base_img = (
                _overlay_lidar_points(rectified, pcd_np, cam_model=cam_model, lidar_offset=lidar_offset)
                if show_overlay
                else rectified
            )
            display = _draw_ui_overlay(
                base_img,
                clicks=clicks,
                frame_idx=img_idx,
                pcd_idx=pcd_idx,
                crop_pov=crop_pov,
                multi_mode=multi_mode,
                show_overlay=show_overlay,
                lidar_offset=lidar_offset,
                cam_model=cam_model,
            )
            cv.imshow(win_name, display)
            key = cv.waitKey(30) & 0xFF
            tick += 1

            if key in (ord("q"), 27):
                break
            elif key == ord("c"):
                clicks.clear()
                state["dirty_rays"] = True
            elif key == ord("v"):
                show_overlay = not show_overlay
            elif key == ord("m"):
                multi_mode = not multi_mode
            elif key == ord("f"):
                crop_pov = not crop_pov
                _reload_current_frame(clear_clicks=False)
            elif key == ord("g"):
                pcd_lag -= 1
                _reload_current_frame(clear_clicks=False)
            elif key == ord("h"):
                pcd_lag += 1
                _reload_current_frame(clear_clicks=False)
            elif key == ord("r"):
                lidar_offset = base_offset
                pcd_lag = int(args.pcd_lag)
                print(f"[Reset] lidar_offset={np.round(lidar_offset, 5).tolist()} pcd_lag={pcd_lag}")
                _reload_current_frame(clear_clicks=False)
            elif key in rpy_adjust:
                axis_i, delta = rpy_adjust[key]
                vals = list(lidar_offset)
                vals[axis_i] += delta
                lidar_offset = tuple(vals)
                print(f"[Calib] --lidar-offset {' '.join(f'{v:.5f}' for v in lidar_offset)}")
                _reload_current_frame(clear_clicks=False)
            elif key in (ord("d"), ord("n"), 83):  # d / n / Right arrow
                pos = (pos + 1) % len(frame_indices)
                _reload_current_frame(clear_clicks=True)
            elif key in (ord("a"), ord("p"), 81):  # a / p / Left arrow
                pos = (pos - 1) % len(frame_indices)
                _reload_current_frame(clear_clicks=True)

            if cv.getWindowProperty(win_name, cv.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cv.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
