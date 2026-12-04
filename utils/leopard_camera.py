"""
Leopard Fisheye Camera Model and Image Rectification Utility.

This module provides a Python implementation of the `Ocam` omnidirectional camera
model from `DEMO/src/leopard_driver/include/leopard_driver/ocam.hpp`, combined with
the OpenCV-based image rectification/calibration pipeline from
`DEMO/src/leopard_driver/src/camera.cpp`.
"""

import json
import math
import os
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple, Type, Union

import cv2
import numpy as np
import yaml

# Default Leopard camera constants matching DEMO/src/leopard_driver/src/camera.cpp
LEOPARD_IMG_W: int = 1920
LEOPARD_IMG_H: int = 1080
LEOPARD_IMG_FPS: int = 60
LEOPARD_FOV: float = 120.0

# Verified center-camera ROS calibration & 6-DoF extrinsic defaults for the dataset
DEFAULT_CAMERA_CALIB_YAML: str = "/home/olel/Projects/TA/DEMO/src/ros2_utils/configs/camera_center_calib.yaml"
DEFAULT_OCAM_CALIB_JSON: str = "/home/olel/Projects/TA/DEMO/src/leopard_driver/configs/ocam_calib.json"
DEFAULT_PINHOLE_FOCAL: float = 628.0
DEFAULT_LIDAR_OFFSET: Tuple[float, float, float, float, float, float] = (
    -0.36395,
    0.0,
    0.24401,
    -0.05215,
    0.11667,
    0.02205,
)


def euler_to_rot_mat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """
    Compute the 3x3 ROS extrinsic rotation matrix `R = R_z(yaw) @ R_y(pitch) @ R_x(roll)`.

    Parameters:
        roll (float): Roll rotation around `+X` in radians.
        pitch (float): Pitch rotation around `+Y` in radians.
        yaw (float): Yaw rotation around `+Z` in radians.

    Output:
        np.ndarray: `(3, 3)` `float64` rotation matrix.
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
        dtype=np.float64,
    )

# Float32 machine epsilon matching std::numeric_limits<float>::epsilon() in C++
_FLOAT32_EPS: float = float(np.finfo(np.float32).eps)


class Point3D(NamedTuple):
    """
    3D point in the camera/world coordinate frame (Python equivalent of `point3d_t` in `ocam.hpp`).

    Attributes:
        x (float): X-coordinate in 3D camera space (right).
        y (float): Y-coordinate in 3D camera space (down).
        z (float): Z-coordinate in 3D camera space (forward along optical axis).
    """

    x: float
    y: float
    z: float


class Pixel(NamedTuple):
    """
    2D image pixel coordinate (Python equivalent of `pixel_t` in `ocam.hpp`).

    Attributes:
        x (int): Horizontal pixel coordinate (column index `u`). `-1` if invalid/out of bounds.
        y (int): Vertical pixel coordinate (row index `v`). `-1` if invalid/out of bounds.
    """

    x: int
    y: int


# C++-style type aliases for compatibility with ocam.hpp
point3d_t = Point3D
pixel_t = Pixel

Point3DLike = Union[Point3D, Sequence[float], np.ndarray]


class _HybridLoadMethod:
    """
    Descriptor allowing `load_parameters_json` to be called either on an `Ocam` instance
    (`cam.load_parameters_json(path)`) or directly on the `Ocam` class
    (`Ocam.load_parameters_json(path)`), matching `Ocam::load_parameters_json` in C++.
    """

    def __init__(self, func: Callable[..., Any]) -> None:
        self.func = func
        self.__doc__ = func.__doc__

    def __get__(self, instance: Optional["Ocam"], owner: Type["Ocam"]) -> Callable[..., "Ocam"]:
        if instance is None:
            def class_loader(
                parameters_path: str,
                in_w: int = LEOPARD_IMG_W,
                in_h: int = LEOPARD_IMG_H,
                out_w: int = LEOPARD_IMG_W,
                out_h: int = LEOPARD_IMG_H,
                fov: float = LEOPARD_FOV,
                auto_build_maps: bool = True,
            ) -> "Ocam":
                return owner(
                    json_path=parameters_path,
                    in_w=in_w,
                    in_h=in_h,
                    out_w=out_w,
                    out_h=out_h,
                    fov=fov,
                    auto_build_maps=auto_build_maps,
                )

            class_loader.__doc__ = self.func.__doc__
            return class_loader
        return self.func.__get__(instance, owner)


class Ocam:
    """
    Omnidirectional Fisheye Camera Model (OCamCalib) with integrated OpenCV rectification.

    This class ports the `Ocam` class from `ocam.hpp` and integrates the OpenCV
    rectification map generation and `cv2.remap` calibration pipeline from `camera.cpp`.
    When initialized with a `json_path`, it automatically loads all calibration parameters
    and builds the internal rectification lookup maps (`rect_map_x` and `rect_map_y`),
    allowing immediate image calibration via `calibrate()`.

    Attributes:
        taylor_coefficient (List[float]): Direct polynomial coefficients of length `N_poly`.
        inverse_poly (List[float]): Inverse polynomial coefficients of length `N_inv`
            (ordered from highest degree to constant term for Horner evaluation).
        distortion_center_x (float): Horizontal distortion center `cx` in pixels.
        distortion_center_y (float): Vertical distortion center `cy` in pixels.
        stretch_c (float): Affine stretch matrix element `c` (row 0, col 0).
        stretch_d (float): Affine stretch matrix element `d` (row 0, col 1).
        stretch_e (float): Affine stretch matrix element `e` (row 1, col 0).
        in_w (int): Input fisheye image width in pixels used for rectification maps.
        in_h (int): Input fisheye image height in pixels used for rectification maps.
        out_w (int): Output rectified image width in pixels used for rectification maps.
        out_h (int): Output rectified image height in pixels used for rectification maps.
        fov (float): Horizontal/major-axis field of view in degrees for rectification.
        rect_map_x (Optional[np.ndarray]): Precomputed OpenCV horizontal remap table of
            shape `(out_h, out_w)` and dtype `np.float32`.
        rect_map_y (Optional[np.ndarray]): Precomputed OpenCV vertical remap table of
            shape `(out_h, out_w)` and dtype `np.float32`.
        bev_map_x (Optional[np.ndarray]): Precomputed Bird's-Eye View horizontal remap
            table of shape `(bev_h, bev_w)` and dtype `np.float32` (populated if
            `build_bev_maps()` is called).
        bev_map_y (Optional[np.ndarray]): Precomputed Bird's-Eye View vertical remap
            table of shape `(bev_h, bev_w)` and dtype `np.float32` (populated if
            `build_bev_maps()` is called).
        focal_length (float): Virtual pinhole focal length `f` in pixels for the rectified image.
        cx (float): Virtual pinhole principal point X-coordinate in pixels (`out_w / 2.0`).
        cy (float): Virtual pinhole principal point Y-coordinate in pixels (`out_h / 2.0`).
        intrinsic_matrix (Optional[np.ndarray]): Rectified pinhole camera intrinsic matrix `K`
            of shape `(3, 3)` and dtype `np.float64`.
        projection_matrix (Optional[np.ndarray]): Rectified pinhole camera projection matrix `P`
            of shape `(3, 4)` and dtype `np.float64`.
    """

    def __init__(
        self,
        json_path: Optional[str] = None,
        in_w: int = LEOPARD_IMG_W,
        in_h: int = LEOPARD_IMG_H,
        out_w: int = LEOPARD_IMG_W,
        out_h: int = LEOPARD_IMG_H,
        fov: float = LEOPARD_FOV,
        taylor_coeff: Optional[Sequence[float]] = None,
        dist_cx: float = 0.0,
        dist_cy: float = 0.0,
        s_c: float = 1.0,
        s_d: float = 0.0,
        s_e: float = 0.0,
        inv_poly: Optional[Sequence[float]] = None,
        auto_build_maps: bool = True,
    ) -> None:
        """
        Initialize the Ocam camera model, load parameters from JSON, and build rectification maps.

        Description:
            Constructs an `Ocam` instance. If `json_path` is provided, it automatically loads
            the OCAM calibration parameters (`taylor_coefficient`, `distortion_center`,
            `stretch_matrix`, `inverse_poly`) from the JSON file and builds the OpenCV
            rectification maps (`rect_map_x`, `rect_map_y`) for the specified resolution and FOV.
            If `json_path` is not provided, it initializes the parameters from the explicitly
            supplied arguments (`taylor_coeff`, `dist_cx`, `dist_cy`, `s_c`, `s_d`, `s_e`, `inv_poly`).

        Parameters:
            json_path (Optional[str]): Path to the OCAM calibration JSON file (e.g.,
                `"DEMO/src/leopard_driver/configs/ocam_calib.json"`). If `None`, manual
                parameters are used. Defaults to `None`.
            in_w (int): Expected width of the raw input fisheye image in pixels.
                Format: positive integer scalar. Defaults to `1920`.
            in_h (int): Expected height of the raw input fisheye image in pixels.
                Format: positive integer scalar. Defaults to `1080`.
            out_w (int): Target width of the rectified output image in pixels.
                Format: positive integer scalar. Defaults to `1920`.
            out_h (int): Target height of the rectified output image in pixels.
                Format: positive integer scalar. Defaults to `1080`.
            fov (float): Desired field of view in degrees for the rectified virtual pinhole
                camera. Format: float scalar in `(0.0, 180.0)`. Defaults to `120.0`.
            taylor_coeff (Optional[Sequence[float]]): Direct Taylor polynomial coefficients
                (used when `json_path` is `None`). Format: 1D sequence of floats of shape `(N_poly,)`.
                Defaults to `None` (empty list).
            dist_cx (float): Horizontal distortion center in pixels (used when `json_path` is `None`).
                Format: float scalar. Defaults to `0.0`.
            dist_cy (float): Vertical distortion center in pixels (used when `json_path` is `None`).
                Format: float scalar. Defaults to `0.0`.
            s_c (float): Stretch matrix element `c` (used when `json_path` is `None`).
                Format: float scalar. Defaults to `1.0`.
            s_d (float): Stretch matrix element `d` (used when `json_path` is `None`).
                Format: float scalar. Defaults to `0.0`.
            s_e (float): Stretch matrix element `e` (used when `json_path` is `None`).
                Format: float scalar. Defaults to `0.0`.
            inv_poly (Optional[Sequence[float]]): Inverse polynomial coefficients (used when
                `json_path` is `None`). Format: 1D sequence of floats of shape `(N_inv,)`.
                Defaults to `None` (empty list).
            auto_build_maps (bool): Whether to automatically compute `rect_map_x` and `rect_map_y`
                during initialization when calibration parameters are present.
                Format: boolean scalar. Defaults to `True`.

        Output:
            None
        """
        self.taylor_coefficient: List[float] = [float(x) for x in taylor_coeff] if taylor_coeff is not None else []
        self.inverse_poly: List[float] = [float(x) for x in inv_poly] if inv_poly is not None else []

        self.distortion_center_x: float = float(dist_cx)
        self.distortion_center_y: float = float(dist_cy)

        self.stretch_c: float = float(s_c)
        self.stretch_d: float = float(s_d)
        self.stretch_e: float = float(s_e)

        self.in_w: int = int(in_w)
        self.in_h: int = int(in_h)
        self.out_w: int = int(out_w)
        self.out_h: int = int(out_h)
        self.fov: float = float(fov)

        self.rect_map_x: Optional[np.ndarray] = None
        self.rect_map_y: Optional[np.ndarray] = None
        self.bev_map_x: Optional[np.ndarray] = None
        self.bev_map_y: Optional[np.ndarray] = None

        self.focal_length: float = 0.0
        self.cx: float = self.out_w / 2.0
        self.cy: float = self.out_h / 2.0
        self.intrinsic_matrix: Optional[np.ndarray] = None
        self.projection_matrix: Optional[np.ndarray] = None

        if json_path is not None:
            self.load_parameters_json(json_path)

        if auto_build_maps and len(self.inverse_poly) > 0:
            self.build_rectify_maps(
                in_w=self.in_w,
                in_h=self.in_h,
                out_w=self.out_w,
                out_h=self.out_h,
                fov=self.fov,
            )

    @_HybridLoadMethod
    def load_parameters_json(self, parameters_path: str) -> "Ocam":
        """
        Load OCAM camera calibration parameters from a JSON file.

        Description:
            Reads and parses the calibration JSON file containing `"distortion_center"`,
            `"taylor_coefficient"`, `"inverse_poly"`, and `"stretch_matrix"`. Updates the
            instance attributes in-place. Can also be called as a class method
            `Ocam.load_parameters_json(parameters_path)` to instantiate and return a new
            `Ocam` object (matching `Ocam::load_parameters_json` in `ocam.hpp`).

        Parameters:
            parameters_path (str): File path to the JSON calibration file.
                Format: string path to a JSON file containing keys:
                - `"distortion_center"`: list of 2 floats `[cx, cy]`, shape `(2,)`.
                - `"taylor_coefficient"`: list of floats, shape `(N_poly,)`.
                - `"inverse_poly"`: list of floats, shape `(N_inv,)`.
                - `"stretch_matrix"`: 2x2 nested list `[[c, d], [e, 1.0]]` of shape `(2, 2)`
                  or flat list `[c, d, e, 1.0]` of shape `(4,)`.

        Output:
            Ocam: The updated `Ocam` instance (`self`), or a newly constructed `Ocam` instance
            if invoked on the class `Ocam.load_parameters_json(...)`.

        Raises:
            RuntimeError: If the file cannot be opened or required calibration fields are missing.
        """
        try:
            with open(parameters_path, "r", encoding="utf-8") as file:
                data = json.load(file)
        except OSError as exc:
            raise RuntimeError(f"Could not open JSON file at: {parameters_path}") from exc
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Invalid JSON format in file: {parameters_path}") from exc

        dist_center = np.asarray(data.get("distortion_center", []), dtype=np.float32).flatten()
        taylor_coeff = np.asarray(data.get("taylor_coefficient", []), dtype=np.float32).flatten()
        inv_poly = np.asarray(data.get("inverse_poly", []), dtype=np.float32).flatten()
        stretch_mat = np.asarray(data.get("stretch_matrix", []), dtype=np.float32).flatten()

        if dist_center.size < 2 or stretch_mat.size < 4:
            raise RuntimeError("JSON parsing failed: Missing required calibration data.")

        self.taylor_coefficient = [float(x) for x in taylor_coeff]
        self.inverse_poly = [float(x) for x in inv_poly]
        self.distortion_center_x = float(dist_center[0])
        self.distortion_center_y = float(dist_center[1])
        self.stretch_c = float(stretch_mat[0])
        self.stretch_d = float(stretch_mat[1])
        self.stretch_e = float(stretch_mat[2])

        return self

    def get_incident_angle(self, world_point: Point3DLike) -> Union[float, np.ndarray]:
        """
        Compute the incident angle (in radians) between 3D ray(s) and the camera optical axis (+Z).

        Description:
            Calculates the angle `theta = arccos(z / norm)` where `norm = sqrt(x^2 + y^2 + z^2)`,
            clamping `z / norm` to `[-1.0, 1.0]`. If `norm <= eps`, returns `0.0`.
            Supports both a single 3D point and a vectorized NumPy array of 3D points.

        Parameters:
            world_point (Union[Point3D, Sequence[float], np.ndarray]): 3D point(s) `(x, y, z)`
                in the camera coordinate frame.
                Format & Shape:
                - Single point: `Point3D(x, y, z)`, tuple/list of 3 floats `(x, y, z)`,
                  or 1D `np.ndarray` of shape `(3,)`.
                - Batch/grid of points: `np.ndarray` of shape `(..., 3)` (e.g., `(N, 3)` or `(H, W, 3)`).

        Output:
            Union[float, np.ndarray]:
                - If input is a single 3D point: `float` scalar representing the incident angle
                  in radians in `[0.0, pi]`.
                - If input is an array of shape `(..., 3)`: `np.ndarray` of shape `(...)` and
                  dtype `np.float32` containing the incident angles in radians.
        """
        if isinstance(world_point, np.ndarray) and world_point.ndim >= 2:
            pts = world_point.astype(np.float32, copy=False)
            x = pts[..., 0]
            y = pts[..., 1]
            z = pts[..., 2]

            norm = np.sqrt(x * x + y * y + z * z)
            valid = norm > _FLOAT32_EPS
            safe_norm = np.where(valid, norm, np.float32(1.0))
            normalized_z = np.clip(z / safe_norm, np.float32(-1.0), np.float32(1.0))
            theta = np.where(valid, np.arccos(normalized_z), np.float32(0.0))
            return theta.astype(np.float32, copy=False)

        if hasattr(world_point, "x") and hasattr(world_point, "y") and hasattr(world_point, "z"):
            x_val = float(world_point.x)
            y_val = float(world_point.y)
            z_val = float(world_point.z)
        else:
            x_val = float(world_point[0])
            y_val = float(world_point[1])
            z_val = float(world_point[2])

        norm_val = math.sqrt(x_val * x_val + y_val * y_val + z_val * z_val)
        if norm_val <= _FLOAT32_EPS:
            return 0.0

        normalized_z_val = z_val / norm_val
        normalized_z_val = max(-1.0, min(1.0, normalized_z_val))
        return float(math.acos(normalized_z_val))

    def _project_points_array(self, world_points: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Vectorized helper to project an array of 3D points to rounded fisheye pixel coordinates.

        Description:
            Executes the exact float32 polynomial and affine stretch projection from
            `Ocam::world2cam_fast` across an arbitrary array of 3D points using NumPy.

        Parameters:
            world_points (np.ndarray): Array of 3D points `(x, y, z)` in camera coordinates.
                Format & Shape: `np.ndarray` of shape `(..., 3)`, convertible to `np.float32`.

        Output:
            Tuple[np.ndarray, np.ndarray, np.ndarray]: A 3-tuple `(px, py, valid_mask)`:
                - `px`: Rounded horizontal pixel coordinates, `np.ndarray` of shape `(...)`, dtype `np.float32`.
                - `py`: Rounded vertical pixel coordinates, `np.ndarray` of shape `(...)`, dtype `np.float32`.
                - `valid_mask`: Boolean mask indicating coordinates within `[0.0, 65534.0]`,
                  `np.ndarray` of shape `(...)`, dtype `bool`.
        """
        pts = world_points.astype(np.float32, copy=False)
        theta = self.get_incident_angle(pts)

        # Horner's method for inverse polynomial evaluation: rho = sum(c_i * theta^(N-1-i))
        rho = np.zeros_like(theta, dtype=np.float32)
        for coeff in self.inverse_poly:
            rho = rho * theta + np.float32(coeff)

        x = pts[..., 0]
        y = pts[..., 1]
        perspective_radius = np.sqrt(x * x + y * y)
        perspective_radius = np.where(
            perspective_radius <= _FLOAT32_EPS,
            np.float32(_FLOAT32_EPS),
            perspective_radius,
        )

        orig_x = (x / perspective_radius) * rho
        orig_y = (y / perspective_radius) * rho

        stretched_x = (
            orig_x * np.float32(self.stretch_c)
            + orig_y * np.float32(self.stretch_d)
            + np.float32(self.distortion_center_x)
        )
        stretched_y = (
            orig_x * np.float32(self.stretch_e)
            + orig_y
            + np.float32(self.distortion_center_y)
        )

        valid_mask = (
            (stretched_x >= 0.0)
            & (stretched_y >= 0.0)
            & (stretched_x <= 65534.0)
            & (stretched_y <= 65534.0)
        )

        # Match C++ std::round for non-negative values (round half away from zero)
        px = np.floor(stretched_x + np.float32(0.5))
        py = np.floor(stretched_y + np.float32(0.5))
        return px, py, valid_mask

    def world2cam_fast(self, world_point: Point3DLike) -> Union[Pixel, np.ndarray]:
        """
        Project 3D point(s) in the camera coordinate frame to 2D fisheye image pixel coordinates.

        Description:
            Projects 3D world/camera coordinates `(x, y, z)` onto the distorted fisheye image
            plane `(u, v)` using the OCAM inverse polynomial (`inverse_poly`), affine stretch
            matrix (`stretch_c`, `stretch_d`, `stretch_e`), and distortion center
            (`distortion_center_x`, `distortion_center_y`). Replicates `Ocam::world2cam_fast`
            from `ocam.hpp`. Supports both a single 3D point and a vectorized NumPy array of points.

        Parameters:
            world_point (Union[Point3D, Sequence[float], np.ndarray]): 3D point(s) `(x, y, z)`
                in the camera coordinate frame.
                Format & Shape:
                - Single point: `Point3D(x, y, z)`, tuple/list of 3 floats `(x, y, z)`,
                  or 1D `np.ndarray` of shape `(3,)`.
                - Batch/grid of points: `np.ndarray` of shape `(..., 3)` (e.g., `(N, 3)` or `(H, W, 3)`).

        Output:
            Union[Pixel, np.ndarray]:
                - If input is a single 3D point: `Pixel(x, y)` (NamedTuple of 2 `int` values,
                  accessible as `pixel.x, pixel.y` or unpackable as `u, v = pixel`). Returns
                  `Pixel(-1, -1)` if `inverse_poly` is empty or the projected coordinate is outside
                  `[0, 65534]`.
                - If input is an array of shape `(..., 3)`: `np.ndarray` of shape `(..., 2)` and
                  dtype `np.int32` containing `[x, y]` pixel coordinates (with `[-1, -1]` for
                  invalid/out-of-range points).
        """
        if isinstance(world_point, np.ndarray) and world_point.ndim >= 2:
            out = np.full(world_point.shape[:-1] + (2,), -1, dtype=np.int32)
            if not self.inverse_poly:
                return out

            px, py, valid_mask = self._project_points_array(world_point)
            out[..., 0] = np.where(valid_mask, px.astype(np.int32), -1)
            out[..., 1] = np.where(valid_mask, py.astype(np.int32), -1)
            return out

        if not self.inverse_poly:
            return Pixel(-1, -1)

        theta = float(self.get_incident_angle(world_point))

        rho = 0.0
        for coeff in self.inverse_poly:
            rho = rho * theta + coeff

        if hasattr(world_point, "x") and hasattr(world_point, "y"):
            wx = float(world_point.x)
            wy = float(world_point.y)
        else:
            wx = float(world_point[0])
            wy = float(world_point[1])

        perspective_radius = math.sqrt(wx * wx + wy * wy)
        if perspective_radius <= _FLOAT32_EPS:
            perspective_radius = _FLOAT32_EPS

        orig_x = (wx / perspective_radius) * rho
        orig_y = (wy / perspective_radius) * rho

        stretched_x = (orig_x * self.stretch_c) + (orig_y * self.stretch_d) + self.distortion_center_x
        stretched_y = (orig_x * self.stretch_e) + (orig_y * 1.0) + self.distortion_center_y

        if 0.0 <= stretched_x <= 65534.0 and 0.0 <= stretched_y <= 65534.0:
            return Pixel(int(math.floor(stretched_x + 0.5)), int(math.floor(stretched_y + 0.5)))

        return Pixel(-1, -1)

    def build_rectify_maps(
        self,
        in_w: Optional[int] = None,
        in_h: Optional[int] = None,
        out_w: Optional[int] = None,
        out_h: Optional[int] = None,
        fov: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Build and store internal OpenCV rectification lookup tables (`rect_map_x`, `rect_map_y`).

        Description:
            Computes the backward mapping from every pixel `(u, v)` in a virtual pinhole rectified
            image of size `(out_h, out_w)` with field of view `fov` to the corresponding distorted
            fisheye pixel `(x, y)` in the input image of size `(in_h, in_w)`, replicating
            `CameraNode::build_rectify_maps` in `camera.cpp`. Stores the resulting maps in
            `self.rect_map_x` and `self.rect_map_y` and updates the virtual pinhole camera
            intrinsics (`self.focal_length`, `self.cx`, `self.cy`, `self.intrinsic_matrix`,
            and `self.projection_matrix`).

        Parameters:
            in_w (Optional[int]): Input fisheye image width in pixels. If `None`, uses `self.in_w`.
                Format: positive integer scalar. Defaults to `None`.
            in_h (Optional[int]): Input fisheye image height in pixels. If `None`, uses `self.in_h`.
                Format: positive integer scalar. Defaults to `None`.
            out_w (Optional[int]): Output rectified image width in pixels. If `None`, uses `self.out_w`.
                Format: positive integer scalar. Defaults to `None`.
            out_h (Optional[int]): Output rectified image height in pixels. If `None`, uses `self.out_h`.
                Format: positive integer scalar. Defaults to `None`.
            fov (Optional[float]): Field of view in degrees for focal length calculation
                `f = max(out_w, out_h) / (2 * tan(fov / 2))`. If `None`, uses `self.fov`.
                Format: float scalar in `(0.0, 180.0)`. Defaults to `None`.

        Output:
            Tuple[np.ndarray, np.ndarray]: A 2-tuple `(rect_map_x, rect_map_y)`:
                - `rect_map_x`: Horizontal source pixel lookup map for `cv2.remap`,
                  `np.ndarray` of shape `(out_h, out_w)` and dtype `np.float32` (`-1.0` where invalid).
                - `rect_map_y`: Vertical source pixel lookup map for `cv2.remap`,
                  `np.ndarray` of shape `(out_h, out_w)` and dtype `np.float32` (`-1.0` where invalid).

        Raises:
            RuntimeError: If `inverse_poly` is empty (calibration parameters not loaded).
        """
        if not self.inverse_poly:
            raise RuntimeError("Cannot build rectification maps: 'inverse_poly' is empty. Load calibration JSON first.")

        if in_w is not None:
            self.in_w = int(in_w)
        if in_h is not None:
            self.in_h = int(in_h)
        if out_w is not None:
            self.out_w = int(out_w)
        if out_h is not None:
            self.out_h = int(out_h)
        if fov is not None:
            self.fov = float(fov)

        max_dim = float(max(self.out_w, self.out_h))
        f = max_dim / (2.0 * math.tan((self.fov / 2.0) * math.pi / 180.0))
        cx = self.out_w / 2.0
        cy = self.out_h / 2.0

        self.focal_length = f
        self.cx = cx
        self.cy = cy
        self.intrinsic_matrix = np.array(
            [
                [f, 0.0, cx],
                [0.0, f, cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self.projection_matrix = np.array(
            [
                [f, 0.0, cx, 0.0],
                [0.0, f, cy, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        )

        # Build grid of 3D rays (out_h, out_w, 3) matching camera.cpp nested (v, u) loops
        u_coords = np.arange(self.out_w, dtype=np.float32) - np.float32(cx)
        v_coords = np.arange(self.out_h, dtype=np.float32) - np.float32(cy)
        ray_x, ray_y = np.meshgrid(u_coords, v_coords)
        ray_z = np.full_like(ray_x, np.float32(f))
        world_pts = np.stack((ray_x, ray_y, ray_z), axis=-1)

        px, py, valid_u16 = self._project_points_array(world_pts)
        in_bounds = valid_u16 & (px >= 0.0) & (py >= 0.0) & (px < float(self.in_w)) & (py < float(self.in_h))

        self.rect_map_x = np.where(in_bounds, px, np.float32(-1.0)).astype(np.float32, copy=False)
        self.rect_map_y = np.where(in_bounds, py, np.float32(-1.0)).astype(np.float32, copy=False)

        return self.rect_map_x, self.rect_map_y

    def calibrate(
        self,
        image: np.ndarray,
        out_size: Optional[Tuple[int, int]] = None,
        interpolation: int = cv2.INTER_LINEAR,
        border_mode: int = cv2.BORDER_CONSTANT,
        border_value: Union[int, float, Tuple[int, ...]] = (0, 0, 0),
    ) -> np.ndarray:
        """
        Calibrate (rectify/undistort) a fisheye image using OpenCV and internal rectification maps.

        Description:
            Applies the precomputed rectification maps (`self.rect_map_x` and `self.rect_map_y`)
            to a raw fisheye image using `cv2.remap`, replicating the OpenCV rectification pipeline
            in `CameraNode::process_image` from `camera.cpp`.
            - If the maps have not been built yet, builds them automatically.
            - If the input image resolution `(H, W)` differs from `(self.in_h, self.in_w)`,
              resizes the input image to `(self.in_w, self.in_h)` prior to remapping (matching
              `CameraNode::callback_sub_image` in `camera.cpp`).
            - If `out_size=(width, height)` is specified, resizes the rectified output image
              to `(width, height)` (matching `pub_w_`, `pub_h_` in `camera.cpp`).

        Parameters:
            image (np.ndarray): Input distorted fisheye image.
                Format & Shape: OpenCV image as `np.ndarray` of shape `(H, W, C)` (e.g., BGR
                color image with `C=3`) or `(H, W)` (grayscale), typically `dtype=np.uint8`.
            out_size (Optional[Tuple[int, int]]): Optional output `(width, height)` in pixels
                to resize the rectified image after remapping. If `None`, keeps the map resolution
                `(self.out_w, self.out_h)`. Format: 2-tuple of positive integers `(width, height)`.
                Defaults to `None`.
            interpolation (int): OpenCV interpolation flag for `cv2.remap`.
                Format: integer enum (e.g., `cv2.INTER_LINEAR`, `cv2.INTER_NEAREST`).
                Defaults to `cv2.INTER_LINEAR`.
            border_mode (int): OpenCV pixel extrapolation method for out-of-bounds pixels.
                Format: integer enum (e.g., `cv2.BORDER_CONSTANT`).
                Defaults to `cv2.BORDER_CONSTANT`.
            border_value (Union[int, float, Tuple[int, ...]]): Constant fill value used when
                `border_mode == cv2.BORDER_CONSTANT`. Format: scalar or 3-tuple of ints `(B, G, R)`.
                Defaults to `(0, 0, 0)`.

        Output:
            np.ndarray: Rectified pinhole perspective image.
                Format & Shape: `np.ndarray` with the same number of channels and `dtype` as
                `image`, and spatial shape `(self.out_h, self.out_w, C)` (or `(out_size[1], out_size[0], C)`
                if `out_size` is provided; 2D if input is grayscale).

        Raises:
            ValueError: If `image` is `None` or not a valid 2D/3D NumPy array.
            RuntimeError: If calibration parameters have not been loaded.
        """
        if image is None or not isinstance(image, np.ndarray) or image.ndim not in (2, 3):
            raise ValueError("Input 'image' must be a valid 2D or 3D numpy.ndarray.")

        if self.rect_map_x is None or self.rect_map_y is None:
            self.build_rectify_maps()

        src_img = image
        if src_img.shape[1] != self.in_w or src_img.shape[0] != self.in_h:
            src_img = cv2.resize(src_img, (self.in_w, self.in_h))

        rectified = cv2.remap(
            src_img,
            self.rect_map_x,
            self.rect_map_y,
            interpolation=interpolation,
            borderMode=border_mode,
            borderValue=border_value,
        )

        if out_size is not None:
            out_width, out_height = int(out_size[0]), int(out_size[1])
            if rectified.shape[1] != out_width or rectified.shape[0] != out_height:
                rectified = cv2.resize(rectified, (out_width, out_height))

        return rectified

    def calibrate_image(
        self,
        image: np.ndarray,
        out_size: Optional[Tuple[int, int]] = None,
        interpolation: int = cv2.INTER_LINEAR,
        border_mode: int = cv2.BORDER_CONSTANT,
        border_value: Union[int, float, Tuple[int, ...]] = (0, 0, 0),
    ) -> np.ndarray:
        """
        Alias for `calibrate()` to rectify a raw fisheye image using the instance's parameters.

        Description:
            Rectifies a raw fisheye image using OpenCV's `cv2.remap` and the precomputed
            internal `rect_map_x` and `rect_map_y` tables. See `calibrate()` for full details.

        Parameters:
            image (np.ndarray): Input distorted fisheye image of shape `(H, W, C)` or `(H, W)`.
            out_size (Optional[Tuple[int, int]]): Optional target `(width, height)` in pixels.
                Defaults to `None`.
            interpolation (int): OpenCV interpolation flag. Defaults to `cv2.INTER_LINEAR`.
            border_mode (int): OpenCV border mode flag. Defaults to `cv2.BORDER_CONSTANT`.
            border_value (Union[int, float, Tuple[int, ...]]): Border fill value.
                Defaults to `(0, 0, 0)`.

        Output:
            np.ndarray: Rectified image of shape `(self.out_h, self.out_w, C)` (or
            `(out_size[1], out_size[0], C)` if `out_size` is provided), preserving input dtype.
        """
        return self.calibrate(
            image=image,
            out_size=out_size,
            interpolation=interpolation,
            border_mode=border_mode,
            border_value=border_value,
        )

    def rectify(
        self,
        image: np.ndarray,
        out_size: Optional[Tuple[int, int]] = None,
        interpolation: int = cv2.INTER_LINEAR,
        border_mode: int = cv2.BORDER_CONSTANT,
        border_value: Union[int, float, Tuple[int, ...]] = (0, 0, 0),
    ) -> np.ndarray:
        """
        Alias for `calibrate()` to rectify a raw fisheye image using the instance's parameters.

        Description:
            Rectifies a raw fisheye image using OpenCV's `cv2.remap` and the precomputed
            internal `rect_map_x` and `rect_map_y` tables. See `calibrate()` for full details.

        Parameters:
            image (np.ndarray): Input distorted fisheye image of shape `(H, W, C)` or `(H, W)`.
            out_size (Optional[Tuple[int, int]]): Optional target `(width, height)` in pixels.
                Defaults to `None`.
            interpolation (int): OpenCV interpolation flag. Defaults to `cv2.INTER_LINEAR`.
            border_mode (int): OpenCV border mode flag. Defaults to `cv2.BORDER_CONSTANT`.
            border_value (Union[int, float, Tuple[int, ...]]): Border fill value.
                Defaults to `(0, 0, 0)`.

        Output:
            np.ndarray: Rectified image of shape `(self.out_h, self.out_w, C)` (or
            `(out_size[1], out_size[0], C)` if `out_size` is provided), preserving input dtype.
        """
        return self.calibrate(
            image=image,
            out_size=out_size,
            interpolation=interpolation,
            border_mode=border_mode,
            border_value=border_value,
        )

    def cam2perspective_indirect(self, fisheye_img: np.ndarray) -> np.ndarray:
        """
        Project a fisheye image to a perspective image using unit focal length (`z = 1.0`).

        Description:
            Direct Python port of `Ocam::cam2perspective_indirect` from `ocam.hpp`.
            For each pixel `(u, v)` in the output image of the same dimensions as `fisheye_img`,
            constructs a 3D ray `(u - distortion_center_x, v - distortion_center_y, 1.0)`,
            projects it via `world2cam_fast`, and copies the source pixel value directly.

        Parameters:
            fisheye_img (np.ndarray): Input fisheye image.
                Format & Shape: `np.ndarray` of shape `(H, W, C)` or `(H, W)`, any dtype
                (typically `np.uint8`).

        Output:
            np.ndarray: Perspective-projected image.
                Format & Shape: `np.ndarray` of the exact same shape `(H, W, C)` (or `(H, W)`)
                and `dtype` as `fisheye_img`, with out-of-bounds regions filled with zeros.
        """
        if fisheye_img is None or not isinstance(fisheye_img, np.ndarray) or fisheye_img.ndim not in (2, 3):
            raise ValueError("Input 'fisheye_img' must be a valid 2D or 3D numpy.ndarray.")

        rows, cols = fisheye_img.shape[:2]
        perspective_img = np.zeros_like(fisheye_img)

        if not self.inverse_poly:
            return perspective_img

        u_coords = np.arange(cols, dtype=np.float32) - np.float32(self.distortion_center_x)
        v_coords = np.arange(rows, dtype=np.float32) - np.float32(self.distortion_center_y)
        ray_x, ray_y = np.meshgrid(u_coords, v_coords)
        ray_z = np.ones_like(ray_x, dtype=np.float32)
        world_pts = np.stack((ray_x, ray_y, ray_z), axis=-1)

        px, py, valid_u16 = self._project_points_array(world_pts)
        in_bounds = valid_u16 & (px >= 0.0) & (py >= 0.0) & (px < float(cols)) & (py < float(rows))

        src_x = px[in_bounds].astype(np.intp)
        src_y = py[in_bounds].astype(np.intp)
        perspective_img[in_bounds] = fisheye_img[src_y, src_x]

        return perspective_img

    def build_bev_maps(
        self,
        camera_height: float = 1.958,
        pitch_deg: float = 0.0,
        mpp: float = 0.01,
        bev_w: int = 1600,
        bev_h: int = 2400,
        pub_w: Optional[int] = None,
        pub_h: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Build and store Bird's-Eye View (BEV) ground-plane projection lookup maps.

        Description:
            Port of `CameraNode::build_bev_maps` from `camera.cpp`. Projects a top-down
            ground grid of size `(bev_h, bev_w)` with resolution `mpp` (meters per pixel),
            camera mounting height `camera_height` (meters), and camera pitch angle `pitch_deg`
            (degrees) into the fisheye image coordinate space using `world2cam_fast`. Stores
            the resulting OpenCV remap tables in `self.bev_map_x` and `self.bev_map_y`.

        Parameters:
            camera_height (float): Height of the camera above the ground plane in meters.
                Format: float scalar. Defaults to `1.958`.
            pitch_deg (float): Camera pitch angle in degrees.
                Format: float scalar. Defaults to `0.0`.
            mpp (float): Meters per pixel in the BEV output grid.
                Format: positive float scalar. Defaults to `0.01`.
            bev_w (int): Width of the BEV output grid in pixels.
                Format: positive integer scalar. Defaults to `1600`.
            bev_h (int): Height of the BEV output grid in pixels.
                Format: positive integer scalar. Defaults to `2400`.
            pub_w (Optional[int]): Published/scaled source image width in pixels. If `None`,
                uses `self.in_w` (no horizontal scaling). Format: positive integer scalar.
                Defaults to `None`.
            pub_h (Optional[int]): Published/scaled source image height in pixels. If `None`,
                uses `self.in_h` (no vertical scaling). Format: positive integer scalar.
                Defaults to `None`.

        Output:
            Tuple[np.ndarray, np.ndarray]: A 2-tuple `(bev_map_x, bev_map_y)`:
                - `bev_map_x`: Horizontal source pixel lookup map, `np.ndarray` of shape
                  `(bev_h, bev_w)` and dtype `np.float32` (`-1.0` where invalid).
                - `bev_map_y`: Vertical source pixel lookup map, `np.ndarray` of shape
                  `(bev_h, bev_w)` and dtype `np.float32` (`-1.0` where invalid).
        """
        target_pub_w = float(pub_w if pub_w is not None else self.in_w)
        target_pub_h = float(pub_h if pub_h is not None else self.in_h)

        cos_p = math.cos(pitch_deg * math.pi / 180.0)
        sin_p = math.sin(pitch_deg * math.pi / 180.0)

        bx = np.arange(bev_w, dtype=np.float64)
        by = np.arange(bev_h, dtype=np.float64)
        bx_grid, by_grid = np.meshgrid(bx, by)

        x_ground = (bx_grid - bev_w / 2.0) * mpp
        z_ground = (bev_h - 1 - by_grid) * mpp
        y_ground = float(camera_height)

        x_rot = x_ground
        y_rot = y_ground * cos_p - z_ground * sin_p
        z_rot = y_ground * sin_p + z_ground * cos_p

        valid_ray = (z_rot > 0.1) & (y_rot > 0.0)
        world_pts = np.stack((x_rot, y_rot, z_rot), axis=-1).astype(np.float32)

        px, py, valid_u16 = self._project_points_array(world_pts)
        in_bounds = (
            valid_ray
            & valid_u16
            & (px >= 0.0)
            & (px < float(self.in_w))
            & (py >= 0.0)
            & (py < float(self.in_h))
        )

        scale_x = np.float32(target_pub_w / float(self.in_w))
        scale_y = np.float32(target_pub_h / float(self.in_h))

        self.bev_map_x = np.where(in_bounds, px * scale_x, np.float32(-1.0)).astype(np.float32, copy=False)
        self.bev_map_y = np.where(in_bounds, py * scale_y, np.float32(-1.0)).astype(np.float32, copy=False)

        return self.bev_map_x, self.bev_map_y

    def get_camera_info(
        self,
        pub_w: Optional[int] = None,
        pub_h: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Get the rectified pinhole camera intrinsic parameters (`K`, `P`, `R`, `D`).

        Description:
            Computes the virtual pinhole camera intrinsic and projection matrices for the
            rectified image, replicating the `rect_camera_info_` construction in
            `CameraNode::build_rectify_maps` from `camera.cpp`.

        Parameters:
            pub_w (Optional[int]): Target output width in pixels to scale the intrinsics to.
                If `None`, uses `self.out_w`. Format: positive integer scalar. Defaults to `None`.
            pub_h (Optional[int]): Target output height in pixels to scale the intrinsics to.
                If `None`, uses `self.out_h`. Format: positive integer scalar. Defaults to `None`.

        Output:
            Dict[str, Any]: Dictionary containing rectified camera calibration parameters:
                - `"width"` (`int`): Output image width in pixels.
                - `"height"` (`int`): Output image height in pixels.
                - `"distortion_model"` (`str`): `"plumb_bob"`.
                - `"d"` (`np.ndarray`): Distortion coefficients `[0, 0, 0, 0, 0]` of shape `(5,)`,
                  dtype `np.float64`.
                - `"k"` (`np.ndarray`): Intrinsic matrix `K` of shape `(3, 3)`, dtype `np.float64`.
                - `"p"` (`np.ndarray`): Projection matrix `P` of shape `(3, 4)`, dtype `np.float64`.
                - `"r"` (`np.ndarray`): Rectification matrix `R` (identity) of shape `(3, 3)`,
                  dtype `np.float64`.
        """
        if self.rect_map_x is None or self.rect_map_y is None:
            self.build_rectify_maps()

        target_w = int(pub_w if pub_w is not None else self.out_w)
        target_h = int(pub_h if pub_h is not None else self.out_h)

        new_cx = float(self.cx * target_w / self.in_w)
        new_cy = float(self.cy * target_h / self.in_h)
        new_f = float(self.focal_length * target_w / self.in_w)

        k_mat = np.array(
            [
                [new_f, 0.0, new_cx],
                [0.0, new_f, new_cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        p_mat = np.array(
            [
                [new_f, 0.0, new_cx, 0.0],
                [0.0, new_f, new_cy, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        )
        r_mat = np.eye(3, dtype=np.float64)
        d_vec = np.zeros(5, dtype=np.float64)

        return {
            "width": target_w,
            "height": target_h,
            "distortion_model": "plumb_bob",
            "d": d_vec,
            "k": k_mat,
            "p": p_mat,
            "r": r_mat,
        }

    @property
    def intrinsics_k(self) -> Tuple[float, float, float, float]:
        """
        Return rectified pinhole intrinsics as `(fx, fy, cx, cy)` in pixels.

        Output:
            Tuple[float, float, float, float]: `(self.focal_length, self.focal_length, self.cx, self.cy)`.
        """
        return (float(self.focal_length), float(self.focal_length), float(self.cx), float(self.cy))

    def crop_pointcloud_to_pov(
        self,
        pointcloud: np.ndarray,
        lidar_offset: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        rectified: bool = True,
        degrees: bool = False,
    ) -> np.ndarray:
        """
        Crop a 3D LiDAR point cloud to only the points visible within the camera's field of view (POV).

        Description:
            Takes a LiDAR point cloud of shape `(N, 3)` with columns `(x, y, z)` or `(N, 4)` with
            columns `(x, y, z, intensity)` in the standard ROS coordinate frame (`+X` front, `+Y` left,
            `+Z` up), temporarily transforms the 3D coordinates into the camera frame using
            `lidar_offset = (x, y, z, r, p, y)` (the pose of the LiDAR relative to the camera in the
            ROS frame), converts them to the camera optical frame (`+X_opt` right, `+Y_opt` down,
            `+Z_opt` front), and filters for points that lie in front of the camera and project inside
            the camera's image bounds. Returns the filtered subset of points in the **original LiDAR
            coordinate frame** (without the offset applied), preserving the input column format
            (`(M, 3)` or `(M, 4)`).

        Parameters:
            pointcloud (np.ndarray): Input LiDAR point cloud in the LiDAR's ROS frame
                (`+X` front, `+Y` left, `+Z` up).
                Format & Shape: 2D `np.ndarray` of shape `(N, 3)` (`[x, y, z]`) or `(N, 4)`
                (`[x, y, z, intensity]`), typically `dtype=np.float32` or `np.float64`.
            lidar_offset (Sequence[float]): Optional 6-DoF extrinsic offset `(x, y, z, r, p, y)`
                from the camera to the LiDAR in the standard ROS frame (`+X` front, `+Y` left, `+Z` up):
                - `x, y, z`: Translation in meters from the camera to the LiDAR (e.g., if the LiDAR
                  is 20 cm below the camera, `(0.0, 0.0, -0.2, 0.0, 0.0, 0.0)`).
                - `r, p, y`: Roll (about `+X`), pitch (about `+Y`), and yaw (about `+Z`) angles
                  in radians (or degrees if `degrees=True`).
                Format & Shape: Tuple, list, or 1D `np.ndarray` of 6 floats of shape `(6,)`.
                Defaults to `(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)`.
            rectified (bool): If `True`, crops to the rectified pinhole image POV (both within
                the `[0, out_w) x [0, out_h)` pinhole FOV of `calibrate()` and within the valid
                `[0, in_w) x [0, in_h)` fisheye sensor area). If `False`, crops to the full raw
                fisheye sensor POV `[0, in_w) x [0, in_h)` using `world2cam_fast`.
                Format: boolean scalar. Defaults to `True`.
            degrees (bool): If `True`, interprets the `r, p, y` angles in `lidar_offset` as degrees
                instead of radians. Format: boolean scalar. Defaults to `False`.

        Output:
            np.ndarray: Cropped point cloud containing only the points inside the camera POV,
                preserved in the **original LiDAR coordinate frame** (without `lidar_offset` applied).
                Format & Shape: 2D `np.ndarray` of shape `(M, 3)` (if input was `(N, 3)`) or `(M, 4)`
                (if input was `(N, 4)`), where `0 <= M <= N`, with the same columns and `dtype`
                as `pointcloud`.

        Raises:
            ValueError: If `pointcloud` does not have shape `(N, 3)` or `(N, 4)`, or `lidar_offset`
                does not have 6 elements.
            RuntimeError: If calibration parameters (`inverse_poly`) have not been loaded.
        """
        if (
            not isinstance(pointcloud, np.ndarray)
            or pointcloud.ndim != 2
            or pointcloud.shape[1] not in (3, 4)
        ):
            raise ValueError(
                f"Expected 'pointcloud' to be a 2D numpy.ndarray of shape (N, 3) or (N, 4), "
                f"got {type(pointcloud).__name__} with shape {getattr(pointcloud, 'shape', None)}."
            )

        offset_arr = np.asarray(lidar_offset, dtype=np.float64).flatten()
        if offset_arr.size != 6:
            raise ValueError(
                f"Expected 'lidar_offset' to have 6 elements (x, y, z, r, p, y), got {offset_arr.size}."
            )

        if not self.inverse_poly:
            raise RuntimeError("Cannot crop point cloud: 'inverse_poly' is empty. Load calibration JSON first.")

        if pointcloud.shape[0] == 0:
            return pointcloud.copy()

        if rectified and (self.rect_map_x is None or self.rect_map_y is None or self.focal_length <= 0.0):
            self.build_rectify_maps()

        tx, ty, tz, roll, pitch, yaw = (
            float(offset_arr[0]),
            float(offset_arr[1]),
            float(offset_arr[2]),
            float(offset_arr[3]),
            float(offset_arr[4]),
            float(offset_arr[5]),
        )

        if degrees:
            roll = math.radians(roll)
            pitch = math.radians(pitch)
            yaw = math.radians(yaw)

        xyz_lidar = pointcloud[:, :3].astype(np.float32, copy=False)

        # Apply 6-DoF camera-to-LiDAR offset in ROS frame (+X front, +Y left, +Z up):
        # p_cam_ros = R_z(yaw) * R_y(pitch) * R_x(roll) * p_lidar + [tx, ty, tz]
        if roll != 0.0 or pitch != 0.0 or yaw != 0.0:
            rot_mat = euler_to_rot_mat(roll, pitch, yaw).astype(np.float32)
            xyz_cam_ros = xyz_lidar @ rot_mat.T
        else:
            xyz_cam_ros = xyz_lidar.copy()

        if tx != 0.0 or ty != 0.0 or tz != 0.0:
            xyz_cam_ros[:, 0] += np.float32(tx)
            xyz_cam_ros[:, 1] += np.float32(ty)
            xyz_cam_ros[:, 2] += np.float32(tz)

        # Convert from Camera ROS frame (+X front, +Y left, +Z up)
        # to Camera Optical frame (+X_opt right, +Y_opt down, +Z_opt front)
        x_opt = -xyz_cam_ros[:, 1]
        y_opt = -xyz_cam_ros[:, 2]
        z_opt = xyz_cam_ros[:, 0]

        in_front = z_opt > np.float32(0.0)
        if not np.any(in_front):
            return pointcloud[:0].copy()

        pts_opt_front = np.stack((x_opt[in_front], y_opt[in_front], z_opt[in_front]), axis=-1)
        px, py, valid_u16 = self._project_points_array(pts_opt_front)
        in_pov_front = (
            valid_u16
            & (px >= 0.0)
            & (px < float(self.in_w))
            & (py >= 0.0)
            & (py < float(self.in_h))
        )

        if rectified:
            f = np.float32(self.focal_length)
            cx = np.float32(self.cx)
            cy = np.float32(self.cy)
            z_front = pts_opt_front[:, 2]
            u_rect = (pts_opt_front[:, 0] / z_front) * f + cx
            v_rect = (pts_opt_front[:, 1] / z_front) * f + cy
            in_rect = (
                (u_rect >= 0.0)
                & (u_rect < float(self.out_w))
                & (v_rect >= 0.0)
                & (v_rect < float(self.out_h))
            )
            in_pov_front = in_pov_front & in_rect

        full_mask = np.zeros(pointcloud.shape[0], dtype=bool)
        full_mask[in_front] = in_pov_front

        return pointcloud[full_mask]

    def crop_pointcloud(
        self,
        pointcloud: np.ndarray,
        lidar_offset: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        rectified: bool = True,
        degrees: bool = False,
    ) -> np.ndarray:
        """
        Alias for `crop_pointcloud_to_pov()` to filter an `(N, 3)` or `(N, 4)` point cloud to the camera POV.

        Description:
            Filters an `(N, 3)` (`[x, y, z]`) or `(N, 4)` (`[x, y, z, intensity]`) LiDAR point cloud
            in the ROS frame (`+X` front, `+Y` left, `+Z` up) to only the points visible in the camera
            POV, accounting for the optional camera-to-LiDAR offset `(x, y, z, r, p, y)`, and returns
            the kept points in their original LiDAR coordinate frame with the same column count
            (`(M, 3)` or `(M, 4)`). See `crop_pointcloud_to_pov()` for full details.

        Parameters:
            pointcloud (np.ndarray): Input LiDAR point cloud of shape `(N, 3)` or `(N, 4)`.
            lidar_offset (Sequence[float]): Optional camera-to-LiDAR offset `(x, y, z, r, p, y)`
                in the ROS frame, of shape `(6,)`. Defaults to `(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)`.
            rectified (bool): Whether to restrict to the rectified pinhole POV (`True`) or full raw
                fisheye POV (`False`). Defaults to `True`.
            degrees (bool): Whether `r, p, y` in `lidar_offset` are in degrees (`True`) or
                radians (`False`). Defaults to `False`.

        Output:
            np.ndarray: Filtered point cloud of shape `(M, 3)` or `(M, 4)` (matching the input's
            second dimension) in the original coordinate frame without the offset applied.
        """
        return self.crop_pointcloud_to_pov(
            pointcloud=pointcloud,
            lidar_offset=lidar_offset,
            rectified=rectified,
            degrees=degrees,
        )


class PinholeYamlCamera:
    """
    Rectified pinhole camera model built from a ROS `camera_info` YAML (`plumb_bob`).

    Description:
        Undistorts raw images using the calibrated `camera_matrix` (`K`) and
        `distortion_coefficients` (`D`) into an isotropic virtual pinhole view
        (`K_rect`) while exposing the same interface as `Ocam` (`focal_length`, `cx`,
        `cy`, `out_w`, `out_h`, `intrinsics_k`, `calibrate`, `get_camera_info`,
        `crop_pointcloud_to_pov`, `crop_pointcloud`).
    """

    def __init__(
        self,
        yaml_path: str = DEFAULT_CAMERA_CALIB_YAML,
        fov: Optional[float] = None,
        rect_focal: float = DEFAULT_PINHOLE_FOCAL,
        out_w: Optional[int] = None,
        out_h: Optional[int] = None,
    ) -> None:
        """
        Load ROS camera calibration YAML and build OpenCV undistort-rectify lookup maps.

        Parameters:
            yaml_path (str): Path to a ROS `camera_info` YAML file.
                Defaults to `DEFAULT_CAMERA_CALIB_YAML`.
            fov (Optional[float]): Optional rectified horizontal FOV in degrees; when set,
                overrides `rect_focal` as `out_w / (2 * tan(fov / 2))`. Defaults to `None`.
            rect_focal (float): Target virtual pinhole focal length in pixels when `fov`
                is `None`. Defaults to `628.0`.
            out_w (Optional[int]): Optional rectified output width (defaults to YAML width).
            out_h (Optional[int]): Optional rectified output height (defaults to YAML height).

        Output:
            None
        """
        with open(yaml_path, "r", encoding="utf-8") as file:
            cfg = yaml.safe_load(file)

        self.in_w: int = int(cfg["image_width"])
        self.in_h: int = int(cfg["image_height"])
        self.out_w: int = int(out_w if out_w is not None else self.in_w)
        self.out_h: int = int(out_h if out_h is not None else self.in_h)
        self.K_raw: np.ndarray = np.asarray(cfg["camera_matrix"]["data"], dtype=np.float64).reshape(3, 3)
        self.D_raw: np.ndarray = np.asarray(cfg["distortion_coefficients"]["data"], dtype=np.float64)

        if fov is not None:
            self.focal_length: float = float(self.out_w) / (2.0 * math.tan(math.radians(float(fov)) / 2.0))
        else:
            self.focal_length = float(rect_focal) * (float(self.out_w) / float(self.in_w))

        self.fov: float = 2.0 * math.degrees(math.atan2(float(self.out_w) / 2.0, self.focal_length))
        self.cx: float = self.out_w / 2.0
        self.cy: float = self.out_h / 2.0
        self.K_rect: np.ndarray = np.array(
            [[self.focal_length, 0.0, self.cx], [0.0, self.focal_length, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self.projection_matrix: np.ndarray = np.array(
            [
                [self.focal_length, 0.0, self.cx, 0.0],
                [0.0, self.focal_length, self.cy, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        )
        self.rect_map_x, self.rect_map_y = cv2.initUndistortRectifyMap(
            self.K_raw, self.D_raw, np.eye(3), self.K_rect, (self.out_w, self.out_h), cv2.CV_32FC1
        )

    @property
    def intrinsics_k(self) -> Tuple[float, float, float, float]:
        """
        Return rectified pinhole intrinsics as `(fx, fy, cx, cy)` in pixels.

        Output:
            Tuple[float, float, float, float]: `(self.focal_length, self.focal_length, self.cx, self.cy)`.
        """
        return (float(self.focal_length), float(self.focal_length), float(self.cx), float(self.cy))

    def calibrate(
        self,
        image: np.ndarray,
        interpolation: int = cv2.INTER_LINEAR,
        border_mode: int = cv2.BORDER_CONSTANT,
        border_value: Union[int, float, Tuple[int, ...]] = (0, 0, 0),
    ) -> np.ndarray:
        """
        Undistort and rectify a raw BGR camera frame into the virtual pinhole view.

        Parameters:
            image (np.ndarray): Input raw BGR image `(H, W, 3)` or `(H, W)`.
            interpolation (int): OpenCV interpolation flag. Defaults to `cv2.INTER_LINEAR`.
            border_mode (int): OpenCV border mode flag. Defaults to `cv2.BORDER_CONSTANT`.
            border_value (Union[int, float, Tuple[int, ...]]): Border fill value.

        Output:
            np.ndarray: Rectified image of shape `(self.out_h, self.out_w, ...)`.
        """
        if image is None or not isinstance(image, np.ndarray) or image.ndim not in (2, 3):
            raise ValueError("Input 'image' must be a valid 2D or 3D numpy.ndarray.")
        if image.shape[1] != self.in_w or image.shape[0] != self.in_h:
            image = cv2.resize(image, (self.in_w, self.in_h), interpolation=interpolation)
        return cv2.remap(
            image,
            self.rect_map_x,
            self.rect_map_y,
            interpolation=interpolation,
            borderMode=border_mode,
            borderValue=border_value,
        )

    def rectify(self, image: np.ndarray, **kwargs: Any) -> np.ndarray:
        """Alias for `calibrate()`."""
        return self.calibrate(image, **kwargs)

    def get_camera_info(self, pub_w: Optional[int] = None, pub_h: Optional[int] = None) -> Dict[str, Any]:
        """
        Return ROS2-style `CameraInfo` dictionary for the rectified pinhole image.

        Parameters:
            pub_w (Optional[int]): Target published width (defaults to `self.out_w`).
            pub_h (Optional[int]): Target published height (defaults to `self.out_h`).

        Output:
            Dict[str, Any]: Dictionary with keys `"width"`, `"height"`, `"distortion_model"`,
                `"d"`, `"k"`, `"p"`, `"r"`.
        """
        target_w = int(pub_w if pub_w is not None else self.out_w)
        target_h = int(pub_h if pub_h is not None else self.out_h)
        sx = float(target_w) / float(self.out_w)
        sy = float(target_h) / float(self.out_h)
        fx, fy, cx, cy = self.focal_length * sx, self.focal_length * sy, self.cx * sx, self.cy * sy
        k_mat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        p_mat = np.array([[fx, 0.0, cx, 0.0], [0.0, fy, cy, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=np.float64)
        return {
            "width": target_w,
            "height": target_h,
            "distortion_model": "plumb_bob",
            "d": np.zeros(5, dtype=np.float64),
            "k": k_mat,
            "p": p_mat,
            "r": np.eye(3, dtype=np.float64),
        }

    def crop_pointcloud_to_pov(
        self,
        pointcloud: np.ndarray,
        lidar_offset: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        rectified: bool = True,
        degrees: bool = False,
    ) -> np.ndarray:
        """
        Crop a ROS-frame LiDAR point cloud `(N, 3)` or `(N, 4)` to the camera POV.

        Description:
            Transforms LiDAR points using `lidar_offset = (x, y, z, roll, pitch, yaw)` into
            the camera frame, keeps points in front that project inside both the distorted raw
            sensor bounds `[0, in_w) x [0, in_h)` and (when `rectified=True`) the rectified
            pinhole image bounds `[0, out_w) x [0, out_h)`.

        Parameters:
            pointcloud (np.ndarray): LiDAR point cloud array `(N, 3)` or `(N, 4)`.
            lidar_offset (Sequence[float]): 6-DoF `(x, y, z, roll, pitch, yaw)` camera-to-LiDAR
                extrinsic transform (`p_cam_ros = R @ p_lidar + t`).
            rectified (bool): Whether to also enforce rectified `[0, out_w) x [0, out_h)` bounds.
            degrees (bool): Whether `roll, pitch, yaw` are in degrees. Defaults to `False`.

        Output:
            np.ndarray: Filtered subset of `pointcloud` in its original LiDAR frame.
        """
        if not isinstance(pointcloud, np.ndarray) or pointcloud.ndim != 2 or pointcloud.shape[1] not in (3, 4):
            raise ValueError(
                f"Expected 'pointcloud' to be a 2D numpy.ndarray of shape (N, 3) or (N, 4), "
                f"got {type(pointcloud).__name__} with shape {getattr(pointcloud, 'shape', None)}."
            )
        offset_arr = np.asarray(lidar_offset, dtype=np.float64).flatten()
        if offset_arr.size != 6:
            raise ValueError(f"Expected 'lidar_offset' to have 6 elements (x, y, z, r, p, y), got {offset_arr.size}.")
        if pointcloud.shape[0] == 0:
            return pointcloud.copy()

        tx, ty, tz, roll, pitch, yaw = [float(v) for v in offset_arr]
        if degrees:
            roll, pitch, yaw = math.radians(roll), math.radians(pitch), math.radians(yaw)

        pts = np.asarray(pointcloud[:, :3], dtype=np.float64)
        rot = euler_to_rot_mat(roll, pitch, yaw) if (roll or pitch or yaw) else np.eye(3, dtype=np.float64)
        cam_ros = (pts @ rot.T) + np.array([tx, ty, tz], dtype=np.float64)

        in_front = cam_ros[:, 0] > 0.1
        if not np.any(in_front):
            return pointcloud[:0].copy()

        cam_front = cam_ros[in_front]
        opt_front = np.stack((-cam_front[:, 1], -cam_front[:, 2], cam_front[:, 0]), axis=-1)

        # Enforce distorted sensor bounds so points behind masked top/bottom arcs are also excluded.
        uv_raw, _ = cv2.projectPoints(opt_front, np.zeros(3), np.zeros(3), self.K_raw, self.D_raw)
        uv_raw = uv_raw.reshape(-1, 2)
        in_pov = (
            (uv_raw[:, 0] >= 0.0)
            & (uv_raw[:, 0] < float(self.in_w))
            & (uv_raw[:, 1] >= 0.0)
            & (uv_raw[:, 1] < float(self.in_h))
        )

        if rectified:
            u_rect = self.cx + self.focal_length * (opt_front[:, 0] / opt_front[:, 2])
            v_rect = self.cy + self.focal_length * (opt_front[:, 1] / opt_front[:, 2])
            in_pov &= (
                (u_rect >= 0.0)
                & (u_rect < float(self.out_w))
                & (v_rect >= 0.0)
                & (v_rect < float(self.out_h))
            )

        mask = np.zeros(pointcloud.shape[0], dtype=bool)
        mask[in_front] = in_pov
        return pointcloud[mask]

    def crop_pointcloud(
        self,
        pointcloud: np.ndarray,
        lidar_offset: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        rectified: bool = True,
        degrees: bool = False,
    ) -> np.ndarray:
        """Alias for `crop_pointcloud_to_pov()`."""
        return self.crop_pointcloud_to_pov(
            pointcloud=pointcloud, lidar_offset=lidar_offset, rectified=rectified, degrees=degrees
        )


def load_camera_model(
    calib_path: str = DEFAULT_CAMERA_CALIB_YAML,
    fov: Optional[float] = None,
    rect_focal: float = DEFAULT_PINHOLE_FOCAL,
) -> Union[PinholeYamlCamera, Ocam]:
    """
    Instantiate either a `PinholeYamlCamera` (`.yaml`/`.yml`) or `Ocam` (`.json`) model.

    Parameters:
        calib_path (str): Path to a ROS `camera_info` YAML file or OCam JSON file.
        fov (Optional[float]): Optional rectified horizontal FOV override in degrees.
        rect_focal (float): Default pinhole focal length in pixels when `fov` is `None` for YAML.

    Output:
        Union[PinholeYamlCamera, Ocam]: Calibrated camera model instance.
    """
    ext = os.path.splitext(calib_path)[1].lower()
    if ext in (".yaml", ".yml"):
        return PinholeYamlCamera(calib_path, fov=fov, rect_focal=rect_focal)
    return Ocam(calib_path, fov=float(fov) if fov is not None else LEOPARD_FOV)
