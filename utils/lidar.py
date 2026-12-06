"""
LiDAR Point Cloud File I/O and ROS2 Publishing Utilities.

This module provides helper functions for reading LiDAR point clouds from `.pcd`
(ASCII, binary, or binary_compressed) and KITTI-style `.bin` files, writing `.pcd`
and `.bin` files, and publishing point clouds as `sensor_msgs.msg.PointCloud2`
messages in ROS2.
"""

from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple, Union
from types import SimpleNamespace

import numpy as np

try:
    import open3d as o3d
except ImportError:
    o3d = None

try:
    from builtin_interfaces.msg import Duration
    from geometry_msgs.msg import Point
    from rclpy.node import Node
    from rclpy.publisher import Publisher
    from sensor_msgs.msg import PointCloud2, PointField
    from std_msgs.msg import ColorRGBA, Header
    from visualization_msgs.msg import Marker, MarkerArray
except ImportError:
    Duration = Any
    Point = Any
    Node = Any
    Publisher = Any
    PointCloud2 = Any
    PointField = Any
    ColorRGBA = Any
    Header = Any
    Marker = Any
    MarkerArray = Any

from utils.misc import build_ros_header as _build_ros_header

# Default ROS2 LiDAR frame ID used across the project (e.g., data_viewer.py)
DEFAULT_LIDAR_FRAME_ID: str = "lidartengah"

# 12 cuboid edge index pairs matching BoxerBoxes3D.corners (bottom 0..3, top 4..7)
_BOX3D_EDGE_INDICES: Tuple[Tuple[int, int], ...] = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
)

_DEFAULT_CLASS_COLORS_RGB: dict[str, Tuple[float, float, float]] = {
    "car": (0.1, 0.9, 0.2),
    "person": (1.0, 0.85, 0.1),
    "bicycle": (1.0, 0.5, 0.1),
    "motorcycle": (0.95, 0.2, 0.9),
}

_FALLBACK_BOX_COLORS_RGB: Tuple[Tuple[float, float, float], ...] = (
    (0.1, 0.9, 0.2),
    (0.1, 0.8, 1.0),
    (1.0, 0.6, 0.1),
    (0.95, 0.2, 0.8),
    (1.0, 0.9, 0.1),
    (0.3, 0.5, 1.0),
)


def read_pcd(
    pcd_path: Union[str, Path],
    include_intensity: bool = False,
    remove_nonfinite: bool = False,
) -> np.ndarray:
    """
    Read a 3D LiDAR point cloud from a `.pcd` (Point Cloud Data) file.

    Description:
        Parses the `.pcd` file header and loads the point cloud coordinates into a
        contiguous `np.float32` NumPy array. For `DATA binary` files with unit field
        counts, uses a zero-copy structured NumPy dtype mapping (`np.fromfile`) for
        maximum speed. For `DATA ascii`, `DATA binary_compressed`, or non-standard headers,
        automatically falls back to `np.loadtxt` or `open3d.io.read_point_cloud`.

    Parameters:
        pcd_path (Union[str, Path]): Path to the `.pcd` file to read.
            Format: string or `pathlib.Path` pointing to an existing `.pcd` file.
        include_intensity (bool): If `False`, returns only the 3D spatial coordinates
            `[x, y, z]` of shape `(N, 3)`. If `True`, includes the `intensity` column
            (defaulting to `0.0` if the file has no `"intensity"` field) and returns
            shape `(N, 4)` (`[x, y, z, intensity]`).
            Format: boolean scalar. Defaults to `False`.
        remove_nonfinite (bool): If `True`, filters out any point rows containing
            `NaN` or `Inf` values. Format: boolean scalar. Defaults to `False`.

    Output:
        np.ndarray: Loaded point cloud array.
            Format & Shape: Contiguous 2D `np.ndarray` of dtype `np.float32` with shape:
            - `(N, 3)` with columns `[x, y, z]` when `include_intensity=False`.
            - `(N, 4)` with columns `[x, y, z, intensity]` when `include_intensity=True`.

    Raises:
        FileNotFoundError: If `pcd_path` does not exist.
        RuntimeError: If the PCD format requires Open3D fallback and `open3d` is not installed.
    """
    pcd_path = Path(pcd_path)
    if not pcd_path.is_file():
        raise FileNotFoundError(f"PCD file not found at: {pcd_path}")

    with open(pcd_path, "rb") as pcd_file:
        header_lines = []
        while True:
            raw_header_line = pcd_file.readline()
            if not raw_header_line:
                break
            header_line = raw_header_line.decode("ascii", errors="ignore").strip()
            header_lines.append(header_line)
            if header_line.startswith("DATA"):
                break
        header_size_in_bytes = pcd_file.tell()

    header_values = {}
    for header_line in header_lines:
        header_parts = header_line.split()
        if header_parts and not header_parts[0].startswith("#"):
            header_values[header_parts[0]] = header_parts[1:]

    data_format = header_values.get("DATA", [""])[0].lower()
    field_names = header_values.get("FIELDS", header_values.get("FIELD", []))
    field_sizes = [int(size) for size in header_values.get("SIZE", [])]
    field_types = header_values.get("TYPE", [])
    field_counts = [int(count) for count in header_values.get("COUNT", ["1"] * len(field_names))]
    declared_point_count = int(header_values.get("POINTS", ["0"])[0])

    num_out_cols = 4 if include_intensity else 3

    can_use_numpy_binary = (
        data_format == "binary"
        and len(field_names) > 0
        and len(field_names) == len(field_sizes) == len(field_types)
        and all(count == 1 for count in field_counts)
        and len(set(field_names)) == len(field_names)
        and all(axis_name in field_names for axis_name in ("x", "y", "z"))
    )

    if can_use_numpy_binary:
        structured_point_dtype = np.dtype(
            {
                "names": field_names,
                "formats": [
                    f"<{field_type.lower()}{field_size}"
                    for field_type, field_size in zip(field_types, field_sizes)
                ],
            }
        )
        structured_points = np.fromfile(
            pcd_path,
            dtype=structured_point_dtype,
            count=declared_point_count,
            offset=header_size_in_bytes,
        )
        points = np.empty((structured_points.shape[0], num_out_cols), dtype=np.float32)
        points[:, 0] = structured_points["x"]
        points[:, 1] = structured_points["y"]
        points[:, 2] = structured_points["z"]
        if include_intensity:
            if "intensity" in field_names:
                points[:, 3] = structured_points["intensity"]
            else:
                points[:, 3] = 0.0
    elif data_format == "ascii" and all(axis_name in field_names for axis_name in ("x", "y", "z")):
        with open(pcd_path, "rb") as pcd_file:
            pcd_file.seek(header_size_in_bytes)
            raw_ascii = np.loadtxt(pcd_file, dtype=np.float32, ndmin=2)
        if raw_ascii.size == 0:
            points = np.empty((0, num_out_cols), dtype=np.float32)
        else:
            x_idx = field_names.index("x")
            y_idx = field_names.index("y")
            z_idx = field_names.index("z")
            points = np.empty((raw_ascii.shape[0], num_out_cols), dtype=np.float32)
            points[:, 0] = raw_ascii[:, x_idx]
            points[:, 1] = raw_ascii[:, y_idx]
            points[:, 2] = raw_ascii[:, z_idx]
            if include_intensity:
                if "intensity" in field_names:
                    points[:, 3] = raw_ascii[:, field_names.index("intensity")]
                else:
                    points[:, 3] = 0.0
    else:
        if o3d is None:
            raise RuntimeError(
                f"Cannot read PCD file '{pcd_path}' with DATA='{data_format}': "
                "Open3D is not installed for fallback parsing."
            )
        open3d_point_cloud = o3d.io.read_point_cloud(str(pcd_path))
        xyz = np.ascontiguousarray(open3d_point_cloud.points, dtype=np.float32)
        if include_intensity:
            points = np.zeros((xyz.shape[0], 4), dtype=np.float32)
            points[:, :3] = xyz
        else:
            points = xyz

    if remove_nonfinite and points.shape[0] > 0:
        points = np.ascontiguousarray(points[np.isfinite(points).all(axis=1)], dtype=np.float32)

    return points


def read_bin(
    bin_path: Union[str, Path],
    include_intensity: bool = False,
    num_fields: int = 4,
    remove_nonfinite: bool = False,
) -> np.ndarray:
    """
    Read a 3D LiDAR point cloud from a raw binary KITTI-style `.bin` file.

    Description:
        Loads a flat `float32` binary point cloud file (such as KITTI `velodyne/*.bin`
        where each point is stored as `num_fields` consecutive 32-bit floats
        `[x, y, z, intensity]`), reshapes it to `(N, num_fields)`, and returns either
        `(N, 3)` (`[x, y, z]`) or `(N, 4)` (`[x, y, z, intensity]`).

    Parameters:
        bin_path (Union[str, Path]): Path to the `.bin` point cloud file.
            Format: string or `pathlib.Path` pointing to an existing `.bin` file.
        include_intensity (bool): If `False`, returns only the `[x, y, z]` coordinates
            of shape `(N, 3)`. If `True`, returns `[x, y, z, intensity]` of shape `(N, 4)`.
            Format: boolean scalar. Defaults to `False`.
        num_fields (int): Number of `float32` fields stored per point in the binary file.
            Format: positive integer scalar (`>= 3`, typically `4` for KITTI `.bin` files).
            Defaults to `4`.
        remove_nonfinite (bool): If `True`, filters out any point rows containing
            `NaN` or `Inf` values. Format: boolean scalar. Defaults to `False`.

    Output:
        np.ndarray: Loaded point cloud array.
            Format & Shape: Contiguous 2D `np.ndarray` of dtype `np.float32` with shape:
            - `(N, 3)` with columns `[x, y, z]` when `include_intensity=False`.
            - `(N, 4)` with columns `[x, y, z, intensity]` when `include_intensity=True`.

    Raises:
        FileNotFoundError: If `bin_path` does not exist.
        ValueError: If `num_fields < 3` or the file float count is not divisible by `num_fields`.
    """
    bin_path = Path(bin_path)
    if not bin_path.is_file():
        raise FileNotFoundError(f"Binary point cloud file not found at: {bin_path}")

    if num_fields < 3:
        raise ValueError(f"Expected 'num_fields' >= 3, got {num_fields}.")

    raw_floats = np.fromfile(bin_path, dtype=np.float32)
    if raw_floats.size % num_fields != 0:
        raise ValueError(
            f"Binary file '{bin_path}' contains {raw_floats.size} float32 values, "
            f"which is not divisible by num_fields={num_fields}."
        )

    points = raw_floats.reshape(-1, num_fields)

    if include_intensity:
        if num_fields >= 4:
            points = np.ascontiguousarray(points[:, :4], dtype=np.float32)
        else:
            padded = np.zeros((points.shape[0], 4), dtype=np.float32)
            padded[:, :3] = points[:, :3]
            points = padded
    else:
        points = np.ascontiguousarray(points[:, :3], dtype=np.float32)

    if remove_nonfinite and points.shape[0] > 0:
        points = np.ascontiguousarray(points[np.isfinite(points).all(axis=1)], dtype=np.float32)

    return points

def _boxes7d_to_corners(boxes_7d: np.ndarray) -> np.ndarray:
    """
    Compute `(M, 8, 3)` corner coordinates from `(M, 7)` 3D boxes `[x, y, z, dx, dy, dz, yaw]`.

    Parameters:
        boxes_7d (np.ndarray): Array of 3D boxes of shape `(M, 7)`.

    Output:
        np.ndarray: Corner coordinates of shape `(M, 8, 3)` and dtype `np.float32`.
    """
    boxes = np.asarray(boxes_7d, dtype=np.float32)
    if boxes.ndim == 1:
        boxes = boxes[None, :]
    if boxes.shape[0] == 0:
        return np.zeros((0, 8, 3), dtype=np.float32)

    centers = boxes[:, :3]
    dx = boxes[:, 3] * 0.5
    dy = boxes[:, 4] * 0.5
    dz = boxes[:, 5] * 0.5
    yaw = boxes[:, 6]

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


def _extract_corners_and_metadata(
    boundingbox: Any,
) -> Tuple[np.ndarray, List[str], Optional[np.ndarray]]:
    """
    Extract `(M, 8, 3)` 3D corners, labels, and scores from a `BoxerBoxes3D` or NumPy array.

    Parameters:
        boundingbox (Any): `BoxerBoxes3D` returned by `Boxer()` / `WilDet3D()`, or `(M, 7)` /
            `(M, 8, 3)` NumPy array (or `None`).

    Output:
        Tuple[np.ndarray, List[str], Optional[np.ndarray]]: `(corners (M, 8, 3), labels, scores)`.
    """
    if boundingbox is None:
        return np.zeros((0, 8, 3), dtype=np.float32), [], None

    corners_attr = getattr(boundingbox, "corners", None)
    if corners_attr is not None:
        corners = np.asarray(corners_attr, dtype=np.float32)
        if corners.ndim == 2 and corners.shape == (8, 3):
            corners = corners[None, :, :]
    else:
        arr = np.asarray(boundingbox, dtype=np.float32)
        if arr.size == 0:
            corners = np.zeros((0, 8, 3), dtype=np.float32)
        elif arr.ndim == 1 and arr.size == 7:
            corners = _boxes7d_to_corners(arr[None, :])
        elif arr.ndim == 2 and arr.shape == (8, 3):
            corners = arr[None, :, :]
        elif arr.ndim == 2 and arr.shape[1] == 7:
            corners = _boxes7d_to_corners(arr)
        elif arr.ndim == 3 and arr.shape[1:] == (8, 3):
            corners = arr
        else:
            raise ValueError(
                f"Expected 'boundingbox' to be BoxerBoxes3D or shape (M, 7) / (M, 8, 3), "
                f"got shape {arr.shape}."
            )

    num_boxes = int(corners.shape[0])
    raw_labels = getattr(boundingbox, "labels", None)
    labels = (
        [str(raw_labels[i]) for i in range(min(num_boxes, len(raw_labels)))]
        if raw_labels is not None
        else []
    )
    if len(labels) < num_boxes:
        labels.extend([""] * (num_boxes - len(labels)))

    raw_scores = getattr(boundingbox, "scores", None)
    scores = np.asarray(raw_scores, dtype=np.float32) if raw_scores is not None else None
    return np.ascontiguousarray(corners, dtype=np.float32), labels, scores


def _resolve_box_rgba(
    idx: int,
    label: str,
    alpha: float,
    color: Optional[Sequence[float]],
) -> ColorRGBA:
    """
    Create a `std_msgs.msg.ColorRGBA` for box `idx` using explicit `color` or class palette.

    Parameters:
        idx (int): Box index.
        label (str): Box class label string.
        alpha (float): Default opacity in `[0.0, 1.0]`.
        color (Optional[Sequence[float]]): Optional 3- or 4-element RGB/RGBA sequence.

    Output:
        std_msgs.msg.ColorRGBA: Resolved ROS2 color message.
    """
    if color is not None:
        vals = [float(c) for c in color]
        if len(vals) not in (3, 4):
            raise ValueError(f"Expected 'color' to have 3 (RGB) or 4 (RGBA) values, got {len(vals)}.")
        scale = 255.0 if max(vals[:3]) > 1.0 else 1.0
        r, g, b = vals[0] / scale, vals[1] / scale, vals[2] / scale
        a = vals[3] / (255.0 if len(vals) == 4 and vals[3] > 1.0 else 1.0) if len(vals) == 4 else float(alpha)
        return ColorRGBA(r=float(r), g=float(g), b=float(b), a=float(a))

    norm_label = label.strip().lower()
    rgb = _DEFAULT_CLASS_COLORS_RGB.get(
        norm_label,
        _FALLBACK_BOX_COLORS_RGB[idx % len(_FALLBACK_BOX_COLORS_RGB)],
    )
    return ColorRGBA(r=float(rgb[0]), g=float(rgb[1]), b=float(rgb[2]), a=float(alpha))


def _make_duration(lifetime_sec: float) -> Duration:
    """
    Convert a non-negative float duration in seconds to `builtin_interfaces.msg.Duration`.

    Parameters:
        lifetime_sec (float): Duration in seconds (`0.0` means persistent until overwritten).

    Output:
        builtin_interfaces.msg.Duration: ROS2 duration message.
    """
    dur = Duration()
    secs_total = max(0.0, float(lifetime_sec))
    whole_secs = int(secs_total)
    dur.sec = whole_secs
    dur.nanosec = int(round((secs_total - whole_secs) * 1e9))
    return dur


def publish_pcl(
    node: Node,
    publisher: Publisher,
    pointcloud: np.ndarray,
    frame_id: str = DEFAULT_LIDAR_FRAME_ID,
    stamp: Optional[Any] = None,
    header: Optional[Header] = None,
    is_dense: bool = False,
    include_intensity: bool = False,
) -> PointCloud2:
    """
    Build and publish a ROS2 `sensor_msgs.msg.PointCloud2` message from a NumPy point cloud.

    Description:
        Converts a 2D NumPy point cloud array of shape `(N, 3)` (`[x, y, z]`) or `(N, 4)`
        (`[x, y, z, intensity]`) into a ROS2 `PointCloud2` message with an automatically
        populated `std_msgs.msg.Header` (using `node.get_clock().now().to_msg()` and
        `frame_id="lidartengah"` by default unless overridden), and publishes it through
        `publisher.publish(...)`. Replicates the fast binary serialization in `data_viewer.py`.

    Parameters:
        node (rclpy.node.Node): Active ROS2 node instance used to obtain the current clock
            timestamp (`node.get_clock().now().to_msg()`) when `stamp` and `header` are `None`.
            Format: `rclpy.node.Node` instance.
        publisher (rclpy.publisher.Publisher): ROS2 publisher created for `sensor_msgs.msg.PointCloud2`.
            Format: `rclpy.publisher.Publisher` instance.
        pointcloud (np.ndarray): Input 3D point cloud array to publish.
            Format & Shape: 2D `np.ndarray` of shape `(N, 3)` (`[x, y, z]`) or `(N, 4)`
            (`[x, y, z, intensity]`), convertible to `np.float32`.
        frame_id (str): Coordinate frame ID assigned to `msg.header.frame_id` (ignored if a custom
            `header` with a non-empty `frame_id` is provided).
            Format: string. Defaults to `"lidartengah"`.
        stamp (Optional[builtin_interfaces.msg.Time]): Optional ROS2 timestamp assigned to
            `msg.header.stamp`. If `None`, defaults to `node.get_clock().now().to_msg()`.
            Format: `builtin_interfaces.msg.Time` or `None`. Defaults to `None`.
        header (Optional[std_msgs.msg.Header]): Optional pre-constructed ROS2 `Header` object.
            If `None`, a new `Header` is created using `frame_id` and `stamp`.
            Format: `std_msgs.msg.Header` or `None`. Defaults to `None`.
        is_dense (bool): Value for `PointCloud2.is_dense` (`True` if all points are guaranteed finite).
            Format: boolean scalar. Defaults to `False`.
        include_intensity (bool): If `True` and `pointcloud` has shape `(N, 4)`, packs 4 `FLOAT32`
            fields (`x`, `y`, `z`, `intensity`, 16 bytes/point) into the `PointCloud2` message.
            If `False` (default), packs 3 `FLOAT32` fields (`x`, `y`, `z`, 12 bytes/point), slicing
            `pointcloud[:, :3]` if a 4-column array is passed.
            Format: boolean scalar. Defaults to `False`.

    Output:
        sensor_msgs.msg.PointCloud2: The constructed and published ROS2 `PointCloud2` message.

    Raises:
        ValueError: If `pointcloud` is not a 2D NumPy array with 3 or 4 columns.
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

    message_header = _build_ros_header(node=node, frame_id=frame_id, stamp=stamp, header=header)

    use_intensity = include_intensity and pointcloud.shape[1] == 4
    if use_intensity:
        pts_f32 = np.ascontiguousarray(pointcloud[:, :4], dtype=np.float32)
        bytes_per_point = 16
        fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name="intensity", offset=12, datatype=PointField.FLOAT32, count=1),
        ]
    else:
        pts_f32 = np.ascontiguousarray(pointcloud[:, :3], dtype=np.float32)
        bytes_per_point = 12
        fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        ]

    point_count = int(pts_f32.shape[0])

    point_cloud_message = PointCloud2()
    point_cloud_message.header = message_header
    point_cloud_message.height = 1
    point_cloud_message.width = point_count
    point_cloud_message.fields = fields
    point_cloud_message.is_bigendian = False
    point_cloud_message.is_dense = bool(is_dense)
    point_cloud_message.point_step = bytes_per_point
    point_cloud_message.row_step = bytes_per_point * point_count
    point_cloud_message.data = pts_f32.tobytes()

    publisher.publish(point_cloud_message)
    return point_cloud_message


def _make_deleteall_marker(header: Header, ns: str) -> Marker:
    """
    Create a `Marker.DELETEALL` marker to clear a namespace in RViz2.

    Parameters:
        header (std_msgs.msg.Header): Message header.
        ns (str): Marker namespace to clear.

    Output:
        visualization_msgs.msg.Marker: Configured `DELETEALL` marker.
    """
    marker = Marker()
    marker.header = header
    marker.ns = ns
    marker.id = 0
    marker.action = Marker.DELETEALL
    return marker


def publish_3d_bboxes(
    node: Node,
    publisher: Publisher,
    boundingbox: Any,
    frame_id: str = DEFAULT_LIDAR_FRAME_ID,
    stamp: Optional[Any] = None,
    header: Optional[Header] = None,
    ns: str = "bboxes_3d",
    line_width: float = 0.05,
    alpha: float = 0.9,
    color: Optional[Sequence[float]] = None,
    show_labels: bool = True,
    lifetime_sec: float = 0.0,
) -> Union[MarkerArray, Marker]:
    """
    Build and publish 3D oriented bounding boxes as ROS2 visualization markers in RViz2.

    Description:
        Converts `boundingbox` (`BoxerBoxes3D` returned by `Boxer().__call__()` or `WilDet3D()`,
        or a plain `(M, 7)` `[x, y, z, dx, dy, dz, yaw]` / `(M, 8, 3)` corners array) into 12-edge
        wireframe `visualization_msgs.msg.Marker` messages and publishes via `publisher.publish(...)`.
        - When `publisher` is a `MarkerArray` publisher (recommended, e.g.
          `node.create_publisher(MarkerArray, "bboxes_3d", 10)`), prepends a `Marker.DELETEALL`
          marker so previous-frame boxes clear cleanly, followed by one `Marker.LINE_LIST` per box
          (plus optional `Marker.TEXT_VIEW_FACING` label/score markers when `show_labels=True`).
        - When `publisher` is a single `Marker` publisher (`node.create_publisher(Marker, ...)`),
          batches all boxes into a single `Marker.LINE_LIST` (or `Marker.DELETE` when empty).

    Parameters:
        node (rclpy.node.Node): Active ROS2 node used to obtain the current timestamp when
            `stamp` and `header` are `None`.
        publisher (rclpy.publisher.Publisher): ROS2 publisher for
            `visualization_msgs.msg.MarkerArray` (or `visualization_msgs.msg.Marker`).
        boundingbox (Any): 3D bounding box predictions from `Boxer().__call__()` (`BoxerBoxes3D`
            of shape `(M, 7)` with `.corners`, `.labels`, `.scores`), or an `(M, 7)` / `(M, 8, 3)`
            NumPy array (or `None`).
        frame_id (str): TF coordinate frame ID for `header.frame_id`. Should match the frame used
            by `publish_pcl()` (e.g. `"lidartengah"` or `"map"`). Defaults to `"lidartengah"`.
        stamp (Optional[builtin_interfaces.msg.Time]): Optional timestamp override. Defaults to
            `node.get_clock().now().to_msg()`.
        header (Optional[std_msgs.msg.Header]): Optional pre-constructed ROS2 header. Defaults to
            `None`.
        ns (str): Marker namespace string. Defaults to `"bboxes_3d"`.
        line_width (float): Wireframe edge thickness in meters (`scale.x`). Defaults to `0.05`.
        alpha (float): Marker opacity in `[0.0, 1.0]`. Defaults to `0.9`.
        color (Optional[Sequence[float]]): Optional fixed `(r, g, b)` or `(r, g, b, a)` color
            override (in `[0, 1]` or `[0, 255]`). When `None`, colors boxes by class label.
        show_labels (bool): When publishing a `MarkerArray`, add floating `TEXT_VIEW_FACING` markers
            showing `<label> <score>` above each box. Defaults to `True`.
        lifetime_sec (float): Optional marker auto-expire lifetime in seconds (`0.0` persists until
            the next update). Defaults to `0.0`.

    Output:
        Union[visualization_msgs.msg.MarkerArray, visualization_msgs.msg.Marker]: The constructed
        and published `MarkerArray` (or single `Marker` when `publisher.msg_type is Marker`).
    """
    message_header = _build_ros_header(node=node, frame_id=frame_id, stamp=stamp, header=header)
    corners_all, labels, scores = _extract_corners_and_metadata(boundingbox)
    num_boxes = int(corners_all.shape[0])
    dur = _make_duration(lifetime_sec)

    # Support single-Marker publishers seamlessly in addition to standard MarkerArray publishers.
    if getattr(publisher, "msg_type", None) is Marker:
        marker = Marker()
        marker.header = message_header
        marker.ns = ns
        marker.id = 0
        marker.type = Marker.LINE_LIST
        marker.pose.orientation.w = 1.0
        marker.scale.x = float(line_width)
        marker.lifetime = dur
        if num_boxes == 0:
            marker.action = Marker.DELETE
        else:
            marker.action = Marker.ADD
            points: List[Point] = []
            colors: List[ColorRGBA] = []
            for box_idx in range(num_boxes):
                c = corners_all[box_idx]
                rgba = _resolve_box_rgba(box_idx, labels[box_idx], alpha=alpha, color=color)
                for i0, i1 in _BOX3D_EDGE_INDICES:
                    p0 = Point(x=float(c[i0, 0]), y=float(c[i0, 1]), z=float(c[i0, 2]))
                    p1 = Point(x=float(c[i1, 0]), y=float(c[i1, 1]), z=float(c[i1, 2]))
                    points.extend((p0, p1))
                    colors.extend((rgba, rgba))
            marker.points = points
            marker.colors = colors
        publisher.publish(marker)
        return marker

    marker_array = MarkerArray()
    marker_array.markers.append(_make_deleteall_marker(message_header, ns))

    if show_labels:
        marker_array.markers.append(_make_deleteall_marker(message_header, f"{ns}_labels"))

    for box_idx in range(num_boxes):
        c = corners_all[box_idx]
        rgba = _resolve_box_rgba(box_idx, labels[box_idx], alpha=alpha, color=color)

        wire = Marker()
        wire.header = message_header
        wire.ns = ns
        wire.id = box_idx + 1
        wire.type = Marker.LINE_LIST
        wire.action = Marker.ADD
        wire.pose.orientation.w = 1.0
        wire.scale.x = float(line_width)
        wire.color = rgba
        wire.lifetime = dur
        wire.points = [
            pt
            for i0, i1 in _BOX3D_EDGE_INDICES
            for pt in (
                Point(x=float(c[i0, 0]), y=float(c[i0, 1]), z=float(c[i0, 2])),
                Point(x=float(c[i1, 0]), y=float(c[i1, 1]), z=float(c[i1, 2])),
            )
        ]
        marker_array.markers.append(wire)

        if show_labels:
            lab = labels[box_idx]
            sc = float(scores[box_idx]) if (scores is not None and box_idx < len(scores)) else None
            txt = f"{lab} {sc:.2f}" if (lab and sc is not None) else (lab or (f"{sc:.2f}" if sc is not None else ""))
            if txt:
                text_marker = Marker()
                text_marker.header = message_header
                text_marker.ns = f"{ns}_labels"
                text_marker.id = box_idx + 1
                text_marker.type = Marker.TEXT_VIEW_FACING
                text_marker.action = Marker.ADD
                center_xy = c.mean(axis=0)
                top_z = float(c[:, 2].max()) + 0.25
                text_marker.pose.position = Point(
                    x=float(center_xy[0]), y=float(center_xy[1]), z=top_z
                )
                text_marker.pose.orientation.w = 1.0
                text_marker.scale.z = 0.4
                text_marker.color = rgba
                text_marker.lifetime = dur
                text_marker.text = txt
                marker_array.markers.append(text_marker)

    publisher.publish(marker_array)
    return marker_array

def publish_idd3d_label(
    node: Node,
    publisher: Publisher,
    labels: list,
    frame_id: str = "map",
    stamp: Optional[Any] = None,
    header: Optional[Header] = None,
    ns: str = "idd3d_labels",
    line_width: float = 0.05,
    alpha: float = 0.5,
    color: Optional[tuple] = None,
    show_labels: bool = True,
    lifetime_sec: float = 0.0
) -> Union[MarkerArray, Marker]:
    """
    Publish 3D bounding boxes as visualization markers.

    Parameters:
        node (rclpy.node.Node): Active ROS2 node for clock timestamp lookup.
        publisher (rclpy.publisher.Publisher): Publisher for MarkerArray messages.
        labels (list): List of the label json in idd3d format.
    """

    boxes = [
        [
            label["psr"]["position"]["x"],
            label["psr"]["position"]["y"],
            label["psr"]["position"]["z"],
            label["psr"]["scale"]["x"],
            label["psr"]["scale"]["y"],
            label["psr"]["scale"]["z"],
            label["psr"]["rotation"]["z"]
        ]
        for label in labels
    ]
    corners = _boxes7d_to_corners(np.array(boxes)) if len(boxes) > 0 else np.empty((0, 8, 3))
    labels = [label["obj_type"] for label in labels]
    scores = [1.0 for _ in labels]  # Human annotated labels

    all_labels = SimpleNamespace(
        corners=corners,
        labels=labels,
        scores=scores
    )

    return publish_3d_bboxes(node, publisher, all_labels, frame_id=frame_id, stamp=stamp, header=header, ns=ns, line_width=line_width, alpha=alpha, color=color, show_labels=show_labels, lifetime_sec=lifetime_sec)


def publish_ray(
    node: Node,
    publisher: Publisher,
    rays: Any,
    frame_id: str = DEFAULT_LIDAR_FRAME_ID,
    stamp: Optional[Any] = None,
    header: Optional[Header] = None,
    ns: str = "clicked_rays",
    line_width: float = 0.04,
    alpha: float = 1.0,
    color: Sequence[float] = (0.0, 1.0, 1.0),
    hit_points: Optional[Any] = None,
    hit_radius: float = 0.25,
    hit_color: Sequence[float] = (1.0, 0.2, 0.2),
    labels: Optional[Sequence[str]] = None,
    lifetime_sec: float = 0.0,
) -> Union[MarkerArray, Marker]:
    """
    Publish one or more 3D ray line segments (and optional hit spheres/labels) to ROS2 RViz2.

    Description:
        Builds `visualization_msgs.msg.Marker.LINE_LIST` markers for ray segments `[p_start, p_end]`
        in 3D space and publishes via `publisher.publish(...)`. Supports both `MarkerArray` and
        single-`Marker` publishers automatically via `publisher.msg_type`. When `rays` is empty,
        publishes `Marker.DELETEALL` (for `MarkerArray`) or `Marker.DELETE` (for `Marker`) so
        previously clicked rays clear cleanly in RViz2.

    Parameters:
        node (rclpy.node.Node): Active ROS2 node for clock timestamp when `stamp`/`header` are
            `None`.
        publisher (rclpy.publisher.Publisher): ROS2 `MarkerArray` or `Marker` publisher.
        rays (Any): Ray line segments of shape `(M, 2, 3)` (`[[p_start, p_end], ...]`), `(2, 3)`
            for a single ray, or `None` / empty sequence to clear.
        frame_id (str): TF coordinate frame ID matching the point cloud (e.g. `"map"` or
            `"lidartengah"`). Defaults to `"lidartengah"`.
        stamp (Optional[builtin_interfaces.msg.Time]): Optional timestamp override.
        header (Optional[std_msgs.msg.Header]): Optional pre-constructed header.
        ns (str): Marker namespace string. Defaults to `"clicked_rays"`.
        line_width (float): Ray line thickness in meters (`scale.x`). Defaults to `0.04`.
        alpha (float): Ray opacity in `[0.0, 1.0]`. Defaults to `1.0`.
        color (Sequence[float]): Ray RGB or RGBA color (`[0, 1]` or `[0, 255]`). Defaults to cyan
            `(0.0, 1.0, 1.0)`.
        hit_points (Optional[Any]): Optional 3D hit coordinates `(K, 3)` or `(3,)` along the rays
            to highlight with spheres (`Marker.SPHERE_LIST`) in RViz2. Defaults to `None`.
        hit_radius (float): Diameter of each hit sphere marker in meters. Defaults to `0.25`.
        hit_color (Sequence[float]): RGB/RGBA color for hit spheres. Defaults to red `(1.0, 0.2, 0.2)`.
        labels (Optional[Sequence[str]]): Optional text label per ray rendered near the hit point
            or ray midpoint (in `MarkerArray` mode). Defaults to `None`.
        lifetime_sec (float): Marker auto-expire lifetime in seconds (`0.0` persists until
            cleared/overwritten). Defaults to `0.0`.

    Output:
        Union[visualization_msgs.msg.MarkerArray, visualization_msgs.msg.Marker]: Published ROS2
        marker message.
    """
    message_header = _build_ros_header(node=node, frame_id=frame_id, stamp=stamp, header=header)
    dur = _make_duration(lifetime_sec)

    if rays is None:
        rays_arr = np.zeros((0, 2, 3), dtype=np.float32)
    else:
        rays_arr = np.asarray(rays, dtype=np.float32)
        if rays_arr.size == 0:
            rays_arr = np.zeros((0, 2, 3), dtype=np.float32)
        elif rays_arr.ndim == 2 and rays_arr.shape == (2, 3):
            rays_arr = rays_arr[None, :, :]
        elif rays_arr.ndim != 3 or rays_arr.shape[1:] != (2, 3):
            raise ValueError(
                f"Expected 'rays' to have shape (M, 2, 3) or (2, 3), got {rays_arr.shape}."
            )

    num_rays = int(rays_arr.shape[0])
    ray_rgba = _resolve_box_rgba(0, "", alpha=alpha, color=color)

    if getattr(publisher, "msg_type", None) is Marker:
        marker = Marker()
        marker.header = message_header
        marker.ns = ns
        marker.id = 0
        marker.type = Marker.LINE_LIST
        marker.pose.orientation.w = 1.0
        marker.scale.x = float(line_width)
        marker.color = ray_rgba
        marker.lifetime = dur
        if num_rays == 0:
            marker.action = Marker.DELETE
        else:
            marker.action = Marker.ADD
            pts: List[Point] = []
            for p0, p1 in rays_arr:
                pts.append(Point(x=float(p0[0]), y=float(p0[1]), z=float(p0[2])))
                pts.append(Point(x=float(p1[0]), y=float(p1[1]), z=float(p1[2])))
            marker.points = pts
        publisher.publish(marker)
        return marker

    marker_array = MarkerArray()
    marker_array.markers.append(_make_deleteall_marker(message_header, ns))
    marker_array.markers.append(_make_deleteall_marker(message_header, f"{ns}_hits"))
    marker_array.markers.append(_make_deleteall_marker(message_header, f"{ns}_labels"))

    if num_rays > 0:
        line_marker = Marker()
        line_marker.header = message_header
        line_marker.ns = ns
        line_marker.id = 1
        line_marker.type = Marker.LINE_LIST
        line_marker.action = Marker.ADD
        line_marker.pose.orientation.w = 1.0
        line_marker.scale.x = float(line_width)
        line_marker.color = ray_rgba
        line_marker.lifetime = dur
        line_marker.points = [
            Point(x=float(pt[0]), y=float(pt[1]), z=float(pt[2]))
            for seg in rays_arr
            for pt in seg
        ]
        marker_array.markers.append(line_marker)

        if hit_points is not None:
            hp_arr = np.asarray(hit_points, dtype=np.float32)
            if hp_arr.ndim == 1 and hp_arr.size == 3:
                hp_arr = hp_arr[None, :]
            if hp_arr.ndim == 2 and hp_arr.shape[0] > 0 and hp_arr.shape[1] == 3:
                valid_hp = [hp for hp in hp_arr if np.all(np.isfinite(hp))]
                if valid_hp:
                    hits_marker = Marker()
                    hits_marker.header = message_header
                    hits_marker.ns = f"{ns}_hits"
                    hits_marker.id = 1
                    hits_marker.type = Marker.SPHERE_LIST
                    hits_marker.action = Marker.ADD
                    hits_marker.pose.orientation.w = 1.0
                    hits_marker.scale.x = float(hit_radius)
                    hits_marker.scale.y = float(hit_radius)
                    hits_marker.scale.z = float(hit_radius)
                    hits_marker.color = _resolve_box_rgba(0, "", alpha=alpha, color=hit_color)
                    hits_marker.lifetime = dur
                    hits_marker.points = [
                        Point(x=float(hp[0]), y=float(hp[1]), z=float(hp[2])) for hp in valid_hp
                    ]
                    marker_array.markers.append(hits_marker)

        if labels is not None:
            for idx, text_val in enumerate(labels[:num_rays]):
                if not text_val:
                    continue
                p0, p1 = rays_arr[idx]
                anchor = p0 + 0.35 * (p1 - p0)
                if hit_points is not None:
                    hp_arr = np.asarray(hit_points, dtype=np.float32)
                    if hp_arr.ndim == 2 and idx < hp_arr.shape[0] and np.all(np.isfinite(hp_arr[idx])):
                        anchor = hp_arr[idx]
                txt_marker = Marker()
                txt_marker.header = message_header
                txt_marker.ns = f"{ns}_labels"
                txt_marker.id = idx + 1
                txt_marker.type = Marker.TEXT_VIEW_FACING
                txt_marker.action = Marker.ADD
                txt_marker.pose.position = Point(
                    x=float(anchor[0]), y=float(anchor[1]), z=float(anchor[2]) + 0.3
                )
                txt_marker.pose.orientation.w = 1.0
                txt_marker.scale.z = 0.35
                txt_marker.color = ray_rgba
                txt_marker.lifetime = dur
                txt_marker.text = str(text_val)
                marker_array.markers.append(txt_marker)

    publisher.publish(marker_array)
    return marker_array
