import open3d as o3d
import numpy as  np
from scipy.spatial.transform import Rotation

def read_points(pcd_path):
    # Read only the PCD header (text lines up to and including the DATA line).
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

    data_format = header_values.get("DATA", [""])[0]
    field_names = header_values.get("FIELDS", [])
    field_sizes = [int(size) for size in header_values.get("SIZE", [])]
    field_types = header_values.get("TYPE", [])
    field_counts = [int(count) for count in header_values.get("COUNT", ["1"] * len(field_names))]
    declared_point_count = int(header_values.get("POINTS", ["0"])[0])

    can_use_numpy_reader = (
        data_format == "binary"
        and len(field_names) > 0
        and all(count == 1 for count in field_counts)
        and len(set(field_names)) == len(field_names)
        and all(axis_name in field_names for axis_name in ("x", "y", "z"))
    )

    if can_use_numpy_reader:
        # Same idea as the bag2kitti script: map the raw bytes onto a structured dtype, no parsing.
        structured_point_dtype = np.dtype({
            "names": field_names,
            "formats": [
                f"<{field_type.lower()}{field_size}"
                for field_type, field_size in zip(field_types, field_sizes)
            ],
        })
        structured_points = np.fromfile(
            pcd_path,
            dtype=structured_point_dtype,
            count=declared_point_count,
            offset=header_size_in_bytes,
        )
        point_coordinates_xyz = np.empty((structured_points.shape[0], 3), dtype=np.float32)
        point_coordinates_xyz[:, 0] = structured_points["x"]
        point_coordinates_xyz[:, 1] = structured_points["y"]
        point_coordinates_xyz[:, 2] = structured_points["z"]
        reader_name = "numpy"
    else:
        # ASCII, binary_compressed, or unusual headers: let Open3D handle them.
        open3d_point_cloud = o3d.io.read_point_cloud(pcd_path)
        point_coordinates_xyz = np.ascontiguousarray(open3d_point_cloud.points, dtype=np.float32)
        reader_name = "open3d fallback"

    return point_coordinates_xyz

def extract_box_points(points, position, dimensions, box_orientation, margin=1.0):
    finite_points = points[np.isfinite(points).all(axis=1)]
    if len(finite_points) == 0:
        return np.empty((0, 3), dtype=np.float64)

    points_in_box = box_orientation.inv().apply(finite_points - position)
    half_extents = np.asarray(dimensions, dtype=np.float64) / 2 + margin
    inside_box = np.all(np.abs(points_in_box) <= half_extents, axis=1)
    return np.ascontiguousarray(finite_points[inside_box], dtype=np.float64)

pc_frame = read_points("/home/olel/Projects/TA/data/label_sedikit/velodyne_points/data/000206.pcd")
# 4wheel 0.00 0 0.00 0.00 0.00 0.00 0.00 1.80 4.87 2.05 48.39 -7.19 -1.00 1.72
pc_cropped = extract_box_points(
    pc_frame, 
    (48.39, -7.19, -1.00), 
    (1.80, 4.87, 2.05),
    Rotation.from_euler("z", 1.72 + np.pi / 2)
)

pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(pc_cropped)
o3d.visualization.draw_geometries([pcd])