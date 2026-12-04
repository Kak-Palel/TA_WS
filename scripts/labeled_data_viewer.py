import open3d as o3d
import rclpy
import numpy as np
import os
import pygicp
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2, PointField
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
import time

def load_odometry(path):
    odometry = np.loadtxt(path, dtype=np.float64, ndmin=2)
    if odometry.shape[1] != 6 or not np.isfinite(odometry).all():
        raise ValueError(f"{path} must contain six finite values per frame")
    return odometry


def integrate_odometry_deltas(deltas):
    if len(deltas) == 0:
        raise ValueError("Odometry file contains no frame deltas")
    if not np.allclose(deltas[0], 0.0, rtol=0.0, atol=1e-8):
        raise ValueError(
            "The first odometry row must be zero; regenerate odometry.txt "
            "with build_odometry.py"
        )

    positions = np.zeros((len(deltas), 3), dtype=np.float64)
    orientations = [Rotation.identity()]
    for frame_index in range(1, len(deltas)):
        previous_orientation = orientations[-1]
        relative_orientation = Rotation.from_euler(
            "xyz", deltas[frame_index, 3:6]
        )
        positions[frame_index] = positions[frame_index - 1] + (
            previous_orientation.apply(deltas[frame_index, :3])
        )
        orientations.append(previous_orientation * relative_orientation)

    return list(zip(positions, orientations))


def transform_label_pose(position, rotation_y, previous_pose, current_pose):
    previous_position, world_from_previous_lidar = previous_pose
    current_position, world_from_current_lidar = current_pose

    world_position = (
        world_from_previous_lidar.apply(position) + previous_position
    )
    current_lidar_position = world_from_current_lidar.inv().apply(
        world_position - current_position
    )

    world_from_box = world_from_previous_lidar * Rotation.from_euler(
        "z", rotation_y + np.pi / 2
    )
    current_lidar_from_box = (
        world_from_current_lidar.inv() * world_from_box
    )
    world_from_heading = world_from_previous_lidar * Rotation.from_euler(
        "z", rotation_y
    )
    current_lidar_from_heading = (
        world_from_current_lidar.inv() * world_from_heading
    )
    return current_lidar_position, current_lidar_from_box, current_lidar_from_heading


def extract_box_points(points, position, dimensions, box_orientation, margin=1.0):
    finite_points = points[np.isfinite(points).all(axis=1)]
    if len(finite_points) == 0:
        return np.empty((0, 3), dtype=np.float64)

    points_in_box = box_orientation.inv().apply(finite_points - position)
    half_extents = np.asarray(dimensions, dtype=np.float64) / 2 + margin
    inside_box = np.all(np.abs(points_in_box) <= half_extents, axis=1)
    return np.ascontiguousarray(finite_points[inside_box], dtype=np.float64)


def estimate_box_gicp(previous_points, current_points, initial_guess):
    target_tree = cKDTree(previous_points)
    best_transform = None
    best_cost = np.inf
    best_fitness_score = np.inf
    max_correspondence_distance = 2.0
    max_fitness_score = 1.0

    for scale in (0.0, 0.5, 1.0, 1.5):
        guess = np.eye(4, dtype=np.float32)
        guess[:3, :3] = Rotation.from_rotvec(
            Rotation.from_matrix(initial_guess[:3, :3]).as_rotvec() * scale
        ).as_matrix()
        guess[:3, 3] = initial_guess[:3, 3] * scale
        transform = pygicp.align_points(
            target=previous_points,
            source=current_points,
            method="GICP",
            k_correspondences=20,
            max_correspondence_distance=max_correspondence_distance,
            num_threads=0,
            initial_guess=guess,
        )
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            continue

        rotation_matrix = transform[:3, :3]
        if (
            np.linalg.det(rotation_matrix) <= 0
            or not np.allclose(
                rotation_matrix.T @ rotation_matrix,
                np.eye(3),
                rtol=0.0,
                atol=1e-3,
            )
        ):
            continue

        aligned_points = current_points @ rotation_matrix.T + transform[:3, 3]
        distances, _ = target_tree.query(
            aligned_points,
            k=1,
            distance_upper_bound=max_correspondence_distance,
            workers=1,
        )
        inlier_distances = distances[np.isfinite(distances)]
        if len(inlier_distances) < 20:
            continue
        fitness_score = (
            np.mean(inlier_distances**2)
        )
        best_fitness_score = min(best_fitness_score, fitness_score)
        if not np.isfinite(fitness_score) or fitness_score > max_fitness_score:
            continue

        cost = np.mean(np.minimum(distances, max_correspondence_distance) ** 2)
        if cost < best_cost:
            best_transform = transform
            best_cost = cost

    return best_transform, best_fitness_score


def publish_pcd(pcd_path):
    start_time = time.time()
    global pc_publisher
    global node

    # Read only the PCD header (text lines up to and including the DATA line).
    start_reading_time = time.time()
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
    if ENABLE_TIME_LOGGING:
        node.get_logger().info(f"Read PCD header in {(time.time() - start_reading_time):.4f} seconds.")

    build_header_start_time = time.time()
    header_values = {}
    for header_line in header_lines:
        header_parts = header_line.split()
        if header_parts and not header_parts[0].startswith("#"):
            header_values[header_parts[0]] = header_parts[1:]
    if ENABLE_TIME_LOGGING:
        node.get_logger().info(f"Built header values in {(time.time() - build_header_start_time):.4f} seconds.")

    data_format = header_values.get("DATA", [""])[0]
    field_names = header_values.get("FIELDS", [])
    field_sizes = [int(size) for size in header_values.get("SIZE", [])]
    field_types = header_values.get("TYPE", [])
    field_counts = [int(count) for count in header_values.get("COUNT", ["1"] * len(field_names))]
    declared_point_count = int(header_values.get("POINTS", ["0"])[0])

    reading_points_start_time = time.time()
    can_use_numpy_reader = (
        data_format == "binary"
        and len(field_names) > 0
        and all(count == 1 for count in field_counts)
        and len(set(field_names)) == len(field_names)
        and all(axis_name in field_names for axis_name in ("x", "y", "z"))
    )
    if ENABLE_TIME_LOGGING:
        node.get_logger().info(f"Can use numpy reader: {can_use_numpy_reader}. Read PCD points in {(time.time() - reading_points_start_time):.4f} seconds.")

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

    point_count = point_coordinates_xyz.shape[0]
    bytes_per_point = 12  # x, y, z as float32

    build_message_start_time = time.time()
    message_header = Header()
    message_header.stamp = (
        current_frame_stamp
        if current_frame_stamp is not None
        else node.get_clock().now().to_msg()
    )
    message_header.frame_id = "lidartengah"

    point_cloud_message = PointCloud2()
    point_cloud_message.header = message_header
    point_cloud_message.height = 1
    point_cloud_message.width = point_count
    point_cloud_message.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    point_cloud_message.is_bigendian = False
    point_cloud_message.is_dense = False
    point_cloud_message.point_step = bytes_per_point
    point_cloud_message.row_step = bytes_per_point * point_count
    point_cloud_message.data = point_coordinates_xyz.tobytes()
    if ENABLE_TIME_LOGGING:
        node.get_logger().info(f"Built PointCloud2 message in {(time.time() - build_message_start_time):.4f} seconds.")
    
    publish_start_time = time.time()
    pc_publisher.publish(point_cloud_message)
    if ENABLE_TIME_LOGGING:
        node.get_logger().info(f"Published PointCloud2 message in {(time.time() - publish_start_time):.4f} seconds.")

    if ENABLE_TIME_LOGGING:
        node.get_logger().info(
            f"Published {point_count} points from {pcd_path} in {(time.time() - start_time):.4f} seconds ({reader_name} reader)."
        )
    return point_coordinates_xyz


def publish_labels(label_path, current_frame_points):
    start_time = time.time()

    global label_publisher
    global node
    global previous_label_anchor_state
    global previous_label_frame_index
    global previous_corrected_box_state
    global previous_frame_points

    # tiap line di txt adalah satu cuboid, format: class truncation occlusion alpha bbox_left bbox_top bbox_right bbox_bottom height width length x y z rotation_y
    with open(label_path, "r") as f:
        lines = f.readlines()

    if EDIT_LABELS:
        frame_index = int(os.path.splitext(os.path.basename(label_path))[0])
        if frame_index >= len(lidar_poses):
            raise IndexError(
                f"Frame {frame_index} has no matching odometry pose "
                f"({len(lidar_poses)} poses loaded)"
            )
        sequential_frame = previous_label_frame_index == frame_index - 1
        current_label_anchors = {}
        current_corrected_box_state = {}
        signature_occurrences = {}
        source_frame_cache = {}

        def find_source_frame(signature):
            source_frame = frame_index
            for candidate_frame in range(frame_index - 1, -1, -1):
                candidate_path = os.path.join(
                    label_dir, f"{candidate_frame:06d}.txt"
                )
                with open(candidate_path, "r") as candidate_file:
                    candidate_lines = candidate_file.readlines()
                if not any(
                    len(candidate_parts := candidate_line.strip().split()) >= 15
                    and (candidate_parts[0], *candidate_parts[8:15]) == signature
                    for candidate_line in candidate_lines
                ):
                    break
                source_frame = candidate_frame
            return source_frame
    
    marker_array = MarkerArray()
    now = (
        current_frame_stamp
        if current_frame_stamp is not None
        else node.get_clock().now().to_msg()
    )

    # Opsional: Hapus marker lama agar tidak menumpuk jika jumlah objek antar frame berkurang
    delete_marker = Marker()
    delete_marker.action = Marker.DELETEALL
    marker_array.markers.append(delete_marker)

    for i, line in enumerate(lines):
        parts = line.strip().split()
        if len(parts) < 15:
            continue
        class_name = parts[0]
        h, w, l = map(float, parts[8:11])
        x, y, z = map(float, parts[11:14])
        rotation_y = float(parts[14])
        box_orientation = Rotation.from_euler("z", rotation_y + np.pi / 2)
        heading_orientation = Rotation.from_euler("z", rotation_y)

        if EDIT_LABELS:
            signature = (class_name, *parts[8:15])
            occurrence = signature_occurrences.get(signature, 0)
            signature_occurrences[signature] = occurrence + 1
            label_key = (signature, occurrence)
            position = np.array([x, y, z], dtype=np.float64)
            if sequential_frame:
                source_frame = previous_label_anchor_state.get(
                    label_key, frame_index
                )
            else:
                if signature not in source_frame_cache:
                    source_frame_cache[signature] = find_source_frame(signature)
                source_frame = source_frame_cache[signature]
            current_label_anchors[label_key] = source_frame

            if source_frame < frame_index:
                position, box_orientation, heading_orientation = transform_label_pose(
                    position,
                    rotation_y,
                    lidar_poses[source_frame],
                    lidar_poses[frame_index],
                )
                x, y, z = position

            if (
                sequential_frame
                and previous_frame_points is not None
                and label_key in previous_corrected_box_state
                and USE_BOX_GICP_REFINEMENT
            ):
                previous_box = previous_corrected_box_state[label_key]
                previous_box_points = extract_box_points(
                    previous_frame_points,
                    previous_box["position"],
                    previous_box["dimensions"],
                    previous_box["orientation"],
                )
                current_box_points = extract_box_points(
                    current_frame_points,
                    position,
                    (l, w, h),
                    box_orientation,
                )
                minimum_points = 21
                if (
                    len(previous_box_points) < minimum_points
                    or len(current_box_points) < minimum_points
                ):
                    node.get_logger().warning(
                        f"Skipping box GICP for label {i} in frame "
                        f"{frame_index}: too few points in expanded ROIs "
                        f"({len(previous_box_points)} previous, "
                        f"{len(current_box_points)} current)"
                    )
                else:
                    previous_lidar_position, previous_lidar_orientation = (
                        lidar_poses[frame_index - 1]
                    )
                    current_lidar_position, current_lidar_orientation = lidar_poses[
                        frame_index
                    ]
                    previous_from_current = np.eye(4, dtype=np.float32)
                    previous_from_current[:3, :3] = (
                        previous_lidar_orientation.inv()
                        * current_lidar_orientation
                    ).as_matrix()
                    previous_from_current[:3, 3] = (
                        previous_lidar_orientation.inv().apply(
                            current_lidar_position - previous_lidar_position
                        )
                    )
                    relative_transform, fitness_score = estimate_box_gicp(
                        previous_box_points,
                        current_box_points,
                        previous_from_current,
                    )
                    if relative_transform is None:
                        node.get_logger().warning(
                            f"Skipping box GICP for label {i} in frame "
                            f"{frame_index}: no registration passed quality "
                            f"checks (best fitness={fitness_score:.3f})"
                        )
                    else:
                        current_from_previous_rotation = Rotation.from_matrix(
                            relative_transform[:3, :3]
                        ).inv()
                        current_from_previous_translation = (
                            -current_from_previous_rotation.apply(
                                relative_transform[:3, 3]
                            )
                        )
                        position = current_from_previous_rotation.apply(
                            previous_box["position"]
                        ) + current_from_previous_translation
                        box_orientation = (
                            current_from_previous_rotation
                            * previous_box["orientation"]
                        )
                        heading_orientation = (
                            current_from_previous_rotation
                            * previous_box["heading_orientation"]
                        )
                        x, y, z = position

            current_corrected_box_state[label_key] = {
                "position": position.copy(),
                "dimensions": (l, w, h),
                "orientation": box_orientation,
                "heading_orientation": heading_orientation,
            }

        box_qx, box_qy, box_qz, box_qw = box_orientation.as_quat()

        # 1. MARKER CUBE (Bounding Box 3D)
        marker = Marker()
        marker.header.frame_id = "lidartengah"
        marker.header.stamp = now
        marker.ns = "label_box"
        marker.id = i
        marker.type = Marker.CUBE
        marker.action = Marker.ADD
        marker.pose.position.x = x
        marker.pose.position.y = y
        marker.pose.position.z = z
        marker.pose.orientation.x = box_qx
        marker.pose.orientation.y = box_qy
        marker.pose.orientation.z = box_qz
        marker.pose.orientation.w = box_qw
        marker.scale.x = l
        marker.scale.y = w
        marker.scale.z = h

        if class_name == "4wheel":
            marker.color.r = 1.0
            marker.color.g = 0.0
            marker.color.b = 0.0
            marker.color.a = 0.5
        elif class_name == "Pedestrian":
            marker.color.r = 0.0
            marker.color.g = 1.0
            marker.color.b = 0.0
            marker.color.a = 0.5
        else:
            marker.color.r = 0.5
            marker.color.g = 0.5
            marker.color.b = 0.5
            marker.color.a = 0.5

        marker_array.markers.append(marker)

        # 2. MARKER ARROW (Penunjuk Arah Depan / Heading)
        arrow = Marker()
        arrow.header.frame_id = "lidartengah"
        arrow.header.stamp = now
        arrow.ns = "label_arrow"  # Namespace berbeda agar ID tidak bentrok dengan CUBE
        arrow.id = i
        arrow.type = Marker.ARROW
        arrow.action = Marker.ADD
        arrow.pose.position.x = x
        arrow.pose.position.y = y
        arrow.pose.position.z = z
        heading_qx, heading_qy, heading_qz, heading_qw = (
            heading_orientation.as_quat()
        )
        arrow.pose.orientation.x = heading_qx
        arrow.pose.orientation.y = heading_qy
        arrow.pose.orientation.z = heading_qz
        arrow.pose.orientation.w = heading_qw

        # Ukuran panah: panjang sedikit melebihi setengah panjang box agar ujungnya terlihat keluar
        arrow.scale.x = (l / 2.0) + 0.8
        arrow.scale.y = 0.25
        arrow.scale.z = 0.25

        # Warna panah (kuning terang agar kontras dengan kotak merah/hijau)
        arrow.color.r = 1.0
        arrow.color.g = 1.0
        arrow.color.b = 0.0
        arrow.color.a = 0.9

        marker_array.markers.append(arrow)

    if EDIT_LABELS:
        previous_label_anchor_state = current_label_anchors
        previous_label_frame_index = frame_index
        previous_corrected_box_state = current_corrected_box_state
        previous_frame_points = current_frame_points

    label_publisher.publish(marker_array)

    if ENABLE_TIME_LOGGING:
        node.get_logger().info(f"Published {len(lines)} labels from {label_path} in {(time.time() - start_time):.4f} seconds.")


def publish_lidar_transform(frame_index, stamp):
    if frame_index >= len(lidar_poses):
        raise IndexError(
            f"Frame {frame_index} has no matching odometry pose "
            f"({len(lidar_poses)} poses loaded)"
        )

    position, orientation = lidar_poses[frame_index]
    transform = TransformStamped()
    transform.header.stamp = stamp
    transform.header.frame_id = "map"
    transform.child_frame_id = "base_link"
    transform.transform.translation.x = float(position[0])
    transform.transform.translation.y = float(position[1])
    transform.transform.translation.z = float(position[2])# + 2.00825
    (
        transform.transform.rotation.x,
        transform.transform.rotation.y,
        transform.transform.rotation.z,
        transform.transform.rotation.w,
    ) = orientation.as_quat()
    tf_broadcaster.sendTransform(transform)


pcd_dir = "/home/olel/Projects/TA/data/label_sedikit/velodyne_points/data/"
label_dir = "/home/olel/Projects/TA/data/label_sedikit_kitti/"
odometry_file_path = "/home/olel/Projects/TA/data/odometry.txt"

rclpy.init()
node = Node("pcd_publisher")
pc_publisher = node.create_publisher(PointCloud2, "visual", 10)
label_publisher = node.create_publisher(MarkerArray, "label", 10)

ENABLE_TIME_LOGGING = False
EDIT_LABELS = True
ENABLE_TF_PUBLISHING = True
USE_BOX_GICP_REFINEMENT = False

odometry_poses = None
lidar_poses = None

if EDIT_LABELS or ENABLE_TF_PUBLISHING:
    odometry_poses = load_odometry(odometry_file_path)
    lidar_poses = integrate_odometry_deltas(odometry_poses)

if EDIT_LABELS:
    previous_label_anchor_state = {}
    previous_label_frame_index = None
    previous_corrected_box_state = {}
    previous_frame_points = None

tf_broadcaster = (
    TransformBroadcaster(node) if ENABLE_TF_PUBLISHING else None
)
current_frame_stamp = None

# first_frame_points = publish_pcd(os.path.join(pcd_dir, "000000.pcd"))
# publish_labels(os.path.join(label_dir, "000000.txt"), first_frame_points)
# print(os.path.join(label_dir, "000000.txt"))
# exit()

# while True:
#     first_frame_points = publish_pcd(os.path.join(pcd_dir, "000000.pcd"))
#     publish_labels(os.path.join(label_dir, "000000.txt"), first_frame_points)

start_index = 150
stop_index = 420
target_fps = 10.0
last_publish_time = time.time()

for i in range(len(os.listdir(pcd_dir))):
    
    index_str = str(i).zfill(6)
    filename = f"{index_str}.pcd"
    if i < start_index:
        continue
    file_path = os.path.join(pcd_dir, filename)
    label_path = os.path.join(label_dir, filename.replace(".pcd", ".txt"))
    
    if time.time() - last_publish_time < 1.0 / target_fps:
        time.sleep(max(0, (1.0 / target_fps) - (time.time() - last_publish_time)))

    current_frame_stamp = node.get_clock().now().to_msg()
    if ENABLE_TF_PUBLISHING:
        publish_lidar_transform(i, current_frame_stamp)

    current_frame_points = publish_pcd(file_path)
    publish_labels(label_path, current_frame_points)

    last_publish_time = time.time()

    if i > stop_index:
        break