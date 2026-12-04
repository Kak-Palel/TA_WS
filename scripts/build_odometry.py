import sqlite3
from pathlib import Path

import numpy as np
import yaml
from rclpy.serialization import deserialize_message
from scipy.spatial.transform import Rotation, Slerp
from sensor_msgs.msg import Imu, NavSatFix
from tf2_msgs.msg import TFMessage


SAMPLED_DATASET_PATH = Path("/home/olel/Projects/TA/data/label_sedikit_kitti")
ROSBAG_PATH = Path("/home/olel/Projects/TA/data/raw/rosbag2_2026_11_04-13_49_00")
TRANSFORM_BAG_PATH = Path("/home/olel/Projects/TA/data/raw/transform")
OUTPUT_PATH = Path("/home/olel/Projects/TA/data/odometry_gps_imu.txt")


def iter_topic_messages(database_paths, topic_name, message_type):
    found_topic = False
    for database_path in database_paths:
        uri = f"{database_path.resolve().as_uri()}?mode=ro"
        with sqlite3.connect(uri, uri=True) as connection:
            topic = connection.execute(
                "SELECT id FROM topics WHERE name = ?", (topic_name,)
            ).fetchone()
            if topic is None:
                continue
            found_topic = True
            for timestamp, data in connection.execute(
                "SELECT timestamp, data FROM messages "
                "WHERE topic_id = ? ORDER BY timestamp",
                (topic[0],),
            ):
                yield int(timestamp), deserialize_message(data, message_type)

    if not found_topic:
        raise ValueError(f"Topic {topic_name!r} was not found in the bag databases")


def read_gps(database_paths):
    samples = []
    for timestamp, message in iter_topic_messages(
        database_paths, "/fix", NavSatFix
    ):
        latitude = message.latitude
        longitude = message.longitude
        altitude = message.altitude
        if (
            message.status.status >= 0
            and np.isfinite([latitude, longitude, altitude]).all()
            and -90 <= latitude <= 90
            and -180 <= longitude <= 180
        ):
            samples.append((timestamp, latitude, longitude, altitude))

    if not samples:
        raise ValueError("The /fix topic contains no valid GPS fixes")
    samples.sort(key=lambda sample: sample[0])
    timestamps = np.asarray([sample[0] for sample in samples], dtype=np.int64)
    values = np.asarray([sample[1:] for sample in samples], dtype=np.float64)
    timestamps, indices = np.unique(timestamps, return_index=True)
    return timestamps, values[indices]


def read_imu(database_paths):
    samples = []
    for timestamp, message in iter_topic_messages(
        database_paths, "/hardware/imu", Imu
    ):
        if message.orientation_covariance[0] == -1:
            continue
        quaternion = np.array(
            [
                message.orientation.x,
                message.orientation.y,
                message.orientation.z,
                message.orientation.w,
            ],
            dtype=np.float64,
        )
        if np.isfinite(quaternion).all() and np.linalg.norm(quaternion) > 0:
            samples.append((timestamp, *quaternion))

    if not samples:
        raise ValueError("The /hardware/imu topic contains no valid orientations")
    samples.sort(key=lambda sample: sample[0])
    timestamps = np.asarray([sample[0] for sample in samples], dtype=np.int64)
    quaternions = np.asarray([sample[1:] for sample in samples], dtype=np.float64)
    timestamps, indices = np.unique(timestamps, return_index=True)
    return timestamps, quaternions[indices]


def read_static_transform_graph(bag_path):
    with (bag_path / "metadata.yaml").open(encoding="utf-8") as metadata_file:
        metadata = yaml.safe_load(metadata_file)["rosbag2_bagfile_information"]

    graph = {}
    found_topic = False
    for relative_path in metadata["relative_file_paths"]:
        database_path = bag_path / relative_path
        if not database_path.is_file():
            raise FileNotFoundError(f"Transform database not found: {database_path}")
        uri = f"{database_path.resolve().as_uri()}?mode=ro"
        with sqlite3.connect(uri, uri=True) as connection:
            topic = connection.execute(
                "SELECT id FROM topics WHERE name = '/tf_static'"
            ).fetchone()
            if topic is None:
                continue
            found_topic = True
            for (data,) in connection.execute(
                "SELECT data FROM messages WHERE topic_id = ? ORDER BY timestamp",
                (topic[0],),
            ):
                for transform in deserialize_message(data, TFMessage).transforms:
                    parent = transform.header.frame_id.lstrip("/")
                    child = transform.child_frame_id.lstrip("/")
                    translation = transform.transform.translation
                    quaternion = transform.transform.rotation
                    parent_from_child = np.eye(4)
                    parent_from_child[:3, :3] = Rotation.from_quat(
                        [
                            quaternion.x,
                            quaternion.y,
                            quaternion.z,
                            quaternion.w,
                        ]
                    ).as_matrix()
                    parent_from_child[:3, 3] = [
                        translation.x,
                        translation.y,
                        translation.z,
                    ]
                    graph.setdefault(parent, {})[child] = parent_from_child
                    graph.setdefault(child, {})[parent] = np.linalg.inv(
                        parent_from_child
                    )

    if not found_topic:
        raise ValueError(f"No /tf_static topic found in {bag_path}")
    return graph


def lookup_transform(graph, source_frame, target_frame):
    source_frame = source_frame.lstrip("/")
    target_frame = target_frame.lstrip("/")
    pending = [(source_frame, np.eye(4))]
    visited = {source_frame}

    while pending:
        frame, source_from_frame = pending.pop()
        if frame == target_frame:
            return source_from_frame
        for neighbor, frame_from_neighbor in graph.get(frame, {}).items():
            if neighbor not in visited:
                visited.add(neighbor)
                pending.append(
                    (neighbor, source_from_frame @ frame_from_neighbor)
                )

    raise ValueError(
        f"No static transform connects {source_frame!r} to {target_frame!r}"
    )


def build_lidar_poses(gps_positions, world_from_imu, static_transforms):
    base_from_imu = lookup_transform(static_transforms, "base_link", "imu_link")
    base_from_gps = lookup_transform(static_transforms, "base_link", "gps")
    base_from_lidar = lookup_transform(
        static_transforms, "base_link", "lidartengah"
    )

    world_from_base = world_from_imu * Rotation.from_matrix(
        base_from_imu[:3, :3]
    ).inv()
    world_from_lidar = world_from_base * Rotation.from_matrix(
        base_from_lidar[:3, :3]
    )
    world_from_base_positions = gps_positions - world_from_base.apply(
        base_from_gps[:3, 3]
    )
    world_from_lidar_positions = world_from_base_positions + world_from_base.apply(
        base_from_lidar[:3, 3]
    )
    return world_from_lidar_positions, world_from_lidar


def geodetic_to_enu(latitude, longitude, altitude, origin):
    semi_major_axis = 6378137.0
    flattening = 1 / 298.257223563
    eccentricity_squared = flattening * (2 - flattening)

    latitude = np.radians(latitude)
    longitude = np.radians(longitude)
    origin_latitude, origin_longitude, origin_altitude = origin
    origin_latitude = np.radians(origin_latitude)
    origin_longitude = np.radians(origin_longitude)

    def to_ecef(lat, lon, alt):
        radius = semi_major_axis / np.sqrt(
            1 - eccentricity_squared * np.sin(lat) ** 2
        )
        return np.stack(
            (
                (radius + alt) * np.cos(lat) * np.cos(lon),
                (radius + alt) * np.cos(lat) * np.sin(lon),
                (radius * (1 - eccentricity_squared) + alt) * np.sin(lat),
            ),
            axis=-1,
        )

    ecef = to_ecef(latitude, longitude, altitude)
    origin_ecef = to_ecef(origin_latitude, origin_longitude, origin_altitude)
    delta = ecef - origin_ecef
    sin_latitude, cos_latitude = np.sin(origin_latitude), np.cos(origin_latitude)
    sin_longitude, cos_longitude = np.sin(origin_longitude), np.cos(origin_longitude)
    east = -sin_longitude * delta[..., 0] + cos_longitude * delta[..., 1]
    north = (
        -sin_latitude * cos_longitude * delta[..., 0]
        - sin_latitude * sin_longitude * delta[..., 1]
        + cos_latitude * delta[..., 2]
    )
    up = (
        cos_latitude * cos_longitude * delta[..., 0]
        + cos_latitude * sin_longitude * delta[..., 1]
        + sin_latitude * delta[..., 2]
    )
    return np.stack((east, north, up), axis=-1)


def main():
    dataset_frames = sorted(
        path for path in SAMPLED_DATASET_PATH.iterdir() if path.is_file()
    )
    if not dataset_frames:
        raise ValueError(f"No dataset frames found in {SAMPLED_DATASET_PATH}")
    dataset_len = len(dataset_frames)

    metadata_path = ROSBAG_PATH / "metadata.yaml"
    with metadata_path.open(encoding="utf-8") as metadata_file:
        metadata = yaml.safe_load(metadata_file)["rosbag2_bagfile_information"]

    duration_ns = int(metadata["duration"]["nanoseconds"])
    start_ns = int(metadata["starting_time"]["nanoseconds_since_epoch"])
    database_paths = [
        ROSBAG_PATH / relative_path
        for relative_path in metadata["relative_file_paths"]
    ]
    for database_path in database_paths:
        if not database_path.is_file():
            raise FileNotFoundError(f"Rosbag database not found: {database_path}")
    if duration_ns <= 0:
        raise ValueError(f"Invalid rosbag duration: {duration_ns} nanoseconds")

    sample_times = np.linspace(0, duration_ns / 1e9, dataset_len)

    gps_timestamps, gps = read_gps(database_paths)
    gps_times = (gps_timestamps - start_ns) / 1e9
    gps_enu = geodetic_to_enu(gps[:, 0], gps[:, 1], gps[:, 2], gps[0])
    positions = np.column_stack(
        [
            np.interp(sample_times, gps_times, gps_enu[:, axis])
            for axis in range(3)
        ]
    )

    imu_timestamps, quaternions = read_imu(database_paths)
    imu_times = (imu_timestamps - start_ns) / 1e9
    rotations = Rotation.from_quat(quaternions)
    if len(imu_times) == 1:
        world_from_imu = Rotation.from_quat(
            np.repeat(rotations.as_quat(), dataset_len, axis=0)
        )
    else:
        sampled_imu_times = np.clip(sample_times, imu_times[0], imu_times[-1])
        world_from_imu = Slerp(imu_times, rotations)(sampled_imu_times)

    static_transform_graph = read_static_transform_graph(TRANSFORM_BAG_PATH)
    lidar_positions, world_from_lidar = build_lidar_poses(
        positions, world_from_imu, static_transform_graph
    )
    relative_deltas = np.zeros((dataset_len, 6), dtype=np.float64)
    for frame_index in range(1, dataset_len):
        previous_rotation = world_from_lidar[frame_index - 1]
        current_rotation = world_from_lidar[frame_index]
        relative_rotation = previous_rotation.inv() * current_rotation
        relative_translation = previous_rotation.inv().apply(
            lidar_positions[frame_index] - lidar_positions[frame_index - 1]
        )
        relative_deltas[frame_index, :3] = relative_translation
        relative_deltas[frame_index, 3:] = relative_rotation.as_euler("xyz")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(OUTPUT_PATH, relative_deltas, fmt="%.9f")
    print(f"Wrote {len(relative_deltas)} relative poses to {OUTPUT_PATH}")
    print(
        "Each row is T(previous_lidar)^-1 * T(current_lidar): "
        "translation in the previous LiDAR frame (meters), "
        "then relative roll, pitch, yaw (radians); row 0 is zero."
    )


if __name__ == "__main__":
    main()
