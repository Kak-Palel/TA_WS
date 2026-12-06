import argparse
from pathlib import Path

import numpy as np
import pygicp
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


DEFAULT_PCD_DIR = Path(
    "/home/olel/Projects/TA/data/label_sedikit/velodyne_points/data"
)
DEFAULT_OUTPUT_PATH = Path("/home/olel/Projects/TA/data/odometry.txt")

PCD_TYPE_FORMATS = {
    ("F", 4): "<f4",
    ("F", 8): "<f8",
    ("I", 1): "<i1",
    ("I", 2): "<i2",
    ("I", 4): "<i4",
    ("I", 8): "<i8",
    ("U", 1): "<u1",
    ("U", 2): "<u2",
    ("U", 4): "<u4",
    ("U", 8): "<u8",
}


def read_binary_pcd_xyz(path):
    header = {}
    with path.open("rb") as pcd_file:
        while True:
            line = pcd_file.readline()
            if not line:
                raise ValueError(f"{path} ended before its PCD DATA header")
            parts = line.decode("ascii").strip().split()
            if parts:
                header[parts[0]] = parts[1:]
            if parts and parts[0] == "DATA":
                data_offset = pcd_file.tell()
                break

    if header["DATA"] != ["binary"]:
        raise ValueError(f"{path} must use uncompressed binary PCD data")

    names = header["FIELDS"]
    sizes = [int(value) for value in header["SIZE"]]
    types = header["TYPE"]
    counts = [int(value) for value in header.get("COUNT", ["1"] * len(names))]
    if not (len(names) == len(sizes) == len(types) == len(counts)):
        raise ValueError(f"{path} has inconsistent PCD field metadata")

    offsets = []
    formats = []
    point_step = 0
    for name, size, field_type, count in zip(names, sizes, types, counts):
        base_format = PCD_TYPE_FORMATS.get((field_type, size))
        if base_format is None:
            raise ValueError(
                f"{path} uses unsupported PCD type {field_type}{size} "
                f"for field {name!r}"
            )
        field_format = np.dtype(base_format)
        if count != 1:
            field_format = (field_format, (count,))
        offsets.append(point_step)
        formats.append(field_format)
        point_step += size * count

    if any(name not in names for name in ("x", "y", "z")):
        raise ValueError(f"{path} must contain x, y, and z fields")
    if any(counts[names.index(axis)] != 1 for axis in ("x", "y", "z")):
        raise ValueError(f"{path} x, y, and z fields must each have count 1")

    if "POINTS" in header:
        point_count = int(header["POINTS"][0])
    else:
        point_count = int(header["WIDTH"][0]) * int(header["HEIGHT"][0])
    point_dtype = np.dtype(
        {
            "names": names,
            "formats": formats,
            "offsets": offsets,
            "itemsize": point_step,
        }
    )
    records = np.fromfile(
        path, dtype=point_dtype, count=point_count, offset=data_offset
    )
    if len(records) != point_count:
        raise ValueError(f"{path} contains fewer points than its PCD header declares")

    points = np.column_stack((records["x"], records["y"], records["z"]))
    points = np.ascontiguousarray(
        points[np.isfinite(points).all(axis=1)], dtype=np.float64
    )
    if len(points) < 3:
        raise ValueError(f"{path} contains fewer than three finite XYZ points")
    return points


def downsample(points, resolution):
    if resolution <= 0:
        return points
    result = np.ascontiguousarray(
        pygicp.downsample(points, resolution), dtype=np.float64
    )
    if len(result) < 3:
        raise ValueError("Downsampling left fewer than three points for GICP")
    return result


def estimate_relative_transform(
    previous_points, current_points, args, initial_guess
):
    target_tree = cKDTree(previous_points)
    best_result = None
    best_cost = np.inf
    best_fitness_score = np.inf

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
            k_correspondences=args.k_correspondences,
            max_correspondence_distance=args.max_correspondence_distance,
            num_threads=args.num_threads,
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

        aligned_source = (
            current_points @ rotation_matrix.T + transform[:3, 3]
        )
        distances, _ = target_tree.query(
            aligned_source,
            k=1,
            distance_upper_bound=args.max_correspondence_distance,
            workers=args.num_threads if args.num_threads > 0 else 1,
        )
        inlier_distances = distances[np.isfinite(distances)]
        fitness_score = (
            np.mean(inlier_distances**2) if len(inlier_distances) else np.inf
        )
        best_fitness_score = min(best_fitness_score, fitness_score)
        if not np.isfinite(fitness_score) or fitness_score > args.max_fitness_score:
            continue

        bounded_distances = np.minimum(
            distances, args.max_correspondence_distance
        )
        registration_cost = np.mean(bounded_distances**2)
        if registration_cost < best_cost:
            best_result = transform, fitness_score
            best_cost = registration_cost

    if best_result is None:
        raise RuntimeError(
            "No GICP initialization passed the fitness limit "
            f"{args.max_fitness_score:.3f}; best score was "
            f"{best_fitness_score:.3f}"
        )
    return best_result


def build_odometry(pcd_paths, args):
    deltas = np.zeros((len(pcd_paths), 6), dtype=np.float64)
    fitness_scores = np.zeros(len(pcd_paths), dtype=np.float64)
    previous_points = downsample(read_binary_pcd_xyz(pcd_paths[0]), args.voxel_size)
    initial_guess = np.eye(4, dtype=np.float32)

    for frame_index in range(1, len(pcd_paths)):
        current_points = downsample(
            read_binary_pcd_xyz(pcd_paths[frame_index]), args.voxel_size
        )
        try:
            relative_transform, fitness_score = estimate_relative_transform(
                previous_points, current_points, args, initial_guess
            )
        except RuntimeError as error:
            raise RuntimeError(
                f"Failed to register frames {frame_index - 1:06d} and "
                f"{frame_index:06d}: {error}"
            ) from error
        deltas[frame_index, :3] = relative_transform[:3, 3]
        deltas[frame_index, 3:] = Rotation.from_matrix(
            relative_transform[:3, :3]
        ).as_euler("xyz")
        fitness_scores[frame_index] = fitness_score
        previous_points = current_points
        initial_guess = relative_transform.astype(np.float32)

        if frame_index % args.progress_every == 0:
            print(
                f"Registered {frame_index}/{len(pcd_paths) - 1} scan pairs "
                f"(fitness={fitness_score:.3f})",
                flush=True,
            )

    return deltas, fitness_scores


def parse_args():
    parser = argparse.ArgumentParser(
        description="Estimate relative scan-to-scan odometry with pygicp."
    )
    parser.add_argument("--pcd-dir", type=Path, default=DEFAULT_PCD_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument(
        "--voxel-size",
        type=float,
        default=0.0,
        help="Voxel size in meters; 0 disables downsampling",
    )
    parser.add_argument("--max-correspondence-distance", type=float, default=2.0)
    parser.add_argument("--k-correspondences", type=int, default=20)
    parser.add_argument("--max-fitness-score", type=float, default=1.0)
    parser.add_argument("--num-threads", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--progress-every", type=int, default=1)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.voxel_size < 0:
        raise ValueError("--voxel-size must be non-negative")
    if args.max_correspondence_distance <= 0:
        raise ValueError("--max-correspondence-distance must be positive")
    if args.k_correspondences < 1:
        raise ValueError("--k-correspondences must be positive")
    if args.max_fitness_score <= 0:
        raise ValueError("--max-fitness-score must be positive")
    if args.num_threads < 0:
        raise ValueError("--num-threads must be non-negative")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be at least one")
    if args.progress_every < 1:
        raise ValueError("--progress-every must be at least one")

    pcd_paths = sorted(args.pcd_dir.glob("*.pcd"))
    if not pcd_paths:
        raise FileNotFoundError(f"No PCD files found in {args.pcd_dir}")
    for frame_index, path in enumerate(pcd_paths):
        if path.stem != f"{frame_index:06d}":
            raise ValueError(
                f"Expected contiguous six-digit PCD frames; found {path.name} "
                f"at frame index {frame_index}"
            )
    if args.limit is not None:
        pcd_paths = pcd_paths[:args.limit]

    deltas, fitness_scores = build_odometry(pcd_paths, args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(args.output, deltas, fmt="%.9f")
    print(f"Wrote {len(deltas)} relative poses to {args.output}")
    if len(fitness_scores) > 1:
        print(
            "GICP fitness score (median/max): "
            f"{np.median(fitness_scores[1:]):.3f}/"
            f"{np.max(fitness_scores[1:]):.3f}"
        )
    print(
        "Each row is T(previous_lidar)^-1 * T(current_lidar): "
        "translation in the previous scan frame (meters), "
        "then relative roll, pitch, yaw (radians); row 0 is zero."
    )


if __name__ == "__main__":
    main()
