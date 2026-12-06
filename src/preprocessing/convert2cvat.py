import shutil
from pathlib import Path

import numpy as np

SRC = Path("/home/olel/Projects/TA/data/mykitti")
DST = Path("/home/olel/Projects/TA/data/mykitti_cvat")

def write_pcd(path, points):
    """Write an (N, 4) float32 array as a binary PCD with x, y, z, intensity."""
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        "FIELDS x y z intensity\n"
        "SIZE 4 4 4 4\n"
        "TYPE F F F F\n"
        "COUNT 1 1 1 1\n"
        f"WIDTH {len(points)}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {len(points)}\n"
        "DATA binary\n"
    )
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(points.astype(np.float32).tobytes())

(DST / "pointcloud").mkdir(parents=True, exist_ok=True)

for bin_path in sorted((SRC / "velodyne").glob("*.bin")):
    name = bin_path.stem
    points = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4)
    write_pcd(DST / "pointcloud" / f"{name}.pcd", points)

    image_path = SRC / "image_2" / f"{name}.png"  # your script writes image_0, not image_2
    if image_path.exists():
        related_dir = DST / "related_images" / f"{name}_pcd"
        related_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(image_path, related_dir / image_path.name)