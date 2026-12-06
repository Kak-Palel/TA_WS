#!/usr/bin/env python3
"""KITTI-style folder (velodyne/*.bin, image_2/*, calib/*.txt) -> 3D-BAT sequence.

Writes under <out>/<dataset>/<sequence>/:
  point_clouds/<lidar>/NNNNNN.pcd   (ASCII)
  images/<camera>/NNNNNN.<ext>
  annotations/<lidar>/NNNNNN.json   (empty OpenLABEL)
  annotation_filenames.txt, point_cloud_filenames.txt, <camera>_filenames.txt
and inserts the dataset as the FIRST entry of src/application/config/config.json.
"""
import argparse, copy, json, shutil
from pathlib import Path
import numpy as np
from PIL import Image

IMG_EXT = (".png", ".jpg", ".jpeg")
EMPTY_ANNO = {"openlabel": {"metadata": {"schema_version": "1.0.0"},
                            "frames": {"0": {"objects": {},
                                             "frame_properties": {"image_file_names": []}}}}}

def read_bin(path):
    pts = np.fromfile(path, dtype=np.float32).reshape(-1, 4)  # x y z intensity
    return pts[np.isfinite(pts).all(axis=1)]

def write_pcd_ascii(path, pts):
    n = len(pts)
    header = ("# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\n"
              "FIELDS x y z intensity\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\n"
              f"WIDTH {n}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA ascii\n")
    with open(path, "w") as f:
        f.write(header)
        np.savetxt(f, pts, fmt="%.6f")

def projection_from_kitti(calib_file):
    vals = {}
    for line in open(calib_file):
        if ":" in line:
            k, v = line.split(":", 1)
            vals[k.strip()] = np.array(v.split(), dtype=float)
    p2 = vals["P2"].reshape(3, 4)
    r0 = np.eye(4); r0[:3, :3] = vals["R0_rect"].reshape(3, 3)
    tr = np.eye(4); tr[:3, :4] = vals["Tr_velo_to_cam"].reshape(3, 4)
    return p2 @ r0 @ tr  # 3x4: LiDAR frame -> pixels

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kitti", required=True)
    ap.add_argument("--out", required=True, help="3d-bat/input")
    ap.add_argument("--config", required=True, help="3d-bat/src/application/config/config.json")
    ap.add_argument("--dataset", default="mykitti")
    ap.add_argument("--sequence", default="seq01")
    ap.add_argument("--camera", default="CAM_FRONT")
    ap.add_argument("--lidar", default="lidar")
    ap.add_argument("--lidar-pos", type=float, nargs=3, default=[0.0, 0.0, 1.8])
    ap.add_argument("--scale", type=float, default=1.0, help="image_scale_factor")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    kitti = Path(a.kitti)
    seq = Path(a.out) / a.dataset / a.sequence
    if seq.exists() and not a.overwrite:
        raise SystemExit(f"{seq} exists; delete it or pass --overwrite")
    pc_dir = seq / "point_clouds" / a.lidar
    img_dir = seq / "images" / a.camera
    ann_dir = seq / "annotations" / a.lidar
    for d in (pc_dir, img_dir, ann_dir):
        d.mkdir(parents=True, exist_ok=True)

    bins = sorted((kitti / "velodyne").glob("*.bin"))
    if a.limit:
        bins = bins[:a.limit]
    if not bins:
        raise SystemExit("no .bin files found")

    proj0, img_size = None, None
    pcd_names, img_names, ann_names = [], [], []
    for i, b in enumerate(bins):
        name = f"{i:06d}"  # the app indexes frames 0..N-1
        img = next((p for e in IMG_EXT if (p := kitti / "image_2" / f"{b.stem}{e}").exists()), None)
        calib = kitti / "calib" / f"{b.stem}.txt"
        if img is None:
            raise SystemExit(f"no image for frame {b.stem}")
        if not calib.exists():
            raise SystemExit(f"no calib for frame {b.stem}")

        write_pcd_ascii(pc_dir / f"{name}.pcd", read_bin(b))
        shutil.copy(img, img_dir / f"{name}{img.suffix.lower()}")
        (ann_dir / f"{name}.json").write_text(json.dumps(EMPTY_ANNO))
        pcd_names.append(f"{name}.pcd")
        img_names.append(f"{name}{img.suffix.lower()}")
        ann_names.append(f"{name}.json")

        proj = projection_from_kitti(calib)
        if proj0 is None:
            proj0 = proj
            img_size = list(Image.open(img).size)
        elif np.abs(proj - proj0).max() > 1e-6:
            print(f"warning: calib differs at {b.stem}; using the first frame's")

    (seq / "point_cloud_filenames.txt").write_text("\n".join(pcd_names) + "\n")
    (seq / f"{a.camera}_filenames.txt").write_text("\n".join(img_names) + "\n")
    (seq / "annotation_filenames.txt").write_text("\n".join(ann_names) + "\n")

    weather = ["SUNNY", "CLOUDY", "WINDY", "RAINY", "FOGGY", "SNOWY"]
    colors = {"Car": "#51C38C", "Van": "#EBCF36", "Truck": "#56FFB6",
              "Pedestrian": "#FF604B", "Cyclist": "#B18CFF"}
    entry = {
        "name": a.dataset,
        "sequences": [{"name": a.sequence, "num_frames": len(bins),
                       "default_weather_type": "SUNNY"}],
        "default_sequence": a.sequence,
        "num_frames": len(bins),
        "classes": [{"name": n, "annotation_color": c, "attributes": []}
                    for n, c in colors.items()],
        "position_lidar": a.lidar_pos,
        "image_size": img_size,
        "image_scale_factor": a.scale,
        "frame_annotation_type": "continuous_sequence",
        "lidar_channels": [{"channel": a.lidar}],
        "camera_channels": [{"channel": a.camera, "positionCamera": [0, 0, 0],
                             "projectionMatrix": proj0.tolist()}],
        "weather_types": weather,
        "weather_type": weather,
        "rotation_convention": "standard",
        "coordinate_system": {"x-axis": "forward", "y-axis": "left", "z-axis": "up"},
    }

    cfg_path = Path(a.config)
    bak = cfg_path.with_suffix(".json.bak")
    if not bak.exists():
        shutil.copy(cfg_path, bak)
    cfg = json.loads(cfg_path.read_text())
    cfg["datasets"] = [entry] + [d for d in cfg["datasets"] if d["name"] != a.dataset]
    cfg_path.write_text(json.dumps(cfg, indent=2))
    print(f"{len(bins)} frames -> {seq}\nconfig updated: {cfg_path} (backup: {bak})")

if __name__ == "__main__":
    main()
