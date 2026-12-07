import os
import numpy as np
from src.dataset.idd_3d import IDD3DDataset
from tqdm import tqdm

DATASET_INDEX_FILE = "/home/olel/Projects/TA/data/idd_3d/index.npy"
OUTPUT_FOLDER = "/home/olel/Projects/TA/thirdparty/OpenPCDet/data/custom/"
TRAIN_SPLIT = 0.8

CLASS_MAP = {
    "Car": "Vehicle",
    "TourCar": "Vehicle",
    "Truck": "Vehicle",
    "Bus": "Vehicle",
    "Van": "Vehicle",
    "Auto": "Vehicle",
    "Pedestrian": "Pedestrian",
    "Person": "Pedestrian",
    "MotorcyleRider": "Cyclist",
    "MotorcycleRider": "Cyclist",
    "ScooterRider": "Cyclist",
    "BicycleRider": "Cyclist",
    "Cyclist": "Cyclist",
}

dataset_index = np.load(DATASET_INDEX_FILE)
dataset = IDD3DDataset(dataset_index)

points_dir = os.path.join(OUTPUT_FOLDER, "points")
labels_dir = os.path.join(OUTPUT_FOLDER, "labels")
imagesets_dir = os.path.join(OUTPUT_FOLDER, "ImageSets")

os.makedirs(points_dir, exist_ok=True)
os.makedirs(labels_dir, exist_ok=True)
os.makedirs(imagesets_dir, exist_ok=True)

pad_width = len(str(len(dataset)))
valid_ids = []

for i in tqdm(range(len(dataset))):
    data = dataset[i]
    pcl = data.get("pcl", None)
    if pcl is None:
        continue

    sample_id = str(i).zfill(pad_width)
    np.save(os.path.join(points_dir, f"{sample_id}.npy"), pcl)

    labels = data.get("labels", [])
    with open(os.path.join(labels_dir, f"{sample_id}.txt"), "w", encoding="utf-8") as f:
        for obj in labels:
            mapped_name = CLASS_MAP.get(obj.get("obj_type"))
            if mapped_name is None:
                continue

            pos = obj["psr"]["position"]
            scale = obj["psr"]["scale"]
            rot = obj["psr"]["rotation"]
            f.write(
                f"{pos['x']:.4f} {pos['y']:.4f} {pos['z']:.4f} "
                f"{scale['x']:.4f} {scale['y']:.4f} {scale['z']:.4f} "
                f"{rot['z']:.4f} {mapped_name}\n"
            )
        f.flush()

    valid_ids.append(sample_id)

split_idx = int(len(valid_ids) * TRAIN_SPLIT)
train_ids = valid_ids[:split_idx]
val_ids = valid_ids[split_idx:]

with open(os.path.join(imagesets_dir, "train.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(train_ids) + "\n")

with open(os.path.join(imagesets_dir, "val.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(val_ids) + "\n")
