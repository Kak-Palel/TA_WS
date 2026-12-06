import numpy as np
import os

DATASET_DIR = "/home/olel/Projects/TA/data/idd_3d/train_val"
OUTPUT_FILE = "/home/olel/Projects/TA/data/idd_3d/index"

dataset_path = "/home/olel/Projects/TA/data/idd_3d/train_val"
all_datasets = os.listdir(dataset_path)
dataset_ids = np.unique([s.split("_")[0] for s in all_datasets])

all_indices = np.array([])

for dataset_id in dataset_ids:
    seq_numbers = np.array([int(s.split("_")[-1]) if s.startswith(dataset_id) else 0 for s in all_datasets])

    MIN_SEQ_NUMBER = seq_numbers.min()
    MAX_SEQ_NUMBER = seq_numbers.max()

    length = 0
    for seq in range(MIN_SEQ_NUMBER, MAX_SEQ_NUMBER + 1):
        dataset_name = f"{dataset_id}_seq_{seq}"
        dataset_dir = os.path.join(dataset_path, dataset_name)
        if not os.path.exists(dataset_dir):
            continue

        lidar_folder = os.path.join(dataset_dir, "lidar")
        seq_length = len(os.listdir(lidar_folder))

        index = np.array([[dataset_id, seq, str(seq*100 + i).zfill(5)] for i in range(seq_length)])
        all_indices = np.append(all_indices, index)

all_indices = all_indices.reshape(-1, 3)
np.save(OUTPUT_FILE, all_indices)