import os
import numpy as np

dataset_path = "/home/olel/Projects/TA/data/idd-3d/train_val"
all_datasets = os.listdir(dataset_path)
dataset_ids = np.unique([s.split("_")[0] for s in all_datasets])
seq_numbers = np.array([int(s.split("_")[-1]) for s in all_datasets])

MIN_SEQ_NUMBER = seq_numbers.min()
MAX_SEQ_NUMBER = seq_numbers.max()

print(" | Dataset ID | Lengths | Min Seq | Max Seq | Sequences |")
print(" |------------|---------|---------|---------|-----------|")

total_length = 0

for id in dataset_ids:
    sequence_lenths = []
    dataset_lenth = 0
    min_seq = MAX_SEQ_NUMBER = seq_numbers.max() + 1
    max_seq = MIN_SEQ_NUMBER = seq_numbers.min() -1
    for seq in range(MIN_SEQ_NUMBER, MAX_SEQ_NUMBER + 1):
        dataset_name = f"{id}_seq_{seq}"
        dataset_dir = os.path.join(dataset_path, dataset_name)
        if not os.path.exists(dataset_dir):
            continue

        lidar_folder = os.path.join(dataset_dir, "lidar")

        seq_length = len(os.listdir(lidar_folder))

        sequence_lenths.append(seq_length)
        dataset_lenth += seq_length
        min_seq = min(min_seq, seq)
        max_seq = max(max_seq, seq)
    print(f" | {id} | {dataset_lenth} | {min_seq} | {max_seq} | {sequence_lenths} |")
    total_length += dataset_lenth

print(f"Total length: {total_length}")