import json

import numpy as np
import os
import torch
import json
from torch.utils.data import Dataset
from utils.lidar import read_pcd
import cv2 as cv

class IDD3DDataset(Dataset):
    def __init__(self, indexes : np.ndarray, data_dir : str = "/home/olel/Projects/TA/data/idd_3d/train_val"):
        self.indexes = indexes # np array [id, seq, index]
        self.data_dir = data_dir
        self.length = len(indexes)

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        if idx < 0 or idx >= self.length:
            raise IndexError(f"Index {idx} is out of bounds for dataset of length {self.length}")

        dataset_name = f"{self.indexes[idx][0]}_seq_{self.indexes[idx][1]}"
        index_str = self.indexes[idx][2]

        pcl = read_pcd(os.path.join(self.data_dir, dataset_name, "lidar", f"{index_str}.pcd"))
        img0 = cv.imread(os.path.join(self.data_dir, dataset_name, "camera", "cam0", f"{index_str}.png"))
        img1 = cv.imread(os.path.join(self.data_dir, dataset_name, "camera", "cam1", f"{index_str}.png"))
        img2 = cv.imread(os.path.join(self.data_dir, dataset_name, "camera", "cam2", f"{index_str}.png"))
        img3 = cv.imread(os.path.join(self.data_dir, dataset_name, "camera", "cam3", f"{index_str}.png"))
        img4 = cv.imread(os.path.join(self.data_dir, dataset_name, "camera", "cam4", f"{index_str}.png"))
        img5 = cv.imread(os.path.join(self.data_dir, dataset_name, "camera", "cam5", f"{index_str}.png"))
        with open(os.path.join(self.data_dir, dataset_name, "label", f"{index_str}.json"), "r") as f:
            labels = json.load(f)           

        return {
            "pcl": pcl,
            "img0": img0,
            "img1": img1,
            "img2": img2,
            "img3": img3,
            "img4": img4,
            "img5": img5,
            "labels": labels
        }

# if __name__ == "__main__":
#     index_file = "/home/olel/Projects/TA/data/idd_3d/index.npy"

#     if not os.path.isfile(index_file):
#         import errno
#         raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), index_file)

#     all_indexes = np.load(index_file)

#     train_size = int(0.8 * len(all_indexes))
#     val_size = int(0.15 * len(all_indexes))

#     train_index = all_indexes[:train_size]
#     val_index = all_indexes[train_size:train_size + val_size]
#     test_index = all_indexes[train_size + val_size:]

#     train_data = IDD3DDataset(train_index)
#     test_data = IDD3DDataset(test_index)
#     val_data = IDD3DDataset(val_index)

#     print(len(train_data))
#     print(len(test_data))
#     print(len(val_data))