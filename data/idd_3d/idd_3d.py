import json

import numpy as np
import os
import torch
import json
from torch.utils.data import Dataset
from utils.lidar import read_pcd
import cv2 as cv

class IDD3DDataset(Dataset):
    def __init__(self, data_dir = "/home/olel/Projects/TA/data/idd_3d/train_val", dataset_id="20220118103808"):
        self.data_dir = data_dir
        self.dataset_id = dataset_id

        all_datasets = os.listdir(self.data_dir)

        self.seq_numbers = np.array([int(s.split("_")[-1]) if s.startswith(self.dataset_id) else 0 for s in all_datasets])

        self.MIN_SEQ_NUMBER = self.seq_numbers.min()
        self.MAX_SEQ_NUMBER = self.seq_numbers.max()

        self.seq_lengths = []

        self.length = 0
        for seq in range(self.MIN_SEQ_NUMBER, self.MAX_SEQ_NUMBER + 1):
            dataset_name = f"{self.dataset_id}_seq_{seq}"
            dataset_dir = os.path.join(self.data_dir, dataset_name)
            if not os.path.exists(dataset_dir):
                continue

            lidar_folder = os.path.join(dataset_dir, "lidar")
            seq_length = len(os.listdir(lidar_folder))
            self.seq_lengths.append(seq_length)
            self.length += seq_length

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        if idx < 0 or idx >= self.length:
            raise IndexError(f"Index {idx} is out of bounds for dataset of length {self.length}")

        offset = 0
        for i, seq_length in enumerate(self.seq_lengths):
            offset += seq_length
            if idx < offset:
                dataset_name = f"{self.dataset_id}_seq_{self.MIN_SEQ_NUMBER + i}"

                index_str = f"{(self.MIN_SEQ_NUMBER + i)*100 + (idx - (offset - seq_length))}".zfill(5)
                # print(offset, idx, seq_length, i, dataset_name, index_str)
                # print(os.path.join(self.data_dir, dataset_name, 'lidar', '{index_str}.pcd'))
                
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