from utils.lidar import read_pcd, publish_pcl, publish_idd3d_label
from utils.image import publish_img
import os
import json
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2, Image
from visualization_msgs.msg import MarkerArray
import cv2 as cv
import numpy as np

dataset_path = "/home/olel/Projects/TA/data/idd-3d/train_val"
all_datasets = os.listdir(dataset_path)
dataset_ids = np.unique([s.split("_")[0] for s in all_datasets])
seq_numbers = np.array([int(s.split("_")[-1]) for s in all_datasets])

MIN_SEQ_NUMBER = seq_numbers.min()
MAX_SEQ_NUMBER = seq_numbers.max()

rclpy.init()
node = Node("view_idd_node")
pcl_pub = node.create_publisher(PointCloud2, "lidar", 10)
cam0_pub = node.create_publisher(Image, "cam0/image", 10)
cam1_pub = node.create_publisher(Image, "cam1/image", 10)
cam2_pub = node.create_publisher(Image, "cam2/image", 10)
cam3_pub = node.create_publisher(Image, "cam3/image", 10)
cam4_pub = node.create_publisher(Image, "cam4/image", 10)
cam5_pub = node.create_publisher(Image, "cam5/image", 10)
label_publisher = node.create_publisher(MarkerArray, "label", 10)


for id in dataset_ids:
    for seq in range(MIN_SEQ_NUMBER, MAX_SEQ_NUMBER + 1):
        dataset_name = f"{id}_seq_{seq}"
        dataset_dir = os.path.join(dataset_path, dataset_name)
        if not os.path.exists(dataset_dir):
            continue

        lidar_folder = os.path.join(dataset_dir, "lidar")
        cam0_folder = os.path.join(dataset_dir, "camera", "cam0")
        cam1_folder = os.path.join(dataset_dir, "camera", "cam1")
        cam2_folder = os.path.join(dataset_dir, "camera", "cam2")
        cam3_folder = os.path.join(dataset_dir, "camera", "cam3")
        cam4_folder = os.path.join(dataset_dir, "camera", "cam4")
        cam5_folder = os.path.join(dataset_dir, "camera", "cam5")
        label_folder = os.path.join(dataset_dir, "label")

        seq_length = len(os.listdir(lidar_folder))

        for i in range(seq_length):
            index_str = f"{seq * 100 + i}".zfill(5)

            pcl = read_pcd(os.path.join(lidar_folder, f"{index_str}.pcd"), include_intensity=True)
            cam0_img = cv.imread(os.path.join(cam0_folder, f"{index_str}.png"))
            cam1_img = cv.imread(os.path.join(cam1_folder, f"{index_str}.png"))
            cam2_img = cv.imread(os.path.join(cam2_folder, f"{index_str}.png"))
            cam3_img = cv.imread(os.path.join(cam3_folder, f"{index_str}.png"))
            cam4_img = cv.imread(os.path.join(cam4_folder, f"{index_str}.png"))
            cam5_img = cv.imread(os.path.join(cam5_folder, f"{index_str}.png"))
            with open(os.path.join(label_folder, f"{index_str}.json"), "r") as f:
                labels = json.load(f)

            publish_pcl(node, pcl_pub, pcl, frame_id="map", include_intensity=True)
            publish_img(node, cam0_pub, cam0_img, frame_id="map")
            publish_img(node, cam1_pub, cam1_img, frame_id="map")
            publish_img(node, cam2_pub, cam2_img, frame_id="map")
            publish_img(node, cam3_pub, cam3_img, frame_id="map")
            publish_img(node, cam4_pub, cam4_img, frame_id="map")
            publish_img(node, cam5_pub, cam5_img, frame_id="map")
            publish_idd3d_label(node, label_publisher, labels)