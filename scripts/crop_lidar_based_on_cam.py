from utils.leopard_camera import load_camera_model
from utils.boxer import Boxer, annotate_image, extract_yolo_results
from boxer_nuscenes.src.inference_wrapper import BoxerNuScenes
import open3d as o3d
import numpy as np
import cv2 as cv
from ultralytics import YOLO
import os
import rclpy
from rclpy.node import Node
from rclpy.publisher import Publisher
from sensor_msgs.msg import PointCloud2, PointField
from visualization_msgs.msg import MarkerArray
from utils.lidar import publish_pcl, publish_3d_bboxes

ocam = load_camera_model("/home/olel/Projects/TA/DEMO/src/ros2_utils/configs/camera_center_calib.yaml")
lidar_offset = (-0.36395, 0.0, 0.24401, -0.05215, 0.11667, 0.02205)

model_2d = YOLO("yolo26l.pt")
# model_3d = Boxer(intrinsics=ocam.intrinsics_k)
model_3d = BoxerNuScenes(intrinsics=ocam.intrinsics_k)

DATA_DIR = "/home/olel/Projects/TA/data/mykitti_cvat/"

rclpy.init()
node = Node("pcl")
pc_publisher = node.create_publisher(PointCloud2, "visual", 10)
bbox_publisher = node.create_publisher(MarkerArray, "label", 10)

for i in range(4000, len(os.listdir(os.path.join(DATA_DIR, "pointcloud/")))):
    index_str = str(i).zfill(6)


    frame = cv.imread(f"/home/olel/Projects/TA/data/mykitti_cvat/related_images/{index_str}_pcd/{index_str}.png")
    rectified = ocam.calibrate(frame)
    pcd = o3d.io.read_point_cloud(f"/home/olel/Projects/TA/data/mykitti_cvat/pointcloud/{index_str}.pcd")
    pcd_np = np.asarray(pcd.points)

    cropped_pcd_np = ocam.crop_pointcloud_to_pov(pcd_np, lidar_offset=lidar_offset)
    # pcd.points = o3d.utility.Vector3dVector(cropped_pcd_np)


    results = model_2d(rectified)
    boxes, labels = extract_yolo_results(results)
    boxes_3d = model_3d(rectified, boxes, pointcloud=cropped_pcd_np, lidar_offset=lidar_offset, intrinsics=ocam.intrinsics_k, labels=labels)

    publish_pcl(node, pc_publisher, cropped_pcd_np, frame_id="map")
    publish_3d_bboxes(node, bbox_publisher, boxes_3d, frame_id="map")
    vis_img = annotate_image(rectified, boxes_3d, draw_2d=False, intrinsics=ocam.intrinsics_k)

    # draw = rectified.copy()
    # for box in boxes:
    #     box = np.array(box, dtype=int)
    #     # print(box)
    #     vis_img = cv.rectangle(vis_img, (box[0], box[1]), (box[2], box[3]), color=(0, 255, 0), thickness=2)

    cv.imshow("d", vis_img)
    cv.waitKey(1)
    # cv.imwrite("rectified.png", vis_img)