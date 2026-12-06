from utils.leopard_camera import load_camera_model
from utils.boxer import Boxer, annotate_image, extract_yolo_results
from thirdparty.boxer_nuscenes.src.inference_wrapper import BoxerNuScenes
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


DATA_DIR = "/home/olel/Projects/TA/tes_snapshot/"
OUTPUT_DIR = "/home/olel/Projects/TA/snapshot_res/"
DATA_NAME = '3'
DO_INFERENCE = True

if DO_INFERENCE:
    model_2d = YOLO("yolo26l.pt")
    # model_3d = Boxer(intrinsics=ocam.intrinsics_k)
    model_3d = BoxerNuScenes(intrinsics=ocam.intrinsics_k)
else:
    model_2d = None
    model_3d = None

rclpy.init()
node = Node("pcl")
pc_publisher = node.create_publisher(PointCloud2, "visual", 10)
bbox_publisher = node.create_publisher(MarkerArray, "label", 10)


frame = cv.imread(os.path.join(DATA_DIR, f"{DATA_NAME}.png"))
rectified = ocam.calibrate(frame)
vis_img = rectified.copy()
draw_img = rectified.copy()
# pcd = o3d.io.read_point_cloud(os.path.join(DATA_DIR, f"{DATA_NAME}.bin"))
# pcd_np = np.asarray(pcd.points)
pcd_np = np.fromfile(os.path.join(DATA_DIR, f"{DATA_NAME}.bin"), dtype=np.float32).reshape(-1, 4)  # x y z intensity


cropped_pcd_np = ocam.crop_pointcloud_to_pov(pcd_np, lidar_offset=lidar_offset)
# pcd.points = o3d.utility.Vector3dVector(cropped_pcd_np)

if DO_INFERENCE:
    results = model_2d(rectified)
    boxes, labels = extract_yolo_results(results)
    boxes_3d = model_3d(rectified, boxes, pointcloud=cropped_pcd_np, lidar_offset=lidar_offset, intrinsics=ocam.intrinsics_k, labels=labels)

publish_pcl(node, pc_publisher, cropped_pcd_np, frame_id="map")

if DO_INFERENCE:
    publish_3d_bboxes(node, bbox_publisher, boxes_3d, frame_id="map")
    vis_img = annotate_image(rectified, boxes_3d, draw_2d=False, intrinsics=ocam.intrinsics_k)
    for box in boxes:
        box = np.array(box, dtype=int)
        print(box)
        draw_img = cv.rectangle(draw_img, (box[0], box[1]), (box[2], box[3]), color=(0, 255, 0), thickness=2)

while True:
    cv.imshow("v", vis_img)
    cv.imshow("d", draw_img)
    if cv.waitKey(1) & 0xFF == ord('q'):
        break

OUTPUT_DIR = None
if OUTPUT_DIR is not None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    cv.imwrite(os.path.join(OUTPUT_DIR, f"2d_{DATA_NAME}.png"), draw_img)
    cv.imwrite(os.path.join(OUTPUT_DIR, f"3d_{DATA_NAME}.png"), vis_img)
