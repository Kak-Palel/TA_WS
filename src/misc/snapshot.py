import os
import math
import time
import numpy as np
import cv2 as cv
from cv_bridge import CvBridge
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2, PointField

rclpy.init()
node = Node("mynode")
cv_bridge = CvBridge()

curr_image = None
curr_lidar = None
pointcloud_dtype = None

POINTFIELD_DATATYPE_TO_NUMPY_DTYPE = {
    PointField.INT8: np.int8,
    PointField.UINT8: np.uint8,
    PointField.INT16: np.int16,
    PointField.UINT16: np.uint16,
    PointField.INT32: np.int32,
    PointField.UINT32: np.uint32,
    PointField.FLOAT32: np.float32,
    PointField.FLOAT64: np.float64,
}
LIDAR_FIELD_NAMES = ("x", "y", "z", "intensity")

out_image_filename = "3"
out_lidar_filename = "3"

output_dir = os.path.expanduser('~/tes_snapshot/')
os.makedirs(output_dir, exist_ok=True)


def build_pointcloud_dtype(msg):
    byte_order = ">" if msg.is_bigendian else "<"
    fields_by_name = {field.name: field for field in msg.fields}

    return np.dtype({
        "names": list(LIDAR_FIELD_NAMES),
        "formats": [
            np.dtype(
                POINTFIELD_DATATYPE_TO_NUMPY_DTYPE[fields_by_name[name].datatype]
            ).newbyteorder(byte_order)
            for name in LIDAR_FIELD_NAMES
        ],
        "offsets": [fields_by_name[name].offset for name in LIDAR_FIELD_NAMES],
        "itemsize": msg.point_step,
    })


def write_data_points(image, lidar):
    image_filename = os.path.join(output_dir, f'{out_image_filename}.png')
    lidar_filename = os.path.join(output_dir, f'{out_lidar_filename}.bin')

    if image is not None:
        cv_image = cv_bridge.imgmsg_to_cv2(image, desired_encoding='passthrough')
        cv.imwrite(image_filename, cv_image)

    if lidar is not None and lidar.size > 0:
        lidar.tofile(lidar_filename)


def image_callback(msg):
    global curr_image
    curr_image = msg


def lidar_callback(msg):
    global curr_lidar, pointcloud_dtype
    start_time = time.perf_counter()

    if pointcloud_dtype is None:
        pointcloud_dtype = build_pointcloud_dtype(msg)

    num_points = msg.width * msg.height
    points = np.frombuffer(msg.data, dtype=pointcloud_dtype, count=num_points)

    curr_lidar = np.column_stack(
        [points[name] for name in LIDAR_FIELD_NAMES]
    ).astype(np.float32, copy=False)

    elapsed_time = time.perf_counter() - start_time
    node.get_logger().info(
        f"Processed {num_points} lidar points in {elapsed_time:.4f} s "
        f"({num_points / elapsed_time:.0f} points/s)"
    )


img_sub = node.create_subscription(Image, '/camera/image', image_callback, 10)
lidar_sub = node.create_subscription(PointCloud2, '/lidartengah/lidar_points', lidar_callback, 10)

while rclpy.ok() and (curr_image is None or curr_lidar is None):
    rclpy.spin_once(node, timeout_sec=0.1)

print("Data received, snapshotting...")
write_data_points(curr_image, curr_lidar)

node.destroy_node()
rclpy.shutdown()