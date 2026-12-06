import os
import numpy as np
import cv2 as cv
from cv_bridge import CvBridge
import math
import time
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from sensor_msgs.msg import PointCloud2
from sensor_msgs.msg import PointField
from sensor_msgs.msg import Imu
from sensor_msgs.msg import NavSatFix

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

class Ros2Bag2KittiNode(Node):

    def __init__(self):
        super().__init__('ros2bag2kitti_node')

        self.cv_bridge = CvBridge()

        self.declare_parameter('output_dir', '/home/olel/Projects/TA/data/mykitti')
        self.declare_parameter('image_topic', '/camera/image')
        self.declare_parameter('lidar_topic', '/lidartengah/lidar_points')
        self.declare_parameter('imu_topic', '/hardware/imu')
        self.declare_parameter('gps_topic', '/fix')

        self.output_dir = self.get_parameter('output_dir').get_parameter_value().string_value
        self.image_topic = self.get_parameter('image_topic').get_parameter_value().string_value
        self.lidar_topic = self.get_parameter('lidar_topic').get_parameter_value().string_value
        self.imu_topic = self.get_parameter('imu_topic').get_parameter_value().string_value
        self.gps_topic = self.get_parameter('gps_topic').get_parameter_value().string_value

        self.img_sub = self.create_subscription(Image, self.image_topic, self.image_callback, 10)
        self.lidar_sub = self.create_subscription(PointCloud2, self.lidar_topic, self.lidar_callback, 10)
        self.imu_sub = self.create_subscription(Imu, self.imu_topic, self.imu_callback, 10)
        self.gps_sub = self.create_subscription(NavSatFix, self.gps_topic, self.gps_callback, 10)

        self.prepare_output_directory(self.output_dir)

        self.curr_image = None
        self.curr_lidar = np.array([])
        self.curr_imu = None
        self.last_imu = None
        self.curr_gps = None
        self.curr_calib = np.array([])

        self.pointcloud_dtype = None
        self.write_index = "000000"
        self.last_write_time = time.time()

    def prepare_output_directory(self, output_dir, index=2):
        if os.path.exists(output_dir):
            self.get_logger().info(f"Output directory {output_dir} already exists.")
        else:
            os.makedirs(output_dir)
        
        if not os.path.exists(os.path.join(output_dir, f'image_{index}')):
            os.makedirs(os.path.join(output_dir, f'image_{index}'))
        if not os.path.exists(os.path.join(output_dir, 'velodyne')):
            os.makedirs(os.path.join(output_dir, 'velodyne'))
        if not os.path.exists(os.path.join(output_dir, 'oxts')):
            os.makedirs(os.path.join(output_dir, 'oxts'))
        if not os.path.exists(os.path.join(output_dir, 'oxts')):
            os.makedirs(os.path.join(output_dir, 'oxts'))
        if not os.path.exists(os.path.join(output_dir, 'calib')):
            os.makedirs(os.path.join(output_dir, 'calib'))
        if not os.path.exists(os.path.join(output_dir, f'label_{index}')):
            os.makedirs(os.path.join(output_dir, f'label_{index}'))

    def write_data_points(self, image, lidar, imu, gps, index=0):
        start_time = time.time()
        image_filename = os.path.join(self.output_dir, f'image_{index}', f'{self.write_index}.png')
        lidar_filename = os.path.join(self.output_dir, 'velodyne', f'{self.write_index}.bin')
        oxts_filename = os.path.join(self.output_dir, 'oxts', f'{self.write_index}.txt')
        label_filename = os.path.join(self.output_dir, f'label_{index}', f'{self.write_index}.txt')
        calib_filename = os.path.join(self.output_dir, 'calib', f'{self.write_index}.txt')

        # Save image
        if image is not None:
            cv_image = self.cv_bridge.imgmsg_to_cv2(image, desired_encoding='passthrough')
            cv.imwrite(image_filename, cv_image)

        # Save lidar
        if lidar.size > 0:
            lidar.tofile(lidar_filename)

        # Save oxts data (IMU and GPS)
        if imu is not None and gps is not None:
            roll, pitch, yaw = self.quaternion_to_euler(imu.orientation.x, imu.orientation.y, imu.orientation.z, imu.orientation.w)

            if self.last_imu is None:
                velx = 0.0
                vely = 0.0
                velz = 0.0
            else:
                velx = imu.linear_acceleration.x * (self.curr_imu.header.stamp.sec - self.last_imu.header.stamp.sec) + self.last_imu.linear_acceleration.x
                vely = imu.linear_acceleration.y * (self.curr_imu.header.stamp.sec - self.last_imu.header.stamp.sec) + self.last_imu.linear_acceleration.y
                velz = imu.linear_acceleration.z * (self.curr_imu.header.stamp.sec - self.last_imu.header.stamp.sec) + self.last_imu.linear_acceleration.z

            with open(oxts_filename, 'w') as f:
                f.write(f"{gps.latitude} {gps.longitude} {gps.altitude} {roll} {pitch} {yaw} {velx} {vely} {velz} {velx} {vely} {velz} {imu.linear_acceleration.y} {imu.linear_acceleration.z} {imu.linear_acceleration.x} {imu.linear_acceleration.y} {imu.linear_acceleration.z} {imu.linear_acceleration.x} {imu.angular_velocity.y} {imu.angular_velocity.z} {imu.angular_velocity.x} {imu.angular_velocity.y} {imu.angular_velocity.z} {0.0} {0.0} {0.0} {24} {gps.status.status} {0} {0}\n")
        else:
            self.get_logger().warn("IMU or GPS data is None, skipping OXTS data writing.")
            with open(oxts_filename, 'w') as f:
                f.write("0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0 0 0 0 0 0\n")
        
        # write empty label file
        with open(label_filename, 'w') as f:
            f.write("")
        
        # write default calibration file
        identity_matrix_content = (
            "P0: 1 0 0 0 0 1 0 0 0 0 1 0\n"
            "P1: 1 0 0 0 0 1 0 0 0 0 1 0\n"
            "P2: 1 0 0 0 0 1 0 0 0 0 1 0\n"
            "P3: 1 0 0 0 0 1 0 0 0 0 1 0\n"
            "R0_rect: 1 0 0 0 1 0 0 0 1\n"
            "Tr_velo_to_cam: 1 0 0 0 0 1 0 0 0 0 1 0\n"
            "Tr_imu_to_velo: 1 0 0 0 0 1 0 0 0 0 1 0\n"
        )

        with open(calib_filename, 'w') as f:
            f.write(identity_matrix_content)
        
        elapsed_time = time.time() - start_time
        self.get_logger().info(f"Wrote data point for {elapsed_time:.2f} seconds since last write. total process rate: {(1.0/(time.time() - self.last_write_time)):.2f}")

        curr_index = int(self.write_index)
        curr_index += 1
        self.write_index = f"{curr_index:06d}"

    def quaternion_to_euler(self, x, y, z, w):
        t0 = +2.0 * (w * x + y * z)
        t1 = +1.0 - 2.0 * (x * x + y * y)
        roll_x = math.atan2(t0, t1)

        t2 = +2.0 * (w * y - z * x)
        t2 = +1.0 if t2 > +1.0 else t2
        t2 = -1.0 if t2 < -1.0 else t2
        pitch_y = math.asin(t2)

        t3 = +2.0 * (w * z + x * y)
        t4 = +1.0 - 2.0 * (y * y + z * z)
        yaw_z = math.atan2(t3, t4)

        return roll_x, pitch_y, yaw_z

    def build_pointcloud_dtype(self, msg):
        """Build a NumPy structured dtype that matches the memory layout of one
        point in a PointCloud2 message (field offsets, types, byte order, stride)."""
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

    def image_callback(self, msg):
        self.curr_image = msg

    def lidar_callback(self, msg):
        start_time = time.perf_counter()

        if self.pointcloud_dtype is None:
            self.pointcloud_dtype = self.build_pointcloud_dtype(msg)

        num_points = msg.width * msg.height
        points = np.frombuffer(msg.data, dtype=self.pointcloud_dtype, count=num_points)

        # (N, 4) float32 array with columns x, y, z, intensity
        self.curr_lidar = np.column_stack(
            [points[name] for name in LIDAR_FIELD_NAMES]
        ).astype(np.float32, copy=False)

        elapsed_time = time.perf_counter() - start_time
        self.get_logger().info(
            f"Processed {num_points} lidar points in {elapsed_time:.4f} s "
            f"({num_points / elapsed_time:.0f} points/s)"
        )

        self.write_data_points(self.curr_image, self.curr_lidar, self.curr_imu, self.curr_gps)
    def imu_callback(self, msg):
        self.last_imu = self.curr_imu
        self.curr_imu = msg

    def gps_callback(self, msg):
        self.curr_gps = msg


def main(args=None):
    rclpy.init(args=args)

    ros2bag2kitti_node = Ros2Bag2KittiNode()

    rclpy.spin(ros2bag2kitti_node)

    ros2bag2kitti_node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()