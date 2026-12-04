import rclpy
from rclpy.node import Node
import numpy as np
from visualization_msgs.msg import Marker, MarkerArray
import time
from builtin_interfaces.msg import Time
import math

def publish_labels(label):
    global label_publisher
    global node

    marker_array = MarkerArray()

    # Opsional: Hapus marker lama agar tidak menumpuk jika jumlah objek antar frame berkurang
    delete_marker = Marker()
    delete_marker.action = Marker.DELETEALL
    marker_array.markers.append(delete_marker)

    line = label

    parts = line.strip().split()
    class_name = parts[0]
    h, w, l = map(float, parts[8:11])
    x, y, z = map(float, parts[11:14])
    rotation_y = float(parts[14])

    # Hitung orientasi yaw
    yaw_lidar = rotation_y + np.pi/2
    qx = 0.0
    qy = 0.0
    qz = np.sin(yaw_lidar / 2.0)
    qw = np.cos(yaw_lidar / 2.0)

    # 1. MARKER CUBE (Bounding Box 3D)
    marker = Marker()
    marker.header.frame_id = "lidartengah"
    marker.header.stamp = Time(sec=int(time.time()), nanosec=int((time.time() % 1) * 1e9))
    marker.ns = "label_box"
    marker.id = 1
    marker.type = Marker.CUBE
    marker.action = Marker.ADD
    marker.pose.position.x = x
    marker.pose.position.y = y
    marker.pose.position.z = z
    marker.pose.orientation.x = qx
    marker.pose.orientation.y = qy
    marker.pose.orientation.z = qz
    marker.pose.orientation.w = qw
    marker.scale.x = l
    marker.scale.y = w
    marker.scale.z = h

    if class_name == "4wheel":
        marker.color.r = 1.0
        marker.color.g = 0.0
        marker.color.b = 0.0
        marker.color.a = 0.5
    elif class_name == "Pedestrian":
        marker.color.r = 0.0
        marker.color.g = 1.0
        marker.color.b = 0.0
        marker.color.a = 0.5
    else:
        marker.color.r = 0.5
        marker.color.g = 0.5
        marker.color.b = 0.5
        marker.color.a = 0.5

    marker_array.markers.append(marker)

    # 2. MARKER ARROW (Penunjuk Arah Depan / Heading)
    arrow = Marker()
    arrow.header.frame_id = "lidartengah"
    arrow.header.stamp = Time(sec=int(time.time()), nanosec=int((time.time() % 1) * 1e9))
    arrow.ns = "label_arrow"  # Namespace berbeda agar ID tidak bentrok dengan CUBE
    arrow.id = 1
    arrow.type = Marker.ARROW
    arrow.action = Marker.ADD
    arrow.pose.position.x = x
    arrow.pose.position.y = y
    arrow.pose.position.z = z
    arrow.pose.orientation.x = 0.0
    arrow.pose.orientation.y = 0.0
    arrow.pose.orientation.z = np.sin(rotation_y / 2.0)
    arrow.pose.orientation.w = np.cos(rotation_y / 2.0)

    # Ukuran panah: panjang sedikit melebihi setengah panjang box agar ujungnya terlihat keluar
    arrow.scale.x = (l / 2.0) + 0.8
    arrow.scale.y = 0.25
    arrow.scale.z = 0.25

    # Warna panah (kuning terang agar kontras dengan kotak merah/hijau)
    arrow.color.r = 1.0
    arrow.color.g = 1.0
    arrow.color.b = 0.0
    arrow.color.a = 0.9

    marker_array.markers.append(arrow)

    label_publisher.publish(marker_array)


rclpy.init()
node = Node("pcd_publisher")
label_publisher = node.create_publisher(MarkerArray, "label", 10)

# 4wheel 0.0 0 0.0 0.0 0.0 0.0 0.0 1.77 4.98 1.65 8.62 -8.83 -0.91 -2.09

class_label = "4wheel"
truncation = 0.0
occlusion = 0
alpha = 0.0
bbox_left = 0.0
bbox_top = 0.0
bbox_right = 0.0
bbox_bottom = 0.0
height = 1.8
width = 4.87
length = 2.05
rotation_y = 1.72188
x =  47.89796447753906 + 0*math.cos(rotation_y) + 0.5*math.sin(rotation_y)
y = -7.110923767089844 + 0*math.sin(rotation_y) + 0.5*math.cos(rotation_y)
z = -1.0

label = f"{class_label} {truncation:.2f} {occlusion} {alpha:.2f} {bbox_left:.2f} {bbox_top:.2f} {bbox_right:.2f} {bbox_bottom:.2f} {height:.2f} {width:.2f} {length:.2f} {x:.2f} {y:.2f} {z:.2f} {rotation_y:.2f}"
print(label)
publish_labels(label)