import cv2 as cv
import numpy as np
import os
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from typing import Any, Optional

from utils.misc import build_ros_header as _build_ros_header

try:
    from builtin_interfaces.msg import Duration
    from rclpy.node import Node
    from rclpy.publisher import Publisher
    from sensor_msgs.msg import Image
    from std_msgs.msg import  Header
except ImportError:
    Duration = Any
    Node = Any
    Publisher = Any
    Image = Any
    Header = Any

DEFAULT_CAMERA_FRAME_ID: str = "map"
bridge = None

def publish_img(
    node: Node,
    publisher: Publisher,
    image: np.ndarray,
    frame_id: str = DEFAULT_CAMERA_FRAME_ID,     
    stamp: Optional[Any] = None,
    header: Optional[Header] = None,
):
    global bridge
    if bridge is None:
        bridge = CvBridge()
    
    msg = bridge.cv2_to_imgmsg(image, encoding="bgr8")

    msg.header = _build_ros_header(node, frame_id, stamp, header)

    publisher.publish(msg)