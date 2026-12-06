from std_msgs.msg import Header
from rclpy.node import Node
from typing import Any, Optional

def build_ros_header(
    node: Optional[Node],
    frame_id: str,
    stamp: Optional[Any] = None,
    header: Optional[Header] = None,
) -> Header:
    """
    Build or normalize a `std_msgs.msg.Header` from a node clock, `frame_id`, and optional `stamp`.

    Parameters:
        node (Optional[rclpy.node.Node]): Active ROS2 node for clock timestamp lookup when needed.
        frame_id (str): Default TF frame ID when `header` is `None` or has empty `frame_id`.
        stamp (Optional[builtin_interfaces.msg.Time]): Optional timestamp override.
        header (Optional[std_msgs.msg.Header]): Optional pre-constructed header.

    Output:
        std_msgs.msg.Header: Populated ROS2 header.
    """
    if header is not None:
        message_header = header
        if not message_header.frame_id:
            message_header.frame_id = frame_id
        if stamp is not None:
            message_header.stamp = stamp
        return message_header

    message_header = Header()
    message_header.frame_id = frame_id
    if stamp is not None:
        message_header.stamp = stamp
    elif node is not None:
        message_header.stamp = node.get_clock().now().to_msg()
    return message_header
