import argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import PointCloud2, PointField
from visualization_msgs.msg import MarkerArray

from thirdparty.OpenPCDet.pcdet.config import cfg, cfg_from_yaml_file
from thirdparty.OpenPCDet.tools.demo import DemoDataset
from thirdparty.OpenPCDet.pcdet.models import build_network, load_data_to_gpu
from thirdparty.OpenPCDet.pcdet.utils import common_utils
from utils.lidar import _boxes7d_to_corners, publish_3d_bboxes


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

CLASS_NAMES = ['Vehicle', 'Pedestrian', 'Cyclist']

class PCDETRosNode(Node):
    def __init__(self):
        super().__init__('openpcdet_ros_node')
        self.args, self.cfg = self.parse_config()
        self.pcdnet_logger = common_utils.create_logger()
        self.pcdnet_logger.info('-----------------Quick Demo of OpenPCDet-------------------------')

        self.pointcloud_dtype = None
        self.curr_lidar = np.array([])

        self.label_pub = self.create_publisher(MarkerArray, self.args.label_topic, 10)
        self.pcl_sub = self.create_subscription(PointCloud2, self.args.pcl_topic, self.pcl_callback, 10)

        # Ini script buat realtime inference tapi tetap butuh config dataset karena dibutuhkan sama detector3d_template dari OpenPCDet
        self.demo_dataset = DemoDataset(
            dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, training=False,
            root_path=Path(self.args.data_path), ext=self.args.ext, logger=self.pcdnet_logger
        )

        self.model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=self.demo_dataset)
        self.model.load_params_from_file(filename=self.args.ckpt, logger=self.pcdnet_logger, to_cpu=True)
        self.model.cuda()
        self.model.eval()

    def parse_config(self):
        parser = argparse.ArgumentParser(description='arg parser')
        parser.add_argument('--cfg_file', type=str, default='/home/olel/Projects/TA/thirdparty/OpenPCDet/tools/cfgs/custom_models/second.yaml',
                            help='specify the config for demo')
        parser.add_argument('--ckpt', type=str, default='/home/olel/Projects/TA/thirdparty/OpenPCDet/output/home/olel/Projects/TA/thirdparty/OpenPCDet/tools/cfgs/custom_models/second/default/ckpt/checkpoint_epoch_80.pth', help='specify the pretrained model')
        parser.add_argument('--ext', type=str, default='.npy', help='specify the extension of your point cloud data file')
        parser.add_argument('--data_path', type=str, default='/home/olel/Projects/TA/thirdparty/OpenPCDet/tools/cfgs/dataset_configs/custom_dataset.yaml', help='unused, just for formalities of OpenPCDet')
        parser.add_argument('--pcl_topic', type=str, default='lidartengah/lidar_points', help='specify the pointcloud topic name to be subscribed')
        parser.add_argument('--label_topic', type=str, default='label', help='specify the label topic name to be published')

        args = parser.parse_args()

        cfg_from_yaml_file(args.cfg_file, cfg)

        return args, cfg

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

    def pcl_callback(self, msg):

        if self.pointcloud_dtype is None:
            self.pointcloud_dtype = self.build_pointcloud_dtype(msg)

        num_points = msg.width * msg.height
        points = np.frombuffer(msg.data, dtype=self.pointcloud_dtype, count=num_points)

        self.curr_lidar = np.column_stack(
            [points[name] for name in LIDAR_FIELD_NAMES]
        ).astype(np.float32, copy=False)

        data_dict = self.demo_dataset.prepare_data(data_dict={'points': self.curr_lidar, 'frame_id': 0})

        with torch.no_grad():
            data_dict = self.demo_dataset.collate_batch([data_dict])
            load_data_to_gpu(data_dict)
            pred_dicts, _ = self.model.forward(data_dict)


        boxes = pred_dicts[0]['pred_boxes'].cpu().numpy()    # (N, 7): [x, y, z, dx, dy, dz, yaw]
        scores = pred_dicts[0]['pred_scores'].cpu().numpy()  # (N,)
        labels = pred_dicts[0]['pred_labels'].cpu().numpy()  # (N,) 1-indexed

        keep = scores >= 0.35
        boxes, scores, labels = boxes[keep], scores[keep], labels[keep]


        corners = _boxes7d_to_corners(np.array(boxes)) if len(boxes) > 0 else np.empty((0, 8, 3))
        labels_str = []

        for box, score, label_id in zip(boxes, scores, labels):
            x, y, z, dx, dy, dz, yaw = box
            cls_name = CLASS_NAMES[label_id - 1]
            labels_str.append(cls_name)
            print(f"{cls_name} ({score:.2f}): pos=({x:.2f}, {y:.2f}, {z:.2f}), size=({dx:.2f}, {dy:.2f}, {dz:.2f}), yaw={yaw:.2f}")

        all_labels = SimpleNamespace(
            corners=corners,
            labels=labels,
            scores=scores
        )

        publish_3d_bboxes(self, self.label_pub, all_labels)

def main(args=None):
    rclpy.init(args=args)

    pcdet_ros_node = PCDETRosNode()

    rclpy.spin(pcdet_ros_node)

    pcdet_ros_node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()        