import cv2
import numpy as np
import rclpy
import torch
from cv_bridge import CvBridge
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy._rclpy_pybind11 import RCLError
from sensor_msgs.msg import Image

from superpoint_slam.models.superpoint import SuperPoint


class SuperPointKeypointOverlayNode(Node):
    """Draw SuperPoint keypoints on an incoming mono image stream."""

    def __init__(self):
        super().__init__('superpoint_keypoint_overlay')
        self.bridge = CvBridge()
        self.input_topic = self.declare_parameter(
            'input_topic', '/left/image_rect'
        ).value
        self.right_input_topic = self.declare_parameter(
            'right_input_topic', ''
        ).value
        self.output_topic = self.declare_parameter(
            'output_topic', '/vo_compare/deep/keypoints'
        ).value
        self.max_keypoints = int(self.declare_parameter('max_keypoints', 384).value)
        self.keypoint_threshold = float(
            self.declare_parameter('keypoint_threshold', 0.005).value
        )
        self.publish_every_n = max(
            1, int(self.declare_parameter('publish_every_n', 2).value)
        )
        self.point_radius = max(1, int(self.declare_parameter('point_radius', 2).value))
        self.frame_index = 0

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = SuperPoint({
            'nms_radius': 4,
            'keypoint_threshold': self.keypoint_threshold,
            'max_keypoints': self.max_keypoints,
        }).to(self.device).eval()

        self.publisher = self.create_publisher(Image, self.output_topic, 5)
        self.latest_right_msg = None
        self.subscription = self.create_subscription(
            Image, self.input_topic, self.image_callback, 5
        )
        self.right_subscription = None
        if self.right_input_topic:
            self.right_subscription = self.create_subscription(
                Image, self.right_input_topic, self.right_image_callback, 5
            )
        self.get_logger().info(
            f'SuperPoint keypoint overlay: input={self.input_topic}, '
            f'right_input={self.right_input_topic or "disabled"}, '
            f'output={self.output_topic}, device={self.device}, '
            f'max_keypoints={self.max_keypoints}'
        )

    def right_image_callback(self, msg):
        self.latest_right_msg = msg

    def image_callback(self, msg):
        self.frame_index += 1
        if self.frame_index % self.publish_every_n:
            return

        try:
            left_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='mono8')
        except Exception as exc:
            self.get_logger().warn(f'Failed to convert left image: {exc}')
            return

        overlays = [self.make_overlay(left_image, 'Left SuperPoint')]
        if self.right_input_topic and self.latest_right_msg is not None:
            try:
                right_image = self.bridge.imgmsg_to_cv2(
                    self.latest_right_msg, desired_encoding='mono8'
                )
                overlays.append(self.make_overlay(right_image, 'Right SuperPoint'))
            except Exception as exc:
                self.get_logger().warn(f'Failed to convert right image: {exc}')

        overlay = self.stack_overlays(overlays)
        out = self.bridge.cv2_to_imgmsg(overlay, encoding='bgr8')
        out.header = msg.header
        try:
            self.publisher.publish(out)
        except RCLError:
            return

    def make_overlay(self, image, label):
        tensor = (
            torch.from_numpy(image.astype(np.float32) / 255.0)
            .to(self.device)
            .view(1, 1, image.shape[0], image.shape[1])
        )
        with torch.no_grad():
            prediction = self.model({'image': tensor})
        keypoints = prediction['keypoints'][0].detach().cpu().numpy()

        overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        for x, y in keypoints:
            cv2.circle(
                overlay,
                (int(round(x)), int(round(y))),
                self.point_radius,
                (60, 255, 120),
                -1,
                lineType=cv2.LINE_AA,
            )
        cv2.putText(
            overlay,
            f'{label}: {len(keypoints)}',
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return overlay

    def stack_overlays(self, overlays):
        if len(overlays) == 1:
            return overlays[0]
        height = min(image.shape[0] for image in overlays)
        resized = []
        for image in overlays:
            if image.shape[0] != height:
                width = int(round(image.shape[1] * height / image.shape[0]))
                image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
            resized.append(image)
        separator = np.full((height, 8, 3), 32, dtype=np.uint8)
        return np.hstack([resized[0], separator, resized[1]])


def main(args=None):
    rclpy.init(args=args)
    node = SuperPointKeypointOverlayNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
