from rclpy.qos import qos_profile_sensor_data
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import numpy as np
import cv2


class OCamSBayerSplitNode(Node):
    def __init__(self):
        super().__init__('ocams_bayer_split_node')

        self.bridge = CvBridge()

        self.left_pub = self.create_publisher(Image, 'left/image_raw', 10)
        self.right_pub = self.create_publisher(Image, 'right/image_raw', 10)

        self.subscription = self.create_subscription(
            Image,
            'image_raw',
            self.image_callback,
            qos_profile_sensor_data
        )

        self.get_logger().info('oCamS Bayer split node started')

    def image_callback(self, msg):
        try:
            # 1. 원본 데이터 버퍼화 및 2채널 분리
            raw = np.frombuffer(msg.data, dtype=np.uint8)
            img_2ch = raw.reshape((msg.height, msg.width, 2))

            # Channel 0: Right, Channel 1: Left (oCamS 사양 반영)
            right_bayer = img_2ch[:, :, 0]
            left_bayer = img_2ch[:, :, 1]

            # 2. Demosaicing (Color Fix 핵심)
            right_bgr = cv2.cvtColor(right_bayer, cv2.COLOR_BayerGB2BGR)
            left_bgr = cv2.cvtColor(left_bayer, cv2.COLOR_BayerGB2BGR)

            # 3. ROS2 메시지 변환
            right_msg = self.bridge.cv2_to_imgmsg(right_bgr, encoding='bgr8')
            left_msg = self.bridge.cv2_to_imgmsg(left_bgr, encoding='bgr8')

            # 4. Header Synchronization
            right_msg.header = msg.header
            left_msg.header = msg.header

            self.right_pub.publish(right_msg)
            self.left_pub.publish(left_msg)

        except Exception as e:
            self.get_logger().error(f'Processing Error: {e}')


def main(args=None):
    rclpy.init(args=args)
    node = OCamSBayerSplitNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()