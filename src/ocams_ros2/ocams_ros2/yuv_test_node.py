import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2


class YuvTestNode(Node):
    def __init__(self):
        super().__init__('yuv_test_node')
        self.bridge = CvBridge()

        self.sub = self.create_subscription(
            Image,
            'image_raw',
            self.callback,
            10
        )

        self.pub_yuy2 = self.create_publisher(Image, 'test/yuy2', 10)
        self.pub_uyvy = self.create_publisher(Image, 'test/uyvy', 10)
        self.pub_yvyu = self.create_publisher(Image, 'test/yvyu', 10)

        self.get_logger().info('yuv_test_node started')

    def callback(self, msg):
        try:
            raw = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
            self.get_logger().info(
                f'encoding={msg.encoding}, shape={raw.shape}',
                once=True
            )

            rgb_yuy2 = cv2.cvtColor(raw, cv2.COLOR_YUV2RGB_YUY2)
            rgb_uyvy = cv2.cvtColor(raw, cv2.COLOR_YUV2RGB_UYVY)
            rgb_yvyu = cv2.cvtColor(raw, cv2.COLOR_YUV2RGB_YVYU)

            m1 = self.bridge.cv2_to_imgmsg(rgb_yuy2, encoding='rgb8')
            m2 = self.bridge.cv2_to_imgmsg(rgb_uyvy, encoding='rgb8')
            m3 = self.bridge.cv2_to_imgmsg(rgb_yvyu, encoding='rgb8')

            m1.header = msg.header
            m2.header = msg.header
            m3.header = msg.header

            self.pub_yuy2.publish(m1)
            self.pub_uyvy.publish(m2)
            self.pub_yvyu.publish(m3)

        except Exception as e:
            self.get_logger().error(f'Processing Error: {e}')


def main(args=None):
    rclpy.init(args=args)
    node = YuvTestNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
