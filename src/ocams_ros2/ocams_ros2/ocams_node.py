import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge


class OCamSNode(Node):

    def __init__(self):
        super().__init__('ocams_ros2_node')

        self.bridge = CvBridge()

        self.left_pub = self.create_publisher(Image, 'left/image_raw', 10)
        self.right_pub = self.create_publisher(Image, 'right/image_raw', 10)

        self.subscription = self.create_subscription(
            Image,
            'image_raw',
            self.callback,
            10
        )

        self.get_logger().info('OCamS ROS2 node started')

    def callback(self, msg):

        img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='rgb8')

        h, w, c = img.shape
        half = w // 2

        left = img[:, :half]
        right = img[:, half:]

        left_msg = self.bridge.cv2_to_imgmsg(left, encoding='rgb8')
        right_msg = self.bridge.cv2_to_imgmsg(right, encoding='rgb8')

        left_msg.header = msg.header
        right_msg.header = msg.header

        self.left_pub.publish(left_msg)
        self.right_pub.publish(right_msg)


def main(args=None):

    rclpy.init(args=args)

    node = OCamSNode()

    rclpy.spin(node)

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
