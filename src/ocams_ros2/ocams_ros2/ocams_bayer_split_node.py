from rclpy.qos import qos_profile_sensor_data
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
import numpy as np
import cv2
import os
import yaml
from ament_index_python.packages import get_package_share_directory


class OCamSBayerSplitNode(Node):
    def __init__(self):
        super().__init__('ocams_bayer_split_node')

        self.bridge = CvBridge()

        self.left_pub = self.create_publisher(Image, 'left/image_raw', 10)
        self.left_rect_pub = self.create_publisher(Image, 'left/image_rect', 10)
        self.left_info_pub = self.create_publisher(CameraInfo, 'left/camera_info', 10)
        self.right_pub = self.create_publisher(Image, 'right/image_raw', 10)
        self.right_rect_pub = self.create_publisher(Image, 'right/image_rect', 10)
        self.right_info_pub = self.create_publisher(CameraInfo, 'right/camera_info', 10)

        self.left_info = self.load_camera_info('left.yaml')
        self.right_info = self.load_camera_info('right.yaml')
        self.left_rect_maps = None
        self.right_rect_maps = None
        self.rect_width = int(self.declare_parameter('rect_width', 1280).value)
        self.rect_height = int(self.declare_parameter('rect_height', 720).value)
        self.publish_raw_images = bool(self.declare_parameter('publish_raw_images', False).value)
        self.logged_input_format = False

        self.subscription = self.create_subscription(
            Image,
            'image_raw',
            self.image_callback,
            qos_profile_sensor_data,
        )

        self.get_logger().info('oCamS Bayer split node started')

    def load_camera_info(self, yaml_fname):
        package_share_directory = get_package_share_directory('ocams_ros2')
        yaml_path = os.path.join(package_share_directory, 'config', yaml_fname)

        info_msg = CameraInfo()
        try:
            with open(yaml_path, 'r') as f:
                calib_data = yaml.safe_load(f)

            info_msg.width = calib_data['image_width']
            info_msg.height = calib_data['image_height']
            info_msg.k = calib_data['camera_matrix']['data']
            info_msg.d = calib_data['distortion_coefficients']['data']
            info_msg.r = calib_data['rectification_matrix']['data']
            info_msg.p = calib_data['projection_matrix']['data']
            info_msg.distortion_model = calib_data['distortion_model']
        except Exception as e:
            self.get_logger().error(f'Failed to load {yaml_fname}: {e}')

        return info_msg

    def make_rect_maps(self, info_msg, output_size):
        width = int(info_msg.width)
        height = int(info_msg.height)
        k = np.array(info_msg.k, dtype=np.float64).reshape((3, 3))
        d = np.array(info_msg.d, dtype=np.float64)
        r = np.array(info_msg.r, dtype=np.float64).reshape((3, 3))
        p = np.array(info_msg.p, dtype=np.float64).reshape((3, 4))[:, :3].copy()

        out_width, out_height = output_size
        scale_x = out_width / width
        scale_y = out_height / height
        p[0, 0] *= scale_x
        p[0, 2] *= scale_x
        p[1, 1] *= scale_y
        p[1, 2] *= scale_y

        return cv2.initUndistortRectifyMap(
            k, d, r, p, output_size, cv2.CV_16SC2
        )

    def rectify_image(self, image, info_msg, maps):
        if maps is None:
            maps = self.make_rect_maps(info_msg, (self.rect_width, self.rect_height))
        rectified = cv2.remap(image, maps[0], maps[1], cv2.INTER_LINEAR)
        return rectified, maps

    def image_callback(self, msg):
        try:
            if not self.logged_input_format:
                self.get_logger().info(
                    f'Input image: encoding={msg.encoding}, '
                    f'{msg.width}x{msg.height}, step={msg.step}'
                )
                self.logged_input_format = True

            expected_size = msg.height * msg.width * 2
            if len(msg.data) != expected_size:
                self.get_logger().error(
                    f'Unexpected image buffer size: encoding={msg.encoding}, '
                    f'{msg.width}x{msg.height}, step={msg.step}, '
                    f'data={len(msg.data)}, expected={expected_size}. '
                    'This node expects oCamS YUYV/yuv422_yuy2 interleaved stereo input.',
                    throttle_duration_sec=1.0
                )
                return

            # 1. 원본 데이터 버퍼화 및 2채널 분리
            raw = np.frombuffer(msg.data, dtype=np.uint8)
            img_2ch = raw.reshape((msg.height, msg.width, 2))

            # Channel 0: Right, Channel 1: Left (oCamS 사양 반영)
            right_bayer = img_2ch[:, :, 0]
            left_bayer = img_2ch[:, :, 1]

            self.right_info.header.stamp = msg.header.stamp
            self.right_info.header.frame_id = 'camera_right_optical_frame'
            self.left_info.header.stamp = msg.header.stamp
            self.left_info.header.frame_id = 'camera_left_optical_frame'

            if self.publish_raw_images:
                # Raw visualization/calibration output. Disabled by default because it is CPU-heavy.
                right_bgr = cv2.cvtColor(right_bayer, cv2.COLOR_BayerGB2BGR)
                left_bgr = cv2.cvtColor(left_bayer, cv2.COLOR_BayerGB2BGR)

                right_msg = self.bridge.cv2_to_imgmsg(right_bgr, encoding='bgr8')
                left_msg = self.bridge.cv2_to_imgmsg(left_bgr, encoding='bgr8')
                right_msg.header = self.right_info.header
                left_msg.header = self.left_info.header

                self.right_pub.publish(right_msg)
                self.left_pub.publish(left_msg)

            self.right_info_pub.publish(self.right_info)
            self.left_info_pub.publish(self.left_info)

            right_gray = cv2.cvtColor(right_bayer, cv2.COLOR_BayerGB2GRAY)
            left_gray = cv2.cvtColor(left_bayer, cv2.COLOR_BayerGB2GRAY)

            right_rect, self.right_rect_maps = self.rectify_image(
                right_gray, self.right_info, self.right_rect_maps
            )
            left_rect, self.left_rect_maps = self.rectify_image(
                left_gray, self.left_info, self.left_rect_maps
            )

            right_rect_msg = self.bridge.cv2_to_imgmsg(right_rect, encoding='mono8')
            left_rect_msg = self.bridge.cv2_to_imgmsg(left_rect, encoding='mono8')
            right_rect_msg.header = self.right_info.header
            left_rect_msg.header = self.left_info.header

            self.right_rect_pub.publish(right_rect_msg)
            self.left_rect_pub.publish(left_rect_msg)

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
