import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
from rclpy.qos import qos_profile_sensor_data
import numpy as np
import cv2
import os
from ament_index_python.packages import get_package_share_directory

class OCamSBayerSplitNode(Node):
    def __init__(self):
        super().__init__('ocams_bayer_split_node')

        self.bridge = CvBridge()

        # 1. 퍼블리셔 설정 (Image + CameraInfo)
        self.left_pub = self.create_publisher(Image, 'left/image_raw', 10)
        self.left_info_pub = self.create_publisher(CameraInfo, 'left/camera_info', 10)
        self.right_pub = self.create_publisher(Image, 'right/image_raw', 10)
        self.right_info_pub = self.create_publisher(CameraInfo, 'right/camera_info', 10)

        # 2. 캘리브레이션 데이터 로드 함수 호출
        self.left_info = self.load_camera_info('left.yaml')
        self.right_info = self.load_camera_info('right.yaml')

        self.subscription = self.create_subscription(
            Image,
            'image_raw',
            self.image_callback,
            qos_profile_sensor_data
        )

        self.get_logger().info('oCamS Bayer split node with Calibration started')

    def load_camera_info(self, yaml_fname):
        """YAML 파일에서 CameraInfo 메시지를 생성하는 유틸리티"""
        import yaml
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

    def image_callback(self, msg):
        try:
            # 1. 원본 데이터 버퍼화 및 분리
            raw = np.frombuffer(msg.data, dtype=np.uint8)
            img_2ch = raw.reshape((msg.height, msg.width, 2))

            right_bayer = img_2ch[:, :, 0]
            left_bayer = img_2ch[:, :, 1]

            # 2. Demosaicing (Color Fix)
            right_bgr = cv2.cvtColor(right_bayer, cv2.COLOR_BayerGB2BGR)
            left_bgr = cv2.cvtColor(left_bayer, cv2.COLOR_BayerGB2BGR)

            # 3. ROS2 Image 메시지 생성
            right_img_msg = self.bridge.cv2_to_imgmsg(right_bgr, encoding='bgr8')
            left_img_msg = self.bridge.cv2_to_imgmsg(left_bgr, encoding='bgr8')

            # 4. Header 동기화 (Time Stamp 및 Frame ID)
            curr_time = msg.header.stamp
            right_img_msg.header.stamp = curr_time
            left_img_msg.header.stamp = curr_time
            right_img_msg.header.frame_id = "camera_right_optical_frame"
            left_img_msg.header.frame_id = "camera_left_optical_frame"

            # 5. CameraInfo 메시지 동기화 및 발행
            self.right_info.header = right_img_msg.header
            self.left_info.header = left_img_msg.header

            self.right_pub.publish(right_img_msg)
            self.right_info_pub.publish(self.right_info)
            self.left_pub.publish(left_img_msg)
            self.left_info_pub.publish(self.left_info)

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
