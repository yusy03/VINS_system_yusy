import csv
from pathlib import Path

import cv2
import rclpy
from builtin_interfaces.msg import Time as TimeMsg
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image


def read_camera_csv(path):
    rows = []
    with open(path, 'r', encoding='utf-8') as csv_file:
        reader = csv.reader(line for line in csv_file if not line.startswith('#'))
        for row in reader:
            if len(row) >= 2:
                rows.append((int(row[0]), row[1]))
    return rows


class EurocRawPublisher(Node):
    """Publish synchronized raw EuRoC stereo images for VINS-Fusion."""

    def __init__(self):
        super().__init__('euroc_raw_publisher')
        self.bridge = CvBridge()
        self.sequence_path = Path(
            self.declare_parameter('sequence_path', '').value
        ).expanduser().resolve()
        self.rate_hz = max(0.1, float(self.declare_parameter('rate_hz', 20.0).value))
        self.start_delay_sec = max(
            0.0,
            float(self.declare_parameter('start_delay_sec', 5.0).value),
        )
        self.start_index = max(0, int(self.declare_parameter('start_index', 0).value))
        self.end_index = int(self.declare_parameter('end_index', -1).value)
        self.left_topic = self.declare_parameter('left_topic', '/cam0/image_raw').value
        self.right_topic = self.declare_parameter('right_topic', '/cam1/image_raw').value

        self.cam0_dir = self.sequence_path / 'mav0' / 'cam0'
        self.cam1_dir = self.sequence_path / 'mav0' / 'cam1'
        if not self.cam0_dir.is_dir() or not self.cam1_dir.is_dir():
            raise RuntimeError(f'EuRoC mav0/cam0 and cam1 not found: {self.sequence_path}')

        cam0_rows = read_camera_csv(self.cam0_dir / 'data.csv')
        cam1_by_stamp = dict(read_camera_csv(self.cam1_dir / 'data.csv'))
        self.frames = [
            (stamp, left_name, cam1_by_stamp[stamp])
            for stamp, left_name in cam0_rows
            if stamp in cam1_by_stamp
        ]
        if self.end_index < 0 or self.end_index >= len(self.frames):
            self.end_index = len(self.frames) - 1

        self.left_pub = self.create_publisher(Image, self.left_topic, 10)
        self.right_pub = self.create_publisher(Image, self.right_topic, 10)
        self.index = self.start_index
        self.started = self.start_delay_sec <= 0.0
        self.finished = False
        if not self.started:
            self.start_timer = self.create_timer(self.start_delay_sec, self.start_callback)
        self.timer = self.create_timer(1.0 / self.rate_hz, self.timer_callback)
        self.get_logger().info(
            f'EuRoC raw publisher ready: {self.sequence_path}, '
            f'frames={self.start_index}..{self.end_index}, rate={self.rate_hz:.1f}Hz'
        )

    def start_callback(self):
        self.started = True
        self.start_timer.cancel()
        self.destroy_timer(self.start_timer)
        self.get_logger().info('EuRoC raw playback started.')

    @staticmethod
    def stamp_msg(timestamp_ns):
        return TimeMsg(
            sec=int(timestamp_ns // 1_000_000_000),
            nanosec=int(timestamp_ns % 1_000_000_000),
        )

    def timer_callback(self):
        if not self.started or self.finished:
            return
        if self.index > self.end_index:
            self.finished = True
            self.get_logger().info('EuRoC raw sequence finished.')
            return

        timestamp_ns, left_name, right_name = self.frames[self.index]
        left = cv2.imread(str(self.cam0_dir / 'data' / left_name), cv2.IMREAD_GRAYSCALE)
        right = cv2.imread(str(self.cam1_dir / 'data' / right_name), cv2.IMREAD_GRAYSCALE)
        if left is None or right is None:
            self.get_logger().warn(f'Skipping unreadable EuRoC frame {self.index}')
            self.index += 1
            return

        stamp = self.stamp_msg(timestamp_ns)
        left_msg = self.bridge.cv2_to_imgmsg(left, encoding='mono8')
        right_msg = self.bridge.cv2_to_imgmsg(right, encoding='mono8')
        left_msg.header.stamp = stamp
        right_msg.header.stamp = stamp
        left_msg.header.frame_id = 'cam0'
        right_msg.header.frame_id = 'cam1'
        self.left_pub.publish(left_msg)
        self.right_pub.publish(right_msg)
        self.index += 1


def main(args=None):
    rclpy.init(args=args)
    node = EurocRawPublisher()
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
