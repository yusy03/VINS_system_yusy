import math
from collections import deque

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from nav_msgs.msg import Path
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String


class TrajectoryMetricsNode(Node):
    """Compute online trajectory error metrics against the KITTI ground truth path."""

    def __init__(self):
        super().__init__('trajectory_metrics')
        self.bridge = CvBridge()

        self.gt_topic = self.declare_parameter(
            'topics.ground_truth_path',
            '/kitti/ground_truth_path',
        ).value
        self.deep_topic = self.declare_parameter(
            'topics.deep_path',
            '/camera/trajectory',
        ).value
        self.orb_topic = self.declare_parameter(
            'topics.orbslam3_path',
            '/orbslam3/trajectory',
        ).value
        self.baseline_topic = self.declare_parameter(
            'topics.baseline_path',
            self.orb_topic,
        ).value
        self.baseline_label = self.declare_parameter(
            'labels.baseline',
            'ORB-SLAM3',
        ).value
        self.show_baseline = bool(
            self.declare_parameter('metrics.show_baseline', True).value
        )
        self.status_topic = self.declare_parameter(
            'topics.status',
            '/vo_compare/trajectory_metrics',
        ).value
        self.dashboard_topic = self.declare_parameter(
            'topics.dashboard',
            '/vo_compare/trajectory_metrics_dashboard',
        ).value
        self.max_time_diff_sec = float(
            self.declare_parameter('metrics.max_time_diff_sec', 0.2).value
        )
        self.min_pairs = int(self.declare_parameter('metrics.min_pairs', 3).value)
        self.align_mode = str(
            self.declare_parameter('metrics.align_mode', 'se2').value
        ).strip().lower()

        self.gt_path = None
        self.deep_path = None
        self.baseline_path = None
        self.history = {
            'deep_ate_rmse': deque(maxlen=160),
            'baseline_ate_rmse': deque(maxlen=160),
        }

        self.create_subscription(Path, self.gt_topic, self.gt_callback, 10)
        self.create_subscription(Path, self.deep_topic, self.deep_callback, 10)
        if self.show_baseline:
            self.create_subscription(Path, self.baseline_topic, self.baseline_callback, 10)
        self.status_pub = self.create_publisher(String, self.status_topic, 10)
        self.dashboard_pub = self.create_publisher(Image, self.dashboard_topic, 1)
        self.timer = self.create_timer(1.0, self.publish_metrics)

        self.get_logger().info(
            'Trajectory metrics ready: '
            f'gt={self.gt_topic}, deep={self.deep_topic}, '
            f'baseline={self.baseline_topic if self.show_baseline else "disabled"}'
        )

    def gt_callback(self, msg):
        self.gt_path = msg

    def deep_callback(self, msg):
        self.deep_path = msg

    def baseline_callback(self, msg):
        self.baseline_path = msg

    def path_to_samples(self, path_msg):
        if path_msg is None:
            return []
        samples = []
        for pose_stamped in path_msg.poses:
            stamp = pose_stamped.header.stamp
            t = float(stamp.sec) + float(stamp.nanosec) * 1.0e-9
            p = pose_stamped.pose.position
            samples.append((t, np.array([p.x, p.y, p.z], dtype=np.float64)))
        return samples

    def pair_by_time(self, gt_samples, est_samples):
        if not gt_samples or not est_samples:
            return []
        gt_times = np.array([sample[0] for sample in gt_samples], dtype=np.float64)
        pairs = []
        for est_time, est_pos in est_samples:
            nearest = int(np.argmin(np.abs(gt_times - est_time)))
            dt = abs(float(gt_times[nearest]) - float(est_time))
            if dt <= self.max_time_diff_sec:
                pairs.append((gt_samples[nearest][1], est_pos))
        return pairs

    def align_positions(self, gt_positions, est_positions):
        if self.align_mode in ('none', 'raw'):
            return gt_positions, est_positions
        if self.align_mode in ('origin', 'translation'):
            return gt_positions - gt_positions[0], est_positions - est_positions[0]

        # Rigid SE(2) alignment on the ground plane. This matches the usual
        # trajectory-comparison intent without hiding stereo scale drift.
        if self.align_mode in ('se2', 'rigid2d'):
            gt_xy = gt_positions[:, :2]
            est_xy = est_positions[:, :2]
            gt_center = np.mean(gt_xy, axis=0)
            est_center = np.mean(est_xy, axis=0)
            gt_zero = gt_xy - gt_center
            est_zero = est_xy - est_center
            h = est_zero.T @ gt_zero
            u, _, vt = np.linalg.svd(h)
            rot = vt.T @ u.T
            if np.linalg.det(rot) < 0.0:
                vt[-1, :] *= -1.0
                rot = vt.T @ u.T
            aligned = est_positions.copy()
            aligned[:, :2] = (rot @ est_zero.T).T + gt_center
            aligned[:, 2] += float(np.mean(gt_positions[:, 2] - aligned[:, 2]))
            return gt_positions, aligned

        return gt_positions - gt_positions[0], est_positions - est_positions[0]

    def ate_summary(self, est_path):
        gt_samples = self.path_to_samples(self.gt_path)
        est_samples = self.path_to_samples(est_path)
        pairs = self.pair_by_time(gt_samples, est_samples)
        if len(pairs) < self.min_pairs:
            return {
                'pairs': len(pairs),
                'samples': len(est_samples),
                'rmse': math.nan,
                'mean': math.nan,
                'max': math.nan,
                'last': math.nan,
            }

        gt_positions = np.array([pair[0] for pair in pairs], dtype=np.float64)
        est_positions = np.array([pair[1] for pair in pairs], dtype=np.float64)
        gt_aligned, est_aligned = self.align_positions(gt_positions, est_positions)
        errors = np.linalg.norm(est_aligned - gt_aligned, axis=1)
        errors = np.array(errors, dtype=np.float64)
        return {
            'pairs': len(pairs),
            'samples': len(est_samples),
            'rmse': float(np.sqrt(np.mean(errors ** 2))),
            'mean': float(np.mean(errors)),
            'max': float(np.max(errors)),
            'last': float(errors[-1]),
        }

    def metric_text(self, name, summary):
        rmse = summary['rmse']
        rmse_text = 'nan' if math.isnan(rmse) else f'{rmse:.3f}m'
        return (
            f'{name}: samples={summary["samples"]}, pairs={summary["pairs"]}, '
            f'ATE_RMSE={rmse_text}'
        )

    def draw_graph(self, image, title, values, rect, color):
        x, y, w, h = rect
        cv2.rectangle(image, (x, y), (x + w, y + h), (70, 70, 70), 1)
        cv2.putText(
            image, title, (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX,
            0.52, (220, 220, 220), 1, cv2.LINE_AA,
        )
        finite_values = [v for v in values if math.isfinite(v)]
        if len(finite_values) < 2:
            return
        max_value = max(max(finite_values), 0.25)
        step = w / max(1, len(finite_values) - 1)
        points = []
        for index, value in enumerate(finite_values):
            px = int(x + index * step)
            py = int(y + h - (value / max_value) * h)
            points.append((px, py))
        cv2.polylines(image, [np.array(points, dtype=np.int32)], False, color, 2, cv2.LINE_AA)

    def publish_dashboard(self, deep_summary, baseline_summary=None):
        if self.dashboard_pub.get_subscription_count() == 0:
            return

        image = np.full((420, 860, 3), (28, 28, 28), dtype=np.uint8)
        cv2.putText(
            image, 'Trajectory Metrics',
            (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
            (245, 245, 245), 2, cv2.LINE_AA,
        )
        rows = [
            ('GT samples', len(self.path_to_samples(self.gt_path)), (255, 210, 80)),
            ('Deep samples', deep_summary['samples'], (80, 220, 120)),
            ('Deep pairs', deep_summary['pairs'], (80, 220, 120)),
            ('Deep ATE RMSE', deep_summary['rmse'], (80, 220, 120)),
            ('Align mode', self.align_mode, (210, 210, 210)),
            ('Max time diff', self.max_time_diff_sec, (210, 210, 210)),
        ]
        if self.show_baseline and baseline_summary is not None:
            rows[4:4] = [
                (f'{self.baseline_label} samples', baseline_summary['samples'], (90, 190, 255)),
                (f'{self.baseline_label} pairs', baseline_summary['pairs'], (90, 190, 255)),
                (f'{self.baseline_label} ATE RMSE', baseline_summary['rmse'], (90, 190, 255)),
            ]
        for idx, (label, value, color) in enumerate(rows):
            y = 86 + idx * 32
            text = 'nan' if isinstance(value, float) and math.isnan(value) else (
                f'{value:.3f}m' if 'RMSE' in label and isinstance(value, float) else str(value)
            )
            cv2.putText(image, f'{label}:', (28, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (175, 175, 175), 1, cv2.LINE_AA)
            cv2.putText(image, text, (230, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 1, cv2.LINE_AA)

        self.draw_graph(
            image, 'Deep ATE RMSE history',
            self.history['deep_ate_rmse'], (360, 90, 440, 120), (80, 220, 120),
        )
        if self.show_baseline:
            self.draw_graph(
                image, f'{self.baseline_label} ATE RMSE history',
                self.history['baseline_ate_rmse'], (360, 260, 440, 120), (90, 190, 255),
            )

        msg = self.bridge.cv2_to_imgmsg(image, encoding='bgr8')
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'world'
        self.dashboard_pub.publish(msg)

    def publish_metrics(self):
        deep_summary = self.ate_summary(self.deep_path)
        baseline_summary = self.ate_summary(self.baseline_path) if self.show_baseline else None
        self.history['deep_ate_rmse'].append(deep_summary['rmse'])
        if self.show_baseline:
            self.history['baseline_ate_rmse'].append(baseline_summary['rmse'])

        msg = String()
        msg.data = self.metric_text('deep', deep_summary)
        if self.show_baseline:
            msg.data += ' | ' + self.metric_text(self.baseline_label, baseline_summary)
        self.status_pub.publish(msg)
        self.publish_dashboard(deep_summary, baseline_summary)


def main(args=None):
    rclpy.init(args=args)
    node = TrajectoryMetricsNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Keyboard interrupt, shutting down trajectory metrics.')
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
