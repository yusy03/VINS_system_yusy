import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TransformStamped
from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster
from scipy.spatial.transform import Rotation as R_scipy

class OCamSStaticTFNode(Node):
    def __init__(self):
        super().__init__('ocams_static_tf_node')
        self.tf_static_broadcaster = StaticTransformBroadcaster(self)

        # 카메라 원점 대비 IMU의 이동 거리 (단위: m)
        self.declare_parameter('x', 0.0)
        self.declare_parameter('y', 0.0)
        self.declare_parameter('z', 0.0)
        
        # 카메라 원점 대비 IMU의 회전 각도 (단위: Radian)
        self.declare_parameter('roll', 0.0)
        self.declare_parameter('pitch', 0.0)
        self.declare_parameter('yaw', 0.0)

        self.make_transforms()

    def make_transforms(self):
        t = TransformStamped()

        t.header.stamp = self.get_clock().now().to_msg()
        # 부모 프레임 (기준점)
        t.header.frame_id = 'camera_frame'
        # 자식 프레임
        t.child_frame_id = 'camera_imu_frame'

        # 위치(Translation) 파라미터 적용
        t.transform.translation.x = self.get_parameter('x').get_parameter_value().double_value
        t.transform.translation.y = self.get_parameter('y').get_parameter_value().double_value
        t.transform.translation.z = self.get_parameter('z').get_parameter_value().double_value

        # 회전(Rotation) 파라미터 적용 (Euler to Quaternion)
        roll = self.get_parameter('roll').get_parameter_value().double_value
        pitch = self.get_parameter('pitch').get_parameter_value().double_value
        yaw = self.get_parameter('yaw').get_parameter_value().double_value

        # scipy 라이브러리를 사용하여 더 표준적이고 안정적인 방식으로 변환합니다.
        q = R_scipy.from_euler('xyz', [roll, pitch, yaw]).as_quat() # [x, y, z, w]
        t.transform.rotation.x = q[0]
        t.transform.rotation.y = q[1]
        t.transform.rotation.z = q[2]
        t.transform.rotation.w = q[3]

        # Static TF 발행 (한 번만 발행하면 ROS 네트워크 상에 지속적으로 유지됨)
        self.tf_static_broadcaster.sendTransform(t)
        self.get_logger().info('Broadcasted Static TF: [camera_frame] -> [camera_imu_frame]')

def main(args=None):
    rclpy.init(args=args)
    node = OCamSStaticTFNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()