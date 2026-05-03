import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu
import serial
import threading

class OCamSIMUNode(Node):
    def __init__(self):
        super().__init__('ocams_imu_node')
        self.publisher_ = self.create_publisher(Imu, '/imu/data_raw', 50)
        
        # IMU는 주로 ttyACM0 또는 ttyACM1로 잡힙니다.
        self.port = self.declare_parameter('port', '/dev/ttyACM0').value
        self.baudrate = self.declare_parameter('baudrate', 115200).value
        
        # Software PLL (타임스탬프 Jitter 감소용) 파라미터
        # 실제 IMU 하드웨어의 출력 주파수(예: 200Hz)에 맞춰 설정해주세요.
        self.imu_rate = self.declare_parameter('imu_rate', 200.0).value
        self.pll_alpha = self.declare_parameter('pll_alpha', 0.01).value # 오차 보정률 (낮을수록 Jitter에 강하지만, 너무 낮으면 Drift 발생)
        self.pll_time_ns = 0

        try:
            self.serial_port = serial.Serial(self.port, self.baudrate, timeout=1.0)
            # IMU에 쿼터니언(Quaternion) 모드로 데이터를 쏴달라고 명령 송신
            self.serial_port.write(b'@AMGQUA\r\n')
            self.get_logger().info(f'Successfully connected to IMU on {self.port}')
            
            # 메인 루프가 막히지 않도록 백그라운드 스레드에서 시리얼 데이터 수신
            self.receive_thread = threading.Thread(target=self.read_serial_data)
            self.receive_thread.daemon = True
            self.receive_thread.start()
            
        except Exception as e:
            self.get_logger().error(f'Failed to open IMU port {self.port}. 권한 문제일 수 있습니다: {e}')

    def read_serial_data(self):
        while rclpy.ok():
            try:
                if self.serial_port.in_waiting > 0:
                    line = self.serial_port.readline().decode('utf-8', errors='ignore').strip()
                    
                    # 데이터 포맷: $AMGQUA 로 시작
                    if line.startswith('$AMGQUA'):
                        self.publish_imu_data(line)
            except Exception as e:
                self.get_logger().error(f'Serial read error: {e}')

    def publish_imu_data(self, line):
        try:
            # 포맷: $AMGQUA, Accel(x,y,z), Mag(x,y,z), Gyro(x,y,z), Quat(x,y,z,w)
            parts = line.split(',')
            if len(parts) >= 14:
                msg = Imu()
                
                # --- Software PLL 적용 ---
                current_time_ns = self.get_clock().now().nanoseconds
                if self.pll_time_ns == 0:
                    self.pll_time_ns = current_time_ns
                else:
                    expected_dt_ns = int((1.0 / self.imu_rate) * 1e9)
                    self.pll_time_ns += expected_dt_ns
                    
                    error_ns = current_time_ns - self.pll_time_ns
                    
                    # 0.1초(100ms) 이상 오차가 나면 패킷 유실 등 큰 지연이 발생한 것이므로 현재 시간으로 강제 리셋
                    if abs(error_ns) > 100_000_000:
                        self.pll_time_ns = current_time_ns
                    else:
                        self.pll_time_ns += int(self.pll_alpha * error_ns)
                
                msg.header.stamp.sec = int(self.pll_time_ns // 1_000_000_000)
                msg.header.stamp.nanosec = int(self.pll_time_ns % 1_000_000_000)
                msg.header.frame_id = 'camera_imu_frame'
                
                # 가속도 변환 (100 LSB = 1 m/s^2)
                msg.linear_acceleration.x = float(parts[1]) / 100.0
                msg.linear_acceleration.y = float(parts[2]) / 100.0
                msg.linear_acceleration.z = float(parts[3]) / 100.0
                
                # 각속도 변환 (900 LSB = 1 rad/s)
                msg.angular_velocity.x = float(parts[7]) / 900.0
                msg.angular_velocity.y = float(parts[8]) / 900.0
                msg.angular_velocity.z = float(parts[9]) / 900.0
                
                # 자세(Quaternion) 변환 (16384 LSB = 1.0)
                msg.orientation.x = float(parts[10]) / 16384.0
                msg.orientation.y = float(parts[11]) / 16384.0
                msg.orientation.z = float(parts[12]) / 16384.0
                msg.orientation.w = float(parts[13]) / 16384.0
                
                self.publisher_.publish(msg)
        except Exception:
            pass

def main(args=None):
    rclpy.init(args=args)
    node = OCamSIMUNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()