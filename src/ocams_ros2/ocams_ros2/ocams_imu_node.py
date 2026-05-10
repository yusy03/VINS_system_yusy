import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Imu
import serial
import threading
import sys
import time

class OCamSIMUNode(Node):
    def __init__(self):
        super().__init__('ocams_imu_node')
        self.publisher_ = self.create_publisher(Imu, '/imu/data_raw', 50)
        
        # IMU는 주로 ttyACM0 또는 ttyACM1로 잡힙니다.
        self.port = self.declare_parameter('port', '/dev/ttyACM0').value
        self.baudrate = self.declare_parameter('baudrate', 115200).value
        
        # Software PLL (타임스탬프 Jitter 감소용) 파라미터
        # 실제 IMU 하드웨어의 출력 주파수에 맞춰 설정해주세요.
        # 2026-05-09 Allan bag 기준 /imu/data_raw는 약 100Hz로 측정되었습니다.
        self.imu_rate = self.declare_parameter('imu_rate', 100.0).value
        self.pll_alpha = self.declare_parameter('pll_alpha', 0.01).value # 오차 보정률 (낮을수록 Jitter에 강하지만, 너무 낮으면 Drift 발생)
        self.pll_time_ns = 0

        # IMU 센서 데이터 변환을 위한 스케일 팩터 (oCamS-1MGN-U 매뉴얼 기준)
        self.accel_scale = self.declare_parameter('accel_scale', 100.0).value # 100 LSB = 1 m/s^2
        self.gyro_scale = self.declare_parameter('gyro_scale', 900.0).value   # 900 LSB = 1 rad/s
        self.quat_scale = self.declare_parameter('quat_scale', 16384.0).value # 16384 LSB = 1.0
        self.rx_buffer = ''
        self.max_buffer_chars = 8192
        self.running = True

        try:
            self.serial_port = self.open_serial_port()
            self.get_logger().info(f'IMU 포트 {self.port}에 연결 시도 중...')
            
            # 시리얼 포트가 안정화될 시간을 줍니다.
            time.sleep(2.0)
            
            # 이전 데이터가 남아있을 수 있으므로 버퍼를 비웁니다.
            self.serial_port.reset_input_buffer()
            self.serial_port.reset_output_buffer()
            
            # 메인 루프가 막히지 않도록 백그라운드 스레드에서 시리얼 데이터 수신
            self.receive_thread = threading.Thread(target=self.read_serial_data)
            self.receive_thread.daemon = True
            self.receive_thread.start()
            
        except Exception as e:
            self.get_logger().fatal(f'IMU 포트 {self.port} 열기 실패: {e}')
            sys.exit(1)

    def open_serial_port(self):
        try:
            return serial.Serial(
                self.port,
                self.baudrate,
                timeout=0.1,
                exclusive=True,
            )
        except TypeError:
            # Older pyserial versions may not support exclusive=True.
            return serial.Serial(self.port, self.baudrate, timeout=0.1)

    def destroy_node(self):
        self.running = False
        if hasattr(self, 'serial_port') and hasattr(self.serial_port, 'cancel_read'):
            try:
                self.serial_port.cancel_read()
            except Exception:
                pass
        if hasattr(self, 'receive_thread') and self.receive_thread.is_alive():
            self.receive_thread.join(timeout=1.0)
        if hasattr(self, 'serial_port') and self.serial_port.is_open:
            self.serial_port.close()
            if rclpy.ok():
                self.get_logger().info('IMU 시리얼 포트를 안전하게 닫았습니다.')
        super().destroy_node()

    def read_serial_data(self):
        # 스레드가 시작되면 먼저 데이터 요청 명령을 보냅니다.
        self.get_logger().info('IMU에 데이터 스트리밍 시작 요청...')
        self.serial_port.write(b'@AMGQUA\r\n')
        # IMU가 명령을 처리하고 응답을 시작할 시간을 줍니다.
        time.sleep(0.5)

        last_valid_time = time.time() # 마지막으로 정상 데이터를 받은 시간 기록

        while rclpy.ok() and self.running:
            try:
                chunk = self.serial_port.read(4096).decode('utf-8', errors='ignore')
                if not self.running:
                    break

                if chunk:
                    for packet in self.extract_imu_packets(chunk):
                        if self.publish_imu_data(packet):
                            last_valid_time = time.time() # 정상 데이터를 받으면 타이머 초기화
                elif time.time() - last_valid_time > 2.0:
                    # 2초 동안 정상 데이터가 아예 안 들어오면 그때만 진짜 고장으로 판단하고 재요청합니다.
                    self.get_logger().warn('2초간 IMU 정상 데이터 없음. 스트리밍 재요청...', throttle_duration_sec=2.0)
                    self.serial_port.write(b'@AMGQUA\r\n')
                    last_valid_time = time.time()

            except serial.SerialException as e:
                if not self.running:
                    break
                self.get_logger().error(f'Serial read error: {e}')
                self.get_logger().info('시리얼 포트 재연결 시도...')
                try:
                    if self.serial_port.is_open:
                        self.serial_port.close()
                    time.sleep(1.0)
                    self.serial_port = self.open_serial_port()
                    time.sleep(2.0)
                    self.serial_port.reset_input_buffer()
                    self.serial_port.reset_output_buffer()
                    self.rx_buffer = ''
                    self.serial_port.write(b'@AMGQUA\r\n')
                    self.get_logger().info('시리얼 포트 재연결 및 데이터 요청 성공.')
                    last_valid_time = time.time()
                except Exception as reopen_e:
                    self.get_logger().error(f'포트 재연결 실패: {reopen_e}')
                    time.sleep(2.0) # 재연결 실패 시 잠시 대기 후 루프 계속

    def extract_imu_packets(self, chunk):
        marker = '$AMGQUA'
        self.rx_buffer += chunk

        first_marker = self.rx_buffer.find(marker)
        if first_marker < 0:
            self.rx_buffer = self.rx_buffer[-len(marker):]
            return []
        if first_marker > 0:
            self.rx_buffer = self.rx_buffer[first_marker:]

        packets = []
        while True:
            next_marker = self.rx_buffer.find(marker, len(marker))
            newline = self.rx_buffer.find('\n', len(marker))

            end_idx = -1
            if newline >= 0 and (next_marker < 0 or newline < next_marker):
                end_idx = newline + 1
            elif next_marker >= 0:
                end_idx = next_marker

            if end_idx < 0:
                if len(self.rx_buffer) > self.max_buffer_chars:
                    self.get_logger().warn('IMU RX buffer overflow. Dropping buffered partial data.', throttle_duration_sec=2.0)
                    self.rx_buffer = ''
                break

            packet = self.rx_buffer[:end_idx].strip()
            self.rx_buffer = self.rx_buffer[end_idx:]
            if packet.startswith(marker):
                packets.append(packet)

            if self.rx_buffer and not self.rx_buffer.startswith(marker):
                first_marker = self.rx_buffer.find(marker)
                self.rx_buffer = self.rx_buffer[first_marker:] if first_marker >= 0 else ''

        return packets

    def publish_imu_data(self, line):
        try:
            # 실제 들어오는 포맷:
            # 0:$AMGQUA, 1:Timestamp, 2:AccX, 3:AccY, 4:AccZ, 5:MagX, 6:MagY, 7:MagZ, 8:GyroX, 9:GyroY, 10:GyroZ, 11:QuatX, 12:QuatY, 13:QuatZ, 14:QuatW
            parts = line.split(',')
            
            # Timestamp가 포함되어 데이터가 총 15개입니다.
            if len(parts) != 15:
                self.get_logger().warn(
                    f"IMU packet field count mismatch: expected 15, got {len(parts)}. packet='{line}'",
                    throttle_duration_sec=1.0
                )
                return False

            if len(parts) == 15:
                msg = Imu()
                
                # --- Software PLL 적용 ---
                current_time_ns = self.get_clock().now().nanoseconds
                if self.pll_time_ns == 0:
                    self.pll_time_ns = current_time_ns
                else:
                    expected_dt_ns = int((1.0 / self.imu_rate) * 1e9)
                    self.pll_time_ns += expected_dt_ns
                    error_ns = current_time_ns - self.pll_time_ns
                    if abs(error_ns) > 100_000_000:
                        self.pll_time_ns = current_time_ns
                    else:
                        self.pll_time_ns += int(self.pll_alpha * error_ns)
                
                msg.header.stamp.sec = int(self.pll_time_ns // 1_000_000_000)
                msg.header.stamp.nanosec = int(self.pll_time_ns % 1_000_000_000)
                msg.header.frame_id = 'camera_imu_frame'
                
                # 순서가 하나씩 밀린 것을 바로잡았습니다 (인덱스 2부터 시작)
                msg.linear_acceleration.x = float(parts[2]) / self.accel_scale
                msg.linear_acceleration.y = float(parts[3]) / self.accel_scale
                msg.linear_acceleration.z = float(parts[4]) / self.accel_scale
                
                msg.angular_velocity.x = float(parts[8]) / self.gyro_scale
                msg.angular_velocity.y = float(parts[9]) / self.gyro_scale
                msg.angular_velocity.z = float(parts[10]) / self.gyro_scale
                
                msg.orientation.x = float(parts[11]) / self.quat_scale
                msg.orientation.y = float(parts[12]) / self.quat_scale
                msg.orientation.z = float(parts[13]) / self.quat_scale
                msg.orientation.w = float(parts[14]) / self.quat_scale
                
                # /imu/data_raw에서는 VIO가 자체 적분을 하도록 orientation은 사용하지 않습니다.
                # angular_velocity/linear_acceleration covariance는 0으로 두면 "unknown"으로 해석됩니다.
                msg.orientation_covariance[0] = -1.0
                
                self.publisher_.publish(msg)
                return True

        except (ValueError, IndexError) as e:
            self.get_logger().error(f"IMU 데이터 파싱 오류: '{line}'. 에러: {e}", throttle_duration_sec=1.0)
        except Exception as e:
            self.get_logger().error(f"IMU 데이터 처리 중 예기치 않은 오류 발생: {e}", throttle_duration_sec=1.0)
        return False

def main(args=None):
    rclpy.init(args=args)
    node = OCamSIMUNode()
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
