#!/usr/bin/env python3
"""Compare la variation de yaw : odometrie des roues, EKF et gyroscope integre.

Usage (ROS sourcé, simulation et EKF en marche) :
    python3 yaw_check.py

Affiche toutes les 5 s les variations depuis le premier message reçu.
  - robot immobile : les trois valeurs doivent rester proches de 0
  - rotation sur place : elles doivent évoluer ensemble, avec le même signe
"""
import math

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Imu


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class Tracker:
    """Cumule les variations de yaw en gérant le passage de -180 a +180 degres."""

    def __init__(self):
        self.last = None
        self.total = 0.0

    def update(self, yaw):
        if self.last is not None:
            d = yaw - self.last
            self.total += math.atan2(math.sin(d), math.cos(d))
        self.last = yaw


class YawCheck(Node):
    def __init__(self):
        super().__init__('yaw_check')
        self.wheel = Tracker()
        self.ekf = Tracker()
        self.gyro_int = 0.0
        self.gyro_last_t = None
        self.gyro_sum = 0.0
        self.gyro_n = 0
        self.elapsed = 0

        self.create_subscription(Odometry, '/wheel/odom',
                                 lambda m: self.wheel.update(yaw_of(m.pose.pose.orientation)), 20)
        self.create_subscription(Odometry, '/odometry/filtered',
                                 lambda m: self.ekf.update(yaw_of(m.pose.pose.orientation)), 20)
        self.create_subscription(Imu, '/imu/data', self._on_imu, 50)
        self.create_timer(5.0, self._report)

    def _on_imu(self, msg):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        gz = msg.angular_velocity.z
        if self.gyro_last_t is not None:
            dt = t - self.gyro_last_t
            if 0.0 < dt < 1.0:
                self.gyro_int += gz * dt
        self.gyro_last_t = t
        self.gyro_sum += gz
        self.gyro_n += 1

    def _report(self):
        self.elapsed += 5
        mean = self.gyro_sum / self.gyro_n if self.gyro_n else float('nan')
        self.gyro_sum = 0.0
        self.gyro_n = 0
        self.get_logger().info(
            f't={self.elapsed:4d} s | d_yaw roues = {math.degrees(self.wheel.total):+8.2f} deg'
            f' | d_yaw EKF = {math.degrees(self.ekf.total):+8.2f} deg'
            f' | gyro integre = {math.degrees(self.gyro_int):+8.2f} deg'
            f' | gyro z moyen = {math.degrees(mean):+7.3f} deg/s')


def main():
    rclpy.init()
    node = YawCheck()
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