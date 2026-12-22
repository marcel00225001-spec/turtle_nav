#!/usr/bin/env python3
"""Ajoute des covariances aux capteurs simules (IMU et odometrie des roues).

Le pont Gazebo -> ROS laisse toutes les covariances a zero. robot_localization a besoin
de covariances non nulles pour ponderer correctement chaque source.

Abonne : /imu   (sensor_msgs/Imu, issu de ros_gz_bridge)
         /odom  (nav_msgs/Odometry, issu de ros_gz_bridge / plugin DiffDrive)
Publie : /imu/data    (sensor_msgs/Imu, avec covariances)
         /wheel/odom  (nav_msgs/Odometry, avec covariances)
"""
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Imu

BIG = 1e6   # variance enorme = "on ne mesure pas cette grandeur"


class ImuCovarianceRelay(Node):
    def __init__(self):
        super().__init__('imu_covariance_relay')
        self.declare_parameter('imu_in', '/imu')
        self.declare_parameter('imu_out', '/imu/data')
        self.declare_parameter('odom_in', '/odom')
        self.declare_parameter('odom_out', '/wheel/odom')
        self.declare_parameter('gyro_variance', 1e-4)        # (rad/s)^2
        self.declare_parameter('accel_variance', 0.04)       # (m/s^2)^2
        self.declare_parameter('gyro_z_bias', 0.00755)        # rad/s (biais Z a soustraire)
        self.declare_parameter('odom_vx_variance', 1e-3)     # (m/s)^2
        self.declare_parameter('odom_vyaw_variance', 1e-2)   # (rad/s)^2
        self.declare_parameter('odom_pose_variance', 1e-3)   # m^2 et rad^2

        self.gyro_var = self.get_parameter('gyro_variance').value
        self.accel_var = self.get_parameter('accel_variance').value
        self.gyro_z_bias = self.get_parameter('gyro_z_bias').value
        self.vx_var = self.get_parameter('odom_vx_variance').value
        self.vyaw_var = self.get_parameter('odom_vyaw_variance').value
        self.pose_var = self.get_parameter('odom_pose_variance').value

        self.imu_pub = self.create_publisher(
            Imu, self.get_parameter('imu_out').value, 20)
        self.odom_pub = self.create_publisher(
            Odometry, self.get_parameter('odom_out').value, 20)
        self.create_subscription(
            Imu, self.get_parameter('imu_in').value, self._on_imu, 20)
        self.create_subscription(
            Odometry, self.get_parameter('odom_in').value, self._on_odom, 20)

    def _on_imu(self, msg):
        # Compensation du biais residuel sur l'axe Z du gyroscope
        msg.angular_velocity.z -= self.gyro_z_bias

        # Pas de magnetometre : l'orientation absolue n'est pas fiable
        msg.orientation_covariance[0] = -1.0
        for i in (0, 4, 8):
            msg.angular_velocity_covariance[i] = self.gyro_var
            msg.linear_acceleration_covariance[i] = self.accel_var
        self.imu_pub.publish(msg)

    def _on_odom(self, msg):
        # Pose : x, y, yaw mesures ; z, roll, pitch non mesures (robot plan)
        pose = [self.pose_var, self.pose_var, BIG, BIG, BIG, self.pose_var]
        # Vitesses : vx et vyaw mesures ; vy, vz, vroll, vpitch non mesures
        twist = [self.vx_var, BIG, BIG, BIG, BIG, self.vyaw_var]
        for i in range(6):
            msg.pose.covariance[i * 7] = pose[i]
            msg.twist.covariance[i * 7] = twist[i]
        self.odom_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = ImuCovarianceRelay()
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