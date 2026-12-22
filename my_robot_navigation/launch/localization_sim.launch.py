"""Localisation en simulation : relais de covariances IMU + EKF robot_localization.

A lancer en plus de ta simulation Gazebo (robot, ros2_control, bridge, robot_state_publisher).
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory('my_robot_navigation')   # adapte au nom de ton package
    ekf_config = os.path.join(pkg, 'config', 'ekf_sim.yaml')
    use_sim_time = LaunchConfiguration('use_sim_time')

    relay = Node(
        package='my_robot_navigation',
        executable='imu_covariance_relay',
        name='imu_covariance_relay',
        output='screen',
        parameters=[{'use_sim_time': use_sim_time}],
    )

    ekf = Node(
        package='robot_localization',
        executable='ekf_node',
        name='ekf_filter',              # doit correspondre a la cle racine du yaml
        output='screen',
        parameters=[ekf_config, {'use_sim_time': use_sim_time}],
    )

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        relay,
        ekf,
    ])