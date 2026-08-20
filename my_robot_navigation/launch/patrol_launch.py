#!/usr/bin/env python3
"""
patrol_launch.py

Lance patrol_node avec un chemin par defaut vers config/waypoints.yaml,
resolu automatiquement via le package partage (portable, peu importe ou
le workspace est clone).

Usage :
    ros2 launch my_robot_navigation patrol_launch.py
    ros2 launch my_robot_navigation patrol_launch.py loop:=false enable_yolo_check:=true
    ros2 launch my_robot_navigation patrol_launch.py \
        waypoints_file:=/autre/chemin/waypoints.yaml
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():

    package_name = 'my_robot_navigation'
    default_waypoints_path = os.path.join(
        get_package_share_directory(package_name), 'config', 'waypoints.yaml'
    )

    waypoints_file_arg = DeclareLaunchArgument(
        'waypoints_file',
        default_value=default_waypoints_path,
        description='Chemin vers le fichier YAML de waypoints.',
    )

    loop_arg = DeclareLaunchArgument(
        'loop',
        default_value='true',
        description='Boucler indefiniment sur la liste de waypoints.',
    )

    default_wait_time_arg = DeclareLaunchArgument(
        'default_wait_time',
        default_value='3.0',
        description="Temps d'attente par defaut a chaque waypoint (secondes), si non precise dans le YAML.",
    )

    enable_yolo_check_arg = DeclareLaunchArgument(
        'enable_yolo_check',
        default_value='false',
        description="Verifier les detections YOLO pendant la pause a chaque waypoint.",
    )

    yolo_detections_topic_arg = DeclareLaunchArgument(
        'yolo_detections_topic',
        default_value='/yolo/detections',
        description='Topic des detections YOLO a ecouter si enable_yolo_check:=true.',
    )

    use_sim_time_arg = DeclareLaunchArgument(
        'use_sim_time',
        default_value='true',
        description='Utiliser le temps simule (Gazebo).',
    )

    patrol_node = Node(
        package=package_name,
        executable='patrol_node',
        name='patrol_node',
        output='screen',
        emulate_tty=True,
        parameters=[{
            'waypoints_file': LaunchConfiguration('waypoints_file'),
            'loop': LaunchConfiguration('loop'),
            'default_wait_time': LaunchConfiguration('default_wait_time'),
            'enable_yolo_check': LaunchConfiguration('enable_yolo_check'),
            'yolo_detections_topic': LaunchConfiguration('yolo_detections_topic'),
            'use_sim_time': LaunchConfiguration('use_sim_time'),
        }],
    )

    return LaunchDescription([
        waypoints_file_arg,
        loop_arg,
        default_wait_time_arg,
        enable_yolo_check_arg,
        yolo_detections_topic_arg,
        use_sim_time_arg,
        patrol_node,
    ])