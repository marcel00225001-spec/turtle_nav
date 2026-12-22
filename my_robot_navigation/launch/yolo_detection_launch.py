#!/usr/bin/env python3
"""
yolo_detection_launch.py

Lance le nœud de détection YOLO (personnes, objets, animaux) et, en option,
le modèle de pose YOLO en parallèle. Conçu pour le package `my_robot_navigation`
de turtle_nav.

Hypothèses / à adapter selon le nœud que tu écris :
    - package    : my_robot_navigation
    - executable : yolo_detector_node   (le nom que tu donnes à ton script
                    dans setup.py > entry_points > console_scripts)
    - le nœud expose les paramètres ROS2 déclarés ci-dessous (model_path,
      confidence_threshold, device, camera_topic, ...)

Usage :
    ros2 launch my_robot_navigation yolo_detection_launch.py
    ros2 launch my_robot_navigation yolo_detection_launch.py \
        model_variant:=yolov8s.pt device:=cuda:0 enable_pose:=true
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch.conditions import IfCondition
from launch_ros.actions import Node


def generate_launch_description():

    package_name = 'my_robot_navigation'

    # ---------------- Arguments de lancement (surchargables en CLI) ----------------
    model_variant_arg = DeclareLaunchArgument(
        'model_variant',
        default_value='yolov8n.pt',
        description=(
            "Variante YOLO pour la detection objets/personnes/animaux "
            "(yolov8n.pt, yolov8s.pt, yolov8m.pt, ...). "
            "Utiliser un fichier .pt local ou un nom reconnu par ultralytics."
        ),
    )

    pose_model_variant_arg = DeclareLaunchArgument(
        'pose_model_variant',
        default_value='yolov8n-pose.pt',
        description='Variante YOLO-Pose pour l\'estimation de posture humaine.',
    )

    confidence_threshold_arg = DeclareLaunchArgument(
        'confidence_threshold',
        default_value='0.5',
        description='Seuil de confiance minimal pour retenir une detection (0-1).',
    )

    iou_threshold_arg = DeclareLaunchArgument(
        'iou_threshold',
        default_value='0.45',
        description='Seuil IoU pour le non-max suppression.',
    )

    device_arg = DeclareLaunchArgument(
        'device',
        default_value='cpu',
        description="Peripherique d'inference : 'cpu', 'cuda:0', etc.",
    )

    camera_topic_arg = DeclareLaunchArgument(
        'camera_topic',
        default_value='/camera/image_raw',
        description='Topic image source (sensor_msgs/Image) a analyser.',
    )

    detections_topic_arg = DeclareLaunchArgument(
        'detections_topic',
        default_value='/yolo/detections',
        description='Topic de sortie pour les detections (personnes, objets, animaux).',
    )

    annotated_image_topic_arg = DeclareLaunchArgument(
        'annotated_image_topic',
        default_value='/yolo/annotated_image',
        description='Topic de sortie pour l\'image annotee (boites + labels).',
    )

    publish_annotated_image_arg = DeclareLaunchArgument(
        'publish_annotated_image',
        default_value='true',
        description="Publier ou non l'image annotee (utile en debug, couteux en ressources).",
    )

    enable_pose_arg = DeclareLaunchArgument(
        'enable_pose',
        default_value='false',
        description="Activer un second noeud pour l'estimation de pose (YOLO-Pose).",
    )

    use_sim_time_arg = DeclareLaunchArgument(
        'use_sim_time',
        default_value='true',
        description="Utiliser le temps simule (Gazebo) plutot que le temps systeme.",
    )

    # ---------------- Nœud principal : detection objets/personnes/animaux ----------------
    yolo_detector_node = Node(
        package=package_name,
        executable='yolo_detector_node',
        name='yolo_detector_node',
        output='screen',
        emulate_tty=True,
        parameters=[{
            'model_variant': LaunchConfiguration('model_variant'),
            'confidence_threshold': LaunchConfiguration('confidence_threshold'),
            'iou_threshold': LaunchConfiguration('iou_threshold'),
            'device': LaunchConfiguration('device'),
            'camera_topic': LaunchConfiguration('camera_topic'),
            'detections_topic': LaunchConfiguration('detections_topic'),
            'annotated_image_topic': LaunchConfiguration('annotated_image_topic'),
            'publish_annotated_image': LaunchConfiguration('publish_annotated_image'),
            'use_sim_time': LaunchConfiguration('use_sim_time'),
        }],
    )

    # ---------------- Nœud optionnel : estimation de pose (YOLO-Pose) ----------------
    # Lance uniquement si enable_pose:=true. Séparé du détecteur principal pour
    # pouvoir l'activer/désactiver sans recharger tout le pipeline de detection.
    yolo_pose_node = Node(
        package=package_name,
        executable='yolo_pose_node',
        name='yolo_pose_node',
        output='screen',
        emulate_tty=True,
        condition=IfCondition(LaunchConfiguration('enable_pose')),
        parameters=[{
            'model_variant': LaunchConfiguration('pose_model_variant'),
            'confidence_threshold': LaunchConfiguration('confidence_threshold'),
            'device': LaunchConfiguration('device'),
            'camera_topic': LaunchConfiguration('camera_topic'),
            'poses_topic': '/yolo/poses',
            'annotated_image_topic': '/yolo/pose_annotated_image',
            'publish_annotated_image': LaunchConfiguration('publish_annotated_image'),
            'use_sim_time': LaunchConfiguration('use_sim_time'),
        }],
    )

    startup_log = LogInfo(
        msg=[
            'Lancement YOLO detection sur le topic ',
            LaunchConfiguration('camera_topic'),
            ' (modele: ',
            LaunchConfiguration('model_variant'),
            ', device: ',
            LaunchConfiguration('device'),
            ')',
        ]
    )

    return LaunchDescription([
        model_variant_arg,
        pose_model_variant_arg,
        confidence_threshold_arg,
        iou_threshold_arg,
        device_arg,
        camera_topic_arg,
        detections_topic_arg,
        annotated_image_topic_arg,
        publish_annotated_image_arg,
        enable_pose_arg,
        use_sim_time_arg,
        startup_log,
        yolo_detector_node,
        yolo_pose_node,
    ])