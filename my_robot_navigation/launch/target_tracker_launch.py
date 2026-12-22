#!/usr/bin/env python3
"""
Launch file du node target_tracker_node (suivi de cible avec YOLOv8n).

Exemples :
  # Manuel (clic dans la fenetre), simulation Gazebo, commande envoyee a /cmd_vel
  ros2 launch my_robot_navigation target_tracker_launch.py \
      definition_mode:=manual target_classes:=person use_sim_time:=true \
      follow_enabled:=true cmd_vel_topic:=/cmd_vel

  # Auto : suit la personne la plus grande, vitesse reduite
  ros2 launch my_robot_navigation target_tracker_launch.py \
      definition_mode:=auto auto_strategy:=largest max_linear:=0.15 max_angular:=0.7

  # Auto sur les animaux, sans fenetre (Raspberry Pi)
  ros2 launch my_robot_navigation target_tracker_launch.py \
      definition_mode:=auto target_classes:=animals show_window:=false
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _to_bool(value):
    return str(value).strip().lower() in ('true', '1', 'yes', 'on')


def launch_setup(context, *args, **kwargs):
    cfg = lambda name: LaunchConfiguration(name).perform(context)  # noqa: E731

    # "person,dog" -> ['person', 'dog']
    classes = [c.strip() for c in cfg('target_classes').split(',') if c.strip()]
    if not classes:
        classes = ['person']

    tracker = Node(
        package='my_robot_navigation',
        executable='target_tracker_node',
        name='target_tracker_node',
        output='screen',
        emulate_tty=True,
        parameters=[{
            'use_sim_time': _to_bool(cfg('use_sim_time')),
            # Entree / modele
            'image_topic': cfg('image_topic'),
            'model_path': cfg('model_path'),
            'conf': float(cfg('conf')),
            # Definition de la cible
            'definition_mode': cfg('definition_mode'),
            'target_classes': classes,
            'auto_strategy': cfg('auto_strategy'),
            'lock_frames': int(cfg('lock_frames')),
            'lost_timeout': float(cfg('lost_timeout')),
            'show_window': _to_bool(cfg('show_window')),
            # Suivi par le robot
            'follow_enabled': _to_bool(cfg('follow_enabled')),
            'max_linear': float(cfg('max_linear')),
            'max_angular': float(cfg('max_angular')),
            'k_linear': float(cfg('k_linear')),
            'k_angular': float(cfg('k_angular')),
            'desired_height_ratio': float(cfg('desired_height_ratio')),
            # Securite LiDAR
            'use_lidar_safety': _to_bool(cfg('use_lidar_safety')),
            'scan_topic': cfg('scan_topic'),
            'stop_distance': float(cfg('stop_distance')),
            'slow_distance': float(cfg('slow_distance')),
            'safety_cone_deg': float(cfg('safety_cone_deg')),
        }],
        remappings=[
            ('/target_tracker/cmd_vel', cfg('cmd_vel_topic')),
        ],
    )
    return [tracker]


def generate_launch_description():
    def arg(name, default, description):
        return DeclareLaunchArgument(name, default_value=default,
                                     description=description)

    return LaunchDescription([
        # --- Definition de la cible ---
        arg('definition_mode', 'manual',
            "Definition de la cible : 'manual' (clic / select_id) ou 'auto'"),
        arg('target_classes', 'person',
            "Classes COCO separees par des virgules (ex: person,dog), 'animals' ou 'any'"),
        arg('auto_strategy', 'largest',
            "Strategie du mode auto : largest | center | confident"),
        arg('lock_frames', '8',
            "Frames stables avant verrouillage (mode auto)"),
        arg('lost_timeout', '3.0',
            "Secondes de perte avant retour a la definition"),
        # --- Entree / modele ---
        arg('image_topic', '/camera/image_raw', "Topic de l'image camera"),
        arg('model_path', 'yolov8n.pt', "Chemin du modele YOLO"),
        arg('conf', '0.4', "Seuil de confiance YOLO"),
        arg('show_window', 'true',
            "Afficher la fenetre OpenCV (necessaire pour le clic)"),
        # --- Suivi par le robot ---
        arg('follow_enabled', 'false',
            "Publier une commande Twist pour suivre la cible"),
        arg('cmd_vel_topic', '/target_tracker/cmd_vel',
            "Topic de sortie du Twist (ex: /cmd_vel, ou l'entree de ton arbitrator)"),
        arg('max_linear', '0.25', "Vitesse d'avance maximale (m/s)"),
        arg('max_angular', '1.0', "Vitesse de rotation maximale (rad/s)"),
        arg('k_linear', '1.0', "Gain de la vitesse d'avance"),
        arg('k_angular', '1.2', "Gain de la vitesse de rotation"),
        arg('desired_height_ratio', '0.6',
            "Hauteur visee de la cible dans l'image (0-1) : plus grand = plus pres"),
        # --- Securite LiDAR ---
        arg('use_lidar_safety', 'true',
            "Limiter l'avance selon l'obstacle le plus proche devant (LiDAR)"),
        arg('scan_topic', '/scan', "Topic LaserScan du LiDAR"),
        arg('stop_distance', '0.5', "Distance d'arret complet (m)"),
        arg('slow_distance', '1.0', "Distance a partir de laquelle le robot ralentit (m)"),
        arg('safety_cone_deg', '25.0', "Demi-angle du cone de securite avant (degres)"),
        # --- Simulation ---
        arg('use_sim_time', 'false', "true en simulation Gazebo"),
        OpaqueFunction(function=launch_setup),
    ])