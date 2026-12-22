from launch import LaunchDescription
from launch.actions import ExecuteProcess

def generate_launch_description():
    return LaunchDescription([
        ExecuteProcess(
            cmd=[
                # 1. On force l'utilisation du Python de ton environnement virtuel
                '/home/aldrishmarcel/ros2_venv/bin/python3',
                
                # 2. Le chemin absolu vers ton script de téléopération
                '/home/aldrishmarcel/ros2_ws/src/my_robot_navigation/launch/hand_teleop_node.py',
                
                # 3. Les paramètres ROS 2 passés en arguments
                '--ros-args',
                '-p', 'cmd_vel_topic:=/cmd_vel_teleop',
                '-p', 'model_path:=/home/aldrishmarcel/ros2_ws/src/my_robot_navigation/launch/hand_landmarker.task'
            ],
            output='screen',
            name='hand_teleop_node'
        )
    ])