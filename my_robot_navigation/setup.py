from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'my_robot_navigation'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),

     
        (os.path.join('share', package_name, 'launch'),
            glob('launch/*.py')),

        (os.path.join('share', package_name, 'config'),
            glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='aldrishmarcel',
    maintainer_email='aldrishmarcel@todo.todo',
    description='Navigation package for my_robot',
    license='TODO: License declaration',
    extras_require={
        'test': ['pytest'],
    },
    entry_points={
        'console_scripts': [
            'yolo_detector_node = my_robot_navigation.yolo_detector_node:main',
            'yolo_pose_node = my_robot_navigation.yolo_pose_node:main',
            'patrol_node = my_robot_navigation.patrol_node:main',
            'target_tracker_node = my_robot_navigation.target_tracker_node:main',
            'mapping_with_known_poses = my_robot_navigation.mapping_with_known_poses:main',
            'imu_covariance_relay = my_robot_navigation.imu_covariance_relay:main',
        ],
    },

)