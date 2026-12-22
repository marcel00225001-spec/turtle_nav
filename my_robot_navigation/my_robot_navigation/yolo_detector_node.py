#!/usr/bin/env python3
"""
yolo_detector_node.py

Nœud ROS2 (Jazzy) de détection d'objets/personnes/animaux basé sur Ultralytics
YOLO. Souscrit à un flux sensor_msgs/Image, exécute l'inférence YOLO, et publie :
    - les détections structurées sur un topic vision_msgs/Detection2DArray
    - (optionnel) l'image annotée (boîtes + labels) sur un topic sensor_msgs/Image

Compatible avec les modèles YOLOv8/v9/v10/v11 d'Ultralytics (COCO pré-entraîné :
80 classes incluant personnes, animaux domestiques/sauvages, véhicules, objets
du quotidien...).

Installation des dépendances :
    pip install ultralytics opencv-python
    sudo apt install ros-jazzy-vision-msgs ros-jazzy-cv-bridge

Lancement :
    ros2 run my_robot_navigation yolo_detector_node.py
    # ou via le launch file :
    ros2 launch my_robot_navigation yolo_detection_launch.py
"""

import cv2
import numpy as np
from ultralytics import YOLO

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import Image
from vision_msgs.msg import (
    Detection2DArray,
    Detection2D,
    ObjectHypothesisWithPose,
)
from cv_bridge import CvBridge


def cv2_to_imgmsg_bgr8(frame_bgr, header):
    """
    Construit un sensor_msgs/Image 'bgr8' manuellement, sans passer par
    cv_bridge.cv2_to_imgmsg(). Contourne un bug connu de compatibilite
    entre cv_bridge (compile contre le python3-opencv systeme) et un
    module cv2 charge depuis opencv-python (pip), qui produit un
    KeyError lors de la construction de la table de types en interne.
    Pour du bgr8 c'est une simple copie d'octets, donc rien n'est perdu.
    """
    msg = Image()
    msg.header = header
    msg.height, msg.width, channels = frame_bgr.shape
    msg.encoding = 'bgr8'
    msg.is_bigendian = 0
    msg.step = msg.width * channels
    msg.data = frame_bgr.tobytes()
    return msg


class YoloDetectorNode(Node):
    def __init__(self):
        super().__init__('yolo_detector_node')

        # ---------------- Paramètres ROS2 ----------------
        self.declare_parameter('model_variant', 'yolov8n.pt')
        self.declare_parameter('confidence_threshold', 0.5)
        self.declare_parameter('iou_threshold', 0.45)
        self.declare_parameter('device', 'cpu')
        self.declare_parameter('camera_topic', '/camera/image_raw')
        self.declare_parameter('detections_topic', '/yolo/detections')
        self.declare_parameter('annotated_image_topic', '/yolo/annotated_image')
        self.declare_parameter('publish_annotated_image', True)
        # Classes à garder (vide = toutes les classes du modèle).
        # Ex.: ['person', 'dog', 'cat'] pour filtrer sur personnes/animaux uniquement.
        self.declare_parameter('class_filter', [''])

        self.model_variant = self.get_parameter('model_variant').value
        self.conf_thresh = float(self.get_parameter('confidence_threshold').value)
        self.iou_thresh = float(self.get_parameter('iou_threshold').value)
        self.device = self.get_parameter('device').value
        camera_topic = self.get_parameter('camera_topic').value
        detections_topic = self.get_parameter('detections_topic').value
        annotated_topic = self.get_parameter('annotated_image_topic').value
        self.publish_annotated = bool(self.get_parameter('publish_annotated_image').value)

        class_filter = self.get_parameter('class_filter').value
        self.class_filter = [c for c in class_filter if c]  # retire les entrées vides

        # ---------------- Chargement du modèle YOLO ----------------
        self.get_logger().info(f'Chargement du modele YOLO "{self.model_variant}" sur "{self.device}"...')
        try:
            self.model = YOLO(self.model_variant)
            self.model.to(self.device)
        except Exception as exc:
            self.get_logger().error(f'Echec du chargement du modele YOLO : {exc}')
            raise

        self.class_names = self.model.names  # dict {id: nom_classe}

        # Précalcule les IDs de classes correspondant au filtre demandé
        self.allowed_class_ids = None
        if self.class_filter:
            name_to_id = {name: cid for cid, name in self.class_names.items()}
            self.allowed_class_ids = {
                name_to_id[name] for name in self.class_filter if name in name_to_id
            }
            unknown = [name for name in self.class_filter if name not in name_to_id]
            if unknown:
                self.get_logger().warn(f'Classes inconnues ignorees dans class_filter : {unknown}')

        self.get_logger().info(f'Modele charge. Classes disponibles : {len(self.class_names)}')

        # ---------------- ROS I/O ----------------
        self.bridge = CvBridge()

        self.image_sub = self.create_subscription(
            Image, camera_topic, self.image_callback, qos_profile_sensor_data
        )

        self.detections_pub = self.create_publisher(Detection2DArray, detections_topic, 10)

        self.annotated_pub = None
        if self.publish_annotated:
            self.annotated_pub = self.create_publisher(Image, annotated_topic, 10)

        self.get_logger().info(
            f'Souscription a "{camera_topic}", publication des detections sur "{detections_topic}"'
        )

    # ------------------------------------------------------------------
    def image_callback(self, msg: Image):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as exc:
            self.get_logger().warn(f'Conversion image echouee : {exc}')
            return

        results = self.model.predict(
            frame,
            conf=self.conf_thresh,
            iou=self.iou_thresh,
            device=self.device,
            verbose=False,
        )[0]

        detection_array = Detection2DArray()
        detection_array.header = msg.header

        for box in results.boxes:
            cls_id = int(box.cls.item())

            if self.allowed_class_ids is not None and cls_id not in self.allowed_class_ids:
                continue

            confidence = float(box.conf.item())
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            width, height = (x2 - x1), (y2 - y1)

            detection = Detection2D()
            detection.header = msg.header

            hypothesis = ObjectHypothesisWithPose()
            hypothesis.hypothesis.class_id = self.class_names.get(cls_id, str(cls_id))
            hypothesis.hypothesis.score = confidence
            detection.results.append(hypothesis)

            detection.bbox.center.position.x = cx
            detection.bbox.center.position.y = cy
            detection.bbox.size_x = width
            detection.bbox.size_y = height

            detection_array.detections.append(detection)

        self.detections_pub.publish(detection_array)

        if self.publish_annotated and self.annotated_pub is not None:
            annotated_frame = results.plot()  # image BGR annotee (boites + labels)
            annotated_msg = cv2_to_imgmsg_bgr8(annotated_frame, msg.header)
            self.annotated_pub.publish(annotated_msg)


def main(args=None):
    rclpy.init(args=args)
    node = YoloDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()