#!/usr/bin/env python3
"""
yolo_pose_node.py

Nœud ROS2 (Jazzy) d'estimation de pose humaine basé sur Ultralytics YOLO-Pose
(ex. yolov8n-pose.pt). Souscrit à un flux sensor_msgs/Image, détecte les
personnes et leurs 17 keypoints (format COCO), et publie :
    - les poses sous forme de vision_msgs/Detection2DArray, où chaque
      Detection2D correspond à une personne détectée (bbox + score), et les
      17 keypoints sont encodés dans un message geometry_msgs/PoseArray
      associé (un PoseArray par personne, publié sur un topic dédié)
    - (optionnel) l'image annotée (squelette dessiné) sur un topic Image

Pourquoi ce choix de messages : ROS2 n'a pas de message standard "pose 2D
avec keypoints nommés" dans vision_msgs/geometry_msgs de base. Plutôt que de
définir un message custom (.msg) qui complexifierait le build du package,
on réutilise Detection2DArray pour les bboxes/scores, et un PoseArray par
personne pour les keypoints (x, y en pixels dans position.x/position.y,
confiance du keypoint dans position.z). Si tu veux un message dédié plus
tard (ex. PersonPose.msg avec des champs nommés par articulation), dis-le
moi et je l'ajoute avec le .msg + CMakeLists correspondant.

Installation des dépendances :
    pip install ultralytics opencv-python
    sudo apt install ros-jazzy-vision-msgs ros-jazzy-cv-bridge

Lancement :
    ros2 run my_robot_navigation yolo_pose_node.py
    # ou via le launch file (avec enable_pose:=true) :
    ros2 launch my_robot_navigation yolo_detection_launch.py enable_pose:=true
"""

import cv2
import math
import numpy as np
from ultralytics import YOLO

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import Image
from std_msgs.msg import String
from vision_msgs.msg import (
    Detection2DArray,
    Detection2D,
    ObjectHypothesisWithPose,
)
from geometry_msgs.msg import PoseArray, Pose
from cv_bridge import CvBridge


LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_HIP, RIGHT_HIP = 11, 12
MIN_KEYPOINT_CONFIDENCE = 0.5


def classify_posture(person_keypoints, bbox_width, bbox_height,
                      torso_angle_threshold=50.0, bbox_aspect_threshold=1.25):
    """
    Classifie une personne comme 'debout' ou 'couche' a partir de ses 17
    keypoints COCO et de sa bounding box (meme logique que patrol_node.py,
    dupliquee ici pour que ce noeud reste autonome).
    """
    def midpoint(a, b):
        if a[2] < MIN_KEYPOINT_CONFIDENCE or b[2] < MIN_KEYPOINT_CONFIDENCE:
            return None
        return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)

    shoulder_mid = midpoint(person_keypoints[LEFT_SHOULDER], person_keypoints[RIGHT_SHOULDER])
    hip_mid = midpoint(person_keypoints[LEFT_HIP], person_keypoints[RIGHT_HIP])

    torso_angle = None
    if shoulder_mid is not None and hip_mid is not None:
        dx = hip_mid[0] - shoulder_mid[0]
        dy = hip_mid[1] - shoulder_mid[1]
        torso_angle = math.degrees(math.atan2(abs(dx), abs(dy) + 1e-6))

    bbox_aspect = (bbox_width / bbox_height) if bbox_height > 0 else 0.0

    if torso_angle is None and bbox_aspect == 0.0:
        return 'indetermine'

    is_lying = (torso_angle is not None and torso_angle > torso_angle_threshold) \
        or (bbox_aspect > bbox_aspect_threshold)

    return 'couche' if is_lying else 'debout'


def cv2_to_imgmsg_bgr8(frame_bgr, header):
    """
    Construit un sensor_msgs/Image 'bgr8' manuellement, sans passer par
    cv_bridge.cv2_to_imgmsg(). Contourne un bug connu de compatibilite
    entre cv_bridge (compile contre le python3-opencv systeme) et un
    module cv2 charge depuis opencv-python (pip), qui produit un
    KeyError lors de la construction de la table de types en interne.
    """
    msg = Image()
    msg.header = header
    msg.height, msg.width, channels = frame_bgr.shape
    msg.encoding = 'bgr8'
    msg.is_bigendian = 0
    msg.step = msg.width * channels
    msg.data = frame_bgr.tobytes()
    return msg


# Noms des 17 keypoints COCO, dans l'ordre retourné par YOLO-Pose.
# Utile pour du logging/debug ou pour indexer un keypoint précis
# (ex. COCO_KEYPOINT_NAMES.index('left_wrist')).
COCO_KEYPOINT_NAMES = [
    'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
    'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
    'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
    'left_knee', 'right_knee', 'left_ankle', 'right_ankle',
]


class YoloPoseNode(Node):
    def __init__(self):
        super().__init__('yolo_pose_node')

        # ---------------- Paramètres ROS2 ----------------
        self.declare_parameter('model_variant', 'yolov8n-pose.pt')
        self.declare_parameter('confidence_threshold', 0.5)
        self.declare_parameter('keypoint_confidence_threshold', 0.5)
        self.declare_parameter('device', 'cpu')
        self.declare_parameter('camera_topic', '/camera/image_raw')
        self.declare_parameter('poses_topic', '/yolo/poses')
        self.declare_parameter('detections_topic', '/yolo/pose_detections')
        self.declare_parameter('annotated_image_topic', '/yolo/pose_annotated_image')
        self.declare_parameter('publish_annotated_image', True)
        self.declare_parameter('torso_angle_threshold', 50.0)
        self.declare_parameter('bbox_aspect_threshold', 1.25)
        self.declare_parameter('alert_topic', '/yolo/pose_alert')

        self.model_variant = self.get_parameter('model_variant').value
        self.conf_thresh = float(self.get_parameter('confidence_threshold').value)
        self.kp_conf_thresh = float(self.get_parameter('keypoint_confidence_threshold').value)
        self.device = self.get_parameter('device').value
        camera_topic = self.get_parameter('camera_topic').value
        poses_topic = self.get_parameter('poses_topic').value
        detections_topic = self.get_parameter('detections_topic').value
        annotated_topic = self.get_parameter('annotated_image_topic').value
        self.publish_annotated = bool(self.get_parameter('publish_annotated_image').value)
        self.torso_angle_threshold = float(self.get_parameter('torso_angle_threshold').value)
        self.bbox_aspect_threshold = float(self.get_parameter('bbox_aspect_threshold').value)
        alert_topic = self.get_parameter('alert_topic').value

        # ---------------- Chargement du modèle YOLO-Pose ----------------
        self.get_logger().info(f'Chargement du modele YOLO-Pose "{self.model_variant}" sur "{self.device}"...')
        try:
            self.model = YOLO(self.model_variant)
            self.model.to(self.device)
        except Exception as exc:
            self.get_logger().error(f'Echec du chargement du modele YOLO-Pose : {exc}')
            raise

        self.get_logger().info('Modele charge.')

        # ---------------- ROS I/O ----------------
        self.bridge = CvBridge()

        self.image_sub = self.create_subscription(
            Image, camera_topic, self.image_callback, qos_profile_sensor_data
        )

        self.detections_pub = self.create_publisher(Detection2DArray, detections_topic, 10)
        # Un PoseArray par personne détectée, dans une liste publiée en une seule fois
        # via un topic par index n'est pas pratique en ROS2 -> on publie plutôt une
        # liste de PoseArray sous forme d'un seul PoseArray par callback contenant
        # TOUTES les personnes concaténées, avec le nombre de keypoints par personne
        # fixe (17) pour pouvoir les re-séparer côté abonné : personne i = keypoints
        # [i*17 : (i+1)*17].
        self.poses_pub = self.create_publisher(PoseArray, poses_topic, 10)

        self.annotated_pub = None
        if self.publish_annotated:
            self.annotated_pub = self.create_publisher(Image, annotated_topic, 10)

        self.alert_pub = self.create_publisher(String, alert_topic, 10)

        self.get_logger().info(
            f'Souscription a "{camera_topic}", publication des poses sur "{poses_topic}" '
            f'({len(COCO_KEYPOINT_NAMES)} keypoints/personne)'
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
            device=self.device,
            verbose=False,
        )[0]

        detection_array = Detection2DArray()
        detection_array.header = msg.header

        pose_array = PoseArray()
        pose_array.header = msg.header

        if results.boxes is None or results.keypoints is None:
            self.detections_pub.publish(detection_array)
            self.poses_pub.publish(pose_array)
            return

        boxes = results.boxes
        keypoints = results.keypoints  # results.keypoints.xy et .conf, un jeu de 17 par personne

        annotated_frame = frame.copy() if self.publish_annotated else None
        any_lying = False

        for i in range(len(boxes)):
            confidence = float(boxes.conf[i].item())
            x1, y1, x2, y2 = boxes.xyxy[i].tolist()
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            width, height = (x2 - x1), (y2 - y1)

            detection = Detection2D()
            detection.header = msg.header

            hypothesis = ObjectHypothesisWithPose()
            hypothesis.hypothesis.class_id = 'person'
            hypothesis.hypothesis.score = confidence
            detection.results.append(hypothesis)

            detection.bbox.center.position.x = cx
            detection.bbox.center.position.y = cy
            detection.bbox.size_x = width
            detection.bbox.size_y = height

            detection_array.detections.append(detection)

            # 17 keypoints COCO pour cette personne : (x, y, confiance)
            person_kpts_xy = keypoints.xy[i]      # tensor [17, 2]
            person_kpts_conf = keypoints.conf[i]   # tensor [17]

            person_kpts = []
            for kp_idx in range(person_kpts_xy.shape[0]):
                kp_x, kp_y = person_kpts_xy[kp_idx].tolist()
                kp_conf = float(person_kpts_conf[kp_idx].item())

                kp_pose = Pose()
                if kp_conf >= self.kp_conf_thresh:
                    kp_pose.position.x = float(kp_x)
                    kp_pose.position.y = float(kp_y)
                else:
                    kp_pose.position.x = 0.0
                    kp_pose.position.y = 0.0
                kp_pose.position.z = kp_conf  # confiance du keypoint stockee ici

                pose_array.poses.append(kp_pose)
                person_kpts.append((kp_pose.position.x, kp_pose.position.y, kp_conf))

            status = classify_posture(
                person_kpts, width, height,
                self.torso_angle_threshold, self.bbox_aspect_threshold,
            )
            if status == 'couche':
                any_lying = True

            if annotated_frame is not None:
                if status == 'couche':
                    color = (0, 0, 255)     # rouge (BGR)
                elif status == 'debout':
                    color = (0, 255, 0)     # vert (BGR)
                else:
                    color = (0, 165, 255)   # orange : statut indetermine
                label = f'{status} ({confidence:.2f})'
                cv2.rectangle(annotated_frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                cv2.putText(
                    annotated_frame, label, (int(x1), max(int(y1) - 10, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2,
                )
                for kp_x, kp_y, kp_conf in person_kpts:
                    if kp_conf >= self.kp_conf_thresh:
                        cv2.circle(annotated_frame, (int(kp_x), int(kp_y)), 4, color, -1)

        self.detections_pub.publish(detection_array)
        self.poses_pub.publish(pose_array)

        if any_lying:
            alert_msg = String()
            alert_msg.data = 'ALERTE_CHUTE'
            self.alert_pub.publish(alert_msg)

        if self.publish_annotated and self.annotated_pub is not None:
            annotated_msg = cv2_to_imgmsg_bgr8(annotated_frame, msg.header)
            self.annotated_pub.publish(annotated_msg)


def main(args=None):
    rclpy.init(args=args)
    node = YoloPoseNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()