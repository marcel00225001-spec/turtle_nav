#!/usr/bin/env python3
"""
hand_teleop_node.py

Nœud ROS2 utilisant la webcam + MediaPipe Hands pour piloter
le robot via des gestes discrets d'une seule main.

Logique de contrôle :
    - ✋ Main ouverte (5)      -> STOP
    - ☝️ Index (1)             -> Avance
    - ✌️ Signe "V" (2)         -> Recule
    - 👈 Forme en "L" (2)      -> Tourne à gauche
    - 🤙 Signe Shaka (2)       -> Tourne à droite (Pouce + Auriculaire)
    - ✊ Poing fermé (0)       -> STOP
    - Tout autre signe         -> STOP (Attente)
"""

import time
import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist


class HandTeleopNode(Node):
    def __init__(self):
        super().__init__('hand_teleop_node')

        # ---------------- Paramètres ROS2 ----------------
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')
        self.declare_parameter('camera_index', 0)
        self.declare_parameter('max_linear_speed', 0.4)   # m/s
        self.declare_parameter('max_angular_speed', 1.0)  # rad/s
        self.declare_parameter('show_window', True)
        self.declare_parameter('publish_rate_hz', 20.0)
        self.declare_parameter('model_path', './hand_landmarker.task')

        topic = self.get_parameter('cmd_vel_topic').value
        self.camera_index = int(self.get_parameter('camera_index').value)
        self.max_lin = float(self.get_parameter('max_linear_speed').value)
        self.max_ang = float(self.get_parameter('max_angular_speed').value)
        self.show_window = bool(self.get_parameter('show_window').value)
        rate = float(self.get_parameter('publish_rate_hz').value)
        model_path = self.get_parameter('model_path').value

        # ---------------- Publisher ----------------
        self.cmd_pub = self.create_publisher(Twist, topic, 10)
        self.get_logger().info(f'Publication des Twist sur "{topic}"')

        # ---------------- MediaPipe HandLandmarker ----------------
        try:
            options = HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=model_path),
                running_mode=RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=0.6,
                min_tracking_confidence=0.6,
            )
            self.landmarker = HandLandmarker.create_from_options(options)
        except Exception as exc:
            self.get_logger().error(f'Erreur de chargement du modèle : {exc}')
            raise

        self._start_time_ms = int(time.time() * 1000)

        # ---------------- Webcam ----------------
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            self.get_logger().error('Camera non disponible')
            raise RuntimeError('Camera non disponible')

        self.current_twist = Twist()
        self.timer = self.create_timer(1.0 / rate, self.control_loop)

    def _get_finger_states(self, landmarks, handedness_label):
        """
        Retourne une liste de 5 booléens représentant l'état des doigts :
        [Pouce, Index, Majeur, Annulaire, Auriculaire]
        1 = Levé, 0 = Plié
        """
        tips = [4, 8, 12, 16, 20]
        pip_joints = [3, 6, 10, 14, 18]
        fingers = []

        # Pouce (logique d'axe X dépendante de l'étiquette de la main)
        if handedness_label == 'Right':
            fingers.append(1 if landmarks[tips[0]].x < landmarks[pip_joints[0]].x else 0)
        else:
            fingers.append(1 if landmarks[tips[0]].x > landmarks[pip_joints[0]].x else 0)

        # Autres doigts (logique d'axe Y)
        for tip, pip in zip(tips[1:], pip_joints[1:]):
            fingers.append(1 if landmarks[tip].y < landmarks[pip].y else 0)

        return fingers

    def control_loop(self):
        ret, frame = self.cap.read()
        if not ret:
            self.get_logger().warn('Frame caméra non lue.')
            self._publish_stop()
            return

        frame = cv2.flip(frame, 1)  # Effet miroir
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int(time.time() * 1000) - self._start_time_ms
        results = self.landmarker.detect_for_video(mp_image, timestamp_ms)

        twist = Twist()
        status_text = 'STOP (Aucune main)'
        color = (0, 0, 255) # Rouge

        if results.hand_landmarks and results.handedness:
            landmarks = results.hand_landmarks[0]
            raw_label = results.handedness[0][0].category_name
            
            # Récupère l'état exact des 5 doigts
            fingers = self._get_finger_states(landmarks, raw_label)

            # --- DÉFINITION DES GESTES ---
            SIGNE_STOP_OUVERT = [1, 1, 1, 1, 1]
            SIGNE_STOP_FERME = [0, 0, 0, 0, 0]
            SIGNE_AVANCE = [0, 1, 0, 0, 0]
            SIGNE_RECULE = [0, 1, 1, 0, 0]
            SIGNE_GAUCHE = [1, 1, 0, 0, 0]
            SIGNE_DROITE = [1, 0, 0, 0, 1]  # Shaka (Pouce + Auriculaire)

            # --- LOGIQUE DE CONTRÔLE ---
            if fingers == SIGNE_STOP_OUVERT or fingers == SIGNE_STOP_FERME:
                status_text = 'STOP (Securite)'
                color = (0, 0, 255)
                
            elif fingers == SIGNE_AVANCE:
                twist.linear.x = self.max_lin
                status_text = 'AVANCE (Index)'
                color = (0, 255, 0)
                
            elif fingers == SIGNE_RECULE:
                twist.linear.x = -self.max_lin
                status_text = 'RECULE (Signe V)'
                color = (255, 165, 0) # Orange
                
            elif fingers == SIGNE_GAUCHE:
                twist.angular.z = self.max_ang
                status_text = 'GAUCHE (Forme L)'
                color = (255, 255, 0) # Cyan
                
            elif fingers == SIGNE_DROITE:
                twist.angular.z = -self.max_ang
                status_text = 'DROITE (Signe Shaka)'
                color = (255, 0, 255) # Magenta
                
            else:
                status_text = 'ATTENTE (Geste inconnu)'
                color = (0, 255, 255) # Jaune

            # Affichage des points sur l'image
            if self.show_window:
                for lm in landmarks:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(frame, (cx, cy), 4, color, -1)

        self.current_twist = twist
        self.cmd_pub.publish(twist)

        if self.show_window:
            cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, color, 2, cv2.LINE_AA)
            cv2.imshow('Hand Teleop - ROS2', frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                self._publish_stop()
                rclpy.shutdown()

    def _publish_stop(self):
        self.cmd_pub.publish(Twist())

    def destroy_node(self):
        self._publish_stop()
        self.cap.release()
        cv2.destroyAllWindows()
        self.landmarker.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = HandTeleopNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()