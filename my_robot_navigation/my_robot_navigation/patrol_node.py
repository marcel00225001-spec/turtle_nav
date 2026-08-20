#!/usr/bin/env python3
"""
patrol_node.py

Nœud de patrouille pour turtle_nav, base sur nav2_simple_commander. Charge
une liste de waypoints depuis un fichier YAML, les visite un par un via
Nav2 (goToPose), et boucle indefiniment. A chaque arret, peut marquer une
pause et verifier les dernieres detections YOLO (utile pour une patrouille
de securite : "arrive a la salle X, y a-t-il quelqu'un ?").

Format du fichier YAML attendu (voir waypoints_example.yaml) :

    waypoints:
      - name: "salon"
        x: 1.0
        y: 0.5
        yaw: 0.0
        wait_time: 5.0
      - name: "cuisine"
        x: 2.5
        y: -1.0
        yaw: 1.57
        wait_time: 3.0

Installation :
    pip install pyyaml   # generalement deja present avec ROS2

Lancement :
    ros2 run my_robot_navigation patrol_node.py --ros-args \
        -p waypoints_file:=/home/aldrishmarcel/ros2_ws/maps/waypoints.yaml \
        -p loop:=true \
        -p enable_yolo_check:=true
"""

import math
import time

import yaml

import rclpy
from geometry_msgs.msg import PoseStamped, PoseArray
from vision_msgs.msg import Detection2DArray

from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult


# Indices COCO (memes que dans yolo_pose_node.py)
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_HIP, RIGHT_HIP = 11, 12
KEYPOINTS_PER_PERSON = 17
MIN_KEYPOINT_CONFIDENCE = 0.5


def classify_posture(person_keypoints, bbox_width, bbox_height,
                      torso_angle_threshold=50.0, bbox_aspect_threshold=1.25):
    """
    Classifie une personne comme 'debout' ou 'couche' a partir de ses 17
    keypoints COCO et de sa bounding box, en combinant deux indicateurs
    couramment utilises dans la litterature sur la detection de chute :
      - l'angle du torse (vecteur epaules -> hanches) par rapport a la
        verticale : proche de 0 degre = debout, proche de 90 = allonge
      - le ratio largeur/hauteur de la bounding box : > seuil = allonge
    Retourne 'debout', 'couche', ou 'indetermine' si pas assez de keypoints
    fiables pour trancher.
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
        # angle par rapport a l'axe vertical (0 = torse vertical/debout)
        torso_angle = math.degrees(math.atan2(abs(dx), abs(dy) + 1e-6))

    bbox_aspect = (bbox_width / bbox_height) if bbox_height > 0 else 0.0

    if torso_angle is None and bbox_aspect == 0.0:
        return 'indetermine'

    is_lying = (torso_angle is not None and torso_angle > torso_angle_threshold) \
        or (bbox_aspect > bbox_aspect_threshold)

    return 'couche' if is_lying else 'debout'


def yaw_to_quaternion(yaw: float):
    """Quaternion (x, y, z, w) pour une rotation autour de Z uniquement."""
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)


def load_waypoints(filepath: str):
    with open(filepath, 'r') as f:
        data = yaml.safe_load(f)
    waypoints = data.get('waypoints', [])
    if not waypoints:
        raise ValueError(f"Aucun waypoint trouve dans {filepath}")
    return waypoints


class PatrolNavigator(BasicNavigator):
    """
    Etend BasicNavigator (deja un Node ROS2) pour y ajouter une souscription
    aux detections YOLO, utilisee pendant les pauses a chaque waypoint.
    """

    def __init__(self):
        super().__init__(node_name='patrol_navigator')

        self.declare_parameter('waypoints_file', '')
        self.declare_parameter('loop', True)
        self.declare_parameter('default_wait_time', 3.0)
        self.declare_parameter('enable_yolo_check', False)
        self.declare_parameter('yolo_detections_topic', '/yolo/detections')
        self.declare_parameter('alert_classes', ['person'])
        self.declare_parameter('pose_detections_topic', '/yolo/pose_detections')
        self.declare_parameter('poses_topic', '/yolo/poses')
        self.declare_parameter('torso_angle_threshold', 50.0)
        self.declare_parameter('bbox_aspect_threshold', 1.25)
        self.declare_parameter('max_attempts', 3)
        self.declare_parameter('enable_room_scan', True)
        self.declare_parameter('spin_time_allowance', 20.0)

        self.waypoints_file = self.get_parameter('waypoints_file').value
        self.loop = bool(self.get_parameter('loop').value)
        self.default_wait_time = float(self.get_parameter('default_wait_time').value)
        self.enable_yolo_check = bool(self.get_parameter('enable_yolo_check').value)
        yolo_topic = self.get_parameter('yolo_detections_topic').value
        alert_classes = self.get_parameter('alert_classes').value
        self.alert_classes = set(c for c in alert_classes if c)
        pose_detections_topic = self.get_parameter('pose_detections_topic').value
        poses_topic = self.get_parameter('poses_topic').value
        self.torso_angle_threshold = float(self.get_parameter('torso_angle_threshold').value)
        self.bbox_aspect_threshold = float(self.get_parameter('bbox_aspect_threshold').value)
        self.max_attempts = int(self.get_parameter('max_attempts').value)
        self.enable_room_scan = bool(self.get_parameter('enable_room_scan').value)
        self.spin_time_allowance = int(self.get_parameter('spin_time_allowance').value)

        self.latest_detections = None
        self.latest_pose_detections = None
        self.latest_poses = None

        # Dispatcher d'actions par waypoint. Pour ajouter une nouvelle action,
        # ecrire une methode _action_<nom> plus haut et l'ajouter ici.
        self.action_handlers = {
            'wait': self._action_wait,
            'yolo_check': self._action_yolo_check,
            'pose_check': self._action_pose_check,
        }

        # Souscriptions pose (toujours actives : legeres, ne coutent rien
        # si yolo_pose_node ne tourne pas)
        self.create_subscription(
            Detection2DArray, pose_detections_topic, self._pose_detections_callback, 10
        )
        self.create_subscription(
            PoseArray, poses_topic, self._poses_callback, 10
        )

        if self.enable_yolo_check:
            self.create_subscription(
                Detection2DArray, yolo_topic, self._detections_callback, 10
            )
            self.get_logger().info(f'Verification YOLO activee sur "{yolo_topic}"')

    def _detections_callback(self, msg: Detection2DArray):
        self.latest_detections = msg

    def _pose_detections_callback(self, msg: Detection2DArray):
        self.latest_pose_detections = msg

    def _poses_callback(self, msg: PoseArray):
        self.latest_poses = msg

    def make_pose(self, wp: dict) -> PoseStamped:
        pose = PoseStamped()
        pose.header.frame_id = 'map'
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x = float(wp['x'])
        pose.pose.position.y = float(wp['y'])
        qx, qy, qz, qw = yaw_to_quaternion(float(wp.get('yaw', 0.0)))
        pose.pose.orientation.x = qx
        pose.pose.orientation.y = qy
        pose.pose.orientation.z = qz
        pose.pose.orientation.w = qw
        return pose

    def default_action_for(self, wp: dict) -> str:
        """
        Determine l'action a executer pour un waypoint qui ne precise pas
        explicitement 'action' dans le YAML, pour rester compatible avec
        les fichiers de waypoints ecrits avant l'ajout de ce champ.
        """
        if 'action' in wp:
            return wp['action']
        return 'yolo_check' if self.enable_yolo_check else 'wait'

    def run_action(self, action: str, wp: dict, waypoint_name: str):
        """
        Dispatche vers le bon handler d'action. Pour ajouter une nouvelle
        action (ex. 'take_photo', 'play_sound'), ecrire une methode
        _action_<nom> puis l'enregistrer dans self.action_handlers.
        """
        handler = self.action_handlers.get(action)
        if handler is None:
            self.get_logger().warn(
                f'[{waypoint_name}] Action inconnue "{action}", '
                f'actions disponibles : {list(self.action_handlers)}. '
                f'Utilisation de "wait" par defaut.'
            )
            handler = self.action_handlers['wait']
        handler(wp, waypoint_name)

    def _action_wait(self, wp: dict, waypoint_name: str):
        """Attend simplement sur place, sans verification particuliere."""
        wait_time = float(wp.get('wait_time', self.default_wait_time))
        self._spin_for(wait_time)
        self.get_logger().info(f'[{waypoint_name}] Pause terminee ({wait_time}s).')

    def _do_room_scan(self, waypoint_name: str):
        """
        Fait pivoter le robot sur 360 degres (comportement Nav2 'Spin')
        pour inspecter toute la piece plutot qu'un seul point de vue fixe.
        Bloque jusqu'a la fin de la rotation (ou du time_allowance).
        """
        self.get_logger().info(f'[{waypoint_name}] Inspection 360 degres en cours...')
        self.spin(spin_dist=2 * math.pi, time_allowance=self.spin_time_allowance)
        while not self.isTaskComplete():
            rclpy.spin_once(self, timeout_sec=0.2)
        spin_result = self.getResult()
        if spin_result != TaskResult.SUCCEEDED:
            self.get_logger().warn(f'[{waypoint_name}] Rotation d\'inspection incomplete.')

    def _action_yolo_check(self, wp: dict, waypoint_name: str):
        """
        Inspecte la piece (rotation 360 si scan_spin, sinon pause statique)
        et journalise/alerte sur les classes vues via /yolo/detections.
        """
        self.latest_detections = None
        scan_spin = bool(wp.get('scan_spin', self.enable_room_scan))
        seen_classes = set()

        if scan_spin:
            self.get_logger().info(f'[{waypoint_name}] Inspection 360 degres en cours...')
            self.spin(spin_dist=2 * math.pi, time_allowance=self.spin_time_allowance)
            while not self.isTaskComplete():
                rclpy.spin_once(self, timeout_sec=0.2)
                if self.latest_detections:
                    for det in self.latest_detections.detections:
                        if det.results:
                            seen_classes.add(det.results[0].hypothesis.class_id)
        else:
            wait_time = float(wp.get('wait_time', self.default_wait_time))
            self._spin_for(wait_time)
            if self.latest_detections:
                for det in self.latest_detections.detections:
                    if det.results:
                        seen_classes.add(det.results[0].hypothesis.class_id)

        alerts = seen_classes & self.alert_classes
        if alerts:
            self.get_logger().warn(f'[{waypoint_name}] ALERTE : detecte {sorted(alerts)}')
        elif seen_classes:
            self.get_logger().info(f'[{waypoint_name}] Detections : {sorted(seen_classes)}')
        else:
            self.get_logger().info(f'[{waypoint_name}] Aucune detection.')

    def _action_pose_check(self, wp: dict, waypoint_name: str):
        """
        Inspecte la piece (rotation 360 si scan_spin, sinon pause statique)
        et classifie chaque personne vue comme 'debout' ou 'couche', a
        partir de yolo_pose_node (/yolo/pose_detections + /yolo/poses).
        Le pire statut observe pendant le scan est retenu (une personne
        vue couchee a un instant du scan reste une alerte, meme si elle
        n'est plus dans le champ de vision a la fin de la rotation).
        """
        self.latest_pose_detections = None
        self.latest_poses = None
        scan_spin = bool(wp.get('scan_spin', self.enable_room_scan))
        worst_statuses = set()
        any_person_seen = False

        def sample_once():
            nonlocal any_person_seen
            if self.latest_pose_detections is None or not self.latest_pose_detections.detections:
                return
            if self.latest_poses is None:
                return
            n_people = len(self.latest_pose_detections.detections)
            expected_kpts = n_people * KEYPOINTS_PER_PERSON
            if len(self.latest_poses.poses) < expected_kpts:
                return
            any_person_seen = True
            for i, detection in enumerate(self.latest_pose_detections.detections):
                person_kpts = [
                    (p.position.x, p.position.y, p.position.z)
                    for p in self.latest_poses.poses[i * KEYPOINTS_PER_PERSON:(i + 1) * KEYPOINTS_PER_PERSON]
                ]
                status = classify_posture(
                    person_kpts, detection.bbox.size_x, detection.bbox.size_y,
                    self.torso_angle_threshold, self.bbox_aspect_threshold,
                )
                worst_statuses.add(status)

        if scan_spin:
            self.get_logger().info(f'[{waypoint_name}] Inspection 360 degres en cours...')
            self.spin(spin_dist=2 * math.pi, time_allowance=self.spin_time_allowance)
            while not self.isTaskComplete():
                rclpy.spin_once(self, timeout_sec=0.2)
                sample_once()
        else:
            wait_time = float(wp.get('wait_time', self.default_wait_time))
            start = time.time()
            while time.time() - start < wait_time:
                rclpy.spin_once(self, timeout_sec=0.2)
                sample_once()

        if not any_person_seen:
            self.get_logger().info(f'[{waypoint_name}] Aucune personne detectee (pose).')
        elif 'couche' in worst_statuses:
            self.get_logger().warn(f'[{waypoint_name}] ALERTE : personne couchee detectee !')
        elif worst_statuses == {'debout'}:
            self.get_logger().info(f'[{waypoint_name}] Personne(s) debout, situation normale.')
        else:
            self.get_logger().info(f'[{waypoint_name}] Statuts observes : {sorted(worst_statuses)}')

    def _spin_for(self, duration: float):
        """Laisse tourner les callbacks (dont /yolo/detections) pendant duration secondes."""
        start = time.time()
        while time.time() - start < duration:
            rclpy.spin_once(self, timeout_sec=0.2)


def main(args=None):
    rclpy.init(args=args)
    navigator = PatrolNavigator()

    if not navigator.waypoints_file:
        navigator.get_logger().error(
            'Parametre "waypoints_file" non renseigne. '
            'Lance avec -p waypoints_file:=/chemin/vers/waypoints.yaml'
        )
        navigator.destroy_node()
        rclpy.shutdown()
        return

    try:
        waypoints = load_waypoints(navigator.waypoints_file)
    except Exception as exc:
        navigator.get_logger().error(f'Echec du chargement des waypoints : {exc}')
        navigator.destroy_node()
        rclpy.shutdown()
        return

    navigator.get_logger().info(f'{len(waypoints)} waypoints charges depuis {navigator.waypoints_file}')
    navigator.get_logger().info('Attente que Nav2 soit actif...')
    navigator.waitUntilNav2Active()
    navigator.get_logger().info('Nav2 actif. Debut de la patrouille.')

    try:
        first_pass = True
        while rclpy.ok() and (first_pass or navigator.loop):
            first_pass = False

            for wp in waypoints:
                name = wp.get('name', f'({wp["x"]}, {wp["y"]})')
                pose = navigator.make_pose(wp)

                result = None
                for attempt in range(1, navigator.max_attempts + 1):
                    navigator.get_logger().info(
                        f'Direction : {name} (tentative {attempt}/{navigator.max_attempts})'
                    )
                    navigator.goToPose(pose)

                    while not navigator.isTaskComplete():
                        rclpy.spin_once(navigator, timeout_sec=0.2)

                    result = navigator.getResult()
                    if result == TaskResult.SUCCEEDED:
                        break
                    navigator.get_logger().warn(
                        f'Echec (tentative {attempt}/{navigator.max_attempts}) vers : {name}'
                    )

                if result == TaskResult.SUCCEEDED:
                    navigator.get_logger().info(f'Arrive a : {name}')
                    action = navigator.default_action_for(wp)
                    navigator.run_action(action, wp, name)
                elif result == TaskResult.CANCELED:
                    navigator.get_logger().warn(f'Trajet annule vers : {name}')
                else:
                    navigator.get_logger().error(
                        f'Abandon apres {navigator.max_attempts} tentatives vers : {name}'
                    )

    except KeyboardInterrupt:
        navigator.get_logger().info('Patrouille interrompue par utilisateur.')

    navigator.lifecycleShutdown()
    navigator.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()