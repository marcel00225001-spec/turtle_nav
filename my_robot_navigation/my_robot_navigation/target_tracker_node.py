#!/usr/bin/env python3
"""
target_tracker_node : suivi d'une cible (personne, animal ou objet) avec YOLOv8n.

Le node passe par deux phases :
  1) DEFINITION de la cible
       - mode "manuel" : l'operateur choisit la cible
                           * clic de souris sur une boite dans la fenetre OpenCV
                           * ou topic  target_tracker/select_id  (std_msgs/Int32 = ID de suivi)
       - mode "auto"   : le node verrouille tout seul une cible selon une strategie
                         (largest | center | confident) apres `lock_frames` frames
                         consecutives stables
  2) SUIVI de la cible verrouillee (ByteTrack integre a Ultralytics), avec
     re-identification par histogramme couleur si l'ID est perdu / change.

Le mode est choisi au lancement :
  ros2 run my_robot_navigation target_tracker_node --ros-args \
      -p definition_mode:=auto   -p target_classes:="['person']" -p auto_strategy:=largest
  ros2 run my_robot_navigation target_tracker_node --ros-args \
      -p definition_mode:=manual -p target_classes:="['any']"

Valeurs possibles pour target_classes :
  noms COCO ('person', 'dog', 'bottle', ...), 'animals' (oiseau, chat, chien, cheval,
  mouton, vache, elephant, ours, zebre, girafe) ou 'any' (aucun filtre).

Sorties :
  target_tracker/target           vision_msgs/Detection2DArray  (1 detection si suivi, sinon vide)
  target_tracker/state            std_msgs/String               (DEFINING | TRACKING | LOST)
  target_tracker/image_annotated  sensor_msgs/Image             (si abonne)
  target_tracker/cmd_vel          geometry_msgs/Twist           (si follow_enabled:=true)

Entrees :
  <image_topic>                   sensor_msgs/Image (defaut /camera/image_raw)
  target_tracker/select_id        std_msgs/Int32 (selection manuelle sans interface)
  <scan_topic>                    sensor_msgs/LaserScan (defaut /scan) : securite LiDAR du suivi
Service :
  target_tracker/reset            std_srvs/Trigger (retour a la phase de definition)

Touches dans la fenetre : 'r' = reset, 'q' ou Echap = fermer la fenetre.
Le node n'utilise pas cv_bridge (conversion Image <-> numpy faite a la main) pour
eviter les conflits NumPy 1.x / 2.x.
"""

from enum import Enum

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import Int32, String
from std_srvs.srv import Trigger
from ultralytics import YOLO
from vision_msgs.msg import (Detection2D, Detection2DArray,
                             ObjectHypothesisWithPose)

COCO_ANIMALS = ['bird', 'cat', 'dog', 'horse', 'sheep',
                'cow', 'elephant', 'bear', 'zebra', 'giraffe']
WINDOW_NAME = 'target_tracker'


class State(Enum):
    DEFINING = 'DEFINING'
    TRACKING = 'TRACKING'
    LOST = 'LOST'


class Det:
    """Une detection YOLO (avec ID de suivi eventuel)."""
    __slots__ = ('tid', 'cid', 'name', 'conf', 'x1', 'y1', 'x2', 'y2')

    def __init__(self, tid, cid, name, conf, x1, y1, x2, y2):
        self.tid, self.cid, self.name, self.conf = tid, cid, name, conf
        self.x1, self.y1, self.x2, self.y2 = x1, y1, x2, y2

    @property
    def cx(self):
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self):
        return 0.5 * (self.y1 + self.y2)

    @property
    def w(self):
        return self.x2 - self.x1

    @property
    def h(self):
        return self.y2 - self.y1

    @property
    def area(self):
        return max(self.w, 0.0) * max(self.h, 0.0)


def iou(a, b):
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def imgmsg_to_bgr(msg):
    """sensor_msgs/Image -> ndarray BGR (sans cv_bridge)."""
    enc = msg.encoding.lower()
    channels = {'bgr8': 3, 'rgb8': 3, 'mono8': 1, 'bgra8': 4, 'rgba8': 4}.get(enc)
    if channels is None:
        raise ValueError(f"encodage image non supporte : {msg.encoding}")
    arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    arr = np.ascontiguousarray(arr[:, :msg.width * channels]).reshape(
        msg.height, msg.width, channels)
    if enc == 'bgr8':
        return arr
    if enc == 'rgb8':
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    if enc == 'mono8':
        return cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2BGR)
    if enc == 'bgra8':
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)


def bgr_to_imgmsg(bgr, header):
    msg = Image()
    msg.header = header
    msg.height, msg.width = bgr.shape[:2]
    msg.encoding = 'bgr8'
    msg.is_bigendian = 0
    msg.step = msg.width * 3
    msg.data = np.ascontiguousarray(bgr).tobytes()
    return msg


def set_bbox(bbox, cx, cy, w, h):
    """Compatible vision_msgs 4.x (center.position) et anciennes versions (center.x)."""
    try:
        bbox.center.position.x = float(cx)
        bbox.center.position.y = float(cy)
    except AttributeError:
        bbox.center.x = float(cx)
        bbox.center.y = float(cy)
    bbox.size_x = float(w)
    bbox.size_y = float(h)


class TargetTrackerNode(Node):

    def __init__(self):
        super().__init__('target_tracker_node')

        # ---------------- Parametres ----------------
        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter('model_path', 'yolov8n.pt')
        self.declare_parameter('device', '')
        self.declare_parameter('imgsz', 640)
        self.declare_parameter('conf', 0.4)
        self.declare_parameter('tracker', 'bytetrack.yaml')
        self.declare_parameter('process_rate', 15.0)

        self.declare_parameter('definition_mode', 'manual')   # manual | auto
        self.declare_parameter('target_classes', ['person'])
        self.declare_parameter('auto_strategy', 'largest')    # largest | center | confident
        self.declare_parameter('lock_frames', 8)
        self.declare_parameter('lost_timeout', 3.0)
        self.declare_parameter('reid_threshold', 0.55)
        self.declare_parameter('redefine_on_loss', True)
        self.declare_parameter('show_window', True)

        self.declare_parameter('follow_enabled', False)
        self.declare_parameter('desired_height_ratio', 0.6)
        self.declare_parameter('k_angular', 1.2)
        self.declare_parameter('k_linear', 1.0)
        self.declare_parameter('max_linear', 0.25)
        self.declare_parameter('max_angular', 1.0)

        # Securite LiDAR (limite l'avance selon l'obstacle le plus proche devant)
        self.declare_parameter('scan_topic', '/scan')
        self.declare_parameter('use_lidar_safety', True)
        self.declare_parameter('stop_distance', 0.50)     # m : arret complet
        self.declare_parameter('slow_distance', 1.00)     # m : debut du ralentissement
        self.declare_parameter('safety_cone_deg', 25.0)   # demi-angle du cone avant

        p = lambda name: self.get_parameter(name).value  # noqa: E731
        self.image_topic = p('image_topic')
        self.conf = float(p('conf'))
        self.imgsz = int(p('imgsz'))
        self.tracker = p('tracker')
        self.device = p('device')

        self.mode = str(p('definition_mode')).lower()
        if self.mode not in ('auto', 'manual'):
            self.get_logger().warn(
                f"definition_mode '{self.mode}' invalide -> 'manual'")
            self.mode = 'manual'
        self.auto_strategy = str(p('auto_strategy')).lower()
        if self.auto_strategy not in ('largest', 'center', 'confident'):
            self.get_logger().warn(
                f"auto_strategy '{self.auto_strategy}' invalide -> 'largest'")
            self.auto_strategy = 'largest'
        self.lock_frames = max(1, int(p('lock_frames')))
        self.lost_timeout = float(p('lost_timeout'))
        self.reid_threshold = float(p('reid_threshold'))
        self.redefine_on_loss = bool(p('redefine_on_loss'))
        self.show_window = bool(p('show_window'))

        self.follow_enabled = bool(p('follow_enabled'))
        self.desired_h = float(p('desired_height_ratio'))
        self.k_ang = float(p('k_angular'))
        self.k_lin = float(p('k_linear'))
        self.max_lin = float(p('max_linear'))
        self.max_ang = float(p('max_angular'))

        self.use_lidar = bool(p('use_lidar_safety'))
        self.stop_d = float(p('stop_distance'))
        self.slow_d = float(p('slow_distance'))
        if self.slow_d <= self.stop_d:
            self.get_logger().warn(
                "slow_distance <= stop_distance : slow_distance = stop_distance + 0.5")
            self.slow_d = self.stop_d + 0.5
        self.cone = float(np.deg2rad(float(p('safety_cone_deg'))))

        # ---------------- Modele YOLO ----------------
        self.get_logger().info(f"Chargement du modele {p('model_path')} ...")
        self.model = YOLO(p('model_path'))
        self.class_ids = self._resolve_classes(list(p('target_classes')))
        self.class_filter = sorted(self.class_ids) if self.class_ids else None
        allowed = ('toutes' if self.class_ids is None else
                   ', '.join(self.model.names[i] for i in self.class_filter))
        self.get_logger().info(f"Classes suivies : {allowed}")

        # ---------------- Etat ----------------
        self.state = State.DEFINING
        self.target_id = None
        self.target_cid = None
        self.target_name = ''
        self.ref_hist = None
        self._last_det = None
        self._lost_since = None
        self._cand_id = None
        self._cand_count = 0
        self._pending_id = None
        self._pending_click = None
        self._frame = None          # (bgr, header)
        self._window_ready = False
        self._front_min = None      # distance mini devant (LiDAR)
        self._scan_time = 0.0
        self._moving = False        # vrai si une commande non nulle a ete envoyee

        # ---------------- ROS I/O ----------------
        self.create_subscription(Image, self.image_topic, self._image_cb,
                                 qos_profile_sensor_data)
        self.create_subscription(Int32, 'target_tracker/select_id',
                                 self._select_id_cb, 10)
        self.create_subscription(LaserScan, p('scan_topic'), self._scan_cb,
                                 qos_profile_sensor_data)
        self.pub_target = self.create_publisher(
            Detection2DArray, 'target_tracker/target', 10)
        self.pub_state = self.create_publisher(
            String, 'target_tracker/state', 10)
        self.pub_img = self.create_publisher(
            Image, 'target_tracker/image_annotated', 1)
        self.pub_cmd = self.create_publisher(
            Twist, 'target_tracker/cmd_vel', 10)
        self.create_service(Trigger, 'target_tracker/reset', self._reset_srv)

        self.create_timer(1.0 / max(float(p('process_rate')), 1.0), self._process)

        if self.mode == 'manual':
            self.get_logger().info(
                "Mode MANUEL : cliquez sur une cible dans la fenetre, ou publiez "
                "son ID sur target_tracker/select_id.")
        else:
            self.get_logger().info(
                f"Mode AUTO : strategie '{self.auto_strategy}', verrouillage apres "
                f"{self.lock_frames} frames stables.")

    # ======================================================================
    # Callbacks ROS
    # ======================================================================
    def _image_cb(self, msg):
        try:
            self._frame = (imgmsg_to_bgr(msg), msg.header)
        except ValueError as e:
            self.get_logger().error(str(e), throttle_duration_sec=5.0)

    def _select_id_cb(self, msg):
        self._pending_id = int(msg.data)

    def _reset_srv(self, _req, res):
        self._reset_to_defining('service reset')
        res.success = True
        res.message = 'Retour a la phase de definition'
        return res

    def _on_mouse(self, event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self._pending_click = (x, y)

    # ======================================================================
    # Classes
    # ======================================================================
    def _resolve_classes(self, names):
        name2id = {v.lower(): k for k, v in self.model.names.items()}
        ids = set()
        for n in names:
            n = str(n).strip().lower()
            if n in ('any', 'all', '*'):
                return None
            if n in ('animals', 'animal'):
                ids |= {name2id[a] for a in COCO_ANIMALS if a in name2id}
            elif n in name2id:
                ids.add(name2id[n])
            else:
                self.get_logger().warn(f"Classe inconnue ignoree : '{n}'")
        if not ids:
            self.get_logger().warn("Aucune classe valide -> 'person' par defaut")
            ids = {name2id['person']}
        return ids

    # ======================================================================
    # Boucle principale
    # ======================================================================
    def _process(self):
        if self._frame is None:
            return
        frame, header = self._frame
        self._frame = None
        H, W = frame.shape[:2]

        kwargs = dict(persist=True, conf=self.conf, imgsz=self.imgsz,
                      tracker=self.tracker, classes=self.class_filter,
                      verbose=False)
        if self.device:
            kwargs['device'] = self.device
        results = self.model.track(frame, **kwargs)
        dets = self._parse(results[0])

        now = self.get_clock().now().nanoseconds * 1e-9
        self._update_state(dets, frame, now, W, H)

        self.pub_state.publish(String(data=self.state.value))
        self._publish_target(header)
        self._follow(W, H)
        self._show(frame, dets, header, now)

    def _parse(self, result):
        dets = []
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return dets
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        ids = (boxes.id.cpu().numpy().astype(int)
               if boxes.id is not None else [None] * len(xyxy))
        for (x1, y1, x2, y2), c, k, i in zip(xyxy, conf, cls, ids):
            dets.append(Det(None if i is None else int(i), int(k),
                            self.model.names[int(k)], float(c),
                            float(x1), float(y1), float(x2), float(y2)))
        return dets

    # ======================================================================
    # Machine d'etats
    # ======================================================================
    def _update_state(self, dets, frame, now, W, H):
        # Selection explicite (clic / topic) : valable dans les deux modes,
        # et permet de changer de cible en cours de suivi.
        if self._handle_manual_selection(dets, frame):
            return
        if self.state == State.DEFINING:
            if self.mode == 'auto':
                self._auto_define(dets, frame, W, H)
        else:
            self._track(dets, frame, now)

    def _handle_manual_selection(self, dets, frame):
        chosen = None
        if self._pending_id is not None:
            chosen = next((d for d in dets if d.tid == self._pending_id), None)
            if chosen is None:
                self.get_logger().warn(
                    f"ID {self._pending_id} non visible actuellement")
            self._pending_id = None
        if chosen is None and self._pending_click is not None:
            x, y = self._pending_click
            self._pending_click = None
            inside = [d for d in dets if d.tid is not None
                      and d.x1 <= x <= d.x2 and d.y1 <= y <= d.y2]
            if inside:
                chosen = min(inside, key=lambda d: d.area)
        if chosen is None:
            return False
        self._lock(chosen, frame, 'selection manuelle')
        return True

    def _auto_define(self, dets, frame, W, H):
        cands = [d for d in dets if d.tid is not None]
        if not cands:
            self._cand_id, self._cand_count = None, 0
            return
        current = next((d for d in cands if d.tid == self._cand_id), None)
        if current is not None:
            self._cand_count += 1
        else:
            if self.auto_strategy == 'center':
                current = min(cands, key=lambda d: (d.cx - W / 2) ** 2
                              + (d.cy - H / 2) ** 2)
            elif self.auto_strategy == 'confident':
                current = max(cands, key=lambda d: d.conf)
            else:
                current = max(cands, key=lambda d: d.area)
            self._cand_id, self._cand_count = current.tid, 1
        if self._cand_count >= self.lock_frames:
            self._lock(current, frame, f"auto ({self.auto_strategy})")

    def _lock(self, det, frame, how):
        self.target_id = det.tid
        self.target_cid = det.cid
        self.target_name = det.name
        self.ref_hist = self._signature(frame, det)
        self._last_det = det
        self._lost_since = None
        self._cand_id, self._cand_count = None, 0
        self.state = State.TRACKING
        self.get_logger().info(
            f"Cible definie [{how}] : {det.name} #{det.tid} (conf {det.conf:.2f})")

    def _track(self, dets, frame, now):
        match = next((d for d in dets if d.tid == self.target_id), None)
        if match is not None:
            if self.state == State.LOST:
                self.get_logger().info("Cible retrouvee")
            self.state = State.TRACKING
            self._lost_since = None
            self._last_det = match
            sig = self._signature(frame, match)
            if sig is not None:
                self.ref_hist = (sig if self.ref_hist is None else
                                 (0.9 * self.ref_hist + 0.1 * sig)
                                 ).astype(np.float32)
            return

        if self.state != State.LOST:
            self.state = State.LOST
            self._lost_since = now
            self.get_logger().warn("Cible perdue, tentative de re-identification")

        cand = self._reacquire(dets, frame)
        if cand is not None:
            self.get_logger().info(
                f"Cible re-identifiee : ancien ID #{self.target_id} -> #{cand.tid}")
            self.target_id = cand.tid
            self._last_det = cand
            self.state = State.TRACKING
            self._lost_since = None
            return

        if (self.redefine_on_loss and self._lost_since is not None
                and now - self._lost_since > self.lost_timeout):
            self._reset_to_defining('timeout de perte')

    def _reacquire(self, dets, frame):
        if self.ref_hist is None:
            return None
        best, best_score = None, -1.0
        for d in dets:
            if d.tid is None or d.tid == self.target_id or d.cid != self.target_cid:
                continue
            sig = self._signature(frame, d)
            if sig is None:
                continue
            corr = cv2.compareHist(self.ref_hist, sig, cv2.HISTCMP_CORREL)
            if corr < self.reid_threshold:
                continue
            score = corr + (0.5 * iou(d, self._last_det) if self._last_det else 0.0)
            if score > best_score:
                best, best_score = d, score
        return best

    def _reset_to_defining(self, reason):
        self.get_logger().info(f"Retour a la definition de cible ({reason})")
        self.state = State.DEFINING
        self.target_id = None
        self.target_cid = None
        self.target_name = ''
        self.ref_hist = None
        self._last_det = None
        self._lost_since = None
        self._cand_id, self._cand_count = None, 0
        self._pending_id, self._pending_click = None, None
        if self.follow_enabled and self._moving:
            self.pub_cmd.publish(Twist())
            self._moving = False

    # ======================================================================
    # Signature d'apparence (histogramme HSV) pour la re-identification
    # ======================================================================
    @staticmethod
    def _signature(frame, det):
        H, W = frame.shape[:2]
        mx, my = 0.15 * det.w, 0.15 * det.h   # on retire les bords (fond)
        x1, y1 = max(int(det.x1 + mx), 0), max(int(det.y1 + my), 0)
        x2, y2 = min(int(det.x2 - mx), W), min(int(det.y2 - my), H)
        if x2 - x1 < 6 or y2 - y1 < 6:
            return None
        hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
        return hist

    # ======================================================================
    # Sorties
    # ======================================================================
    def _publish_target(self, header):
        arr = Detection2DArray()
        arr.header = header
        if self.state == State.TRACKING and self._last_det is not None:
            d = self._last_det
            det = Detection2D()
            det.header = header
            det.id = str(d.tid)
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = d.name
            hyp.hypothesis.score = d.conf
            det.results.append(hyp)
            set_bbox(det.bbox, d.cx, d.cy, d.w, d.h)
            arr.detections.append(det)
        self.pub_target.publish(arr)

    def _scan_cb(self, msg):
        """Distance minimale dans le cone avant du robot (+x de base_link)."""
        r = np.asarray(msg.ranges, dtype=np.float32)
        ang = msg.angle_min + np.arange(len(r)) * msg.angle_increment
        ang = np.arctan2(np.sin(ang), np.cos(ang))             # [-pi, pi]
        ok = ((np.abs(ang) <= self.cone) & np.isfinite(r)
              & (r >= msg.range_min) & (r <= msg.range_max))
        self._front_min = float(r[ok].min()) if ok.any() else float('inf')
        self._scan_time = self.get_clock().now().nanoseconds * 1e-9

    def _follow(self, W, H):
        """Commande proportionnelle avec limitation de l'avance par le LiDAR."""
        if not self.follow_enabled:
            return
        if self.state == State.TRACKING and self._last_det is not None:
            d = self._last_det
            cmd = Twist()
            err_x = (d.cx - W / 2.0) / (W / 2.0)               # >0 : cible a droite
            if abs(err_x) > 0.05:
                cmd.angular.z = float(np.clip(-self.k_ang * err_x,
                                              -self.max_ang, self.max_ang))
            err_h = self.desired_h - d.h / H                    # >0 : cible trop loin
            cmd.linear.x = float(np.clip(self.k_lin * err_h, 0.0, self.max_lin))

            if self.use_lidar:
                now = self.get_clock().now().nanoseconds * 1e-9
                if self._front_min is None or now - self._scan_time > 0.5:
                    scale = 0.0                                 # pas de scan recent
                else:
                    scale = float(np.clip(
                        (self._front_min - self.stop_d) / (self.slow_d - self.stop_d),
                        0.0, 1.0))
                cmd.linear.x *= scale

            self.pub_cmd.publish(cmd)
            self._moving = True
        elif self._moving:
            self.pub_cmd.publish(Twist())                       # un seul stop a la perte
            self._moving = False

    # ======================================================================
    # Affichage
    # ======================================================================
    def _banner(self):
        if self.state == State.DEFINING:
            if self.mode == 'auto':
                return (f"DEFINITION (auto/{self.auto_strategy}) : "
                        f"verrouillage {self._cand_count}/{self.lock_frames}")
            return "DEFINITION (manuel) : cliquez sur une cible"
        if self.state == State.TRACKING:
            return f"SUIVI : {self.target_name} #{self.target_id}"
        return "CIBLE PERDUE - recherche..."

    def _annotate(self, frame, dets):
        out = frame.copy()
        for d in dets:
            is_target = (self.state == State.TRACKING and d.tid == self.target_id)
            color = (0, 255, 0) if is_target else (170, 170, 170)
            cv2.rectangle(out, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)),
                          color, 3 if is_target else 1)
            label = d.name + ('' if d.tid is None else f" #{d.tid}") + f" {d.conf:.2f}"
            cv2.putText(out, label, (int(d.x1), max(int(d.y1) - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        banner = self._banner()
        cv2.rectangle(out, (0, 0), (out.shape[1], 26), (0, 0, 0), -1)
        cv2.putText(out, banner, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 255, 255), 1, cv2.LINE_AA)
        return out

    def _show(self, frame, dets, header, _now):
        need_img = self.pub_img.get_subscription_count() > 0
        if not (need_img or self.show_window):
            return
        out = self._annotate(frame, dets)
        if need_img:
            self.pub_img.publish(bgr_to_imgmsg(out, header))
        if not self.show_window:
            return
        try:
            if not self._window_ready:
                cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
                cv2.setMouseCallback(WINDOW_NAME, self._on_mouse)
                self._window_ready = True
            cv2.imshow(WINDOW_NAME, out)
            key = cv2.waitKey(1) & 0xFF
        except cv2.error as e:
            self.get_logger().warn(
                f"Fenetre OpenCV indisponible ({e}). Utilisez "
                f"target_tracker/select_id pour la selection manuelle.")
            self.show_window = False
            return
        if key == ord('r'):
            self._reset_to_defining('touche r')
        elif key in (ord('q'), 27):
            cv2.destroyWindow(WINDOW_NAME)
            self.show_window = False


def main(args=None):
    rclpy.init(args=args)
    node = TargetTrackerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()