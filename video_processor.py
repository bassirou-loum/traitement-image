import os
# Désactiver le GPU de mediapipe avant tout import pour éviter le segfault
# avec face_recognition/dlib sur macOS (conflit contexte OpenGL/mémoire)
os.environ["MEDIAPIPE_DISABLE_GPU"] = "1"

import cv2
import numpy as np
import json
import threading
import time
import face_recognition
import mediapipe as mp

from database import get_all_persons, mark_attendance, is_present_today

# Verrou global : empêche mediapipe et face_recognition de tourner simultanément
_inference_lock = threading.Lock()


class VideoProcessor:
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.mp_draw = mp.solutions.drawing_utils
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=0,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        self._lock = threading.Lock()
        self.known_encodings = []
        self.known_names = []
        self.known_ids = []
        self.reload_faces()

        # Cooldown: don't re-mark the same person within 5 seconds
        self._recently_marked = {}
        self._frame_count = 0
        self._last_detections = []

    def reload_faces(self):
        persons = get_all_persons()
        encs, names, ids = [], [], []
        for p in persons:
            encs.append(np.array(json.loads(p['face_encoding'])))
            names.append(p['name'])
            ids.append(p['id'])
        with self._lock:
            self.known_encodings = encs
            self.known_names = names
            self.known_ids = ids

    # ------------------------------------------------------------------
    # Pose helpers
    # ------------------------------------------------------------------

    def _is_hand_raised(self, landmarks):
        """Return True if either wrist is visibly above the corresponding shoulder."""
        MP = self.mp_pose.PoseLandmark
        lm = landmarks
        try:
            rw = lm[MP.RIGHT_WRIST.value]
            rs = lm[MP.RIGHT_SHOULDER.value]
            lw = lm[MP.LEFT_WRIST.value]
            ls = lm[MP.LEFT_SHOULDER.value]

            # In MediaPipe normalized coords y=0 is top, y=1 is bottom.
            # "Raised" means wrist y < shoulder y by at least a threshold.
            r_raised = (rw.visibility > 0.5 and rs.visibility > 0.5
                        and (rs.y - rw.y) > 0.12)
            l_raised = (lw.visibility > 0.5 and ls.visibility > 0.5
                        and (ls.y - lw.y) > 0.12)
            return r_raised or l_raised
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Attendance mode
    # ------------------------------------------------------------------

    def process_attendance(self, frame):
        self._frame_count += 1
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # --- Pose detection (mediapipe, sous verrou) ---
        with _inference_lock:
            pose_result = self.pose.process(rgb)

        hand_raised = False
        if pose_result.pose_landmarks:
            hand_raised = self._is_hand_raised(pose_result.pose_landmarks.landmark)
            spec = self.mp_draw.DrawingSpec
            self.mp_draw.draw_landmarks(
                frame,
                pose_result.pose_landmarks,
                self.mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=spec(color=(245, 117, 66), thickness=2, circle_radius=2),
                connection_drawing_spec=spec(color=(245, 66, 230), thickness=2),
            )

        # --- Face recognition (dlib, sous verrou, toutes les 3 frames) ---
        if self._frame_count % 3 == 0:
            small = cv2.resize(rgb, (0, 0), fx=0.5, fy=0.5)
            with _inference_lock:
                locations = face_recognition.face_locations(small, model='hog')
                encodings = face_recognition.face_encodings(small, locations)

            with self._lock:
                k_encs = list(self.known_encodings)
                k_names = list(self.known_names)
                k_ids = list(self.known_ids)

            detections = []
            for (top, right, bottom, left), enc in zip(locations, encodings):
                # Scale back to original resolution
                top, right, bottom, left = top * 2, right * 2, bottom * 2, left * 2

                name, pid = "Inconnu", None
                if k_encs:
                    dists = face_recognition.face_distance(k_encs, enc)
                    best = int(np.argmin(dists))
                    if dists[best] < 0.6:
                        name = k_names[best]
                        pid = k_ids[best]

                present = bool(pid and is_present_today(pid))

                # Auto-mark attendance when hand is raised
                if pid and hand_raised and not present:
                    now = time.time()
                    if now - self._recently_marked.get(pid, 0) > 5:
                        mark_attendance(pid)
                        self._recently_marked[pid] = now
                        present = True

                detections.append((top, right, bottom, left, name, pid, present))

            self._last_detections = detections

        # --- Draw cached detection boxes ---
        for (top, right, bottom, left, name, pid, present) in self._last_detections:
            if present:
                color = (0, 200, 0)       # green
                status = "PRESENT"
            elif pid:
                color = (0, 165, 255)     # orange
                status = "Levez la main"
            else:
                color = (60, 60, 220)     # red
                status = "Non enregistre"

            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.rectangle(frame, (left, bottom - 30), (right, bottom), color, cv2.FILLED)
            cv2.putText(frame, name, (left + 4, bottom - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(frame, status, (left, top - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # --- Status banner (top-left) ---
        banner_color = (0, 200, 0) if hand_raised else (80, 80, 80)
        banner_text = "MAIN LEVEE!" if hand_raised else "En attente..."
        cv2.rectangle(frame, (0, 0), (300, 48), (20, 20, 20), cv2.FILLED)
        cv2.putText(frame, banner_text, (10, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.95, banner_color, 2)

        return frame

    # ------------------------------------------------------------------
    # Counter mode
    # ------------------------------------------------------------------

    def process_counter(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        small = cv2.resize(rgb, (0, 0), fx=0.5, fy=0.5)
        with _inference_lock:
            locations = face_recognition.face_locations(small, model='hog')
        count = len(locations)

        for (top, right, bottom, left) in locations:
            top, right, bottom, left = top * 2, right * 2, bottom * 2, left * 2
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 100), 2)
            cv2.rectangle(frame, (left, top - 28), (right, top), (0, 255, 100), cv2.FILLED)
            cv2.putText(frame, "Personne", (left + 4, top - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        # Large counter overlay
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (w, 65), (20, 20, 20), cv2.FILLED)
        cv2.putText(frame, f"Personnes detectees: {count}",
                    (12, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 100), 2)

        return frame, count
