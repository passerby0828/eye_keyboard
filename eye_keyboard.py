import time
import collections
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np

try:
    import pyautogui
except ImportError:
    pyautogui = None

try:
    import winsound
except ImportError:
    winsound = None


# =========================
# Adjustable runtime flags
# =========================
CALIBRATION_MODE = True
CAMERA_INDEX = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
MIRROR_CAMERA = True
SHOW_DEBUG_TEXT = True
ENABLE_SYSTEM_CURSOR = False
CALIBRATION_HOLD_SECONDS = 1.8
CALIBRATION_COUNTDOWN_SECONDS = 2.0
SMOOTHING_WINDOW = 7
CURSOR_RADIUS = 12
HOVER_FLASH_SECONDS = 0.15
CLICK_FLASH_SECONDS = 0.25
EAR_THRESHOLD = 0.19
VALID_BLINK_MIN = 0.20
VALID_BLINK_MAX = 0.80
FACE_MESH_MIN_DETECTION_CONFIDENCE = 0.5
FACE_MESH_MIN_TRACKING_CONFIDENCE = 0.5
PREVIEW_SCALE = 0.28
WINDOW_NAME = "Eye Controlled Virtual Keyboard"
CALIBRATION_STABLE_RADIUS = 0.015
CALIBRATION_STABLE_SECONDS = 0.8
FREEZE_CURSOR_DURING_BLINK = True
BLINK_ANCHOR_HOLD_SECONDS = 0.28


# FaceMesh landmark indices
LEFT_IRIS = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]
LEFT_EYE_H = [33, 133]
LEFT_EYE_V1 = [159, 145]
LEFT_EYE_V2 = [158, 153]
RIGHT_EYE_H = [362, 263]
RIGHT_EYE_V1 = [386, 374]
RIGHT_EYE_V2 = [385, 380]
LEFT_EYE_BOX = [33, 133, 160, 159, 158, 157, 173, 144, 145, 153, 154, 155]
RIGHT_EYE_BOX = [362, 263, 387, 386, 385, 384, 398, 373, 374, 380, 381, 382]


def safe_beep():
    if winsound is not None:
        winsound.Beep(1400, 120)


def clamp(value, min_value, max_value):
    return max(min_value, min(max_value, value))


def point_distance(p1, p2):
    return float(np.linalg.norm(np.array(p1) - np.array(p2)))


def average_points(points):
    pts = np.array(points, dtype=np.float32)
    return float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))


def normalized_to_pixel(norm_point, width, height):
    x = int(clamp(norm_point[0], 0.0, 1.0) * width)
    y = int(clamp(norm_point[1], 0.0, 1.0) * height)
    return x, y


@dataclass
class BlinkEvent:
    clicked: bool
    duration: float
    eye_closed: bool


class MovingAverageSmoother:
    def __init__(self, window_size=5):
        self.window_size = window_size
        self.x_values = collections.deque(maxlen=window_size)
        self.y_values = collections.deque(maxlen=window_size)

    def reset(self):
        self.x_values.clear()
        self.y_values.clear()

    def update(self, x, y):
        self.x_values.append(float(x))
        self.y_values.append(float(y))
        return int(sum(self.x_values) / len(self.x_values)), int(sum(self.y_values) / len(self.y_values))


class BlinkDetector:
    def __init__(self, ear_threshold=EAR_THRESHOLD, min_duration=VALID_BLINK_MIN, max_duration=VALID_BLINK_MAX):
        self.ear_threshold = ear_threshold
        self.min_duration = min_duration
        self.max_duration = max_duration
        self.closed_since = None
        self.eye_closed = False
        self.last_valid_blink_time = 0.0

    def compute_ear(self, landmarks, width, height, indices_h, indices_v1, indices_v2):
        p_h1 = self._landmark_xy(landmarks[indices_h[0]], width, height)
        p_h2 = self._landmark_xy(landmarks[indices_h[1]], width, height)
        p_v1a = self._landmark_xy(landmarks[indices_v1[0]], width, height)
        p_v1b = self._landmark_xy(landmarks[indices_v1[1]], width, height)
        p_v2a = self._landmark_xy(landmarks[indices_v2[0]], width, height)
        p_v2b = self._landmark_xy(landmarks[indices_v2[1]], width, height)

        vertical_1 = point_distance(p_v1a, p_v1b)
        vertical_2 = point_distance(p_v2a, p_v2b)
        horizontal = max(point_distance(p_h1, p_h2), 1e-6)
        return (vertical_1 + vertical_2) / (2.0 * horizontal)

    def update(self, landmarks, width, height, timestamp):
        left_ear = self.compute_ear(landmarks, width, height, LEFT_EYE_H, LEFT_EYE_V1, LEFT_EYE_V2)
        right_ear = self.compute_ear(landmarks, width, height, RIGHT_EYE_H, RIGHT_EYE_V1, RIGHT_EYE_V2)
        ear = (left_ear + right_ear) / 2.0

        clicked = False
        duration = 0.0
        eye_closed = ear < self.ear_threshold

        if eye_closed:
            if not self.eye_closed:
                self.closed_since = timestamp
            self.eye_closed = True
        else:
            if self.eye_closed and self.closed_since is not None:
                duration = timestamp - self.closed_since
                if self.min_duration <= duration <= self.max_duration:
                    clicked = True
                    self.last_valid_blink_time = timestamp
            self.eye_closed = False
            self.closed_since = None

        return BlinkEvent(clicked=clicked, duration=duration, eye_closed=eye_closed), ear

    @staticmethod
    def _landmark_xy(landmark, width, height):
        return landmark.x * width, landmark.y * height


class CalibrationManager:
    def __init__(self, width, height, hold_seconds=CALIBRATION_HOLD_SECONDS, countdown_seconds=CALIBRATION_COUNTDOWN_SECONDS):
        self.width = width
        self.height = height
        self.hold_seconds = hold_seconds
        self.countdown_seconds = countdown_seconds
        self.targets = [
            ("TOP-LEFT", (60, 60)),
            ("TOP-RIGHT", (self.width - 60, 60)),
            ("BOTTOM-LEFT", (60, self.height - 60)),
            ("BOTTOM-RIGHT", (self.width - 60, self.height - 60)),
        ]
        self.current_index = 0
        self.samples = {name: [] for name, _ in self.targets}
        self.stage_started = time.time()
        self.recent_points = collections.deque()
        self.stable_started = None
        self.finished = False
        self.message = "Look at the highlighted corner"

    def update(self, iris_point):
        if self.finished:
            return

        now = time.time()
        elapsed = now - self.stage_started
        current_name, _ = self.targets[self.current_index]

        if elapsed < self.countdown_seconds:
            self.recent_points.clear()
            self.stable_started = None
            self.message = f"Prepare: {current_name} in {max(0.0, self.countdown_seconds - elapsed):.1f}s"
            return

        self.recent_points.append((now, iris_point))
        while self.recent_points and now - self.recent_points[0][0] > CALIBRATION_STABLE_SECONDS:
            self.recent_points.popleft()

        points_only = [point for _, point in self.recent_points]
        center = average_points(points_only)
        max_jitter = max(point_distance(point, center) for point in points_only)

        if max_jitter <= CALIBRATION_STABLE_RADIUS and len(self.recent_points) >= 3:
            if self.stable_started is None:
                self.stable_started = now
            stable_elapsed = now - self.stable_started
            remaining = max(0.0, CALIBRATION_STABLE_SECONDS - stable_elapsed)
            self.message = f"Stabilize gaze: {current_name} ({remaining:.1f}s)"
        else:
            self.stable_started = None
            jitter_text = f"{max_jitter:.3f}"
            self.message = f"Look at {current_name} and keep still"
            if SHOW_DEBUG_TEXT:
                self.message += f"  jitter={jitter_text}"
            return

        if self.stable_started is None:
            return

        if now - self.stable_started >= CALIBRATION_STABLE_SECONDS:
            self.samples[current_name].extend(points_only)
            self.current_index += 1
            self.stage_started = now
            self.recent_points.clear()
            self.stable_started = None
            if self.current_index >= len(self.targets):
                self.finished = True
                self.message = "Calibration complete"
            else:
                next_name, _ = self.targets[self.current_index]
                self.message = f"Next target: {next_name}"

    def is_complete(self):
        return self.finished and all(len(v) > 0 for v in self.samples.values())

    def build_mapping(self):
        if not self.is_complete():
            return None

        top_left = average_points(self.samples["TOP-LEFT"])
        top_right = average_points(self.samples["TOP-RIGHT"])
        bottom_left = average_points(self.samples["BOTTOM-LEFT"])
        bottom_right = average_points(self.samples["BOTTOM-RIGHT"])

        return {
            "x_min": (top_left[0] + bottom_left[0]) / 2.0,
            "x_max": (top_right[0] + bottom_right[0]) / 2.0,
            "y_min": (top_left[1] + top_right[1]) / 2.0,
            "y_max": (bottom_left[1] + bottom_right[1]) / 2.0,
        }

    def draw(self, canvas):
        overlay = canvas.copy()
        for index, (name, pos) in enumerate(self.targets):
            color = (80, 80, 80)
            radius = 22
            if index == self.current_index and not self.finished:
                color = (0, 255, 255)
                radius = 32
            cv2.circle(overlay, pos, radius, color, -1)
            cv2.putText(
                overlay,
                name,
                (pos[0] + 20, pos[1] + 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        cv2.putText(
            overlay,
            self.message,
            (40, self.height // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return overlay


class CoordinateMapper:
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.mapping = None
        self.smoother = MovingAverageSmoother(window_size=SMOOTHING_WINDOW)

    def set_mapping(self, mapping):
        self.mapping = mapping
        self.smoother.reset()

    def map_iris_to_screen(self, iris_point):
        if self.mapping is None:
            return self.width // 2, self.height // 2

        x_span = max(self.mapping["x_max"] - self.mapping["x_min"], 1e-5)
        y_span = max(self.mapping["y_max"] - self.mapping["y_min"], 1e-5)

        x_ratio = (iris_point[0] - self.mapping["x_min"]) / x_span
        y_ratio = (iris_point[1] - self.mapping["y_min"]) / y_span

        x_ratio = clamp(x_ratio, 0.0, 1.0)
        y_ratio = clamp(y_ratio, 0.0, 1.0)

        screen_x = int(x_ratio * self.width)
        screen_y = int(y_ratio * self.height)
        return self.smoother.update(screen_x, screen_y)


class VirtualKeyboardUI:
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.typed_text = ""
        self.current_word = ""
        self.confirmed_words = []
        self.hovered_key = None
        self.last_click_time = 0.0
        self.keys = self._build_layout()

    def _build_layout(self):
        keys = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["SPACE", "BACK", "CLEAR"]
        cols = 7
        rows = 5
        top_margin = 210
        side_margin = 120
        bottom_margin = 95
        gap = 14
        area_height = self.height - top_margin - bottom_margin
        key_w = (self.width - 2 * side_margin - (cols - 1) * gap) // cols
        key_h = (area_height - (rows - 1) * gap) // rows

        layout = []
        index = 0
        for row in range(rows):
            for col in range(cols):
                if index >= len(keys):
                    break
                label = keys[index]
                x = side_margin + col * (key_w + gap)
                y = top_margin + row * (key_h + gap)
                layout.append(
                    {
                        "label": label,
                        "rect": (x, y, key_w, key_h),
                    }
                )
                index += 1
        return layout

    def key_at(self, x, y):
        for key in self.keys:
            rx, ry, rw, rh = key["rect"]
            if rx <= x <= rx + rw and ry <= y <= ry + rh:
                return key
        return None

    def clear_text(self):
        self.typed_text = ""
        self.current_word = ""
        self.confirmed_words = []

    def click_key(self, key):
        if key is None:
            return
        label = key["label"]
        if label == "SPACE":
            if self.current_word:
                self.confirmed_words.append(self.current_word)
                self.typed_text += " "
                self.current_word = ""
        elif label == "BACK":
            self._handle_backspace()
        elif label == "CLEAR":
            self.clear_text()
        else:
            self.typed_text += label
            self.current_word += label
        self.last_click_time = time.time()
        safe_beep()

    def _handle_backspace(self):
        if not self.typed_text:
            return

        removed_char = self.typed_text[-1]
        self.typed_text = self.typed_text[:-1]

        if removed_char == " ":
            if self.confirmed_words:
                self.current_word = self.confirmed_words.pop()
        elif self.current_word:
            self.current_word = self.current_word[:-1]

    def draw(self, canvas, cursor_pos, blink_event, ear, preview_frame=None, iris_px=None):
        cv2.rectangle(canvas, (0, 0), (self.width, 130), (24, 24, 24), -1)
        self._draw_word_panel(canvas)
        display_text = self.typed_text if self.typed_text else "TEXT OUTPUT"
        cv2.putText(
            canvas,
            display_text[-45:],
            (40, 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        current_time = time.time()
        self.hovered_key = self.key_at(cursor_pos[0], cursor_pos[1])

        for key in self.keys:
            x, y, w, h = key["rect"]
            is_hover = self.hovered_key is not None and key["label"] == self.hovered_key["label"]
            recently_clicked = (
                current_time - self.last_click_time <= CLICK_FLASH_SECONDS
                and blink_event.clicked
                and self.hovered_key is not None
                and key["label"] == self.hovered_key["label"]
            )

            fill = (70, 70, 70)
            border = (180, 180, 180)
            text_color = (255, 255, 255)

            if is_hover:
                fill = (30, 140, 255)
                border = (255, 255, 255)
            if recently_clicked:
                fill = (0, 255, 0)
                border = (255, 255, 255)
                text_color = (10, 10, 10)

            cv2.rectangle(canvas, (x, y), (x + w, y + h), fill, -1)
            cv2.rectangle(canvas, (x, y), (x + w, y + h), border, 3)

            font_scale = 1.35 if len(key["label"]) <= 1 else 0.9
            text_size = cv2.getTextSize(key["label"], cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)[0]
            text_x = x + (w - text_size[0]) // 2
            text_y = y + (h + text_size[1]) // 2 + 4
            cv2.putText(
                canvas,
                key["label"],
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                text_color,
                2,
                cv2.LINE_AA,
            )

        cv2.circle(canvas, cursor_pos, CURSOR_RADIUS, (0, 255, 255), -1)
        cv2.circle(canvas, cursor_pos, CURSOR_RADIUS + 4, (255, 255, 255), 2)

        if SHOW_DEBUG_TEXT:
            debug = f"EAR: {ear:.3f}  EyeClosed: {blink_event.eye_closed}"
            cv2.putText(
                canvas,
                debug,
                (40, self.height - 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (240, 240, 240),
                2,
                cv2.LINE_AA,
            )

        if preview_frame is not None:
            self._draw_preview(canvas, preview_frame, blink_event.eye_closed, iris_px)

    def _draw_word_panel(self, canvas):
        panel_x = 0
        panel_y = 0
        panel_w = self.width
        panel_h = 44

        cv2.rectangle(canvas, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (40, 40, 40), -1)
        cv2.line(canvas, (0, panel_h), (self.width, panel_h), (110, 110, 110), 2)

        recent_words = self.confirmed_words[-12:]
        committed_text = "Detected Words: " + ("   ".join(recent_words) if recent_words else "-")

        cv2.putText(
            canvas,
            committed_text,
            (20, 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (210, 255, 210),
            2,
            cv2.LINE_AA,
        )

    def _draw_preview(self, canvas, preview_frame, eye_closed, iris_px):
        h, w = preview_frame.shape[:2]
        preview_w = int(self.width * PREVIEW_SCALE)
        preview_h = int(preview_w * h / max(w, 1))
        preview = cv2.resize(preview_frame, (preview_w, preview_h))
        px = self.width - preview_w - 20
        py = 20
        canvas[py : py + preview_h, px : px + preview_w] = preview
        cv2.rectangle(canvas, (px, py), (px + preview_w, py + preview_h), (255, 255, 255), 2)

        if eye_closed:
            cv2.rectangle(canvas, (px, py), (px + preview_w, py + preview_h), (0, 0, 255), 4)


class EyeKeyboardApp:
    def __init__(self):
        self.screen_w, self.screen_h = self._screen_size()
        self.mapper = CoordinateMapper(self.screen_w, self.screen_h)
        self.keyboard_ui = VirtualKeyboardUI(self.screen_w, self.screen_h)
        self.blink_detector = BlinkDetector()
        self.calibration = CalibrationManager(self.screen_w, self.screen_h)
        self.latest_cursor = (self.screen_w // 2, self.screen_h // 2)
        self.prev_eye_closed = False
        self.blink_anchor_cursor = self.latest_cursor
        self.blink_anchor_until = 0.0

        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=FACE_MESH_MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=FACE_MESH_MIN_TRACKING_CONFIDENCE,
        )

    def _screen_size(self):
        if pyautogui is not None:
            size = pyautogui.size()
            return int(size.width), int(size.height)
        return 1366, 768

    def _iris_center(self, landmarks):
        left_center = average_points([(landmarks[i].x, landmarks[i].y) for i in LEFT_IRIS])
        right_center = average_points([(landmarks[i].x, landmarks[i].y) for i in RIGHT_IRIS])
        return ((left_center[0] + right_center[0]) / 2.0, (left_center[1] + right_center[1]) / 2.0)

    def _draw_camera_annotations(self, frame, landmarks, iris_norm, eye_closed):
        frame_h, frame_w = frame.shape[:2]
        iris_px = normalized_to_pixel(iris_norm, frame_w, frame_h)
        cv2.circle(frame, iris_px, 4, (0, 255, 0), -1)
        cv2.circle(frame, iris_px, 8, (0, 255, 0), 2)

        if eye_closed:
            self._draw_eye_box(frame, landmarks, LEFT_EYE_BOX, (0, 0, 255))
            self._draw_eye_box(frame, landmarks, RIGHT_EYE_BOX, (0, 0, 255))

        return iris_px

    def _draw_eye_box(self, frame, landmarks, indices, color):
        frame_h, frame_w = frame.shape[:2]
        pts = []
        for idx in indices:
            pts.append((int(landmarks[idx].x * frame_w), int(landmarks[idx].y * frame_h)))
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        cv2.rectangle(frame, (min(xs) - 4, min(ys) - 4), (max(xs) + 4, max(ys) + 4), color, 2)

    def run(self):
        cap = cv2.VideoCapture(CAMERA_INDEX)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

        if not cap.isOpened():
            raise RuntimeError("Cannot open camera.")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if MIRROR_CAMERA:
                frame = cv2.flip(frame, 1)

            frame_h, frame_w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(rgb)

            canvas = np.zeros((self.screen_h, self.screen_w, 3), dtype=np.uint8)
            canvas[:] = (16, 16, 16)

            blink_event = BlinkEvent(clicked=False, duration=0.0, eye_closed=False)
            ear_value = 1.0
            preview_frame = frame.copy()
            iris_px = None

            if results.multi_face_landmarks:
                face_landmarks = results.multi_face_landmarks[0].landmark
                iris_norm = self._iris_center(face_landmarks)
                iris_px = self._draw_camera_annotations(preview_frame, face_landmarks, iris_norm, False)

                timestamp = time.time()
                blink_event, ear_value = self.blink_detector.update(face_landmarks, frame_w, frame_h, timestamp)
                iris_px = self._draw_camera_annotations(preview_frame, face_landmarks, iris_norm, blink_event.eye_closed)

                if CALIBRATION_MODE and not self.calibration.is_complete():
                    self.calibration.update(iris_norm)
                    if self.calibration.is_complete():
                        self.mapper.set_mapping(self.calibration.build_mapping())
                else:
                    # Fix "cursor jumps down during blink":
                    # anchor cursor on eye-closed transition and keep it stable through the blink.
                    if FREEZE_CURSOR_DURING_BLINK:
                        if blink_event.eye_closed and not self.prev_eye_closed:
                            self.blink_anchor_cursor = self.latest_cursor
                            self.blink_anchor_until = timestamp + BLINK_ANCHOR_HOLD_SECONDS
                        elif blink_event.eye_closed and self.prev_eye_closed:
                            # extend hold while still closed
                            self.blink_anchor_until = timestamp + BLINK_ANCHOR_HOLD_SECONDS

                        if blink_event.eye_closed or timestamp < self.blink_anchor_until:
                            self.latest_cursor = self.blink_anchor_cursor
                        else:
                            self.latest_cursor = self.mapper.map_iris_to_screen(iris_norm)
                    else:
                        self.latest_cursor = self.mapper.map_iris_to_screen(iris_norm)

                    if ENABLE_SYSTEM_CURSOR and pyautogui is not None:
                        pyautogui.moveTo(self.latest_cursor[0], self.latest_cursor[1], _pause=False)

                    click_pos = self.latest_cursor
                    if FREEZE_CURSOR_DURING_BLINK and timestamp < self.blink_anchor_until:
                        click_pos = self.blink_anchor_cursor

                    hovered = self.keyboard_ui.key_at(*click_pos)
                    if blink_event.clicked and hovered is not None:
                        self.keyboard_ui.click_key(hovered)

                    self.prev_eye_closed = blink_event.eye_closed
            else:
                self.prev_eye_closed = False
                cv2.putText(
                    canvas,
                    "Face not detected",
                    (40, self.screen_h - 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )

            self.keyboard_ui.draw(canvas, self.latest_cursor, blink_event, ear_value, preview_frame, iris_px)

            if CALIBRATION_MODE and not self.calibration.is_complete():
                canvas = self.calibration.draw(canvas)

            self._draw_help(canvas)
            cv2.imshow(WINDOW_NAME, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord("q"):
                break
            if key == ord("r"):
                self._reset_calibration()
            if key == ord("c"):
                self.keyboard_ui.clear_text()

        cap.release()
        self.face_mesh.close()
        cv2.destroyAllWindows()

    def _reset_calibration(self):
        self.calibration = CalibrationManager(self.screen_w, self.screen_h)
        self.mapper.set_mapping(None)

    def _draw_help(self, canvas):
        text = "Q/ESC: Quit   R: Recalibrate   C: Clear Text"
        cv2.putText(
            canvas,
            text,
            (40, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (180, 180, 180),
            2,
            cv2.LINE_AA,
        )


def main():
    app = EyeKeyboardApp()
    app.run()


if __name__ == "__main__":
    main()
