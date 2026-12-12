"""Use a webcam-tracked index finger as a calibrated mouse pointer."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import subprocess
import sys

import time
import urllib.error
import urllib.request
from pathlib import Path
from threading import Event
from typing import Any, Optional

import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import pystray
from PIL import Image, ImageDraw


DISPLAY_WIDTH = 960
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
SMOOTHING = 0.25
PINCH_PRESS_RATIO = 0.35
PINCH_RELEASE_RATIO = 0.50
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)
LOGGER = logging.getLogger("airmouse")
STARTUP_VALUE_NAME = "AirMouse"

pyautogui.PAUSE = 0
pyautogui.FAILSAFE = True


class AppControls:
    def __init__(self) -> None:
        self.stop = Event()
        self.paused = Event()
        self.show_preview = Event()
        self.calibrate = Event()
        self.cancel_calibration = Event()


def _get_app_data_dir() -> Path:
    return Path(os.environ.get("LOCALAPPDATA", str(Path.home() / ".cache"))) / "AirMouse"


def _get_hand_model_path() -> Path:
    model_path = _get_app_data_dir() / "hand_landmarker.task"
    if model_path.is_file() and model_path.stat().st_size > 1_000_000:
        return model_path

    try:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(HAND_MODEL_URL, timeout=60) as response:
            model_data = response.read()
        if len(model_data) <= 1_000_000:
            raise RuntimeError("The downloaded hand-tracking model is incomplete.")
        temporary_path = model_path.with_suffix(".task.tmp")
        temporary_path.write_bytes(model_data)
        temporary_path.replace(model_path)
    except (OSError, TimeoutError, urllib.error.URLError) as error:
        raise RuntimeError(
            "Could not download/cache the hand-tracking model. Check your "
            "internet connection and permissions for the local app-data folder."
        ) from error

    return model_path


def _get_startup_command() -> Optional[str]:
    if sys.platform != "win32":
        return None

    import winreg

    try:
        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Run",
            0,
            winreg.KEY_QUERY_VALUE,
        ) as key:
            command, _ = winreg.QueryValueEx(key, STARTUP_VALUE_NAME)
            return command
    except FileNotFoundError:
        return None


def _set_startup_enabled(enabled: bool, arguments: list[str]) -> None:
    if sys.platform != "win32":
        raise OSError("Windows startup registration is available only on Windows.")

    import winreg

    with winreg.CreateKeyEx(
        winreg.HKEY_CURRENT_USER,
        r"Software\Microsoft\Windows\CurrentVersion\Run",
        0,
        winreg.KEY_SET_VALUE,
    ) as key:
        command = ""
        if enabled:
            if getattr(sys, "frozen", False):
                command_parts = [sys.executable, *arguments]
            else:
                command_parts = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    *arguments,
                ]
            command = subprocess.list2cmdline(command_parts)
        winreg.SetValueEx(key, STARTUP_VALUE_NAME, 0, winreg.REG_SZ, command)


def _configure_logging() -> None:
    log_path = _get_app_data_dir() / "airmouse.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=log_path,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        encoding="utf-8",
    )


class AirMouseApp:
    """Track one hand and map its index fingertip onto the desktop."""

    def __init__(
        self, camera_index: int = 1, controls: Optional[AppControls] = None
    ) -> None:
        self.controls = controls or AppControls()
        model_path = _get_hand_model_path()
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.65,
            min_hand_presence_confidence=0.60,
            min_tracking_confidence=0.60,
        )
        self.landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self.capture = cv2.VideoCapture(camera_index)
        if not self.capture.isOpened():
            self.capture.release()
            self.landmarker.close()
            raise RuntimeError(
                f"Could not open camera {camera_index}. "
                "Check the camera connection or try --camera with another index."
            )

        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        self.screen_width, self.screen_height = pyautogui.size()
        self.display_size = (DISPLAY_WIDTH, int(DISPLAY_WIDTH * 9 / 16))
        self.calibration_points: list[tuple[float, float]] = []
        self.transform: Optional[np.ndarray] = None
        self.calibrating = False
        self.dragging = False
        self.smoothed_pointer: Optional[tuple[float, float]] = None
        self.last_timestamp_ms = 0
        self.window_name = "AirMouse"
        self.preview_visible = False
        self.notice: Optional[str] = None
        self.calibration_path = _get_app_data_dir() / "calibration.json"
        self._load_calibration()

    def _load_calibration(self) -> None:
        try:
            saved = json.loads(self.calibration_path.read_text(encoding="utf-8"))
            if saved["screen_size"] != [self.screen_width, self.screen_height]:
                self.notice = "Display changed; calibrate the projected screen again."
                return

            corners = np.asarray(saved["corners"], dtype=np.float32)
            if (
                corners.shape != (4, 2)
                or not cv2.isContourConvex(corners)
                or cv2.contourArea(corners) < 0.02
            ):
                raise ValueError("Saved screen corners are invalid.")

            targets = np.asarray(
                [
                    [0, 0],
                    [self.screen_width - 1, 0],
                    [self.screen_width - 1, self.screen_height - 1],
                    [0, self.screen_height - 1],
                ],
                dtype=np.float32,
            )
            self.transform = cv2.getPerspectiveTransform(corners, targets)
            LOGGER.info("Loaded saved screen calibration.")
        except FileNotFoundError:
            self.notice = "Use the AirMouse tray menu to calibrate the screen."
        except (OSError, ValueError, TypeError, KeyError) as error:
            LOGGER.warning("Could not load saved calibration: %s", error)
            self.notice = "Saved calibration is invalid; calibrate the screen again."

    def _save_calibration(self, corners: np.ndarray) -> None:
        saved = {
            "screen_size": [self.screen_width, self.screen_height],
            "corners": corners.tolist(),
        }
        temporary_path = self.calibration_path.with_suffix(".json.tmp")
        try:
            self.calibration_path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path.write_text(json.dumps(saved), encoding="utf-8")
            temporary_path.replace(self.calibration_path)
            self.notice = None
            LOGGER.info("Saved screen calibration.")
        except OSError as error:
            self.notice = "Calibrated, but could not save; recalibrate after restart."
            LOGGER.exception("Could not save screen calibration: %s", error)

    def _on_mouse(self, event: int, x: int, y: int, *_args: object) -> None:
        del _args
        if event != cv2.EVENT_LBUTTONDOWN or not self.calibrating:
            return

        display_width, display_height = self.display_size
        self.calibration_points.append(
            (x / display_width, y / display_height)
        )
        if len(self.calibration_points) < 4:
            return

        corners = np.asarray(self.calibration_points, dtype=np.float32)
        if not cv2.isContourConvex(corners) or cv2.contourArea(corners) < 0.02:
            self.calibration_points.clear()
            self.notice = "Corners must form a visible quadrilateral; click them again."
            LOGGER.warning("Rejected invalid screen calibration points.")
            return

        targets = np.asarray(
            [
                [0, 0],
                [self.screen_width - 1, 0],
                [self.screen_width - 1, self.screen_height - 1],
                [0, self.screen_height - 1],
            ],
            dtype=np.float32,
        )
        self.transform = cv2.getPerspectiveTransform(corners, targets)
        self._save_calibration(corners)
        self.calibrating = False
        self.smoothed_pointer = None
        LOGGER.info("Screen calibrated.")

    def _start_calibration(self) -> None:
        self._release_mouse()
        self.calibration_points.clear()
        self.smoothed_pointer = None
        self.calibrating = True
        self.notice = "Click the four screen corners clockwise from the top-left."
        LOGGER.info("Screen calibration started.")

    def _open_preview(self) -> None:
        if not self.preview_visible:
            cv2.namedWindow(self.window_name, cv2.WINDOW_AUTOSIZE)
            cv2.setMouseCallback(self.window_name, self._on_mouse)
            self.preview_visible = True

    def _close_preview(self) -> None:
        if self.preview_visible:
            cv2.destroyWindow(self.window_name)
            self.preview_visible = False

    def _release_mouse(self) -> None:
        if self.dragging:
            pyautogui.mouseUp(button="left")
            self.dragging = False

    def _update_click(
        self, landmarks: Any, frame_width: int, frame_height: int
    ) -> None:
        points = landmarks
        thumb = (points[4].x * frame_width, points[4].y * frame_height)
        index = (points[8].x * frame_width, points[8].y * frame_height)
        palm_left = (points[5].x * frame_width, points[5].y * frame_height)
        palm_right = (points[17].x * frame_width, points[17].y * frame_height)
        palm_width = max(math.dist(palm_left, palm_right), 1.0)
        pinch_ratio = math.dist(thumb, index) / palm_width

        if self.dragging and pinch_ratio >= PINCH_RELEASE_RATIO:
            self._release_mouse()
        elif not self.dragging and pinch_ratio <= PINCH_PRESS_RATIO:
            pyautogui.mouseDown(button="left")
            self.dragging = True

    def _move_pointer(self, fingertip: tuple[float, float]) -> None:
        if self.transform is None:
            return

        point = np.asarray([[fingertip]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(point, self.transform)[0, 0]
        x = float(np.clip(mapped[0], 0, self.screen_width - 1))
        y = float(np.clip(mapped[1], 0, self.screen_height - 1))

        if self.smoothed_pointer is None:
            self.smoothed_pointer = (x, y)
        else:
            previous_x, previous_y = self.smoothed_pointer
            x = previous_x + SMOOTHING * (x - previous_x)
            y = previous_y + SMOOTHING * (y - previous_y)
            self.smoothed_pointer = (x, y)

        pyautogui.moveTo(
            int(round(self.smoothed_pointer[0])),
            int(round(self.smoothed_pointer[1])),
            duration=0,
        )

    def _draw_hand(self, frame: np.ndarray, landmarks: Any) -> None:
        frame_height, frame_width = frame.shape[:2]
        points = [
            (
                min(int(point.x * frame_width), frame_width - 1),
                min(int(point.y * frame_height), frame_height - 1),
            )
            for point in landmarks
        ]
        for start, end in HAND_CONNECTIONS:
            cv2.line(frame, points[start], points[end], (0, 220, 0), 2)
        for point in points:
            cv2.circle(frame, point, 3, (255, 100, 0), -1)

    def _draw_overlay(
        self,
        frame: np.ndarray,
        fingertip: Optional[tuple[float, float]],
        status: str,
    ) -> None:
        display_width, display_height = self.display_size
        preview = cv2.resize(frame, self.display_size)

        if self.calibration_points:
            points = [
                (int(x * display_width), int(y * display_height))
                for x, y in self.calibration_points
            ]
            for index, point in enumerate(points):
                cv2.circle(preview, point, 7, (0, 255, 255), -1)
                cv2.putText(
                    preview,
                    str(index + 1),
                    (point[0] + 8, point[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2,
                )
            if len(points) > 1:
                cv2.polylines(
                    preview,
                    [np.asarray(points, dtype=np.int32)],
                    False,
                    (0, 255, 255),
                    2,
                )

        if fingertip is not None:
            point = (
                int(fingertip[0] * display_width),
                int(fingertip[1] * display_height),
            )
            cv2.circle(preview, point, 9, (0, 0, 255), -1)

        if self.calibrating:
            instruction = (
                f"Calibration: click corner {len(self.calibration_points) + 1}/4 "
                "(clockwise from top-left)"
            )
        elif self.transform is None:
            instruction = "Press C, then click the projected screen's four corners"
        else:
            instruction = "Pinch to click/drag  |  P pause  |  C calibrate  |  Esc hide"

        cv2.rectangle(preview, (0, 0), (display_width, 68), (25, 25, 25), -1)
        cv2.putText(
            preview,
            instruction,
            (12, 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            preview,
            status,
            (12, 53),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (80, 230, 120) if self.dragging else (220, 220, 220),
            1,
            cv2.LINE_AA,
        )
        cv2.imshow(self.window_name, preview)

    def run(self) -> None:
        try:
            while not self.controls.stop.is_set():
                if self.controls.cancel_calibration.is_set():
                    self.controls.cancel_calibration.clear()
                    self.calibrating = False
                    self.calibration_points.clear()

                if self.controls.calibrate.is_set():
                    self.controls.calibrate.clear()
                    self.controls.show_preview.set()
                    self._start_calibration()

                ok, frame = self.capture.read()
                if not ok:
                    raise RuntimeError("The camera stopped providing video frames.")

                frame = cv2.flip(frame, 1)
                frame_height, frame_width = frame.shape[:2]
                self.display_size = (
                    DISPLAY_WIDTH,
                    max(1, int(DISPLAY_WIDTH * frame_height / frame_width)),
                )

                timestamp_ms = max(
                    time.monotonic_ns() // 1_000_000,
                    self.last_timestamp_ms + 1,
                )
                self.last_timestamp_ms = timestamp_ms
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame,
                )
                results = self.landmarker.detect_for_video(mp_image, timestamp_ms)
                fingertip = None
                paused = self.controls.paused.is_set()
                status = "Paused" if paused else "No hand detected"

                hand = results.hand_landmarks[0] if results.hand_landmarks else None
                if hand:
                    self._draw_hand(frame, hand)
                    tip = hand[8]
                    fingertip = (tip.x, tip.y)
                    if not paused and not self.calibrating and self.transform is not None:
                        self._update_click(hand, frame_width, frame_height)
                        self._move_pointer(fingertip)
                        status = "Pinching — mouse held" if self.dragging else "Tracking"
                elif self.dragging:
                    self._release_mouse()

                if paused or self.calibrating or self.transform is None:
                    self._release_mouse()

                if self.controls.show_preview.is_set() or self.calibrating:
                    self._open_preview()
                    if self.notice and self.transform is None:
                        status = self.notice
                    self._draw_overlay(frame, fingertip, status)
                    key = cv2.waitKey(1) & 0xFF
                    if key == 27:
                        self.controls.show_preview.clear()
                        if self.calibrating:
                            self.calibrating = False
                            self.calibration_points.clear()
                    elif key in (ord("c"), ord("C"), ord("r"), ord("R")):
                        self._start_calibration()
                    elif key in (ord("p"), ord("P")):
                        if self.controls.paused.is_set():
                            self.controls.paused.clear()
                        else:
                            self.controls.paused.set()
                else:
                    self._close_preview()
                    time.sleep(0.005)
        finally:
            try:
                self._release_mouse()
            finally:
                self._close_preview()
                self.capture.release()
                self.landmarker.close()
                cv2.destroyAllWindows()


class TrayApplication:
    def __init__(self, camera_index: int, startup_arguments: list[str]) -> None:
        self.camera_index = camera_index
        self.startup_arguments = startup_arguments
        self.controls = AppControls()
        menu = pystray.Menu(
            pystray.MenuItem(
                "Show camera preview",
                self._toggle_preview,
                checked=lambda _item: self.controls.show_preview.is_set(),
            ),
            pystray.MenuItem("Calibrate projected screen", self._calibrate),
            pystray.MenuItem(
                "Pause tracking",
                self._toggle_pause,
                checked=lambda _item: self.controls.paused.is_set(),
            ),
            pystray.MenuItem(
                "Start with Windows",
                self._toggle_startup,
                checked=lambda _item: bool(_get_startup_command()),
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Exit", self._exit),
        )
        self.icon = pystray.Icon(
            "AirMouse",
            self._create_icon_image(),
            "AirMouse",
            menu,
        )

    @staticmethod
    def _create_icon_image() -> Image.Image:
        image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        draw.ellipse((4, 4, 60, 60), fill=(35, 115, 210, 255))
        draw.ellipse((22, 10, 42, 38), fill=(255, 255, 255, 255))
        draw.rounded_rectangle((17, 26, 47, 54), radius=12, fill=(255, 255, 255, 255))
        draw.line((32, 13, 32, 30), fill=(35, 115, 210, 255), width=3)
        return image

    def _notify(self, message: str, title: str = "AirMouse") -> None:
        try:
            self.icon.notify(message, title)
        except (NotImplementedError, OSError):
            LOGGER.info("%s: %s", title, message)

    def _toggle_preview(self, _icon: pystray.Icon, _item: pystray.MenuItem) -> None:
        del _icon, _item
        if self.controls.show_preview.is_set():
            self.controls.show_preview.clear()
            self.controls.cancel_calibration.set()
        else:
            self.controls.show_preview.set()
        self.icon.update_menu()

    def _calibrate(self, _icon: pystray.Icon, _item: pystray.MenuItem) -> None:
        del _icon, _item
        self.controls.paused.clear()
        self.controls.show_preview.set()
        self.controls.calibrate.set()
        self.icon.update_menu()

    def _toggle_pause(self, _icon: pystray.Icon, _item: pystray.MenuItem) -> None:
        del _icon, _item
        if self.controls.paused.is_set():
            self.controls.paused.clear()
        else:
            self.controls.paused.set()
        self.icon.update_menu()

    def _toggle_startup(self, _icon: pystray.Icon, _item: pystray.MenuItem) -> None:
        del _icon, _item
        enabled = not bool(_get_startup_command())
        try:
            _set_startup_enabled(enabled, self.startup_arguments)
            self.icon.update_menu()
            self._notify(
                "AirMouse will start with Windows."
                if enabled
                else "AirMouse will no longer start with Windows."
            )
        except OSError as error:
            LOGGER.exception("Could not update Windows startup setting.")
            self._notify(str(error), "AirMouse startup setting")

    def _exit(self, _icon: pystray.Icon, _item: pystray.MenuItem) -> None:
        del _icon, _item
        self.controls.stop.set()

    def run(self) -> None:
        self.icon.run_detached()
        try:
            if _get_startup_command() is None and getattr(sys, "frozen", False):
                _set_startup_enabled(True, self.startup_arguments)
            self.icon.update_menu()
        except OSError as error:
            LOGGER.exception("Could not configure Windows startup.")
            self._notify(str(error), "AirMouse startup setting")

        try:
            app = AirMouseApp(self.camera_index, self.controls)
            if app.transform is None:
                self._notify("Use the tray menu to calibrate the projected screen.")
            app.run()
        except pyautogui.FailSafeException:
            LOGGER.warning("PyAutoGUI fail-safe triggered.")
            self._notify("Fail-safe triggered; pointer control stopped.")
        except Exception as error:
            LOGGER.exception("AirMouse stopped because of an error.")
            self._notify(str(error), "AirMouse error")
            self.controls.stop.wait()
        finally:
            self.controls.stop.set()
            self.icon.stop()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run AirMouse in the Windows system tray."
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=1,
        help="camera device index (default: 1)",
    )
    args = parser.parse_args()

    try:
        _configure_logging()
        TrayApplication(args.camera, sys.argv[1:]).run()
    except Exception:
        LOGGER.exception("Could not start AirMouse.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())