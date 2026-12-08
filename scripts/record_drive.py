"""Record driving sessions for training data.

While recording, the screen is captured at a fixed frame rate and saved as JPEGs
alongside a CSV log of the controller's steering, throttle, and brake values.
Recording is toggled with a controller button. Each session is written to
data/sessions/driveNN/ (frames/ plus log.csv).
"""

import csv
import os
import sys
import time

import cv2
import pygame
import win32api
import win32con

from greenville import paths
from greenville.hardware import grabScreen


# Joystick axis/button indices (these match the controller layout this project uses)
STEERING_AXIS = 0
THROTTLE_AXIS = 5
BRAKE_AXIS = 4
RECORD_TOGGLE_BUTTON = 5
# Saved frame size as (width, height) in pixels
FRAME_SIZE = (768, 432)
# Target captures per second while recording
FRAME_RATE = 15
# Seconds to sleep between main loop iterations, to avoid busy-waiting
POLL_INTERVAL = 0.005


class SessionRecorder:
    """Writes frames and controller inputs for a single recording session."""

    def __init__(self):
        self.session_root = paths.ROOT / "data" / "sessions"
        self.session_path = None
        self.frames_dir = None
        self.log_file = None
        self.csv_writer = None
        self.frame_count = 0

    @property
    def is_recording(self):
        # The log file is only open while a session is active
        return self.log_file is not None

    def start(self):
        """Create a new session directory and open its CSV log."""
        self.session_path = self._create_session_path()
        self.frames_dir = self.session_path / "frames"
        self.frames_dir.mkdir()
        self.log_file = (self.session_path / "log.csv").open(
            "w", newline="", encoding="utf-8"
        )
        self.csv_writer = csv.writer(self.log_file)
        self.csv_writer.writerow(("timestamp", "frame", "steer", "throttle", "brake"))
        self.log_file.flush()
        self.frame_count = 0
        print(f"Recording started: {self.session_path}", flush=True)

    def capture(self, timestamp, steering, throttle, brake):
        """Save the current screen as a frame and log the controller inputs for it."""
        if not self.is_recording:
            raise RuntimeError("Cannot capture a frame when recording is stopped")

        # Frames are numbered from 1 with zero padding so they sort correctly
        frame_name = f"{self.frame_count + 1:06d}.jpg"
        # Restrict the grab to the primary monitor, whose origin is always (0, 0)
        primary_region = (
            0,
            0,
            win32api.GetSystemMetrics(win32con.SM_CXSCREEN) - 1,
            win32api.GetSystemMetrics(win32con.SM_CYSCREEN) - 1,
        )
        rgb_frame = grabScreen.grab_screen(primary_region)
        rgb_frame = cv2.resize(
            rgb_frame, FRAME_SIZE, interpolation=cv2.INTER_AREA
        )
        # OpenCV writes images as BGR, but the screen grab is RGB
        bgr_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
        frame_path = self.frames_dir / frame_name
        if not cv2.imwrite(str(frame_path), bgr_frame):
            raise OSError(f"Could not save frame: {frame_path}")

        self.csv_writer.writerow(
            (
                f"{timestamp:.6f}",
                frame_name,
                f"{steering:.6f}",
                f"{throttle:.6f}",
                f"{brake:.6f}",
            )
        )
        # Flush each row so the log survives a crash or abrupt exit
        self.log_file.flush()
        self.frame_count += 1

    def stop(self):
        """Close the CSV log and end the session. Safe to call when not recording."""
        if not self.is_recording:
            return

        # Clear state first so the recorder reads as stopped even if closing fails
        log_file = self.log_file
        self.log_file = None
        self.csv_writer = None
        try:
            log_file.flush()
        finally:
            log_file.close()

        print(
            f"Recording saved: {self.session_path} "
            f"({self.frame_count} frames)",
            flush=True,
        )

    def _create_session_path(self):
        """Create and return the next unused data/sessions/driveNN directory."""
        self.session_root.mkdir(parents=True, exist_ok=True)
        drive_number = 1
        while True:
            session_path = self.session_root / f"drive{drive_number:02d}"
            try:
                # mkdir fails if the directory exists, so this also claims it atomically
                session_path.mkdir()
            except FileExistsError:
                drive_number += 1
            else:
                return session_path


def normalize_trigger(axis_value):
    """Map a trigger axis from [-1, 1] (-1 = released) to [0, 1], clamped."""
    return min(1.0, max(0.0, (axis_value + 1.0) / 2.0))


def main():
    """Run the recording loop until Ctrl+C. Returns a process exit code."""
    # Keep receiving controller input while the game window has focus
    os.environ["SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS"] = "1"
    pygame.init()
    pygame.joystick.init()
    recorder = SessionRecorder()

    try:
        if pygame.joystick.get_count() == 0:
            print("No joysticks detected", flush=True)
            return 1

        joystick = pygame.joystick.Joystick(0)
        joystick.init()

        # Verify the controller exposes every axis and button this script reads
        required_axis = max(STEERING_AXIS, THROTTLE_AXIS, BRAKE_AXIS)
        if joystick.get_numaxes() <= required_axis:
            print(
                f"Joystick has {joystick.get_numaxes()} axes; "
                "expected steering axis 0, throttle axis 5, and brake axis 4.",
                flush=True,
            )
            return 1

        if joystick.get_numbuttons() <= RECORD_TOGGLE_BUTTON:
            print(
                f"Joystick has {joystick.get_numbuttons()} buttons; "
                f"button {RECORD_TOGGLE_BUTTON} is required to toggle recording.",
                flush=True,
            )
            return 1

        print(f"Joystick 0: {joystick.get_name()}", flush=True)
        print(
            f"Press controller button {RECORD_TOGGLE_BUTTON} to start/stop "
            "recording. Press Ctrl+C to exit.",
            flush=True,
        )

        pygame.event.pump()
        previous_button_state = joystick.get_button(RECORD_TOGGLE_BUTTON)
        next_capture_at = 0.0
        frame_interval = 1.0 / FRAME_RATE

        while True:
            # Process pending events so pygame refreshes joystick state
            pygame.event.get()
            button_state = joystick.get_button(RECORD_TOGGLE_BUTTON)

            # Toggle only on the press edge so holding the button doesn't retrigger
            if button_state and not previous_button_state:
                if recorder.is_recording:
                    recorder.stop()
                else:
                    recorder.start()
                    next_capture_at = time.monotonic()
            previous_button_state = button_state

            now = time.monotonic()
            if recorder.is_recording and now >= next_capture_at:
                steering = joystick.get_axis(STEERING_AXIS)
                throttle = normalize_trigger(
                    joystick.get_axis(THROTTLE_AXIS)
                )
                brake = normalize_trigger(joystick.get_axis(BRAKE_AXIS))
                timestamp = time.monotonic()
                recorder.capture(timestamp, steering, throttle, brake)

                # Schedule on a fixed cadence to avoid drift; if capture ran
                # slower than the frame interval, skip ahead instead of
                # bursting to catch up
                next_capture_at += frame_interval
                finished_at = time.monotonic()
                if next_capture_at <= finished_at:
                    next_capture_at = finished_at + frame_interval

            time.sleep(POLL_INTERVAL)
    except KeyboardInterrupt:
        print("Stopping recorder.", flush=True)
    finally:
        # Always finalize the log and shut down pygame, even on errors
        try:
            recorder.stop()
        finally:
            pygame.quit()

    return 0


if __name__ == "__main__":
    sys.exit(main())
