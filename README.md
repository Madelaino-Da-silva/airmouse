# AirMouse

AirMouse uses a webcam and MediaPipe hand tracking to move the desktop pointer
with your index fingertip. Pinching your thumb and index finger holds the left
mouse button; releasing the pinch releases it, so you can click and drag.

## Setup

Use Python 3.14, then install the dependencies:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run from source:

```powershell
.\.venv\Scripts\python.exe main.py
```

Build a standalone Windows executable:

```powershell
.\build.bat
```

The app is created at `dist\AirMouse.exe`. It runs without a console window.
The first launch of the executable registers AirMouse to start when you sign in
to Windows. Use the tray menu's **Start with Windows** option to turn that off
or on. Keep the executable in the same location after enabling startup.

The default camera index is 1. To choose another camera when running from
source, pass `--camera 0` (or another device index).

## Use

AirMouse starts in the system tray and hides the camera preview. Right-click
the tray icon to pause/resume tracking, show the preview, calibrate, change
startup behavior, or exit.

1. Select **Calibrate projected screen** in the tray menu and aim the webcam so
   the whole projected screen is visible.
2. Click the four projected-screen corners in the preview,
   clockwise starting at the top-left. The preview is mirrored; click the
   corners as they appear there.
3. Point with your index fingertip. Pinch thumb and index finger to press and
   hold the left mouse button; open the pinch to release.
4. Choose **Calibrate projected screen** to recalibrate. Press **Esc** to hide
   the preview; choose **Exit** from the tray menu to close the app.

The pointer maps to the primary desktop display. If your projector is a
separate display, set it as the primary display before starting AirMouse.
Calibration is saved for the current display and restored on the next launch.
On first launch, AirMouse downloads the MediaPipe hand-tracking model and caches
it in your local app-data folder; after that, the model works offline. Camera
frames are processed locally and are not uploaded or recorded.
Errors are logged to `%LOCALAPPDATA%\AirMouse\airmouse.log`.
