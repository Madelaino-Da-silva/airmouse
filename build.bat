@echo off
setlocal

set "PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
    echo Missing .venv. Follow the setup instructions in README.md first.
    exit /b 1
)

"%PYTHON%" -m PyInstaller --noconfirm --clean --onefile --windowed ^
    --name AirMouse ^
    --specpath "%~dp0build" ^
    --distpath "%~dp0dist" ^
    --workpath "%~dp0build\work" ^
    --collect-all mediapipe ^
    --collect-all cv2 ^
    --hidden-import pystray._win32 ^
    "%~dp0main.py"
if errorlevel 1 exit /b %errorlevel%

echo Built %~dp0dist\AirMouse.exe
