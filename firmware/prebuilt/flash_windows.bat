@echo off
setlocal enabledelayedexpansion

REM ShrikeFly Prebuilt ESP32-S3 Flasher for Windows (no Arduino IDE or build required)
REM Usage:
REM   flash_windows.bat COM5
REM   or double-click / run without arguments to enter COM port interactively.

set "SCRIPT_DIR=%~dp0"
set "PORT=%~1"
set "BAUD=%~2"
if "%BAUD%"=="" set "BAUD=460800"

if "%PORT%"=="" (
    echo Scanning serial ports via PowerShell...
    powershell -NoProfile -Command "Get-CimInstance Win32_SerialPort | Select-Object DeviceID, Name | Format-Table -AutoSize"
    set /p PORT="Enter Shrike-Fi COM port (e.g. COM4): "
)

if "%PORT%"=="" (
    echo [error] No COM port provided.
    exit /b 1
)

set "ESPTOOL_CMD="
where esptool >nul 2>&1 && set "ESPTOOL_CMD=esptool"
if "%ESPTOOL_CMD%"=="" (
    where esptool.exe >nul 2>&1 && set "ESPTOOL_CMD=esptool.exe"
)
if "%ESPTOOL_CMD%"=="" (
    python -m esptool version >nul 2>&1 && set "ESPTOOL_CMD=python -m esptool"
)
if "%ESPTOOL_CMD%"=="" (
    py -m esptool version >nul 2>&1 && set "ESPTOOL_CMD=py -m esptool"
)

if "%ESPTOOL_CMD%"=="" (
    echo [error] esptool not found. Install once with:
    echo         pip install esptool
    exit /b 1
)

echo [flash] Writing prebuilt ShrikeFly firmware + Q8V16 connectome to %PORT%...
%ESPTOOL_CMD% --chip esp32s3 --port "%PORT%" --baud %BAUD% --before default_reset --after hard_reset write_flash -z ^
    -fm dio -ff 80m -fs 8MB ^
    0x0      "%SCRIPT_DIR%bootloader.bin" ^
    0x8000   "%SCRIPT_DIR%partitions.bin" ^
    0xe000   "%SCRIPT_DIR%boot_app0.bin" ^
    0x10000  "%SCRIPT_DIR%shrike_fly.bin" ^
    0x670000 "%SCRIPT_DIR%littlefs_8mb.bin"

if errorlevel 1 (
    echo.
    echo [hint] If flashing via Native USB failed, hold BOOT, tap RST, then re-run:
    echo        flash_windows.bat %PORT%
    exit /b 1
)

echo [ok] ShrikeFly ESP32-S3 firmware + 4,800-neuron Q8V16 model flashed successfully!
