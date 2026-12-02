#!/usr/bin/env bash
set -euo pipefail

# ShrikeFly Prebuilt ESP32-S3 Flasher (macOS / Linux)
# Flashes exact pre-compiled firmware + 4,800N Q8V16 LittleFS image with NO Arduino IDE or Python compile needed.
# Usage: ./flash_unix.sh [/dev/cu.usbserial-... | /dev/ttyACM0]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
PORT="${1:-}"

if [[ -z "$PORT" ]]; then
    for pat in /dev/cu.usbserial* /dev/cu.wchusb* /dev/cu.SLAB* /dev/cu.usbmodem* /dev/ttyUSB* /dev/ttyACM*; do
        for dev in $pat; do
            if [[ -e "$dev" ]]; then
                PORT="$dev"
                break 2
            fi
        done
    done
fi

if [[ -z "$PORT" ]]; then
    echo "[error] No ESP32-S3 serial port found. Plug in Shrike-Fi USB cable or pass port explicitly." >&2
    exit 2
fi

BAUD="460800"
if [[ "$PORT" == *usbmodem* || "$PORT" == *ttyACM* ]]; then
    BAUD="921600"
fi

# Locate esptool (Arduino Core package -> .venv -> PATH -> system python)
ESPTOOL_BIN=""
for cand in "$HOME"/Library/Arduino15/packages/esp32/tools/esptool_py/*/esptool \
            "$HOME"/.arduino15/packages/esp32/tools/esptool_py/*/esptool; do
    if [[ -x "$cand" ]]; then
        ESPTOOL_BIN="$cand"
        break
    fi
done

run_esptool() {
    if [[ -n "$ESPTOOL_BIN" ]]; then
        "$ESPTOOL_BIN" "$@"
    elif command -v esptool >/dev/null 2>&1; then
        esptool "$@"
    elif command -v esptool.py >/dev/null 2>&1; then
        esptool.py "$@"
    elif [[ -x "$REPO_DIR/.venv/bin/python" ]] && "$REPO_DIR/.venv/bin/python" -m esptool version >/dev/null 2>&1; then
        "$REPO_DIR/.venv/bin/python" -m esptool "$@"
    elif python3 -m esptool version >/dev/null 2>&1; then
        python3 -m esptool "$@"
    else
        echo "[error] esptool not found. Install once with: pip install esptool" >&2
        exit 1
    fi
}

echo "[flash] Flashing prebuilt ShrikeFly Q8V16 binaries -> $PORT (baud=$BAUD)..."
run_esptool --chip esp32s3 --port "$PORT" --baud "$BAUD" --before default_reset --after hard_reset write_flash -z \
    -fm dio -ff 80m -fs 8MB \
    0x0      "$SCRIPT_DIR/bootloader.bin" \
    0x8000   "$SCRIPT_DIR/partitions.bin" \
    0xe000   "$SCRIPT_DIR/boot_app0.bin" \
    0x10000  "$SCRIPT_DIR/shrike_fly.bin" \
    0x670000 "$SCRIPT_DIR/littlefs_8mb.bin"

echo "[ok] Prebuilt ESP32-S3 firmware + LittleFS brain flashed on $PORT."
