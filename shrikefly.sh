#!/usr/bin/env bash
set -euo pipefail

# ShrikeFly Setup, Flash & Launch Script
# Run inside the repository root: ./shrikefly.sh
# Options:
#   --prebuilt      Flash precompiled binaries directly (skips Arduino compile & mklittlefs)
#   --no-flash      Build/verify desktop app & open it without flashing ESP32-S3
#   --no-launch     Flash/build without opening the desktop window
#   --port <dev>    Use a specific serial port (e.g. /dev/cu.usbserial-0001)
#   --cli <path>    Override arduino-cli binary path
#   -h, --help      Show usage

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

DO_FLASH=1
DO_LAUNCH=1
USE_PREBUILT=0
PORT_ARG="auto"
ARDUINO_CLI_BIN="/Applications/Arduino IDE.app/Contents/Resources/app/lib/backend/resources/arduino-cli"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --prebuilt)
            USE_PREBUILT=1
            shift
            ;;
        --no-flash)
            DO_FLASH=0
            shift
            ;;
        --no-launch)
            DO_LAUNCH=0
            shift
            ;;
        --port)
            PORT_ARG="${2:-}"
            [[ -n "$PORT_ARG" ]] || { echo "[error] --port requires a device path" >&2; exit 2; }
            shift 2
            ;;
        --cli)
            ARDUINO_CLI_BIN="${2:-}"
            [[ -n "$ARDUINO_CLI_BIN" ]] || { echo "[error] --cli requires a path" >&2; exit 2; }
            shift 2
            ;;
        -h|--help)
            sed -n '4,12p' "$0" | sed 's/^# \?//'
            exit 0
            ;;
        *)
            echo "[error] Unknown option: $1 (see --help)" >&2
            exit 2
            ;;
    esac
done

echo "=== ShrikeFly Control Center & ESP32-S3 Launcher ==="
echo "[root] $ROOT_DIR"

# 1. Python environment (used for FlyWire compilation, firmware flashing, and verification)
if [[ ! -x "$ROOT_DIR/.venv/bin/python" ]]; then
    echo "[setup] Creating Python virtualenv & installing requirements..."
    python3 -m venv "$ROOT_DIR/.venv"
    "$ROOT_DIR/.venv/bin/python" -m pip install --upgrade pip
    "$ROOT_DIR/.venv/bin/python" -m pip install -r "$ROOT_DIR/requirements.txt"
fi
PY_BIN="$ROOT_DIR/.venv/bin/python"

# 2. Ensure compiled Q8V16 connectome assets exist under build/
mkdir -p "$ROOT_DIR/build"
if [[ ! -f "$ROOT_DIR/build/brain_3d.json" ]]; then
    if [[ -f "$ROOT_DIR/data/processed/brain_3d.json" ]]; then
        echo "[assets] Staging build/brain_3d.json..."
        cp "$ROOT_DIR/data/processed/brain_3d.json" "$ROOT_DIR/build/brain_3d.json"
    else
        echo "[error] Missing data/processed/brain_3d.json. Run extraction first." >&2
        exit 1
    fi
fi

if [[ ! -f "$ROOT_DIR/build/model_q8v16.sfly" || ! -f "$ROOT_DIR/build/manifest.json" ]]; then
    echo "[assets] Compiling Q8V16 brain model..."
    "$PY_BIN" "$ROOT_DIR/tools/compile_model.py" \
        --processed-dir "$ROOT_DIR/data/processed" \
        --profile "$ROOT_DIR/configs/profiles/q8v16.yaml" \
        --out "$ROOT_DIR/build/model_q8v16.sfly"
fi

# 3. Fetch vendored C++ GUI dependencies if absent (clean checkout support), then build native macOS app
if [[ ! -f "$ROOT_DIR/desktop_cpp/third_party/imgui/imgui.h" ]]; then
    echo "[deps] Downloading Dear ImGui v1.91.8..."
    mkdir -p "$ROOT_DIR/desktop_cpp/third_party"
    curl -fsSL "https://github.com/ocornut/imgui/archive/refs/tags/v1.91.8.tar.gz" -o /tmp/shrikefly_imgui.tar.gz
    tar -xzf /tmp/shrikefly_imgui.tar.gz -C "$ROOT_DIR/desktop_cpp/third_party"
    rm -rf "$ROOT_DIR/desktop_cpp/third_party/imgui"
    mv "$ROOT_DIR/desktop_cpp/third_party/imgui-1.91.8" "$ROOT_DIR/desktop_cpp/third_party/imgui"
    rm -f /tmp/shrikefly_imgui.tar.gz
fi

if [[ ! -f "$ROOT_DIR/desktop_cpp/third_party/json/json.hpp" ]]; then
    echo "[deps] Downloading nlohmann/json v3.11.3..."
    mkdir -p "$ROOT_DIR/desktop_cpp/third_party/json"
    curl -fsSL "https://github.com/nlohmann/json/releases/download/v3.11.3/json.hpp" \
        -o "$ROOT_DIR/desktop_cpp/third_party/json/json.hpp"
fi

echo "[build] Building native C++ desktop app (build/ShrikeFlyControl)..."
NCPU="$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"
make -C "$ROOT_DIR/desktop_cpp" -j"$NCPU"

# Stop any stale open ShrikeFlyControl window so USB isn't double-opened and the latest build launches
if [[ "$DO_LAUNCH" -eq 1 || "$DO_FLASH" -eq 1 ]]; then
    if pgrep -x ShrikeFlyControl >/dev/null 2>&1; then
        echo "[proc] Closing previous ShrikeFlyControl instance..."
        pkill -x ShrikeFlyControl || true
        sleep 0.4
    fi
fi

# 4. Flash & verify ESP32-S3 firmware + LittleFS model image if a board is attached
if [[ "$DO_FLASH" -eq 1 ]]; then
    if [[ ! -x "$ARDUINO_CLI_BIN" ]]; then
        ARDUINO_CLI_BIN="$(command -v arduino-cli || true)"
    fi

    DETECTED_PORT="$PORT_ARG"
    if [[ "$PORT_ARG" == "auto" ]]; then
        DETECTED_PORT="$("$PY_BIN" -c 'from desktop.serial_link import detect_board_port; print(detect_board_port(prefer="uart") or "")')"
    fi

    if [[ -z "$DETECTED_PORT" ]]; then
        echo "[board] No Shrike ESP32-S3 USB port detected — skipping flash."
        echo "[board] Connect USB cable anytime and re-run ./shrikefly.sh to flash firmware."
    elif [[ "$USE_PREBUILT" -eq 1 || -z "$ARDUINO_CLI_BIN" || ! -x "$ARDUINO_CLI_BIN" ]]; then
        if [[ -x "$ROOT_DIR/firmware/prebuilt/flash_unix.sh" ]]; then
            echo "[flash] Using prebuilt ESP32-S3 binaries (no Arduino IDE compile needed) on $DETECTED_PORT..."
            if ! "$ROOT_DIR/firmware/prebuilt/flash_unix.sh" "$DETECTED_PORT"; then
                echo "[warn] Prebuilt flash did not complete (check BOOT+RST or esptool); launching desktop app..."
            fi
        else
            echo "[warn] arduino-cli and firmware/prebuilt/flash_unix.sh not found — launching desktop app..."
        fi
    else
        echo "[flash] Flashing ESP32-S3 firmware + Q8V16 brain on $DETECTED_PORT..."
        if ! "$PY_BIN" "$ROOT_DIR/tools/build_firmware.py" \
                --sfly "$ROOT_DIR/build/model_q8v16.sfly" \
                --port "$DETECTED_PORT" \
                --cli "$ARDUINO_CLI_BIN"; then
            if [[ "$DETECTED_PORT" == *usbmodem* && -t 0 ]]; then
                echo ""
                echo "[flash] Native USB bootloader entry failed on $DETECTED_PORT."
                read -r -p "Hold BOOT, tap RST on Shrike, then press Enter to retry (or type 's' to skip flash): " ans
                if [[ "${ans:-}" != "s" && "${ans:-}" != "S" ]]; then
                    "$PY_BIN" "$ROOT_DIR/tools/build_firmware.py" \
                        --sfly "$ROOT_DIR/build/model_q8v16.sfly" \
                        --port "$DETECTED_PORT" \
                        --cli "$ARDUINO_CLI_BIN"
                fi
            else
                echo "[warn] Board flash did not complete (check BOOT+RST or UART port); launching desktop app..."
            fi
        fi
    fi
fi

# 5. Open the native desktop control center
if [[ "$DO_LAUNCH" -eq 1 ]]; then
    echo "[launch] Opening ShrikeFly Control Center..."
    if [[ "$PORT_ARG" != "auto" ]]; then
        exec "$ROOT_DIR/build/ShrikeFlyControl" --root "$ROOT_DIR" --port "$PORT_ARG"
    else
        exec "$ROOT_DIR/build/ShrikeFlyControl" --root "$ROOT_DIR"
    fi
fi
