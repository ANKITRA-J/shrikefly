"""
tools/build_firmware.py
=======================
Stages the compiled .sfly model into firmware/shrike_fly/data/model.sfly, builds a
LittleFS filesystem image via mklittlefs, compiles ESP32-S3 firmware (PSRAM disabled),
and—when `--port` is provided—probes real flash size via esptool, flashes firmware +
LittleFS model image, and verifies the live Protocol v1 HELLO + METRICS handshake.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from desktop.serial_link import detect_board_port

ARDUINO_CLI = "/Applications/Arduino IDE.app/Contents/Resources/app/lib/backend/resources/arduino-cli"
ESP32_PKG = Path.home() / "Library/Arduino15/packages/esp32"

PARTITION_PRESETS = {
    "8MB": {
        "flash_flag": "FlashSize=8M,PartitionScheme=default_8MB,PSRAM=disabled",
        "offset": "0x670000",
        "size": 0x180000,
    },
    "4MB": {
        "flash_flag": "FlashSize=4M,PartitionScheme=default,PSRAM=disabled",
        "offset": "0x290000",
        "size": 0x160000,
    },
}


def make_fqbn(preset_key: str, transport: str) -> str:
    # Vicharak Shrike-Fi 8MB XMC flash requires DIO mode; keep Arduino I/O loop on Core 0
    # so Core 1 stays dedicated to the deterministic 1 ms SNN task.
    # Firmware enables both Serial0 (CH9102 UART0) and SF_USB_CDC (GPIO19/20 USB-JTAG) simultaneously.
    baud_flag = "UploadSpeed=921600," if transport == "cdc" else "UploadSpeed=460800,"
    mode_flags = f"CDCOnBoot=default,{baud_flag}FlashMode=dio,LoopCore=0,EventsCore=0"
    return f"esp32:esp32:esp32s3:{mode_flags},{PARTITION_PRESETS[preset_key]['flash_flag']}"


def _find_tool(pattern: str) -> str:
    matches = sorted(ESP32_PKG.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"Could not locate {pattern} under {ESP32_PKG}")
    return str(matches[-1])


def probe_flash_size(esptool_bin: str, port: str) -> str:
    """Query actual SPI flash capacity via esptool flash-id."""
    try:
        out = subprocess.check_output([esptool_bin, "--port", port, "flash-id"], stderr=subprocess.STDOUT, text=True)
    except subprocess.CalledProcessError as exc:
        msg = (exc.output or "").strip()
        if "usbmodem" in port.lower():
            raise RuntimeError(
                f"Could not enter bootloader via Native USB {port}. "
                "Hold BOOT + tap RST (or flash via the CH9102 UART port which supports auto-reset).\n"
                f"esptool output:\n{msg}"
            ) from exc
        raise RuntimeError(f"esptool flash-id failed on {port}:\n{msg}") from exc
    m = re.search(r"Detected flash size:\s*(\d+MB)", out, re.IGNORECASE)
    cap = m.group(1).upper() if m else "8MB"
    print(f"[probe] {port} -> {cap} flash detected")
    return "4MB" if cap == "4MB" else "8MB"


def main() -> int:
    ap = argparse.ArgumentParser(description="Build, pack LittleFS, flash & probe ShrikeFly ESP32-S3")
    ap.add_argument("--sfly", default="build/model_q8v16.sfly")
    ap.add_argument("--port", default=None, help="Serial port (or 'auto' to scan USB CDC/UART)")
    ap.add_argument("--flash-preset", choices=["auto", "8MB", "4MB"], default="auto")
    ap.add_argument("--cli", default=ARDUINO_CLI)
    ap.add_argument("--transport", choices=["auto", "cdc", "uart"], default="auto")
    ap.add_argument("--probe-only", action="store_true", help="Skip flashing and probe running board")
    ap.add_argument("--no-compile", action="store_true", help="Upload existing build/fw_out artifacts without re-compiling")
    args = ap.parse_args()

    sfly_src = ROOT / args.sfly
    if not sfly_src.exists():
        raise FileNotFoundError(f"Model image missing at {sfly_src}")
    expected_sha = hashlib.sha256(sfly_src.read_bytes()).hexdigest()

    data_dir = ROOT / "firmware" / "shrike_fly" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(sfly_src, data_dir / "model.sfly")
    print(f"[stage] {sfly_src} -> {data_dir / 'model.sfly'} ({sfly_src.stat().st_size / 1024:.1f} KiB, sha256={expected_sha[:12]})")

    port = args.port
    if port == "auto":
        port = detect_board_port(prefer="cdc" if args.probe_only else "uart")
        if not port:
            print("[error] No USB CDC/UART ESP32-S3 serial port found. Check USB data cable / BOOT+RST mode.", file=sys.stderr)
            return 2

    esptool_bin = _find_tool("tools/esptool_py/*/esptool")
    mklittlefs_bin = _find_tool("tools/mklittlefs/*/mklittlefs")

    preset_key = "8MB"
    if args.flash_preset != "auto":
        preset_key = args.flash_preset
    elif port and not args.probe_only:
        preset_key = probe_flash_size(esptool_bin, port)

    preset = PARTITION_PRESETS[preset_key]
    if args.transport == "auto":
        transport = "uart" if (port and "usbserial" in port.lower()) else "cdc"
    else:
        transport = args.transport
    fqbn = make_fqbn(preset_key, transport)
    build_path = ROOT / "build" / "fw_out"
    build_path.mkdir(parents=True, exist_ok=True)
    littlefs_img = ROOT / "build" / f"littlefs_{preset_key.lower()}.bin"

    # Build LittleFS filesystem image (page=256, block=4096) outside fw_out so arduino-cli does not wipe it
    subprocess.run(
        [mklittlefs_bin, "-c", str(data_dir), "-p", "256", "-b", "4096", "-s", str(preset["size"]), str(littlefs_img)],
        check=True,
    )
    print(f"[littlefs] Built {littlefs_img} ({preset_key} preset: offset={preset['offset']}, size={hex(preset['size'])})")

    if not args.probe_only:
        if not args.no_compile:
            cmd = [args.cli, "compile", "--fqbn", fqbn, "--build-path", str(build_path), str(ROOT / "firmware" / "shrike_fly")]
            print("[compile]", " ".join(cmd))
            subprocess.run(cmd, check=True)
        elif not (build_path / "shrike_fly.ino.bin").exists():
            raise FileNotFoundError(f"--no-compile specified but {build_path / 'shrike_fly.ino.bin'} does not exist")

        if port:
            print(f"[upload] Flashing sketch to {port} (transport={transport}) — keep cable plugged in...")
            subprocess.run(
                [args.cli, "upload", "--fqbn", fqbn, "-p", port, "--input-dir", str(build_path), str(ROOT / "firmware" / "shrike_fly")],
                check=True,
            )
            flash_baud = "460800" if transport == "uart" else "921600"
            print(f"[upload] Flashing LittleFS model image at {preset['offset']} to {port} (baud={flash_baud})...")
            subprocess.run(
                [esptool_bin, "--port", port, "--baud", flash_baud, "write-flash", preset["offset"], str(littlefs_img)],
                check=True,
            )

    if port:
        # Wait briefly for USB CDC re-enumeration after reset, then verify HELLO + TELEMETRY + METRICS
        print(f"[verify] Waiting for {port} Protocol v1 handshake...")
        time.sleep(2.0)
        from desktop.serial_link import SerialBoardLink
        link = SerialBoardLink(port, expected_sha256_hex=expected_sha)
        hello = link.connect(timeout_s=6.0)
        print(
            f"[HELLO] session={hello.session} N={hello.n_neurons} M={hello.n_edges} dt={hello.dt_us}us "
            f"clusters={hello.clusters} sha256={hello.model_sha256.hex()[:12]} match={not link.sha_mismatch}"
        )
        t_end = time.monotonic() + 6.0
        while time.monotonic() < t_end and (link.latest_telemetry is None or link.latest_metrics is None):
            time.sleep(0.1)
        if link.latest_telemetry:
            t = link.latest_telemetry
            print(
                f"[TELEM] tick={t.tick} latest_us={t.latest_tick_us} missed={t.missed_deadlines} "
                f"escape={t.escape_event_count} heading={t.decoded_heading_cdeg}"
            )
        if link.latest_metrics:
            m = link.latest_metrics
            print(
                f"[METRICS] p50={m.p50_us}us p95={m.p95_us}us p99={m.p99_us}us max={m.max_us}us "
                f"free_heap={m.free_internal_heap}B min_heap={m.min_free_internal_heap}B largest={m.largest_free_block}B"
            )
        link.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
