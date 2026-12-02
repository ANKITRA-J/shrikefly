# Prebuilt ESP32-S3 Firmware Bundle (Zero-Compile Flashing)

These exact binaries are precompiled for the **Vicharak Shrike-Fi (ESP32-S3, 8 MB Flash, DIO @ 80 MHz, PSRAM disabled)** with the **4,800-neuron FlyWire `v783` `Q8V16`** brain model (`model_sha256`: `19a5171f4b96...`).

You do **not** need Arduino IDE, `arduino-cli`, `mklittlefs`, or Python model compilation to flash the board.

## Flash Offsets & Files

| Offset | File | Contents |
|---|---|---|
| `0x0` | `bootloader.bin` | ESP32-S3 DIO 80 MHz second-stage bootloader |
| `0x8000` | `partitions.bin` | `default_8MB` partition table |
| `0xe000` | `boot_app0.bin` | Arduino OTA boot data |
| `0x10000` | `shrike_fly.bin` | ShrikeFly dual-core SNN + COBS Protocol v1 firmware |
| `0x670000` | `littlefs_8mb.bin` | LittleFS filesystem containing `/model.sfly` (`173.63 KiB`) |

## Option A — Windows (`flash_windows.bat`)

1. Install [`esptool`](https://pypi.org/project/esptool/) once (`pip install esptool`), or ensure Python has `esptool`.
2. Plug in your Vicharak Shrike-Fi over USB.
3. Run:
   ```bat
   flash_windows.bat COM4
   ```
   *(Or double-click `flash_windows.bat` to pick the `COM` port interactively.)*

## Option B — macOS / Linux (`flash_unix.sh`)

```bash
./flash_unix.sh
# or specify port explicitly:
./flash_unix.sh /dev/cu.usbserial-5C3D1022851
```

## Option C — Browser WebSerial (Zero CLI Install)

Open Chrome or Edge on Windows/macOS/Linux with **Adafruit WebSerial ESPTool** or **Espressif esptool-js**, connect at `460800` baud (hold `BOOT` + tap `RST` first if using Native USB), and enter the 5 addresses and files from the table above.
