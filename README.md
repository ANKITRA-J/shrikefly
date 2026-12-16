# ShrikeFly — Quantized Biological Fly Brain SNN on Vicharak Shrike-Fi (ESP32-S3)

![ShrikeFly Live USB Control Center showing Giant Fiber predator evasion in 306 ms](site/assets/live_evasion.png)

**ShrikeFly** brings an authentic biological neural circuit to microcontroller hardware: it extracts a **4,800-neuron, 46,438-synapse** *Drosophila melanogaster* brain circuit from the **FlyWire FAFB v783** whole-brain connectome, **quantizes it from `FP32` down to `Q8V16` fixed-point integer math** (`INT8` synaptic weights, `INT16` voltages, `INT32` accumulators), and runs it live inside the **512 KiB internal SRAM** (`208.35 KiB` brain + state footprint inside `280.64 KiB` allocatable boot DRAM, leaving **`~92.4 KiB`** free runtime heap) of a **Vicharak Shrike-Fi (`ESP32-S3FN8` @ 240 MHz)** — with zero PSRAM and zero cloud/GPU dependency.

Your Mac acts purely as the **Control Center & sensory/body interface** via a native **`1.3M` C++/OpenGL/ImGui desktop app** (`build/ShrikeFlyControl` — no Python/Ursina at runtime), while **100% of neural spiking, synaptic propagation, lesioning/strokes, heading decoding, and escape decisions happen on the ESP32-S3**.

---

## Screenshots & Quantization Charts

| Live USB Predator Evasion (`306 ms`) | Acute Stroke & 3D Lesion Masking |
|---|---|
| ![Live USB Evasion](site/assets/live_evasion.png) | ![Stroke Simulation](site/assets/stroke_lesion.png) |

| Release 6-Panel Control Center (`Clear Bump` Dial) | Pruning & Quantization Frontier (`Q8V16` vs `Q4/Q2`) |
|---|---|
| ![Control Center Overview](site/assets/ui_overview.png) | ![Quantization Sweep](site/assets/quant_sweep.png) |

---

## Why a Quantized Connectome SNN?

Instead of training a black-box statistical model from scratch, ShrikeFly compiles real biological connectome wiring directly into a deterministic **Spiking Neural Network (SNN)**:

- **Real Biological Circuits (`FlyWire v783`):** Combines the **Central Complex Heading Compass** (`EPG`, `PEN`, `Delta7`, `ER` sun landmark & `PFL` L/R leg steering) with the **Visual Looming Escape Reflex** (`LPLC2/LC4` eyes -> `2` **Giant Fiber (`GF`)** jump-takeoff command neurons).
- **`FP32` -> `Q8V16` Quantization (`2.5×+` Memory Reduction):** Compresses full-precision connectome storage (`528.5 KiB` FP32 — which cannot fit alongside IRAM/RTOS/USB overhead in the chip's `512 KiB` total internal SRAM / `280.64 KiB` boot DRAM) down to a **`173.63 KiB`** CRC-verified `.sfly` image (`model_q8v16.sfly`) + **`35.5 KiB`** runtime state (**`208.35 KiB`** used, leaving `94,648 B` free heap), verified bit-exact across **`57/57`** parity tests between Python reference, host C++, and ESP32-S3 firmware.
- **Hardware-Native Execution on Vicharak Shrike-Fi:** Core 1 executes the SNN kernel continuously while Core 0 streams **COBS + CRC-32/ISO-HDLC** binary telemetry, 37-cluster firing rates, and optional **4,800-bit per-neuron spike rasters** over USB to macOS.

---

## System Architecture

```text
Offline Pipeline (tools/ + reference/)
  FlyWire v783 Connectome (annotations TSV + connections Parquet)
    -> extract_flywire.py  : 4,800 neurons, 326,175 raw edges
    -> compile_model.py    : Quantizes FP32 -> Q8V16 (173.63 KiB build/model_q8v16.sfly)
    -> validate_graph.py   : CRC-32 / SHA-256, CSR, and C++ memory layout checks

Live Edge Brain — Vicharak Shrike-Fi (ESP32-S3FN8 @ 240 MHz, 512 KiB SRAM, 8 MB Flash, 0 PSRAM)
  LittleFS (/model.sfly) -> Zero-Copy Internal DRAM Loader (208.35 KiB used of 280.64 KiB boot heap; ~92.4 KiB free)
    -> Core 1 : Deterministic Q8V16 LIF Spiking Kernel + Sensory + Motor/Compass Decode
    -> Core 0 : Non-blocking COBS + CRC-32 Binary Protocol v1 over USB (CDC / UART)

Desktop Control Center — Native macOS C++17 / ObjC++ / OpenGL 3.2 (build/ShrikeFlyControl)
  desktop_cpp/src/ (4,504 LOC, zero Python needed at runtime)
    -> Sends environmental inputs (Sun angle, Darkness, Turn velocity, Predator loom)
    -> Receives live EPG compass, PFL L/R steering, GF jump events & 4,800N spike frames
```

---

## How to Install & Run (`shrikefly.sh`)

### Prerequisites (macOS)
1. **Xcode Command Line Tools** (`clang++`, `make`):
   ```bash
   xcode-select --install
   ```
2. **Python 3.9+** (`python3`) for build/flash scripts (`python -m venv`).
3. **Arduino IDE 2.x** (or `arduino-cli`) with the **`esp32:esp32`** board package installed (required to compile/flash firmware to the Vicharak Shrike-Fi).
4. **Vicharak Shrike-Fi (ESP32-S3)** connected via a USB data cable.

### Clone & First-Time Setup (Flashes Board + Installs & Opens Desktop App)

```bash
git clone https://github.com/ANKITRA-J/shrikefly.git
cd shrikefly
./shrikefly.sh
```

**What `./shrikefly.sh` does automatically:**
1. Creates `.venv` and installs [requirements.txt](requirements.txt) if not present.
2. Stages `build/brain_3d.json` (from `data/processed/brain_3d.json`) and compiles `build/model_q8v16.sfly` if missing.
3. Downloads Dear ImGui `v1.91.8` & `nlohmann/json v3.11.3` (into `desktop_cpp/third_party/`) if absent and compiles **`build/ShrikeFlyControl`**.
4. Auto-detects the connected Shrike-Fi USB port and **flashes** both the ESP32-S3 firmware and the `model.sfly` LittleFS brain image (`tools/build_firmware.py`).
5. Closes any stale window and launches the native **ShrikeFly Control Center**.

> **Note on Native USB (`cu.usbmodem*`) vs UART (`cu.usbserial*`):**
> The UART port auto-resets for flashing. If using the ESP32-S3 Native USB port and bootloader entry fails, `./shrikefly.sh` prompts you to hold **`BOOT`**, tap **`RST`**, and press `Enter` to flash.

### What Does "Flashing" vs `--no-flash` Mean?

- **Flashing (`./shrikefly.sh`):** Writes the compiled brain program (`shrike_fly.ino.bin`) and `4,800`-neuron quantized model (`model.sfly`) onto the ESP32-S3's permanent **8 MB flash chip**. You only need to do this **once** (or after changing firmware / `.sfly` models) — unplugging the board will **not** erase it.
- **Skip Re-Flashing (`./shrikefly.sh --no-flash`):** Leaves the already-installed brain untouched on the Shrike-Fi, rebuilds the Mac C++ app if needed, and opens the GUI immediately:
  ```bash
  ./shrikefly.sh --no-flash
  ```
- Other options: `./shrikefly.sh --prebuilt` (flash prebuilt binaries directly, skipping Arduino compile), `./shrikefly.sh --no-launch` (build/flash without opening GUI), `./shrikefly.sh --port /dev/cu.usbmodem101`.

### Prebuilt Firmware Bundle (`firmware/prebuilt/` — Windows / Linux / Zero-Compile Flash)

You don't need Arduino IDE, `arduino-cli`, `mklittlefs`, or Python compilation scripts just to flash your Vicharak Shrike-Fi. Precompiled binaries for the ESP32-S3 (`Q8V16`, `4,800` neurons) are packaged under [firmware/prebuilt/](firmware/prebuilt/README.md):

- **Windows (`esptool` only):**
  ```bat
  cd firmware\prebuilt
  flash_windows.bat COM4
  ```
- **macOS / Linux (`esptool` only):**
  ```bash
  ./firmware/prebuilt/flash_unix.sh
  ```
- **Web Browser (no CLI install):** Use Chrome/Edge WebSerial ESPTool with the 5 offset files listed in [firmware/prebuilt/README.md](firmware/prebuilt/README.md).
- **Note on Desktop Control Center:** The native C++/OpenGL app (`build/ShrikeFlyControl`) targets macOS Cocoa; Windows/Linux users can still flash the ESP32-S3 brain with `firmware/prebuilt/` and use serial tools or the cross-platform Python/Ursina viewer (`desktop/fly_brain_3d.py`).

---

## Using the Control Center (6 Live Panels)

1. **Behavioral Arena (Top-Left):**
   - Adjust **`Sun°`** (visual compass landmark), toggle **`Dark`** (tests compass memory without visual cues), toggle **`Walk`** (closed-loop `PFL` walking), press **`LAUNCH PREDATOR (L)`**, or trigger simulated **Acute Strokes (`K`) / Recovery (`J`)**:
     - `CX + Walk`: Silences `EPG`, `PEN`, `Delta7`, and `PFL` (loses compass & walking legs, while `LPLC2 -> GF` jump reflex remains intact).
     - `Escape Reflex`: Silences `LPLC2 + GF` (visual loom blindness / cannot jump -> `STRUCK`).
     - `Ring Collapse`: Silences `Delta7 + ER` (disinhibited compass ataxia).
     - `Massive Total`: Silences all 7 circuit groups (`100%` collapse + no escape).
2. **3D Connectome (`4,800N`) (Top-Right):**
   - Filter views (`All`, `Compass`, `Escape`, `Steering`), switch to eye-level **`Level`** / **`Zoom CX`**, zoom **`0.45x–10.0x`**, toggle **`Tracts`** signal flow, or **hover/click neurons directly in 3D** (or use the **`Lesions:`** bar below) to silence/restore individual circuits (`EPG`, `PEN`, `Delta7`, `LPLC2`, `GF`, `PFL`, `ER`).
3. **EPG Compass & Circuits (Bottom-Left):**
   - Live 16-wedge glomeruli polar ring (`Sun - Yaw` cue ray, angular error arc, `Clear Bump` reset, and bilateral `LPLC2`, `GF`, and `PFL L/R` activity bars).
4. **Oscilloscope, 4,800N Raster & ESP32 Budget (Bottom-Center):**
   - Real-time circuit traces, optional **`4800b Trace`** full-brain spike raster (`seq` bitmap frames), and Core 1 timing telemetry.
   - *About `(OVERRUN)` below the raster:* Core 1 targets a `1,000 µs` (`1 ms`) biological step. Idle ticks finish in `~855 µs` (`0` overruns), while heavy bursts (`380–779` simultaneous spikes) take `~1.45–1.58 ms`, asserting `(OVERRUN)`. Zero spikes or frames are dropped (`Drop = 0`) and math remains bit-exact (~`0.65x` real-time pace).
5. **Auto Protocols & Escape Ledger (Bottom-Right):**
   - One-click **`Escape Check`**, **`Cue +90/-90`** (resets bump before testing `+90°` & `-90°`), **`Darkness Hold`**, and **`GF 2-Cell Proof`**, plus predator reaction ledger and optional `.jsonl` recording (`Record Log`, stored under `results/behavior/`).

---

## Key Verified Metrics (`flywire_v783`, `Q8V16`, `N = 4,800`)

| Metric | Value | Source |
|---|---|---|
| Connectome Dataset | FlyWire FAFB `v783` | `data/processed/extraction_report.json` |
| Pruned Deployed Graph | **4,800 neurons**, **46,438 directed edges** (`56.9%` raw contacts) | `data/processed/manifest.json` |
| Quantized Binary Size (`Q8V16`) | **173.63 KiB** (`build/model_q8v16.sfly`) | `data/processed/manifest.json` |
| Board Internal SRAM (`ESP32-S3FN8`) | **512 KiB** total SRAM (`280.64 KiB` allocatable DRAM at boot, `0` PSRAM); **208.35 KiB** used (`~92.4 KiB` free heap) vs `528.5 KiB` FP32 | `docs/hardware_results.md`, `results/quantization/` |
| Native C++ Desktop Binary | **1.3M** Mach-O `arm64` (`4,504` LOC in `desktop_cpp/src/`) | `build/ShrikeFlyControl` |
| ESP32-S3 Firmware Footprint | **2,101** LOC (`360,022 B` Flash `10%`, `40,304 B` static DRAM `12%`) | `docs/hardware_results.md` |
| On-Board ESP32-S3 Runtime (`240 MHz`) | Idle: **`855 µs` (`0` missed)**; Burst: **`1,457 µs` (`0` dropped frames)** | `results/hardware/board_probe.json` |
| Host C++ Kernel Parity Benchmark | **`57.0 µs`** median tick (`N=4,800, M=46,438`) | `results/hardware/host_benchmark.json` |
| Automated Test Suite | **57 / 57 passing** | `pytest` (`tests/`) |

---

## Repository Structure

```text
├── shrikefly.sh                  # One-command setup, ESP32-S3 flash & C++ app launcher
├── desktop_cpp/                  # Native macOS C++/ObjC++ Control Center (OpenGL 3.2 + Dear ImGui)
│   ├── Makefile
│   └── src/                      # main.mm, lab_state.*, ui_panels.*, gl_viewports.*, serial_transport.*
├── firmware/
│   ├── shrike_fly/               # ESP32-S3 dual-core Arduino firmware & Q8V16 SNN C++ kernel
│   ├── prebuilt/                 # Precompiled .bin images + flash_windows.bat / flash_unix.sh
│   └── host_tests/               # Host C++ bridge -> build/libshrikefly_host.dylib
├── data/processed/               # Pre-extracted FlyWire v783 circuit (brain_3d.json, parquet, manifest)
├── configs/                      # FlyWire schemas, circuits (combined/escape/heading), Q* profiles
├── reference/                    # Bit-exact Python SNN reference, fixed-point codecs & Protocol v1
├── tools/                        # Fetch, extract, compile, validate, quant sweep & ESP32 flasher
├── tests/                        # Unit, format, protocol, behavioral & C++ parity tests (57 tests)
├── docs/                         # docs/hardware_results.md & docs/model_card.md
├── results/                      # Verified hardware probe JSON, quantization sweep & behavior reports
└── desktop/ + fly_brain_3d.py    # Legacy Python/Ursina prototype viewer
```

---

## Developer Workflows & Verification

Run the C++ host parity library and full `57`-test suite:

```bash
make -C firmware/host_tests
.venv/bin/python -m pytest -v
```

Re-extract or re-compile from FlyWire source data (`data/raw/`):

```bash
.venv/bin/python tools/fetch_flywire_v783.py --use-hf-parquet
.venv/bin/python tools/extract_flywire.py --mode flywire --config configs/flywire_v783.yaml --circuit configs/circuits/combined.yaml --out-dir data/processed
.venv/bin/python tools/compile_model.py --processed-dir data/processed --profile configs/profiles/q8v16.yaml --out build/model_q8v16.sfly --min-syn 10 --preserve-core-min-syn 3
.venv/bin/python tools/validate_graph.py --input data/processed --sfly build/model_q8v16.sfly
```

Run quantization precision sweeps (`f32`, `q8v16`, `q4v16`, `q8v8`, `q4v8`, `q2v16`):

```bash
.venv/bin/python tools/quantization_sweep.py --processed-dir data/processed --out-dir results/quantization
```
