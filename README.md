# ShrikeFly — Quantized Biological Fly Brain SNN on Vicharak Shrike-Fi (ESP32-S3)

![ShrikeFly Live USB Control Center showing real-time Giant Fiber predator evasion](site/assets/evasion_demo.gif)

**ShrikeFly** brings an authentic biological neural circuit to microcontroller hardware: it extracts a **4,800-neuron, 46,438-synapse** *Drosophila melanogaster* brain circuit from the **FlyWire FAFB v783** whole-brain connectome, **quantizes it from `FP32` down to `Q8V16` fixed-point integer math** (`INT8` synaptic weights, `INT16` voltages, `INT32` accumulators), and runs it live inside the **512 KiB internal SRAM** (`208.35 KiB` brain + state footprint inside `280.64 KiB` allocatable boot DRAM, leaving **`~92.4 KiB`** free runtime heap in the UART build or **`~79.2 KiB`** with Dual-USB CDC active) of a **Vicharak Shrike-Fi (`ESP32-S3FN8` @ 240 MHz)** — with zero PSRAM and zero cloud/GPU dependency.

Your Mac acts purely as the **Control Center & sensory/body interface** via a native **`1.35 MB` (`1.29 MiB`) C++/OpenGL/ImGui desktop app** (`build/ShrikeFlyControl` — no Python/Ursina at runtime), while **100% of neural spiking, synaptic propagation, lesioning/strokes, heading decoding, and escape decisions happen on the ESP32-S3**.

---

## Live Hardware Demos & Architecture Charts

| Acute Stroke (`185` Cells) & Recovery (Live USB) | `2.65×` Eye-Level `EPG` Compass & Darkness Hold |
|---|---|
| ![Live Stroke and Recovery Demo](site/assets/stroke_demo.gif) | ![Live Compass and Darkness Hold Demo](site/assets/compass_demo.gif) |

| Pruning & Quantization Frontier (`Q8V16` vs `Q4/Q2`) | Flash Cartridge Brain-Swapping Architecture |
|---|---|
| ![Quantization Sweep](site/assets/quant_sweep.png) | ![Flash Brain Swapping Architecture](site/assets/flash_swap.png) |

---

## Why a Quantized Connectome SNN?

Instead of training a black-box statistical model from scratch, ShrikeFly compiles real biological connectome wiring directly into a deterministic **Spiking Neural Network (SNN)**:

- **Real Biological Circuits (`FlyWire v783`):** Combines the **Central Complex Heading Compass** (`EPG`, `PEN`, `Delta7`, `ER` sun landmark & `PFL` L/R leg steering) with the **Visual Looming Escape Reflex** (`LPLC2/LC4` eyes -> `2` **Giant Fiber (`GF`)** jump-takeoff command neurons).
- **`FP32` -> `Q8V16` Quantization (`2.54×` Memory Reduction):** Compresses full-precision connectome storage (`528.5 KiB` FP32 — which cannot fit alongside IRAM/RTOS/USB overhead in the chip's `512 KiB` total internal SRAM / `280.64 KiB` boot DRAM) down to a **`173.63 KiB`** CRC-verified `.sfly` image (`model_q8v16.sfly`) + **`34.72 KiB`** runtime state (**`208.35 KiB`** total, leaving `94,648 B` free heap in UART probe or `81,060 B` in Dual-USB CDC), verified bit-exact across **`57/57`** parity tests between Python reference, host C++, and ESP32-S3 firmware.
- **Hardware-Native Execution on Vicharak Shrike-Fi:** Core 1 executes the SNN kernel continuously while Core 0 streams **COBS + CRC-32/ISO-HDLC** binary telemetry, 37-cluster firing rates, and optional **4,800-bit per-neuron spike rasters** over USB to macOS.

### Post-Training Quantization & Connectome Fitting Pipeline (`tools/compile_model.py`)

Instead of gradient-based weight training, `ShrikeFly` fits and quantizes biological EM synapse counts (`FlyWire v783`) directly to fixed-point silicon in four deterministic stages:

1. **Salience-Preserving Edge Pruning (`min_syn=10` + Core `>=3`):** Uniform `min_syn >= 10` magnitude pruning cuts SRAM down to `166.09 KiB`, but breaks compass tracking (`49.24°` MAE) by deleting sparse Central Complex recurrent connections. Keeping verified biological core pathways down to `min_syn >= 3` preserves `14,427` structurally salient synapses (`46,438` total directed edges, `56.87%` of `1,347,386` signed contacts) and restores held-out heading error to **`4.32°` MAE** inside **`208.35 KiB`**.
2. **Per-Neuron E/I Target Normalization (`target_normalized`):** Rescales each neuron's incoming excitatory contacts (`E_i`, `+1` ACh/Glu) to `7.2` and inhibitory contacts (`I_i`, `-1` GABA and context-specific Glu on `Delta7`/`ER`) to `6.5` with a denominator floor of `30.0`, equalizing extreme biological fan-in skew without tuning learned weights.
3. **`P99` Symmetric Quantization (`INT8`, `[-127, +127]`):** Calibrates integer step scale (`weight_unit = 155` for threshold `V_unit = 4096`) at the **99th percentile (`P99`)** of normalized weights with `15%` headroom (`0.85 * 127`) using deterministic half-away-from-zero rounding (`-128` reserved). Only `0.79%` of weights zero out and `0.61%` clip; by comparison, `Q4V16` (`INT4`, `q_max = 7`) expands step width by `18.1×`, zeroing **`62.51%`** of synapses and snapping `LPLC2 -> GF` escape (`0%` detection, `180.00°` MAE).
4. **Mixed-Precision State (`INT32` Accumulator, `INT16` Voltage, `Q15` Leak) & Zero-Copy `.sfly`:** Spiking axons scan via bitset `__builtin_ctz` into `INT32` accumulators (`accum[dst] += q_w`), scale once (`accum * weight_unit`), decay `INT16` voltage (`[-8192, 4095]`, 2-step refractory) with `Q15` integer leak (`alpha_q15 = 29648 / 32768 ≈ exp(-1/10)`), and pack cleanly into 10 CRC-32 CSR binary sections (`173.63 KiB`). Dropping voltage to `INT8` (`Q8V8`) degrades darkness bump memory (`0.106` vs `0.328` confidence).

---

## Scaling to the Full `139,248`-Neuron Fly Brain (Shrike-Fi Flash vs. Vicharak Vaaman & Axon)

While `Shrike-Fi` (`512 KiB` SRAM, `8 MB` Flash) fits `4,800`-neuron behavioral subcircuits in internal SRAM and can page `10–15+` specialized `.sfly` lobes sequentially from SPI Flash, loading **all `139,248` neurons and `15,091,983` directed pairs simultaneously** (`uint32 col_idx` + `INT8` CSR + state) takes **`73.47 MiB`** in `Q8V16` (`116.92 MiB` in `FP32`). Stepping up within the **Vicharak** hardware lineup holds the entire brain in live memory at once:

| Vicharak Board | Compute & Fabric | Memory & Storage | Whole-Fly `139,248N` Brain Role |
|---|---|---|---|
| **Vicharak Shrike-Fi** *(current)* | ESP32-S3 (`240 MHz`) + tiny `SLG47910` FPGA (`1,120` LUTs, `4 KiB` BRAM) | `512 KiB` SRAM (`280.64 KiB` boot DRAM), `8 MB` SPI Flash, `0` PSRAM | Runs **`4,800N` lobes (`208.35 KiB`)** live; scales sequentially via **`8 MB` Flash cartridge swapping (`~20 ms`)** |
| **Vicharak Vaaman** | `Rockchip RK3399` (2×A72 + 4×A53) + **`Efinix Trion T120` FPGA** (`112,128` LEs, `5,407 Kb` BRAM, `320` 18×18 multipliers) | `2–4 GB LPDDR4` (CPU) + **dedicated `512 MB–1 GB DDR3L` FPGA RAM**, eMMC / NVMe | **`73.47 MiB` full `139kN` `Q8V16` CSR** fits ~`7×` inside the FPGA's dedicated `DDR3L` for parallel hardware spike lanes |
| **Vicharak Axon** *(or Axon-Lite)* | `Rockchip RK3588` (4×A76 + 4×A55) + **`6 TOPS` `INT4/INT8/INT16/FP16` matrix coprocessor** *(RK3576 on Axon-Lite)* | **`4–32 GB LPDDR4X/LPDDR5`** (commonly `8 GB`), eMMC 5.1 + M.2 NVMe | Holds the **entire `139,248N` (`15.1M`-edge) connectome** in RAM (`Q8V16` or `FP32`) with zero pruning/swapping + local 3D telemetry |

---

## System Architecture

```text
Offline Pipeline (tools/ + reference/)
  FlyWire v783 Connectome (annotations TSV + connections Parquet)
    -> extract_flywire.py  : 4,800 neurons, 326,175 raw edges
    -> compile_model.py    : Quantizes FP32 -> Q8V16 (173.63 KiB build/model_q8v16.sfly)
    -> validate_graph.py   : CRC-32 / SHA-256, CSR, and C++ memory layout checks

Live Edge Brain — Vicharak Shrike-Fi (ESP32-S3FN8 @ 240 MHz, 512 KiB SRAM, 8 MB Flash, 0 PSRAM)
  LittleFS (/model.sfly) -> Zero-Copy Internal DRAM Loader (208.35 KiB used of 280.64 KiB boot heap; ~92.4 KiB UART / ~79.2 KiB USB-CDC free)
    -> Core 1 : Deterministic Q8V16 LIF Spiking Kernel + Sensory + Motor/Compass Decode
    -> Core 0 : Non-blocking COBS + CRC-32 Binary Protocol v1 over USB (CDC / UART)

Desktop Control Center — Native macOS C++17 / ObjC++ / OpenGL 3.2 (build/ShrikeFlyControl)
  desktop_cpp/src/ (4,512 LOC, zero Python needed at runtime)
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

### Quick Run (Already Cloned / Smart Auto-Run)

Plug in your Vicharak Shrike-Fi (or run disconnected) and run:

```bash
cd "path/to/shrikefly"
./shrikefly.sh
```

`./shrikefly.sh` handles everything automatically so it **just runs** whether your board is already flashed or blank:
- **Board already running matching `Q8V16` firmware?** Skips flashing automatically and opens `build/ShrikeFlyControl` immediately.
- **Board blank or running other firmware?** Auto-flashes `Q8V16` + LittleFS (using prebuilt binaries if `arduino-cli` isn't installed) and then opens the Control Center.
- **No board plugged in?** Skips flashing cleanly and still launches the desktop Control Center.
- **Direct instant binary launch (skip wrapper checks):** `./build/ShrikeFlyControl --root .` (or `--no-flash` via `./shrikefly.sh --no-flash`).

### First-Time Setup from GitHub

```bash
git clone https://github.com/ANKITRA-J/shrikefly.git
cd shrikefly
./shrikefly.sh
```

**What `./shrikefly.sh` does automatically:**
1. Creates `.venv` and installs [requirements.txt](requirements.txt) if not present.
2. Stages `build/brain_3d.json` (from `data/processed/brain_3d.json`) and compiles `build/model_q8v16.sfly` if missing.
3. Downloads Dear ImGui `v1.91.8` & `nlohmann/json v3.11.3` (into `desktop_cpp/third_party/`) if absent and compiles **`build/ShrikeFlyControl`**.
4. Auto-detects the connected Shrike-Fi USB port, probes whether matching `Q8V16` firmware (`sha256`) is already running, and **only flashes** if missing/outdated (`--flash` forces re-flash; `--prebuilt` uses zero-compile `.bin` images; `--no-flash` skips probing/flashing completely).
5. Closes any stale window and launches the native **ShrikeFly Control Center**.

> **Note on Native USB (`cu.usbmodem*`) vs UART (`cu.usbserial*`):**
> The UART port auto-resets for flashing. If using the ESP32-S3 Native USB port and bootloader entry fails, `./shrikefly.sh` prompts you to hold **`BOOT`**, tap **`RST`**, and press `Enter` to flash.

### Launcher Options (`--no-flash`, `--flash`, `--prebuilt`)

- **Default (`./shrikefly.sh`):** Smart mode — probes USB once (~1.5s), skips flashing if ShrikeFly `Q8V16` is already on the board, flashes if needed, or launches disconnected if no board is attached.
- **Skip Probe/Flash (`./shrikefly.sh --no-flash` or `./build/ShrikeFlyControl --root .`):** Launches the desktop Control Center straight away without checking or touching Flash.
- **Force Re-Flash (`./shrikefly.sh --flash` / `./shrikefly.sh --prebuilt`):** Re-writes the compiled sketch (`shrike_fly.ino.bin`) or prebuilt `firmware/prebuilt/` `.bin` images and `model.sfly` onto the **8 MB flash chip** (`--no-launch` skips opening GUI; `--port /dev/cu.usbmodem1101` sets the port explicitly).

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
| Board Internal SRAM (`ESP32-S3FN8`) | **512 KiB** total SRAM (`280.64 KiB` allocatable DRAM at boot, `0` PSRAM); **208.35 KiB** used (`~92.4 KiB` UART / `~79.2 KiB` Dual-USB free heap) vs `528.5 KiB` FP32 | `docs/hardware_results.md`, `results/quantization/` |
| Native C++ Desktop Binary | **1.35 MB** (`1.29 MiB`) Mach-O `arm64` (`4,512` LOC in `desktop_cpp/src/`) | `build/ShrikeFlyControl` |
| ESP32-S3 Firmware Footprint | **2,101** LOC (`360,022 B` Flash `10.8%` UART / `364,688 B` `10.9%` Dual-USB prebuilt, `40,304 B` static DRAM `12.3%`) | `docs/hardware_results.md`, `firmware/prebuilt/` |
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
