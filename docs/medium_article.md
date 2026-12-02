# Putting 4,800 Real Fruit Fly Neurons Inside 208 KiB of ESP32-S3 SRAM

*How we extracted two biological circuits from FlyWire v783, rejected FPGA offload in favor of fixed-point ESP32-S3 execution, replaced a sluggish Python UI with a 1.3 MB C++/OpenGL Control Center, and how Flash bank-switching can scale toward a whole insect brain.*

---

Most microcontroller neural demos run heavy inference on a laptop and treat the board as a serial bridge. For **ShrikeFly**, we wanted the reverse: the laptop should act strictly as a sensory environment and 3D monitor, while **every spike, synapse update, heading decode, and escape decision** executes natively inside the internal SRAM of a **Vicharak Shrike-Fi (ESP32-S3 @ 240 MHz)** with PSRAM disabled.

Here is the real build log — why we picked the ESP32-S3 over the board's FPGA, what survived integer quantization, what broke on live silicon, and how onboard Flash lets us expand this far beyond 4,800 neurons.

---

## 1. Why We Chose the ESP32-S3 Over the Onboard FPGA

The Vicharak Shrike-Fi pairs a dual-core **ESP32-S3** (`240 MHz`, `8 MB` Flash) with a **Renesas SLG47910 ForgeFPGA**. Early in design, we evaluated running neural steps directly in FPGA fabric and ruled it out cleanly:

- The `SLG47910` ForgeFPGA contains only **1,120 LUTs, 4 KiB BRAM, and 640 B of distributed RAM**, with no hardware floating-point unit and no space for `46,438` synaptic edges.
- Streaming membrane potentials and bitmaps across the 4 MHz internal MCU↔FPGA SPI bus already exceeds `2,176 µs` for just 512 cells — slower than a `1 ms` biological tick.

Rather than downsizing the experiment to a 128-neuron FPGA toy, we left the FPGA unused (`backend = 0`), turned **PSRAM completely off** for predictable internal DRAM timing, and ran the entire **4,800-neuron** connectome strictly on the **ESP32-S3** using fixed-point integer arithmetic.

### The Hardware–Desktop Split
- **ESP32-S3 (`firmware/shrike_fly/`):** Core 1 runs a deterministic `Q8V16` LIF tick loop in internal SRAM (`173.63 KiB` `.sfly` image + `35.5 KiB` runtime state = **`208.35 KiB`** total). It decodes circular-mean `EPG` heading, bilateral `PFL` walking drive, `GF` jump triggers, and live `4,800`-bit lesion/stroke masks. Core 0 handles framed `COBS + CRC-32` USB/UART I/O and optional 600-byte full-brain spike traces.
- **Native macOS Control Center (`build/ShrikeFlyControl`):** An early Python/Ursina 3D script dropped frames and caused UI hitches, so we rewrote the desktop layer completely in **C++17 / Objective-C++ / Cocoa / OpenGL 3.2 Core / Dear ImGui** (`4,504` LOC, `1.3 MB` ARM64 executable, **zero Python runtime needed**). Background async serial threads keep rendering locked smoothly while ESP32-S3 does 100% of neural computation.

> **[Insert Image: `site/assets/live_evasion.png`]**
> *Caption: Live USB telemetry (`Port: /dev/cu.usbmodem101`, `Tick: 203068`). Approaching loom fires `LPLC2`, triggering the 2-cell Giant Fiber escape takeoff in `306 ms` (`+196 ms` margin before impact) while 16 `EPG` wedges track compass heading.*

---

## 2. Carving Two Working Loops Out of 139,248 Neurons

The raw FlyWire FAFB `v783` connectome contains **139,248 neurons** and **15,091,983** directed synaptic pairs. Rather than training artificial weights from scratch, `tools/extract_flywire.py` seeds **707 identified cells** and expands 3 hops across candidate partners to **4,800 neurons** (`326,175` raw chemical edges):

1. **Visual Looming Escape:** Bilateral `LPLC2`, `LPLC1`, and `LC4` optic neurons converging onto left and right **Giant Fiber (`GF / DNp01`)** command cells.
2. **Central Complex Compass & Steering:** `ER` landmark gates projecting into a 16-wedge `EPG` ring sharpened by `Delta7` inhibition, shifted asymmetrically by `PEN1/PEN2` velocity integrators (`+3.4°..+5.5°` right vs. `-5.1°..-6.4°` left), and driving `PFL1/2/3` walking steering.

Rather than hand-labeling `EPG` glomeruli orientations, the extractor infers each `EPG` neuron's preferred circular angle directly from the **connectivity eigenmodes** of the biological `EPG–CX` graph.

---

## 3. Why `INT4` Collapsed While `Q8V16` Held (`57/57` Tests Passing)

Full `FP32` arrays for this subgraph require **`528.5 KiB`** — too tight for internal SRAM once FreeRTOS stacks, LittleFS, and USB CDC buffers load. Quantization and pruning sweeps (`results/quantization/quant_sweep_results.json`) quickly exposed two sharp cliffs:

- **Uniform `min_syn = 10` pruning dropped heading accuracy to `49.24°` MAE.** Preserving delicate core biological connections down to `min_syn = 3` (`14,427` kept exceptions -> **`46,438` directed edges**, `56.87%` of contacts) recovered **`4.32°` held-out cue MAE** inside **`208.35 KiB`** internal SRAM.
- **`INT4` (`Q4V16`) collapsed completely:** Under P99 scaling, 4-bit weights quantized **62.5% of edges to zero**, destroying sparse `LPLC2 -> GF` connections (`0%` escape detection, `180°` cue MAE).
- **`Q8V16` preserved behavior bit-exact:** Signed `INT8` weights with `INT16` voltages achieved **`100%` held-out escape detection**, **`0%` false positives**, **`4.32°` cue MAE**, and **`0.988×` spike-rate fidelity vs. `FP32`**. Host C++ parity runs all **`57/57`** pytest checks bit-exact at `57 µs` per host step.

> **[Insert Image: `site/assets/quant_sweep.png`]**
> *Caption: Pruning threshold vs. SRAM budget (left), held-out compass MAE across precisions (center), and escape selectivity vs. footprint (right).*

---

## 4. Measured Hardware Results & Four Real Bugs We Fixed

Probing the flashed ESP32-S3 directly (`results/hardware/board_probe.json`) and running closed-loop suites confirmed:
- **Live Evasion & Ablation Proof:** 100% held-out escape detection across four loom speeds (`263–578 ms` reaction). On hardware (`loom = 60,000`), `GF` fired `264` escape spikes; ablating just the **2 `GF` cells** over USB dropped escape events cleanly to **`0`**.
- **Live Compass Tracking & Circuit Lesions:** `+90°` sun input decoded live on ESP32-S3 to **`+86.0°`** (`+84.86°` ref, `conf = 0.919`); `-90°` locked to **`-80.91°`**. Silencing `EPG` stops spikes (`0` in 200ms); silencing `PEN` breaks bump confidence (`0.103`); silencing `Delta7` unleashes `3,352` diffuse spikes with valid lock lost.
- **Link Stability:** Over `623` RX / `239` TX frames including `600`-byte full-brain `4,800`-bit raster captures (`506` active bits), USB logged **`0` CRC errors**, **`0` dropped frames**, and **`94,648 B`** free internal heap.

Four concrete bugs caught on real hardware:
1. **Core 0 `8 KB` stack crash:** Stack-allocated COBS buffers crashed Core 0 once `4800b Trace` enabled; rewriting `protocol.cpp` with a byte-by-byte streaming `CobsWriter` and static RX frames restored `~6 KB` stack headroom.
2. **Walking paralysis stroke still jumps:** Silencing `EPG + PEN + Delta7 + PFL` (`CX + Walk` stroke) collapses locomotion, yet the fly still jumps from a looming threat. That matches real fly biology: the fast `LPLC2 -> GF` escape shortcut bypasses central-complex walking circuits (`Escape Reflex` or `Massive Total` strokes cut `GF` directly).
3. **Attractor hysteresis on `Cue +90/-90`:** Jumping instantaneously across `180°` trapped the recurrent ring bump near `-44.7°` until `CueStep` cleared membrane voltages cleanly between steps (`Clear Bump`). Truncating 4,800 cells out of 139k leaves `2,281` boundary neurons missing external drive, causing natural darkness drift toward `-40°`.
4. **Idle vs. burst timing:** Core 1 clears resting ticks in **`855 µs`** (`0` missed deadlines). Heavy active bursts (`376–779` firing neurons across `4,573–7,730` edges) take **`1,457–1,575 µs`** (`p99 = 2,125 µs`), pacing cleanly at `~0.65×` real time with zero dropped frames (`Drop = 0`).

> **[Insert Image: `site/assets/stroke_lesion.png`]**
> *Caption: Live CX + Motor stroke silencing 185 neurons (`EPG`, `PEN`, `Delta7`, `PFL`) on ESP32-S3, collapsing gait and flagging dead axons with pulsing crimson `X` markers.*

> **[Insert Image: `site/assets/ui_overview.png`]**
> *Caption: Release C++ Control Center featuring 16-wedge polar compass, `Clear Bump`, Head-Sun readout, neuroanatomy lesion hover info, and prebuilt Windows/Unix flash support.*

> **[Optional Demo Video Here]**

---

## 5. Future Scope: Using Flash Memory to Swap Brain Circuits

Our 4,800-neuron model fits cleanly inside **`208.35 KiB` of internal SRAM** with ~`85–94 KiB` heap remaining, while the full adult *Drosophila* connectome (~`139,248` neurons) is roughly **29×** too large to hold in internal SRAM at once.

Rather than crunching precision down to broken 2-bit approximations, we can treat the Shrike-Fi's **8 MB SPI Flash as a swappable brain cartridge bank**:

> **[Insert Image: `site/assets/flash_swap.png`]**
> *Caption: Modular Flash circuit paging: 8 MB SPI Flash stores multiple quantized `.sfly` connectome lobes while a ~64-byte context register seeds the active SRAM slot on swap.*

- Because `model_loader.cpp` already validates and loads `.sfly` images dynamically from LittleFS into SRAM via CRC-32 checks, `8 MB` Flash easily holds **10–15+ specialized lobes** at `~175–300 KiB` each:
  - **Bank 0 (`/models/escape_compass.sfly`):** Visual loom escape + `EPG` sun compass (`4,800` cells — built and running live today).
  - **Bank 1 (`/models/olfactory_mb.sfly`):** Antennal Lobe (`AL`) + Mushroom Body (`KC / MBON`) odor valence and associative learning.
  - **Bank 2 (`/models/optomotor_flight.sfly`):** Wide-field `HS / VS` optic flow stabilization and wing steering.
  - **Bank 3 (`/models/grooming_motor.sfly`):** Mechanosensory anterior/posterior leg cleaning circuits.
- **Persistent Context Hand-Off (~64 bytes):** Before unloading an active model (`sf_sim_free()`), the ESP32 saves a tiny persistent register (decoded `EPG` heading, threat arousal, recent reward/odor valence), reads the incoming `.sfly` circuit from Flash into SRAM in `~20 ms`, and seeds its sensory drives cleanly before issuing a new `HELLO` session.

One $10 microcontroller could cycle through a nearly complete sequential behavioral repertoire — navigation, escape, foraging, flight stabilization, and grooming — at full `Q8V16` biological fidelity.

---

## Run or Flash It Yourself

Everything — FlyWire extraction/quantization tools, ESP32-S3 firmware, the native C++ Control Center, prebuilt zero-compile Windows/Linux/macOS binaries (`firmware/prebuilt/`), and all `57` host parity tests — is live on GitHub:

**`https://github.com/ANKITRA-J/shrikefly`**

```bash
git clone https://github.com/ANKITRA-J/shrikefly.git
cd shrikefly
./shrikefly.sh              # builds Mac C++ UI + flashes ESP32-S3
./shrikefly.sh --prebuilt   # flashes precompiled binaries (no Arduino IDE needed)
./shrikefly.sh --no-flash   # opens Control Center directly afterward
```
