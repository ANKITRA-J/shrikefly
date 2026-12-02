# Putting a 4,800-Neuron Biological Fly Brain Inside 208 KiB of ESP32-S3 SRAM

*How we extracted a real Drosophila connectome slice from FlyWire v783, quantized it down to Q8V16 fixed-point C++, built a 1.3 MB native OpenGL Control Center, and what it took to debug it on real hardware.*

---

Most microcontroller neural projects run heavy inference on a laptop and treat the board as a dumb serial bridge. For **ShrikeFly**, we wanted the reverse: the laptop should behave strictly like a sensory environment and display monitor, while **every spike, synapse update, heading decode, and escape decision** runs natively inside the internal SRAM of a **Vicharak Shrike-Fi (ESP32-S3 @ 240 MHz)** with PSRAM disabled.

Here is the actual engineering log — what fit, what broke under quantization, the firmware bugs we hit on real hardware, and how Flash bank-switching can scale this past 4,800 neurons.

---

## 1. The Split: ESP32-S3 Brain vs. macOS Body

On a normal laptop CPU (Apple Silicon M-series), stepping 4,800 Leaky Integrate-and-Fire (LIF) neurons across 46,438 synapses takes **57 µs**. That makes it tempting to keep compute on the host machine.

Instead, we split the architecture cleanly:

- **ESP32-S3 (The Brain):** Core 1 runs a deterministic fixed-point SNN tick loop in internal DRAM (`Q8V16`: signed 8-bit weights, 16-bit membrane voltages, 32-bit accumulators). It computes circular-mean `EPG` compass heading, differential `PFL` walking leg drive, `GF` jump takeoff commands, and applies live 4,800-bit stroke/lesion bitmasks. Core 0 handles framed `COBS + CRC-32/ISO-HDLC` USB/UART I/O and optional 600-byte full-brain spike traces.
- **macOS Control Center (`build/ShrikeFlyControl`, 1.3 MB C++17 / OpenGL / Dear ImGui):** An earlier Python/Ursina prototype dropped frames and introduced latency jitter, so we replaced the runtime UI with native C++ (`4,504` LOC) and background non-blocking serial threads. It computes only world kinematics (fly pose, sun landmark angle, darkness, predator looming geometry) and displays what the microcontroller sends back.

> **[Insert Image: `site/assets/live_evasion.png`]**
> *Caption: Live USB telemetry (`LIVE USB Port: /dev/cu.usbmodem101`, `Tick: 203068`). When the visual looming stimulus hits threshold on ESP32-S3, bilateral `LPLC2` detectors trigger the 2-cell Giant Fiber escape circuit (`306 ms` reaction, `+196 ms` margin before impact).*

---

## 2. Carving Two Circuits Out of 139,248 Neurons

The raw FlyWire FAFB `v783` connectome contains **139,248 neurons** and **15,091,983** directed connections. Rather than training synthetic weights from scratch, `tools/extract_flywire.py` seeds **707 core neurons** and expands 3 hops across candidate interneurons up to **4,800 cells** (`326,175` raw edges):

1. **Visual Looming Escape:** Bilateral `LPLC2`, `LPLC1`, and `LC4` lobula columnar neurons feeding directly into **left and right Giant Fiber (`GF` / `DNp01`)** command neurons.
2. **Central Complex Compass & Steering:** `ER` landmark gates projecting into the 16-wedge `EPG` ellipsoid-body ring, lateral sharpening via `Delta7`, asymmetric angular velocity integration through `PEN1/PEN2` (`+3.4°..+5.5°` right vs. `-5.1°..-6.4°` left shift), and downstream `PFL1/2/3` descending steering outputs.

One neat detail from extraction: we didn't hand-label preferred compass angles for the 16 `EPG` wedges. Instead, `_assign_flywire_epg_angles()` infers each `EPG` neuron's circular preferred angle directly from the **connectivity eigenmodes** of the biological `EPG–CX` matrix.

---

## 3. Why `INT4` Collapsed While `Q8V16` Held

Full-precision `FP32` storage for this subgraph runs **~528.5 KiB**. Once FreeRTOS task stacks, LittleFS buffers, and USB serial buffers take their slice of internal SRAM on an ESP32-S3 with PSRAM disabled, `528.5 KiB` leaves uncomfortably tight headroom.

We ran systematic pruning and post-training quantization sweeps (`results/quantization/quant_sweep_results.json`):

- **Uniform `min_syn = 10` pruning Trap:** Cutting all pairs below 10 synaptic contacts shrank SRAM to `166.1 KiB`, **but raised held-out heading error to `49.24°` MAE**. Preserving core biological pathways down to `min_syn = 3` (`14,427` preserved exceptions -> **46,438 directed edges**, `56.87%` of raw contacts) pulled heading error back down to **`4.32°` MAE** inside **`173.63 KiB`** (`.sfly` binary) and **`208.35 KiB`** total internal SRAM.
- **Why `INT4` / `INT2` failed:** Under P99 calibration, 4-bit weights (`Q4V16`) quantized **62.5% of edges to zero**, erasing weaker `LPLC2 -> GF` synapses. Escape detection plummeted from `100%` to **`0%`** and heading MAE exploded to `180°`.
- **Why `Q8V16` won:** Signed 8-bit weights with 16-bit voltages retained `100%` held-out escape detection, `0%` false positives, `4.32°` heading MAE, and a `0.988×` firing-rate ratio relative to `FP32`.

> **[Insert Image: `site/assets/quant_sweep.png`]**
> *Caption: Pruning threshold vs. SRAM budget (left), held-out compass MAE across precisions (center), and escape selectivity vs. footprint (right).*

---

## 4. Squeezing Determinism Into the Firmware

Inside `firmware/shrike_fly/`, a few low-level design choices made the difference between jittery sketches and deterministic behavior:

- **Bitset + `__builtin_ctz` Sparse Traversal:** All 4,800 spikes pack into `150` `uint32_t` words. `propagate_spikes()` masks out silenced stroke cells (`prev_w & ~ablated_w`) and jumps straight to active axons using CPU trailing-zero bit scans, skipping silent cells completely.
- **Resting Zero-Cost Skip:** Neurons resting at zero voltage with no refractory timer and no external drive bypass `int64` leak/threshold math entirely.
- **LUT Integer Trig:** Sensory tuning (`ER` sun angle, `PEN` velocity) and circular-mean `EPG` decoding use pure integer `Q12` cosine and `atan2` lookup tables (`sensory.cpp`, `decoder.cpp`) — zero `float` calls inside Core 1.
- **Zero-Copy `.sfly` Format:** LittleFS reads `/model.sfly` straight into one contiguous `MALLOC_CAP_INTERNAL` buffer with 4-byte-aligned CSR sections, checked by per-section CRC-32 and an embedded SHA-256 fingerprint verified during every USB `HELLO`.

> **[Insert Image: `site/assets/stroke_lesion.png`]**
> *Caption: Clicking neurons directly in the 3D connectome (or selecting a stroke preset) masks functional populations live on the ESP32-S3, collapsing gait and highlighting severed tracts in red.*

---

## 5. Four Real Things That Broke (and Honest Limits)

Publishing only the happy path hides the real engineering lessons. Four concrete issues we caught along the way:

1. **Core 0's `8 KB` Stack Overflow:** Turning on the 4,800-bit live spike trace originally crashed Core 0 (`Stack S/IO` hit zero) because COBS framing allocated large stack buffers per frame. Switching to a byte-by-byte streaming `CobsWriter` with zero dynamic allocation brought free stack headroom back to `~6 KB`.
2. **Attractor Hysteresis on `Cue +90° / -90°`:** Jumping the sun cue instantaneously from `+90°` to `-90°` fought the already-active `EPG–Delta7` bump and pinned the compass near `-44.7°`. Adding an explicit SNN membrane reset (`Clear Bump` / `SF_CTRL_RESET`) between angle steps recovered clean landmark tracking. Even then, cutting 4,800 cells out of 139k leaves `2,281` boundary neurons with `>50%` missing external inputs, creating a natural darkness pull near `-40°`.
3. **Why a Stroke-Collapsed Fly Can Still Jump:** Triggering a `CX + Walk` stroke silences `EPG`, `PEN`, `Delta7`, and `PFL` (paralyzing walking and compass steering), yet the fly still jumps from predators! That actually mirrors real fly neuroanatomy: the fast 2-cell `LPLC2 -> GF` escape reflex bypasses central-complex walking circuits. Only silencing `GF` / `LPLC2` (`Escape Reflex` or `Massive Total` stroke) blocks takeoff (`STRUCK`).
4. **Honest `(OVERRUN)` Timing Ceiling:** Core 1 completes resting ticks in **`855 µs`** (`0` missed deadlines). Under heavy bursts (`380–779` spiking neurons visiting `4,573–7,730` edges per step), one 240 MHz core takes **`1,457–1,575 µs`** (`p99` up to `2.3 ms`). Nothing crashes and zero telemetry frames drop (`Drop = 0`), but biological simulation time runs at roughly **`0.65×` real time** during intense bursts.

> **[Insert Image: `site/assets/ui_overview.png`]**
> *Caption: Final C++ Control Center with 16-sector polar compass, `Clear Bump` reset, Head-Sun angle error readout, lesion neuroanatomy tooltips, and clean session log controls.*

> **[Optional: Insert Demo Video Here]**
> *Live screen recording of USB telemetry, predator evasion, and interactive lesion experiments.*

---

## 6. Future Scope: Using Flash Memory to Swap Brain Circuits

At `4,800` neurons, `Q8V16` takes `208.35 KiB` of internal SRAM with ~`85–94 KiB` heap margin left. A full adult *Drosophila* connectome (~`139,248` neurons) is roughly **29× larger** — far beyond any microcontroller's SRAM if kept resident all at once.

**The solution isn't compressing weights down to broken 2-bit approximations. It's treating Flash memory as a swappable brain cartridge.**

Our Vicharak Shrike-Fi carries **8 MB of SPI Flash**, and our model binary is only **`173.6 KiB`**. Because `model_loader.cpp` already loads `.sfly` images dynamically from LittleFS into SRAM (`sf_sim_free()` -> file read -> `sf_load_sfly_from_buffer()` -> `sf_sim_init()`), we can store **10–15+ specialized connectome circuits** side-by-side in Flash and swap them into SRAM as behavioral context shifts:

- **Bank 0 (`/models/escape_compass.sfly`):** Visual loom escape + `EPG` navigation (`4,800` cells — running today).
- **Bank 1 (`/models/olfactory_mb.sfly`):** Antennal Lobe (`AL`) + Mushroom Body (`KC/MBON`) odor discrimination & associative valence.
- **Bank 2 (`/models/optomotor_flight.sfly`):** Wide-field `HS/VS` optic-flow stabilization & flight control.
- **Bank 3 (`/models/grooming_motor.sfly`):** Mechanosensory leg-cleaning hierarchy.

To avoid "amnesia" during a swap, firmware snapshots a tiny **~64-byte persistent state register** before unloading SRAM (current decoded `EPG` heading, angular velocity, threat arousal, recent odor valence), streams the target `.sfly` lobe from Flash in `~20 ms`, and seeds the incoming circuit's sensory and membrane state before resuming.

Paired with **Phase-2 FPGA acceleration** on Shrike-Fi's unused onboard **ForgeFPGA (`SLG47910`)** to offload sparse CSR synaptic accumulation (`propagate_spikes`), swapped sub-brains could hit `< 1,000 µs` deterministic real-time across a nearly complete sequential fly behavioral repertoire on a $10 board.

---

## Try It Yourself

Full source, prebuilt Windows/Linux/macOS binaries (`firmware/prebuilt/` — zero Arduino compile required), and the 57-test C++ parity suite are open-source on GitHub:

**`https://github.com/ANKITRA-J/shrikefly`**

```bash
git clone https://github.com/ANKITRA-J/shrikefly.git
cd shrikefly
./shrikefly.sh          # builds Mac C++ UI + flashes ESP32-S3
./shrikefly.sh --no-flash   # opens Control Center directly afterward
```
