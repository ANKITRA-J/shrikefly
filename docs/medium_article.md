# Putting 4,800 Real Fruit Fly Neurons Inside an ESP32-S3 (512 KiB SRAM)

*How I extracted two biological circuits from FlyWire v783, chose ESP32-S3 standalone execution over ForgeFPGA, replaced a Python prototype with a 1.35 MB C++/OpenGL Control Center, and how Flash bank-switching can scale toward a whole insect brain.*

---

Most embedded neural demos cheat slightly: the laptop does the real simulation while the microcontroller mostly shuttles serial telemetry. For **ShrikeFly**, I flipped that split cleanly. My macOS app acts strictly as a virtual arena, sensory generator, and real-time oscilloscope, while **every membrane leak, synaptic spike, heading vector decode, and escape decision** executes natively inside the **512 KiB internal SRAM** (`208.35 KiB` brain + state footprint inside `280.64 KiB` allocatable boot DRAM, leaving `~92.4 KiB` free heap in the UART probe or `~79.2 KiB` with Dual-USB CDC active) on a **Vicharak Shrike-Fi (`ESP32-S3FN8` @ 240 MHz)** with PSRAM disabled.

Here is my build log — why I rejected the onboard FPGA in favor of the ESP32-S3, how pruning and quantization behaved on real connectome edges, four hardware bugs I had to fix, and how Flash cartridge swapping opens the door to complete whole-brain behavior on $10 silicon.

---

## 1. Why I Chose the ESP32-S3 Over the Onboard ForgeFPGA

The Vicharak Shrike-Fi pairs a dual-core **ESP32-S3** (`240 MHz`, `8 MB` Flash) right beside a **Renesas SLG47910 ForgeFPGA**. Early in design, I evaluated running neural updates inside the FPGA fabric and quickly ruled it out on hard resource numbers:

- The `SLG47910` contains only **1,120 LUTs, 4 KiB BRAM, and 640 bytes of distributed RAM**, with no hardware floating-point unit and nowhere near enough memory to hold `46,438` synaptic edges and `4,800` neuron accumulators.
- The internal ESP32↔FPGA link is a 4-wire SPI bus. Even at 4 MHz, pushing 512 16-bit currents and reading back a 64-byte spike bitmap in a sequential cycle takes over **`2,176 µs`** before compute or CS overhead — already slower than an entire `1 ms` biological tick.

Rather than miniaturizing the brain down to a 128-neuron FPGA toy circuit, I left the FPGA unused (`backend = 0`), turned **PSRAM completely off** for deterministic internal DRAM timing, and mapped the entire **4,800-neuron** connectome onto the **ESP32-S3** using pure fixed-point integer math.

### The Clean Hardware–Desktop Split
- **ESP32-S3 (`firmware/shrike_fly/`):** Core 1 runs a deterministic `Q8V16` LIF tick loop inside internal SRAM (`173.63 KiB` `.sfly` image + `34.72 KiB` runtime state = **`208.35 KiB`** total). It decodes circular-mean `EPG` heading, bilateral `PFL` walking drive, `GF` jump takeoff commands, and live `4,800`-bit stroke/lesion masks. Core 0 handles framed `COBS + CRC-32/ISO-HDLC` USB/UART I/O and optional 600-byte full-brain spike rasters.
- **Native macOS Control Center (`build/ShrikeFlyControl`):** An early Python/Ursina 3D prototype dropped frames and introduced jitter, so I rebuilt the desktop app from scratch in **C++17, Objective-C++ (Cocoa), OpenGL 3.2 Core, and Dear ImGui** (`4,512` LOC, `1.35 MB` ARM64 executable, **zero Python needed at runtime**). Background async serial threads keep UI rendering smooth at 60 FPS while ESP32-S3 handles 100% of neural computation.

> **[Insert Image: `site/assets/evasion_demo.gif`]**
> *Caption: Live ESP32-S3 USB recording (`Port: /dev/cu.usbmodem1101`). An approaching predator shrinks onto the retina (`LPLC2`), fires the 2-cell Giant Fiber escape takeoff (`GF React 322 ms`, `+274 ms` margin before impact), spikes the live 4,800-neuron trace raster, and logs `EVADED`.*

---

## 2. Carving Two Working Circuits Out of 139,248 Neurons

Instead of training weights from scratch with gradient descent, I started directly from electron-microscopy wiring in **FlyWire FAFB `v783`**: **139,248 annotated neurons** and **15,091,983** directed chemical connections. `tools/extract_flywire.py` seeds **707 core cells** and expands three hops within candidate partners to **4,800 neurons** (`326,175` raw chemical edges):

1. **Circuit A — Visual Looming Escape:** 210 `LPLC2` visual projection neurons (plus `LPLC1` and `LC4`) converging directly onto **2 bilateral Giant Fiber (`GF / DNp01`)** command cells.
2. **Circuit B — Central Complex Compass & Steering:** 278 `ER` landmark gates projecting into a 16-wedge `EPG` heading ring sharpened by 42 `Delta7` inhibitory interneurons, shifted during rotation by 42 `PEN1/PEN2` turn integrators (`+3.4°..+5.5°` right vs. `-5.1°..-6.4°` left shift), and feeding 36 `PFL2/PFL3` + 14 `PFL1` (**`50` total `PFL`**) descending walking steering outputs.

During extraction, three biological constraints proved essential. I kept cholinergic synapses excitatory (`+1`), GABAergic synapses inhibitory (`-1`), modeled context-specific glutamatergic inhibition on `Delta7` and `ER`, and explicitly excluded `15,680` neuromodulator edges (`DA`/`SER`/`OCT`) plus `4,267` edges with neurotransmitter confidence `< 0.35`. Instead of hand-assigning angles to the 16 `EPG` wedges, I computed each cell's circular preferred angle directly from the **connectivity eigenmodes** of the biological `EPG–CX` synaptic graph. And because pulling 4,800 cells out of 139k leaves `2,281` boundary neurons missing >50% of their upstream external inputs, I logged a full `boundary_report.csv` and balanced missing drive via calibrated tonic currents.

---

## 3. How I Fitted & Quantized Real Synapses Without Training (`INT8` vs `INT4`)

Continuous `FP32` arrays for this subgraph require **`528.5 KiB`** — exceeding the `ESP32-S3FN8`'s entire **`512 KiB` internal SRAM** (split across IRAM, cache, and `327,680 B` / `320 KiB` of DRAM, leaving `280.64 KiB` free at boot after static drivers load). Unlike statistical weights produced by gradient descent, EM connectome counts span several orders of magnitude across neuron classes, so I built a four-stage post-training quantization pipeline in `tools/compile_model.py`:

1. **Salience-Preserving Edge Pruning (`min_syn = 10` + Core `>= 3`):** Setting a blanket `min_syn >= 10` floor shrank SRAM down to `166.09 KiB`, **but degraded heading accuracy to `49.24°` MAE** by cutting weaker recurrent Central Complex synapses (`32,011` edges). Just as salient-channel protection prevents collapse in low-bit Transformer quantization (`AWQ` / mixed-precision outlier preservation), lowering the threshold strictly for verified core biological pathways down to `min_syn >= 3` restored **`14,427` structural exceptions** (`46,438` total directed edges, `56.87%` of `1,347,386` signed contacts) and dropped held-out cue error straight down to **`4.32°` MAE** inside **`208.35 KiB`** SRAM (`173.63 KiB` `.sfly` + `34.72 KiB` state).
2. **Per-Neuron E/I Target Normalization (`target_normalized`):** Instead of dividing all edges by one global constant, each postsynaptic neuron sums its incoming positive contacts (`E_i`) and negative contacts (`I_i`), applies a denominator floor of `30.0`, and rescales excitatory synapses toward **`7.2`** and inhibitory synapses toward **`6.5`** (`w_norm = syn * (target / max(sum_i, 30.0))`). This equilibrates firing dynamics cleanly without backprop.
3. **Symmetric `P99` Percentile Quantization & Headroom Scaling (`Q8V16`):** Naive min/max scaling lets rare high-synapse outliers squash typical edges toward zero. Instead, `compile_model.py` calibrates the integer weight scale at the **99th percentile (`P99`)** of `|w_norm|` with `15%` headroom (`weight_unit = round(P99(|w_norm|) * V_unit / (0.85 * q_max)) = 155` at `V_unit = 4096`, `q_max = 127`). Signed values map to symmetric **`[-127, +127]`** (`-128` reserved) via half-away-from-zero rounding (`floor(|x| + 0.5)`), leaving only **`0.79%`** zeroed and **`0.61%`** clipped weights. Dropping to **`INT4` (`Q4V16`, `q_max = 7`)** under the same `P99` scaling makes steps `18.1×` coarser, quantizing **`62.51%` of all edges to zero** and destroying the sparse `LPLC2 -> GF` escape link (`0%` escape detection, `180.00°` cue MAE).
4. **Mixed-Precision State (`INT32` Accumulator, `INT16` V, `Q15` Leak) & Zero-Copy `.sfly`:** Spiking axons accumulate `INT8` weights into `INT32` buffers, scale once per tick (`accum * weight_unit`), add `Q12` sensory currents, and decay **`INT16` voltage** (`threshold = 4096`, `lower_bound = -8192`, `2`-step refractory) using `Q15` exponential math (`alpha_q15 = 29648 / 32768`, rounded away from zero `(num + 16384) >> 15`). Shrinking voltage to `INT8` (`Q8V8`, `v_unit = 64`) kept escape (`100%`) and cue lock (`4.52°`), **but cut darkness working-memory confidence by 3× (`0.106` vs `0.328`)**. Packing the graph into 10 CRC-32 CSR sections gave **`100%` held-out escape, `0%` false positives, `4.32°` cue MAE, `0.988×` `FP32` rate parity**, and **`57/57`** bit-exact C++ host parity tests (`57 µs` per tick on Apple Silicon).

> **[Insert Image: `site/assets/quant_sweep.png`]**
> *Caption: Pruning threshold vs. SRAM budget (left), held-out compass MAE across precisions (center), and escape selectivity vs. footprint (right).*

---

## 4. Dual-Core Firmware Architecture & Why I Dropped Python for C++

Inside `firmware/shrike_fly/`, **Core 1** owns a timer-paced `1 ms` SNN task (`snn_core1_task`), isolated from **Core 0** serial/USB interrupts (`LoopCore=0, EventsCore=0`):

- **Bitset + `__builtin_ctz` Sparse Propagation:** All 4,800 pre-synaptic spikes sit packed into `150` `uint32_t` words. Each step masks out ablated stroke cells (`prev_w & ~ablated_w`) and jumps directly to firing axons via CPU trailing-zero scans, skipping silent cells entirely.
- **Zero-Cost Resting Fast-Path & LUT Trig:** Neurons at resting `0` voltage with empty refractory timers and no external input skip leaky integration math altogether. Landmark cosines and circular `EPG` `atan2` vector averaging run strictly with integer `Q12` and centidegree lookup tables (`sensory.cpp`, `decoder.cpp`).
- **Zero-Copy `.sfly` Boot Verification:** LittleFS loads `/model.sfly` straight into one contiguous internal-DRAM block checked by per-section CRC-32 and an embedded SHA-256 fingerprint verified during every USB `HELLO`. Compiled binary size is **`360,022 B` Flash (`10.8%` UART; `364,688 B` / `10.9%` Dual-USB prebuilt)** and **`40,304 B` static DRAM (`12.3%`)**, keeping **`~92.4 KiB` (`94,648 B`)** free heap in UART benchmark or **`~79.2 KiB` (`81,060 B`)** in Dual-USB CDC release.

Meanwhile, Core 0 polls both CH9102 UART (`460800` baud) and Native USB CDC, streaming `~4 kB/s` telemetry at 33 Hz plus on-demand `600`-byte full-brain spike rasters. On the desktop side, moving off Ursina/Python into native **`C++17 + OpenGL 3.2 + Dear ImGui`** eliminated Python GC freezes and unlocked single-VBO `4,800`-neuron rendering with traveling axon signal packets, eye-level compass zoom, and direct 3D click-to-lesion neuroanatomy tooltips.

---

## 5. Measured Hardware Results & Four Real Bugs Fixed on Silicon

Probing the live ESP32-S3 (`results/hardware/board_probe.json`) and running held-out behavioral suites confirmed every circuit end-to-end:

- **Escape & Causal Proof:** `100%` held-out escape detection across four looming speeds (`441 / 559 / 578 / 263 ms` GF reaction) and `0%` false positives. On hardware (`loom = 60,000`), `GF` fired `264` escape events; ablating just those **2 `GF` cells** over USB immediately dropped escape events to **`0`**.
- **Compass Tracking & Ablations:** `+90°` sun input decoded live on ESP32-S3 to **`+86.0°`** (`+84.86°` ref, conf `0.919`); `-90°` locked to **`-80.91°`**. Silencing `EPG` stops spikes (`0` in 200ms); silencing `PEN` destroys confidence (`0.103`); silencing `Delta7` unleashes `3,352` unfocused spikes with valid lock lost.
- **USB Integrity:** Across `623` RX / `239` TX packets including live 600-byte brain trace dumps (`506` firing bits captured at tick 8,450), USB recorded **`0` CRC errors** and **`0` dropped frames**.

Four concrete hardware bugs surfaced during bring-up:
1. **Core 0 `8 KB` stack crash:** Stack-allocated COBS frame buffers crashed Core 0 as soon as `4800b Trace` started; rewriting `protocol.cpp` around an in-place streaming `CobsWriter` + static RX frame structs restored `~6 KB` stack margin.
2. **Why a walking-paralyzed fly still jumps:** Silencing `EPG + PEN + Delta7 + PFL` (`CX + Walk` stroke) collapses posture into leg/wing seizures, yet the fly still jumps when threatened. That reflects real fly wiring: the 2-cell `LPLC2 -> GF` escape reflex bypasses central-complex walking circuits (`Escape Reflex` or `Massive Total` strokes cut `GF` takeoff).
3. **Attractor hysteresis on `Cue +90/-90`:** Jumping `180°` instantaneously fought old ring activity near `-44.7°` until I pulsed `SF_CTRL_RESET` (`Clear Bump`) between step targets. Extracting 4,800 cells out of 139k also leaves natural darkness pull toward `-40°` without whole-brain inputs.
4. **Idle vs. burst timing:** Core 1 clears idle steps in **`855 µs`** (`0` missed deadlines). Heavy active bursts (`376–779` spiking cells across `4,573–7,730` edges) stretch one step to **`1,457–1,575 µs`** (`p99 = 2,125 µs`), pacing cleanly at `~0.65×` real time with **`0` dropped frames**.

> **[Insert Image: `site/assets/stroke_demo.gif`]**
> *Caption: Live CX + Motor stroke silencing 185 neurons (`EPG`, `PEN`, `Delta7`, `PFL`) directly on ESP32-S3, collapsing gait into tremor, losing `EPG` compass lock (`NO LOCK`), flagging dead axons in 3D with pulsing red `X` markers, and restoring everything instantly on `Recover (J)`.*

> **[Insert Image: `site/assets/compass_demo.gif`]**
> *Caption: Zoomed `2.65×` eye-level Central Complex view on live ESP32-S3 hardware: swinging the visual `Sun` landmark from `+90°` to `-90°` shifts the `EPG` polar ring bump cleanly before switching to `Darkness` working-memory hold.*

---

## 6. Future Scope: Using Flash Memory to Swap Brain Circuits

My 4,800-neuron `Q8V16` model fits cleanly inside **`208.35 KiB`** out of the board's **`512 KiB` internal SRAM** with **`~92.4 KiB` (`94,648 B`)** free heap remaining in UART benchmark (**`~79.2 KiB` / `81,060 B`** in the prebuilt Dual-USB release), whereas the complete adult *Drosophila* connectome (`139,248` neurons) is roughly **29×** too big for microcontroller SRAM all at once.

Instead of crushing synaptic weights down to broken 2-bit approximations, the practical path forward turns the Shrike-Fi's **8 MB SPI Flash into a swappable brain cartridge bank**:

> **[Insert Image: `site/assets/flash_swap.png`]**
> *Caption: Modular Flash circuit paging: 8 MB SPI Flash stores multiple quantized `.sfly` connectome lobes while a ~64-byte context register seeds the active SRAM slot on swap.*

- Because `model_loader.cpp` already validates and loads self-contained `.sfly` images dynamically from LittleFS into SRAM via CRC-32 checks, `8 MB` Flash easily holds **10–15+ specialized lobes** at `~175–300 KiB` each:
  - **Bank 0 (`/models/escape_compass.sfly`):** Visual loom escape + `EPG` sun compass (`4,800` cells — running live today).
  - **Bank 1 (`/models/olfactory_mb.sfly`):** Antennal Lobe (`AL`) + Mushroom Body (`KC / MBON`) odor valence and associative learning.
  - **Bank 2 (`/models/optomotor_flight.sfly`):** Wide-field `HS / VS` optic-flow stabilization and wing steering.
  - **Bank 3 (`/models/grooming_motor.sfly`):** Mechanosensory anterior/posterior leg cleaning circuits.
- **Persistent Context Hand-Off (~64 bytes):** Before unloading an active model (`sf_sim_free()`), firmware saves a tiny persistent register (decoded `EPG` heading, threat arousal, recent reward/odor valence), reads the incoming `.sfly` circuit from Flash into SRAM in `~20 ms`, and seeds its sensory drives cleanly before issuing a new `HELLO` session.

One $10 microcontroller could cycle seamlessly through navigation, predator escape, foraging, flight stabilization, and grooming sequentially at full `Q8V16` biological fidelity.

### Or Step Up to Whole-Brain Execution on Vicharak Vaaman & Vicharak Axon

If I want to load **all `139,248` FlyWire `v783` neurons and `15,091,983` directed pairs simultaneously** without lobe swapping, the full graph (`uint32` column indices + `INT8` weights + `INT16/INT32` state) occupies **`73.47 MiB`** in `Q8V16` (`116.92 MiB` unquantized `FP32`). Moving up in the **Vicharak** hardware ecosystem puts the entire fly brain inside live board memory at once:

- **Vicharak Vaaman (`Rockchip RK3399` + `Efinix Trion T120` FPGA):** Unlike the tiny `SLG47910` on Shrike-Fi (`1,120` LUTs, `4 KiB` BRAM), **Vaaman** pairs Dual Cortex-A72 + Quad Cortex-A53 (`2–4 GB` LPDDR4, eMMC, PCIe Gen 2.1 NVMe) with a **Trion T120 FPGA (`112,128` logic elements, `5,407 Kb` embedded BRAM, `320` 18×18 multipliers) wired directly to dedicated `512 MB` (up to `1 GB`) `DDR3L` FPGA RAM**. `73.47 MiB` for the unpruned `139,248`-neuron `Q8V16` connectome fits nearly **`7×` over** inside FPGA-attached DDR3L, letting parallel integer accumulators chew through full-brain spikes directly in fabric.
- **Vicharak Axon (`Rockchip RK3588`, or `Axon-Lite` on `RK3576`):** Pairs 8 ARM cores (`4× Cortex-A76 + 4× Cortex-A55`), **`4 GB–32 GB` LPDDR4X/LPDDR5** (commonly `8 GB`; `2–8 GB` on Axon-Lite), `32/128 GB` eMMC + M.2 NVMe, and a **`6 TOPS` `INT4/INT8/INT16/FP16` matrix compute accelerator**. With gigabytes of high-bandwidth LPDDR5, **Axon loads the entire `139,248`-neuron adult fruit fly brain resident in RAM — even unpruned in `Q8V16` or full `FP32`** — while leaving plenty of headroom to run live 3D telemetry right on the same single-board computer.

---

## Run or Flash It Yourself

Full source, native 1.35 MB C++/OpenGL Control Center, prebuilt zero-compile Windows/Linux/macOS binaries (`firmware/prebuilt/`), and all `57` host parity tests live in my GitHub repository:

**`https://github.com/ANKITRA-J/shrikefly`**

```bash
git clone https://github.com/ANKITRA-J/shrikefly.git
cd shrikefly
./shrikefly.sh              # builds Mac C++ UI + flashes ESP32-S3
./shrikefly.sh --prebuilt   # flashes precompiled binaries (no Arduino IDE needed)
./shrikefly.sh --no-flash   # opens Control Center directly afterward
```
