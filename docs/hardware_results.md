# ShrikeFly Hardware Build, Memory Fit & Benchmark Report

## 1. ESP32-S3 Firmware Build (`arduino-cli`)
- **Board Hardware Probed**: Vicharak Shrike-Fi (`ESP32-S3FN8 QFN56 rev v0.2`, `240 MHz`, `40 MHz` XTAL, `512 KiB` total internal SRAM split across IRAM/cache and `327,680 B` allocatable DRAM, `Embedded Flash 8MB (XMC)` `DIO`, MAC `ac:a7:04:03:fa:74`, CH9102 USB-UART at `/dev/cu.usbserial-5C3D1022851`)
- **Target FQBN**: `esp32:esp32:esp32s3:CDCOnBoot=default,UploadSpeed=460800,FlashMode=dio,LoopCore=0,EventsCore=0,FlashSize=8M,PartitionScheme=default_8MB,PSRAM=disabled`
- **Arduino Core**: `esp32:esp32 3.3.12` (Xtensa-LX7 @ 240 MHz; LIF kernel compiled with `-O3`)
- **Wireless / FPGA Status**: Wi-Fi/BLE unlinked; ForgeFPGA (`SLG47910`) disabled (`backend = 0`, ESP32-S3 standalone).
- **Compiled Footprint (`build/live_flash.log`)**:
  - Program storage (Flash): **`360,022 bytes` (`10.8%`, displayed `10%`)** of `3,342,336` bytes for UART probe build; **`364,688 bytes` (`10.9%`)** for prebuilt Dual-USB CDC release (`firmware/prebuilt/shrike_fly.bin`, LittleFS `model.sfly` at `0x670000`)
  - Total chip internal SRAM: **`512 KiB`** (no PSRAM; IRAM/cache reserve leaves `327,680 B` / `320 KiB` DRAM)
  - Static global/BSS DRAM: **`40,304 bytes` (`12.3%`, displayed `12%`)** of `327,680` bytes internal DRAM
  - Free internal DRAM available at boot before setup allocs: **`287,376 bytes` (`280.64 KiB`)**

## 2. Internal SRAM Budget Breakdown (`N = 4,800`, `M = 46,438`, `Q8V16`)
Zero-copy `.sfly` loading places read-only sections directly in one internal DRAM buffer (`g_model_buf`), paired with mutable state arrays (`SfSimState`) allocated via `MALLOC_CAP_INTERNAL`:

| Component | Allocation | Size (Bytes) | Size (KiB) |
|---|---|---:|---:|
| Zero-copy `.sfly` image (`CSR + weights + sensory + masks + CRC`) | `g_model_buf` | 177,800 | 173.63 |
| Membrane potential (`int16[4800]`) | `v_i16` | 9,600 | 9.38 |
| Synaptic accumulators (`int32[4800]`) | `accum` | 19,200 | 18.75 |
| Refractory counters (`uint8[4800]`) | `refractory` | 4,800 | 4.69 |
| Prev/Next/Ablated bitmaps (`3 * 150 uint32`) | `spikes_* / ablated` | 1,800 | 1.76 |
| Cluster spike counters & sensory scratch (`37 * 2 + 20 * 4`) | `cluster_counts / sensory_i_ext` | 154 | 0.15 |
| **Total Model + State Allocation** (`manifest.json`) | | **213,354** | **208.35** |
| Remaining Internal DRAM Margin (before stacks/CDC/LittleFS) | | **74,022** | **72.29** |

## 3. Native Host C++ Kernel Benchmarks (`results/hardware/host_benchmark.json`)
Compiled directly from `firmware/shrike_fly/src/*.cpp` with `-O2 -std=c++17`:

| Model | `N` | `M` | `file (KiB)` | Mean Firing (Hz) | Host `p50` (µs) | Host `p95` (µs) | Host `p99` (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|
| FlyWire `v783` `Q8V16` | 4,800 | 46,438 | 173.63 | 116.72 | 57.0 | 77.97 | 91.46 |
| Synthetic Ring `Q8V16` | 202 | 1,820 | 7.79 | 100.04 | 21.42 | 25.00 | 35.38 |

## 4. On-Board Shrike-Fi Measurements (`results/hardware/board_probe.json`)
Measured directly over live COBS + CRC-32/ISO-HDLC Protocol v1 at `460800` baud on `/dev/cu.usbserial-5C3D1022851`:
- **Handshake (`MSG_HELLO`)**: `session=421273`, `N=4,800`, `M=46,438`, `dt=1000 us`, `clusters=37`, `profile=1 (Q8V16)`, `backend=0`, SHA-256 `19a5171f4b96a99578813a238535188450013c324978cd1c4cae0909119546e8` (`sha256_match = true`).
- **Internal SRAM & RTOS Stacks (`MSG_METRICS`, zero PSRAM)**:
  - `free_internal_heap = 94,648 B` (`min_free_internal_heap = 94,364 B`, `largest_free_block = 51,188 B`–`65,535 B`)
  - Stack high-water marks remaining free: `ShrikeFlyBrain` (Core 1) = `7,416 B` (of `8,192 B`); `loopTask` (Core 0) = `3,096 B`
  - Prebuilt Dual-USB CDC release (`firmware/prebuilt/shrike_fly.bin`, probed on `/dev/cu.usbmodem1101`): `SHA-256 = 19a5171f4b96` (`match = true`), idle `p50 = 855 us / p95 = 855 us / p99 = 885 us / max = 956 us` (`missed = 0`), `free_internal_heap = 81,060 B` (`79.16 KiB`, shown as `79.2 KB` in UI due to Native USB-CDC / trace buffers).
- **240 MHz Core 1 Tick Latency (`dt = 1,000 us` target)**:
  - **Resting / Baseline (`4,578` ticks)**: **`p50 = 855 us`, `p95 = 855 us`, `p99 = 865 us`, `max = 944 us`**, **`missed_deadlines = 0`** (`1.0x` real-time).
  - **Heavy Active Loom + Heading Burst (`376` active neurons, `7,730` edge visits/tick)**: `p50 = 855 us`, `p95 = 1,745 us`, `p99 = 2,125 us`, `max = 2,588 us` (peak loom `latest_tick_us = 1,457 us`, cleanly asserting `TFLAG_SLOW_TIME` without silent drift or crashes).
- **Live Closed-Loop Behavioral & Protocol Checks (`623` RX / `239` TX frames, `0` CRC errors, `0` dropped frames)**:
  - `+90.0°` (`+9000 cdeg`) landmark input -> decoded EPG PVA heading **`+86.0°` (`+8600 cdeg`)**, balanced PFL L/R motors `750 / 750`.
  - Looming stimulus (`loom_u16 = 60,000`) -> **`264` escape events** fired (`GF`).
  - `CTRL_ABLATE_GROUP(gid=4, GF)` -> `ACK status=0`, subsequent max-loom escape delta = **`0`**.
  - `CTRL_RESTORE_ALL` (`status=0`), `CTRL_ENABLE_TRACE` (`tick=8,450`, `600 B` / `4,800`-bit bitmap with `506` active spikes), `CTRL_DISABLE_TRACE` (`status=0`), `CTRL_RESET` (`status=0`, clean session rotation `421273 -> 2660490793`).
