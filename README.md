# ShrikeFly — Quantized Connectome-Derived *Drosophila* SNN on Vicharak Shrike-Fi

**ShrikeFly** extracts an authentic **4,800-neuron** chemical-synaptic subcircuit from the **FlyWire FAFB v783** adult *Drosophila melanogaster* connectome (LPLC2/LC4 looming-escape descending pathway + Central Complex EPG/PEN/PEG/Delta7/ER/PFL navigation & heading compass), compiles it into a strict CRC-checked compressed binary image (`.sfly`), executes bit-exact fixed-point LIF simulation on the **ESP32-S3** (internal SRAM only, **PSRAM disabled**), and streams framed binary telemetry over USB CDC to a GPU-batched **3D Ursina Interactive Neuroscience Laboratory**.

---

## Architecture Overview

```
Laptop (Offline Compiler & Reference)
  FlyWire FAFB v783 (annotations TSV + connections Parquet)
    -> tools/extract_flywire.py   (neurons.parquet, edges_raw.parquet, boundary_report.csv)
    -> tools/compile_model.py     (float_model.npz, model_q8v16.sfly, manifest.json)
    -> tools/validate_graph.py    (CRC/SHA-256, CSR, NT sign & C++ loader audit)

Vicharak Shrike-Fi (ESP32-S3 @ 240 MHz, 8 MB Flash, PSRAM Disabled, FPGA Unused)
  LittleFS (/model.sfly) -> Zero-Copy Internal SRAM Loader (sf_load_sfly_from_buffer)
    -> Core 1: 1 ms esp_timer LIF Engine (Q8V16: INT8 weights, INT16 membrane, INT32 accum)
    -> Core 0: COBS + CRC-32/ISO-HDLC Binary USB CDC Link (Protocol v1)

Desktop (3D Ursina Laboratory)
  desktop/fly_brain_3d.py
    -> Left Stage:  3D Fruit Fly Arena (visual landmark, darkness toggle, looming predator)
    -> Right Stage: 3D Batched Connectome Point Cloud (4,800 neurons colored by live rates)
    -> Backends:    Reference (C++ Host / Python) | Live ESP32 | Replay (.jsonl) | Preview
```

---

## Key Verified Metrics (`flywire_v783`, `Q8V16`, `N = 4,800`)

| Metric | Value | Source |
|---|---|---|
| Dataset Release | FlyWire FAFB `v783` | `Supplemental_file1_neuron_annotations.tsv`, `connections.parquet` |
| Extracted Subcircuit | **4,800 neurons**, **326,175 raw edges** | `data/processed/extraction_report.json` |
| Deployed Pruned Graph (`min_syn=10`, core `>=3`) | **46,438 directed edges** (56.9% of contacts) | `data/processed/manifest.json` |
| Model Binary (`build/model_q8v16.sfly`) | **173.63 KiB** (SHA-256: `19a5171f4b96...`) | `tools/compile_model.py` |
| Estimated Internal SRAM (`model + SfSimState`) | **208.35 KiB** (down from 528.5 KiB FP32) | `results/quantization/quant_sweep_results.json` |
| Firmware Flash & Static DRAM (`arduino-cli`, DIO 8M) | **360,022 B Flash (10%)**, **40,304 B DRAM (12%)**, leaving **287,376 B (280.64 KiB)** before setup | `build/live_flash.log` |
| On-Board ESP32-S3 Runtime (`240 MHz`, `/dev/cu.usbserial-*`) | Idle: **855 µs (`p99: 865 µs`, 0 missed)**; Heavy burst: **1,457 µs (`p99: 2,125 µs`)**; Free heap: **94,648 B**; **0 CRC errors** | `results/hardware/board_probe.json` |
| Host C++ Kernel Latency (`N=4,800, M=46,438`) | **57.0 µs median (p99: 91.5 µs)** | `results/hardware/host_benchmark.json` |
| Python vs C++ Reference Parity & Test Suite | **57 / 57 tests passing** | `build/test_results.txt` |

---

## Repository Structure

```
configs/
  flywire_v783.yaml               # Pinned URLs, column aliases, NT sign policy
  circuits/{combined,escape,heading}.yaml
  profiles/{f32,q8v16,q4v16,q8v8,q4v8,q2v16}.yaml
  experiments/{escape,heading}.yaml
reference/                        # Bit-exact numerical contracts & Protocol v1
  fixed_point.py                  # round_away_div, INT8/INT4/INT2 packing, bitmaps
  sensory.py                      # Deterministic Q12 trig & angular looming intensity
  decoder.py                      # Integer PVA heading & PFL motor readout
  model_format.py                 # .sfly v1 binary reader/writer & invariant checks
  protocol.py                     # COBS + CRC-32/ISO-HDLC frame & payload codecs
  float_snn.py, fixed_snn.py      # Continuous FP32 and discrete integer SNN engines
  cpp_kernel.py                   # ctypes bridge to host-compiled C++ firmware kernel
  experiments.py                  # Calibration / held-out escape & heading suites
firmware/
  shrike_fly/                     # ESP32-S3 Arduino sketch + portable C++17 kernel
  host_tests/                     # Native host shared library build (Makefile + bridge)
desktop/                          # Modular 3D Ursina neuroscience laboratory
tools/                            # Fetch, extract, compile, validate, sweep & build
tests/                            # Unit, format, protocol, parity & behavioral suites
docs/                             # Model card & hardware measurement reports
results/                          # Sweep JSON/PNG plots, behavioral & benchmark logs
```

---

## Quickstart

### 1. Environment & Host C++ Parity Library
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
make -C firmware/host_tests
pytest
```

### 2. Fetch, Extract, Compile & Validate (`flywire_v783`)
```bash
python tools/fetch_flywire_v783.py --use-hf-parquet
python tools/extract_flywire.py --mode flywire --config configs/flywire_v783.yaml --circuit configs/circuits/combined.yaml --out-dir data/processed
python tools/compile_model.py --processed-dir data/processed --profile configs/profiles/q8v16.yaml --out build/model_q8v16.sfly --min-syn 10 --preserve-core-min-syn 3
python tools/validate_graph.py --input data/processed --sfly build/model_q8v16.sfly
```

To generate the clearly labeled deterministic synthetic fixture (`N=202, M=1820`):
```bash
python tools/extract_flywire.py --mode synthetic --out-dir build/synthetic
python tools/compile_model.py --processed-dir build/synthetic --profile configs/profiles/q8v16.yaml --out build/synthetic/model_q8v16.sfly --min-syn 1 --preserve-core-min-syn 1
```

### 3. Quantization Sweep & Experiments
```bash
python -m reference.experiments --config configs/experiments/escape.yaml --profile cpp --sfly build/model_q8v16.sfly --manifest data/processed/manifest.json
python -m reference.experiments --config configs/experiments/heading.yaml --profile cpp --sfly build/model_q8v16.sfly --manifest data/processed/manifest.json
python tools/quantization_sweep.py --processed-dir data/processed --out-dir results/quantization
```

### 4. Firmware Flashing & Interactive 3D Lab
```bash
# Auto-detect port, flash LittleFS model + firmware, and verify live HELLO/METRICS:
python tools/build_firmware.py --sfly build/model_q8v16.sfly --port auto

# Launch 3D Ursina Neuroscience Lab (CPU reference or live connected Shrike-Fi ESP32-S3):
python desktop/fly_brain_3d.py --mode reference --sfly build/model_q8v16.sfly --brain-json build/brain_3d.json
python desktop/fly_brain_3d.py --mode hardware --port auto --sfly build/model_q8v16.sfly
```
