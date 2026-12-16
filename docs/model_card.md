# ShrikeFly Model Card (`flywire_v783`, `Q8V16`)

## 1. Model Identity & Provenance
- **Release**: FlyWire FAFB `v783` (materialization 783)
- **Raw Sources**:
  - `Supplemental_file1_neuron_annotations.tsv` (`139,248` neurons, SHA-256: `b214970b55d2fbe0853bba536fdcb9e28730f4eb7ab06f600491df795da683cd`)
  - `connections.parquet` (`15,091,983` directed pairs, SHA-256: `2b9993bc1c8cac8e99431defafc4c2c890a00d02425621bfe416afd80ea4e15f`)
- **Compiled Artifact**: `build/model_q8v16.sfly` (173.63 KiB, SHA-256: `19a5171f4b96a99578813a238535188450013c324978cd1c4cae0909119546e8`)
- **Attribution & License**: CC-BY-4.0 (Schlegel et al. 2024; Dorkenwald et al. 2024 / FlyWire Consortium).

## 2. Subcircuit Selection Criteria (`configs/circuits/combined.yaml`)
1. **Seeds (`707` neurons)**: `LPLC2` (210), `GF`/`DNp01` (2 bilateral cells, left & right), `EPG` (51 incl. `EPGt`), `PEN_a`/`PEN1` (20), `PEN_b`/`PEN2` (22), `PEG` (20), `Delta7` (42), `ER` ring neurons (219 seeds; 278 total after Stage 1 expansion), `PFL2` (12), `PFL3` (24), `FC2` (85).
2. **Stage 1 Pathway Expansion (`1-hop`, `>=5` synapses)**:
   - Visual escape (`+227` -> `934`): `LC4`, `LPLC1`, etc.
   - Heading visual ring (`+210` -> `1,144`): `TuBu`, `ExR`, `AOTU`, `MeTu`.
   - Heading/steering CX (`+990` -> `2,134`): `PFN`, `hDelta`, `vDelta`, `FB`, `FC`, `PFL1`.
3. **Multi-Hop Expansion Strictly Within Candidate Pools**: Hop 2 (`+2,289` -> `4,423`), Hop 3 top synapse-ranked (`+377` -> **`4,800` biological neurons**).

### Neurotransmitter Policy (`configs/flywire_v783.yaml`)
- Excitatory (`+1`): `acetylcholine` and default `glutamate`.
- Inhibitory (`-1`): `gaba` and context-specific `glutamate` on `Delta7` and `ER`.
- Excluded modulators / uncertain signs (across the `326,175` min-1 induced edges): `15,680` modulator edges (`DA`/`SER`/`OCT`) and `4,267` edges with `top_nt_conf < 0.35` or unresolved NT.
- Notice: 1 of 42 `Delta7` annotations carries `top_nt = acetylcholine` in the raw TSV and is explicitly retained with positive sign rather than silently overridden.

## 3. Calibration, Pruning & Quantization Decisions
- **Pruning**: `min_syn = 10` on general interneuron edges with verified biological core-pathway preservation down to `min_syn = 3` (`14,427` additional core edges kept), yielding **`46,438` directed edges** (`56.87%` of retained synaptic contacts).
- **EPG Angular Tuning & PEN Handedness**: EPG preferred angles (`37` total clusters, `16` occupied EB wedges) are extracted from EPG↔CX connectivity eigenvectors and verified against empirical `EPG -> PEN -> EPG` angular shifts (`right PEN` shifts `+3.4°..+5.5°`, `left PEN` shifts `-5.1°..-6.4°`).
- **Calibration (`target_normalized`)**: Separate per-neuron excitatory (`exc_target = 7.2`) and inhibitory (`inh_target = 6.5`, floor `30`) normalization with discrete LIF constants `alpha_q15 = 29648` (~`exp(-1/10)` ms), `threshold = 4096`, `lower_bound = -8192`, `refractory_steps = 2`.
- **Selected Quantization (`Q8V16`)**: Signed `INT8` (`weight_unit` auto-calibrated at 99th percentile / `0.85 * 127`) with `INT16` voltage and `INT32` accumulator (`0.79%` zeroed weights, `0.61%` clipped).

## 4. Measured Validation Results & Known Limitations

| Variant | Est. SRAM (KiB) | Held-out Escape Det / FP | Held-out Cue MAE | Darkness Mean Conf | Rate Ratio vs `f32` |
|---|---:|---:|---:|---:|---:|
| `f32` | 528.5 | 100% / 0% | 51.00° | 0.492 | 1.000 |
| **`q8v16`** | **208.4** | **100% / 0%** | **4.32°** | **0.328** | **0.988** |
| `q8v8` | 203.7 | 100% / 0% | 4.52° | 0.106 | 0.998 |
| `q4v16` | 185.7 | 0% / 0% | 180.00° | 0.057 | 0.853 |
| `q4v8` | 181.0 | 0% / 0% | 135.86° | 0.094 | 0.751 |
| `q2v16` | 174.3 | 0% / 0% | 4.68° | 0.000 | 0.031 |

### Explicit Limitations & Unresolved Biological Behaviors
1. **Boundary Truncation**: Extracting a 4,800-neuron subgraph from a ~139k-neuron whole brain omits external inputs; `2,281 / 4,800` cells have `external_in_fraction > 0.5` (`data/processed/boundary_report.csv`).
2. **Darkness Pinning & Angular Velocity Integration**: In the un-reweighted FlyWire chemical LIF model, discrete attractor asymmetry (`EPG` bin sizes `1..8`, asymmetric `ER`/`Delta7` fan-in) pulls several headings in darkness toward a strong discrete basin near `-40°` and prevents uniform CW/CCW integration under subthreshold velocity drive without conductance-level plasticity. The separate synthetic ring fixture (`build/synthetic/model_q8v16.sfly`) demonstrates symmetric CW (`+56.2°`) and CCW (`-56.2°`) bump integration.
3. **INT4/INT2 Post-Training Collapse**: P99-calibrated uniform `INT4` zeroes `62.5%` of edges (eliminating weaker `LPLC2 -> GF` synapses), proving `INT8` weight precision (`Q8V16`) is required for direct post-training connectome compression without per-channel or QAT reweighting.
4. **Omitted Biophysics**: Electrical gap junctions, graded synaptic transmission, receptor kinetics (`NMDA`/`nAChR` time constants), and neuromodulatory plasticity are outside this chemical LIF model.
