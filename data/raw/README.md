# Raw FlyWire FAFB v783 Data Directory

Raw dataset files are kept **immutable** and excluded from Git (`data/raw/*` in `.gitignore`).

## Pinned Sources (Release v783 / 783.0)

1. **Neuron Annotations (`Supplemental_file1_neuron_annotations.tsv`)**
   - Source: `https://raw.githubusercontent.com/flyconnectome/flywire_annotations/main/supplemental_files/Supplemental_file1_neuron_annotations.tsv`
   - License: CC-BY-4.0 (Schlegel et al. 2024, Nature; Berg et al. 2025)

2. **Proofread Chemical Connectivity (`proofread_connections_783.feather`)**
   - Source: `https://zenodo.org/records/10676866/files/proofread_connections_783.feather?download=1`
   - License: CC-BY-4.0 (FlyWire Consortium, Zenodo 10676866)
   - Expected MD5: `f48f972d262323a102aed49af1396b8a`

To download and verify checksums:
```bash
.venv/bin/python tools/fetch_flywire_v783.py
```
