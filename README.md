[Dynamic Page Search for GPU-Based Disk-Resident ANNS]

This repository contains the implementation and experimental artifacts for our paper, "[Dynamic Page Search for GPU-Based Disk-Resident ANNS]," submitted to PVLDB.

## Getting Started

```bash
git clone --recursive https://github.com/samsungDS-PoCs/DPS.git
```

See [DPS/readme.md](DPS/readme.md) and [MARGO_DPS/README.md](MARGO_DPS/README.md) for build and run instructions.

## License

[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc-sa/4.0/)

This work is licensed under a
[Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License](https://creativecommons.org/licenses/by-nc-sa/4.0/).
See [LICENSE](LICENSE) for the full text.

### Third-party components
- `MARGO_DPS` is based on [DiskANN](https://github.com/microsoft/DiskANN) and includes third-party code
  (MIT, Apache-2.0). See [MARGO_DPS/LICENSE](MARGO_DPS/LICENSE) for details.
- Git submodules (`DPS/deps/*`, `MARGO_DPS/graph_partition`) are distributed under their own respective licenses.
