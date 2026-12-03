# DPS

GPU-SSD hybrid vector search with dynamic page search, based on GustANN.
The index is built and relayout with [MARGO_DPS](../MARGO_DPS).

## Requirements
+ CPU: x86 CPU supporting huge pages (`grep pdpe1gb /proc/cpuinfo`)
+ GPU: NVIDIA GPU with CUDA
+ SSD: NVMe SSDs managed by SPDK, with no partitions or filesystems on them
  - `nvme format` can be used to format a disk. **This erases all data on the disk.**
  - The in-memory backend can be used instead of SPDK.
+ Root privilege for SPDK

## Dependencies
```bash
apt install make cmake g++ libaio-dev libgoogle-perftools-dev libboost-all-dev libmkl-full-dev libjemalloc-dev python3-numpy
```
Other dependencies are in `deps/`.

## Build
SPDK:
```bash
cd deps/spdk
sudo scripts/pkgdep.sh
./configure
make -j
cd ../..
```

DiskANN (used to build the navigation graph):
```bash
cd deps/DiskANN
mkdir -p build && cd build
cmake ..
make -j
cd ../../..
```

DPS:
```bash
mkdir -p build && cd build
cmake ..
make -j
cd ..
```
To build without SPDK, run `cmake -DGUSTANN_USE_SPDK=OFF ..`.

## Configuration
Edit `scripts/config.sh` for your environment.

| Variable | Description |
|---|---|
| `INDEX_DIR` | Index directory produced by MARGO_DPS (same as its `INDEX_DIR`) |
| `QUERY_FILE` | Query vectors (`fvecs` / `bvecs`) |
| `DATA_TYPE` | `float`, `uint8` or `int8` |
| `DIST_FN` | Distance function (e.g. `l2`) |
| `GPU` | GPU id |
| `SSD_LIST` | File listing the PCIe addresses of the SSDs, one per line |
| `HUGEPAGES` | Number of 2MB huge pages per NUMA node |
| `NAV_SAMPLES`, `NAV_R`, `NAV_L` | Navigation graph size and build parameters |
| `IO_BACKEND` | `spdk` or `memory` |
| `TOPK`, `EF_SEARCH` | Number of results and search list size |
| `MINI_BATCH`, `THREADS`, `CTX_PER_THREAD` | Queries per mini-batch, worker threads, mini-batches per thread |
| `REPEAT` | Number of times the query set is repeated |
| `PAGE_EXPAND_MODE` | `cond_all_nodes` (dynamic page search), `all_nodes` or `target_only` |
| `BUSY_MODE`, `GPU_BUSY_PCT` | Width controller mode (`D`) and its threshold (%) |
| `EXPAND_MAX` | Maximum page search width (`0` = whole page) |
| `PAGE_STAGING` | `never` or `auto` |
| `GPU_CACHE_PERCENT`, `CACHE_PERCENT` | Hot-page cache in GPU memory / DRAM (%) |

To find the SSD addresses, run `sudo ./deps/spdk/scripts/setup.sh` and collect the addresses in the `XXXX:XX:XX.X` format:
```plain
0000:8b:00.0
0000:8d:00.0
```

## Usage
### 1. Index build and relayout
Build the index and run the relayout with MARGO_DPS. This writes the relayout index, PQ data, ground truth and base vectors to `INDEX_DIR`.

### 2. Navigation graph
```bash
bash scripts/gen_pivot_graph.sh
```
Builds the navigation graph from the relayout base vectors into `INDEX_DIR/nav`.

### 3. Write the index to SSD (SPDK only)
```bash
sudo bash scripts/write_spdk.sh
```

### 4. Search
```bash
sudo bash scripts/run.sh
```
Options not in `config.sh` can be appended, e.g. `bash scripts/run.sh --log_file run.log`.

QPS, recall and the number of SSD I/Os are printed as `[REPORT]` lines (`QPS`, `RECALL`, `IO`).

## Acknowledgement
Some GPU kernel implementations are from [CuHNSW](https://github.com/js1010/cuhnsw).
