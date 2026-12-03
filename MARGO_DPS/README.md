# MARGO_DPS

Index build and page relayout code for DPS, based on MARGO.

## Dependencies
```bash
apt install build-essential make cmake g++ libboost-all-dev libaio-dev libgoogle-perftools-dev libmkl-full-dev
```

## Configuration
Edit `scripts/config.sh` for your environment.

| Variable | Description |
|---|---|
| `INDEX_DIR` | Output directory of the index (must not exist before the build) |
| `BASE_FILE` | Base vectors (`.fbin` / `.u8bin` / `.i8bin`) |
| `GT_FILE` | Ground truth file |
| `DATA_TYPE` | `float`, `uint8` or `int8` |
| `DIST_FN` | Distance function (e.g. `l2`) |
| `R`, `BUILD_L`, `B`, `M`, `BUILD_T` | Index build parameters |

## Usage
### 1. Index build
```bash
cd scripts
bash run_benchmark.sh release build
```

### Ground truth
If you do not have a ground truth file, compute it with the binary built in step 1 and set `GT_FILE` to its path before the relayout.
```bash
./release/tests/utils/compute_groundtruth --data_type float --dist_fn l2 \
  --base_file ${BASE_FILE} --query_file ${QUERY_FILE} --gt_file ${GT_FILE} --K 10
```

### 2. Relayout
```bash
cd scripts/my_gp
bash mcrun.sh
```

Outputs in `INDEX_DIR`:

| File | Description |
|---|---|
| `_disk.index` | Relayout disk index |
| `_pq_compressed.bin` | PQ codes in the relayout order |
| `_partition.bin` | Page partition |
| `_gt10_relayout.ivecs` | Ground truth in the relayout ids |
| `_base_relayout.{fbin,u8bin,i8bin}` | Base vectors in the relayout order |

The original index and PQ codes are kept as `_disk_beam_search.index` and `_pq_compressed_beam_search.bin`.
