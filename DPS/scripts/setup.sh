#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOME_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${SCRIPT_DIR}/config.sh"

export CUDA_VISIBLE_DEVICES="${GPU}"

BUILD_DIR="${HOME_DIR}/build"
SPDK_DIR="${HOME_DIR}/deps/spdk"
[[ "${DISKANN_DIR}" = /* ]] || DISKANN_DIR="${HOME_DIR}/${DISKANN_DIR}"
[[ "${SSD_LIST}" = /* ]] || SSD_LIST="${HOME_DIR}/${SSD_LIST}"

INDEX_PREFIX="${INDEX_DIR%/}/"
INDEX_FILE="${INDEX_PREFIX}_disk.index"
PQ_PREFIX="${INDEX_PREFIX}_pq"
PARTITION_FILE="${INDEX_PREFIX}_partition.bin"
GT_FILE="${INDEX_PREFIX}_gt10_relayout.ivecs"
NAV_DIR="${INDEX_PREFIX}nav"

case "${DATA_TYPE}" in
  float) DATA_SIZE=4; BASE_EXT=fbin ;;
  uint8) DATA_SIZE=1; BASE_EXT=u8bin ;;
  int8)  DATA_SIZE=1; BASE_EXT=i8bin ;;
  *) echo "DATA_TYPE must be float, uint8 or int8; got ${DATA_TYPE}" >&2; exit 1 ;;
esac
BASE_FILE="${INDEX_PREFIX}_base_relayout.${BASE_EXT}"

require_file() {
  if [ ! -f "$1" ]; then
    echo "File not found: $1" >&2
    [ -n "${2:-}" ] && echo "$2" >&2
    exit 1
  fi
}

setup_spdk() {
  for f in /sys/devices/system/node/node*/hugepages/hugepages-2048kB/nr_hugepages; do
    echo "${HUGEPAGES}" | sudo tee "$f" > /dev/null
  done
  grep Huge /sys/devices/system/node/node*/meminfo
  "${SPDK_DIR}/scripts/setup.sh" reset
  "${SPDK_DIR}/scripts/setup.sh"
}
